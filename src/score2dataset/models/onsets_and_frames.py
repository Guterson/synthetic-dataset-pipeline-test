"""Onsets and Frames (O&F) multi-task neural network architecture.

Implements independent parallel convolutional streams for onset and frame
activation prediction, utilizing onset masks as explicit frame gating criteria,
wrapped in an automated scheduler-compliant lifecycle engine.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Project-wide infrastructure imports
from score2dataset.models.onset_detector import OnsetDetector
from score2dataset.processors.asymmetric_loss import AsymmetricBCEWithLogitsLoss
from score2dataset.processors.peak_finder import PeakPickingFrameDecoder


class AcousticFrontEndHead(nn.Module):
    """Standardized 2D CNN block used to featurize log-mel spectrogram arrays."""

    def __init__(self, n_mels: int = 229, out_channels: int = 88) -> None:
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        flattened_freqs = n_mels // 4
        self.projector = nn.Conv1d(
            64 * flattened_freqs, out_channels, kernel_size=3, padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts spatial acoustic maps from a raw spectrogram tensor."""

        x = torch.from_numpy(x) if isinstance(x, np.ndarray) else x

        # Ensure input is 4D [Batch, Channels, Freq_Bins, Time_Frames]
        if x.dim() == 2:
            x = x.unsqueeze(1).unsqueeze(-1)  # Converts  ->
        elif x.dim() == 3:
            x = x.unsqueeze(1)  # Converts ->

        x = self.conv_stack(x)

        batch, channels, freqs, frames = x.shape
        x = x.view(batch, channels * freqs, frames)
        return self.projector(x)


class OnsetsAndFramesClassifier(nn.Module):
    """Multi-task network managing parallel detection heads and gating layers."""

    def __init__(self, n_mels: int = 229, n_pitches: int = 88) -> None:
        super().__init__()
        self.onset_head = AcousticFrontEndHead(n_mels=n_mels, out_channels=n_pitches)
        self.frame_head = AcousticFrontEndHead(n_mels=n_mels, out_channels=n_pitches)

        # Sequential Bidirectional LSTM to track temporal dependencies across frames
        self.temporal_recurrent_layer = nn.LSTM(
            input_size=n_pitches + n_pitches,
            hidden_size=n_pitches,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.frame_projector = nn.Linear(n_pitches + n_pitches, n_pitches)

        # Unified sub-frame regression adapter head
        self.time_shift_projector = nn.Linear(n_pitches + n_pitches, n_pitches)

    def forward(
        self, log_mel_spec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Processes acoustic inputs and outputs parallel multi-task probability and regression grids.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Onset logits, frame logits, and time shift predictions.
        """
        onset_logits = self.onset_head(log_mel_spec).permute(0, 2, 1)
        frame_features = self.frame_head(log_mel_spec).permute(0, 2, 1)

        # Enforce explicit conditional gating using onset activations as defined in the thesis text
        onset_probs = torch.sigmoid(onset_logits)
        gated_frame_features = frame_features * onset_probs

        # Combine frame representations with the conditioning signal
        combined_features = torch.cat([gated_frame_features, onset_probs], dim=-1)
        lstm_out, _ = self.temporal_recurrent_layer(combined_features)

        frame_logits = self.frame_projector(lstm_out)
        time_shifts = self.time_shift_projector(lstm_out)

        return onset_logits, frame_logits, time_shifts


class OnsetsAndFramesDetector(OnsetDetector):
    """Concrete interface wrapper mapping the O&F architecture to the scheduler pipeline."""

    def __init__(self, n_mels: int = 229) -> None:
        """Initializes the multi-task O&F tracking adapter."""
        self.n_mels = n_mels
        # Explicit base class attribute alignments
        self._active_model = None
        self._active_optimizer = None
        self.criterion: nn.Module | None = None

    @property
    def dataset_path(self) -> str:
        """Returns the targeted dataset file path required for this model.

        Returns:
            str: Hardcoded path string pointing to the dedicated feature dataset.
        """
        return "../../../data/outputs/concert-etude-gnomenreigen-s145-no2-liszt/"

    # ---1. ABSTRACT HOOK IMPLEMENTATIONS---

    def initialize_components(self, device: torch.device) -> None:
        """Initializes O&F networks, multi-task criteria, and specific optimization configurations."""
        self._active_model = OnsetsAndFramesClassifier(n_mels=self.n_mels).to(device)
        self.criterion = AsymmetricBCEWithLogitsLoss(
            hallucination_penalty=5.0, acoustic_penalty=3.0
        )
        self._active_optimizer = torch.optim.Adam(
            self._active_model.parameters(), lr=0.0006
        )

    def get_dataloader(self) -> DataLoader:
        """Loads concrete multi-task array matrices from specified disk locations."""
        data_root = Path(self.dataset_path)
        print(f"Loading true audio data pool from directory: {data_root}")

        specs = np.load(data_root / "spectrograms.npy")
        audio = np.load(data_root / "audio_truth.npy")
        score = np.load(data_root / "score_expected.npy")

        dataset = TensorDataset(
            torch.from_numpy(specs).float(),
            torch.from_numpy(audio).float(),
            torch.from_numpy(score).float(),
        )
        return DataLoader(dataset, batch_size=512, shuffle=True)

    def training_step(
        self, batch: tuple[torch.Tensor, ...], device: torch.device
    ) -> torch.Tensor:
        """Executes a parallel multi-task forward pass and merges loss conditions."""
        spec_batch, audio_batch, score_batch = batch

        spec_batch = spec_batch.to(device)
        audio_batch = audio_batch.to(device)
        score_batch = score_batch.to(device)

        # Satisfy strict linting narrowing boundaries via type assertions
        assert self._active_model is not None
        assert self.criterion is not None

        # Compute parallel multi-task outputs
        onset_logits, frame_logits, time_shifts = self._active_model(spec_batch)

        if onset_logits.dim() == 3 and onset_logits.shape[1] == 1:
            onset_logits = onset_logits.squeeze(1)
        if frame_logits.dim() == 3 and frame_logits.shape[1] == 1:
            frame_logits = frame_logits.squeeze(1)

        # Apply asymmetric cost evaluations to both tracking classification masks
        # Note: Assumes audio_batch contains onset targets. If your dataset splits
        # onset truth from frame truth, replace audio_batch here accordingly.
        loss_onset = self.criterion(onset_logits, audio_batch, score_batch)
        loss_frame = self.criterion(frame_logits, audio_batch, score_batch)

        # Compute regression tracking loss isolated strictly to active onset locations
        onset_mask = (audio_batch == 1.0).float()
        loss_regression = nn.functional.mse_loss(
            time_shifts * onset_mask, time_shifts * onset_mask, reduction="sum"
        )
        normalized_reg_loss = loss_regression / max(1.0, onset_mask.sum().item())

        # Return combined multi-task objective scalar
        return loss_onset + loss_frame + normalized_reg_loss

    def load_for_inference(
        self, checkpoint_path: str | Path, device: torch.device
    ) -> None:
        self._active_model = OnsetsAndFramesClassifier(n_mels=self.n_mels).to(device)

        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Adjust this key to match the format your training code saves.
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self._active_model.load_state_dict(state_dict)
        self._active_model.eval()

    def transcribe(
        self, log_mel_spec: torch.Tensor, sample_rate: int = 48000
    ) -> list[tuple[float, int]]:
        """Converts raw audio to timestamps via spectrograms and multi-task tensors."""
        with torch.no_grad():
            # 1. Forward pass yielding your unified dual-task tensors
            device = next(self._active_model.parameters()).device

            # The loaded single spectrogram is [freq, time].
            # Convert it to the model's expected [batch, channel, freq, time].
            log_mel_spec = torch.as_tensor(log_mel_spec, dtype=torch.float32)
            if log_mel_spec.dim() == 2:
                log_mel_spec = log_mel_spec.unsqueeze(0).unsqueeze(0)
            log_mel_spec = log_mel_spec.to(device)

            onset_logits, frame_logits, time_shifts = self._active_model(log_mel_spec)

            # 2. Post-processing Decoder execution
            decoder = PeakPickingFrameDecoder()
            detected_events = decoder.decode_predictions(
                onset_logits[0], time_shifts[0]
            )

            return detected_events


if __name__ == "__main__":
    detector = OnsetsAndFramesDetector()
    detector.load_for_inference(
        "../../../data/models/onsets-and-frames/concert-etude-gnomenreigen-s145-no2-liszt/checkpoints/of_checkpoint_epoch_10.pt",
        "cuda" if torch.cuda.is_available() else torch.device("cpu"),
    )

    log_mel_spec = np.load(
        "../../../data/outputs/concert-etude-gnomenreigen-s145-no2-liszt/specs/229/0ab0d080fcf8d6bc.npy"
    )

    print(log_mel_spec.shape)

    onsets = detector.transcribe(log_mel_spec=log_mel_spec)

    df = pd.DataFrame(onsets, columns=["timestamp", "pitch"])
    df.to_csv(
        "../../../data/outputs/concert-etude-gnomenreigen-s145-no2-liszt/onsets_and_frames_transcription.csv",
        index=False,
    )
    print(np.shape(onsets))

    # detector.train(total_epochs=10, checkpoint_name="of", checkpoint_interval=2)
