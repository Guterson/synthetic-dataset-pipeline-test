"""Data curation tool to compute time-aligned log-mel feature spectrograms.

This module acts as an isolated preparation pipeline utility. It ingests raw
high-resolution time-domain waveforms and transforms them into fixed 24ms
logarithmic mel-frequency energy blocks required by the onset detector network models.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torchaudio


def extract_log_mel_features(
    audio_path: Path,
    n_mels: int = 229,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Return a log-mel spectrogram with shape [n_mels, frames]."""
    waveform, native_sr = torchaudio.load(str(audio_path))

    # Convert stereo or multichannel audio to mono.
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample when the file's sample rate differs from the target rate.
    if native_sr != sample_rate:
        resampler = torchaudio.transforms.Resample(
            orig_freq=native_sr,
            new_freq=sample_rate,
        )
        waveform = resampler(waveform)

    hop_length = int(0.024 * sample_rate)
    n_fft = hop_length * 2

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        center=True,
    )

    mel_spectrogram = mel_transform(waveform)
    log_mel_spec = torch.log(torch.clamp(mel_spectrogram, min=1e-5))

    return log_mel_spec.squeeze(0).numpy()


def process_one_file(
    audio_path_str: str,
    output_dir_str: str,
    n_mels: int,
    sample_rate: int,
) -> tuple[str, tuple[int, ...]]:
    """Worker function: extract and save features for one audio file."""
    audio_path = Path(audio_path_str)
    output_dir = Path(output_dir_str)

    features = extract_log_mel_features(
        audio_path,
        n_mels=n_mels,
        sample_rate=sample_rate,
    )

    output_path = output_dir / f"{audio_path.stem}.npy"
    np.save(output_path, features)

    return str(output_path), features.shape


def main() -> None:
    input_dir = Path("../data/outputs/concert-etude-gnomenreigen-s145-no2-liszt/audio")
    output_dir = Path(
        "../data/outputs/concert-etude-gnomenreigen-s145-no2-liszt/specs/229"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_paths = sorted(input_dir.glob("*.wav"))

    if not audio_paths:
        print(f"No WAV files found in {input_dir}")
        return

    # Set max_workers to the number of CPU processes you want to use.
    max_workers = 12

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                process_one_file,
                str(audio_path),
                str(output_dir),
                229,
                48000,
            )
            for audio_path in audio_paths
        ]

        for future in as_completed(futures):
            try:
                output_path, shape = future.result()
                print(f"Saved {output_path} with shape {shape}")
            except Exception as exc:
                print(f"Failed to process a file: {exc}")


if __name__ == "__main__":
    main()
