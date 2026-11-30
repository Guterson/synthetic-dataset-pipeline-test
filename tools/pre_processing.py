from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

# Audio and MIDI alignment parameters
HOP_SEC = 0.024
MIN_MIDI = 21
NUM_PITCHES = 88


def process_file_pair(paths):
    spec_path, csv_path = paths
    if not csv_path.exists():
        return None

    try:
        spec = np.load(spec_path)
    except Exception as e:
        print(f"Error loading {spec_path}: {e}")
        return None

    # Remove extra singleton dimensions if present (e.g., (1, mels, frames))
    spec = np.squeeze(spec)

    if spec.ndim != 2:
        print(f"Skipping {spec_path}: invalid shape {spec.shape}")
        return None

    # Ensure shape is (num_frames, num_mels) so concatenation axis 0 is time
    if spec.shape[0] < spec.shape[1]:
        spec = spec.T

    num_frames = spec.shape[0]

    audio_truth_mat = np.zeros((num_frames, NUM_PITCHES), dtype=np.float32)
    score_expected_mat = np.zeros((num_frames, NUM_PITCHES), dtype=np.float32)

    df = pd.read_csv(csv_path)

    for _, row in df.iterrows():
        onset_sec = float(row["onset_time"])
        midi_pitch = int(row["pitch_midi"])
        expected_flag = float(row["score_expected"])
        audio_flag = float(row["audio_present"]) if "audio_present" in row else 1.0

        frame_idx = int(onset_sec / HOP_SEC)
        pitch_idx = midi_pitch - MIN_MIDI

        if 0 <= frame_idx < num_frames and 0 <= pitch_idx < NUM_PITCHES:
            audio_truth_mat[frame_idx, pitch_idx] = audio_flag
            score_expected_mat[frame_idx, pitch_idx] = expected_flag

    return spec, audio_truth_mat, score_expected_mat


def consolidate_datasets(dataset_roots, output_dir, max_workers=30):
    output_path = Path(output_dir)
    tasks = []

    for root_str in dataset_roots:
        root = Path(root_str)
        specs_dir = root / "specs/229"
        csvs_dir = root / "annotations"

        for spec_path in specs_dir.glob("*.npy"):
            csv_path = csvs_dir / f"{spec_path.stem}.csv"
            tasks.append((spec_path, csv_path))

    if not tasks:
        raise ValueError(f"No .npy files found in directories: {dataset_roots}")

    print(f"Processing {len(tasks)} file pairs across {max_workers} CPU cores...")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_file_pair, tasks))

    specs_list = []
    audio_list = []
    score_list = []

    for res in results:
        if res is not None:
            s, a, e = res
            specs_list.append(s)
            audio_list.append(a)
            score_list.append(e)

    if not specs_list:
        raise ValueError(
            "No valid file pairs were loaded. Verify file paths and names."
        )

    final_specs = np.concatenate(specs_list, axis=0)
    final_audio = np.concatenate(audio_list, axis=0)
    final_score = np.concatenate(score_list, axis=0)

    output_path.mkdir(parents=True, exist_ok=True)
    np.save(output_path / "spectrograms.npy", final_specs)
    np.save(output_path / "audio_truth.npy", final_audio)
    np.save(output_path / "score_expected.npy", final_score)

    print("Consolidation complete!")
    print(f"Spectrograms shape:   {final_specs.shape}")
    print(f"Audio Truth shape:    {final_audio.shape}")
    print(f"Score Expected shape: {final_score.shape}")


if __name__ == "__main__":
    datasets = [
        "../data/outputs/concert-etude-gnomenreigen-s145-no2-liszt",
        # "../data/dataset_2",
        # "../data/dataset_3",
    ]
    destination = "../data/outputs/concert-etude-gnomenreigen-s145-no2-liszt"

    consolidate_datasets(datasets, destination, max_workers=30)
