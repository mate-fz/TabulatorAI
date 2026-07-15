import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import os
import jams


def _get_jams_name(wav_name: str) -> str:
    base_name = wav_name.replace('.wav', '')
    for suffix in ['_mic', '_mix', '_hex_pickup_debleeded', '_hex_pickup_original', '_mono_pickup_mix']:
        base_name = base_name.replace(suffix, '')
    return base_name + '.jams'


class GuitarPitchDataset(Dataset):
    def __init__(self, audio_dir, annotation_dir, sample_rate=22050, hop_length=512, max_frames=32, stride=16):
        self.audio_dir = audio_dir
        self.annotation_dir = annotation_dir
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.max_frames = max_frames
        self.stride = stride

        self.file_list: list[str] = sorted([f for f in os.listdir(audio_dir) if f.endswith('.wav')])

        self.cqt_cache: list[np.ndarray] = []
        self.jams_cache: list[list[tuple[float, float, int]]] = []
        self.slices: list[tuple[int, int]] = []

        self._preload_dataset()

    def _preload_dataset(self):
        print("Preloading dataset into RAM...")
        for file_idx, wav_name in enumerate(self.file_list):
            wav_path = os.path.join(self.audio_dir, wav_name)
            jams_name = _get_jams_name(wav_name)
            jams_path = os.path.join(self.annotation_dir, jams_name)

            # calculating CQT to file
            y, sr = librosa.load(wav_path, sr=self.sample_rate)
            cqt = librosa.cqt(y, sr=self.sample_rate, hop_length=self.hop_length, n_bins=72)
            cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)
            self.cqt_cache.append(cqt_db)

            # 2. JAMS to RAM
            notes = []
            try:
                jam = jams.load(jams_path)
                for annotation in jam.search(namespace='note_midi'):
                    for data in annotation.data:
                        notes.append((data.time, data.time + data.duration, round(data.value)))
            except Exception:
                pass
            self.jams_cache.append(notes)

            # calculating slices
            total_frames = cqt_db.shape[1]
            for start_frame in range(0, total_frames - self.max_frames + 1, self.stride):
                self.slices.append((file_idx, start_frame))

            if (file_idx + 1) % 50 == 0 or (file_idx + 1) == len(self.file_list):
                print(f"Loaded {file_idx + 1}/{len(self.file_list)} files...")

        print(f"Indexing done. Available slices: {len(self.slices)}")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        file_idx, start_frame = self.slices[idx]

        # right to RAM
        cqt_db = self.cqt_cache[file_idx]
        notes = self.jams_cache[file_idx]

        # cut slice
        end_frame = start_frame + self.max_frames
        cqt_slice = cqt_db[:, start_frame:end_frame]

        x_tensor = torch.tensor(cqt_slice, dtype=torch.float32).unsqueeze(0)
        y_label = torch.zeros(44, dtype=torch.float32)

        # time tracking
        start_time = (start_frame * self.hop_length) / self.sample_rate
        window_end_time = (end_frame * self.hop_length) / self.sample_rate

        for note_start, note_end, midi_note in notes:
            if note_start < window_end_time and note_end > start_time:
                vector_idx = midi_note - 40
                if 0 <= vector_idx < 44:
                    y_label[vector_idx] = 1.0

        return x_tensor, y_label

if __name__ == "__main__":
    audio_folder = "dataset/audio"
    annotation_folder = "dataset/annotation"

    if os.path.exists(audio_folder) and os.path.exists(annotation_folder):
        dataset = GuitarPitchDataset(audio_folder, annotation_folder)
        if len(dataset) > 0:
            print("Random sampling test")
            x, y = dataset[100]
            print("X size: ", x.shape)
            print("Active note indexes in window:", torch.where(y == 1.0)[0].tolist())