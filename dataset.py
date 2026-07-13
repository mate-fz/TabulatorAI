import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import os

class GuitarPitchDataset(Dataset):
    def __init__(self, audio_dir, sample_rate=22050, hop_length=512, max_frames=32):
        self.audio_dir = audio_dir
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.max_frames = max_frames

        self.file_list = [f for f in os.listdir(audio_dir) if f.endswith('.wav')]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_name = self.file_list[idx]
        file_path = os.path.join(self.audio_dir, file_name)

        y, sr = librosa.load(file_path, sr=self.sample_rate)

        # constant q transform
        cqt = librosa.cqt(y, sr=self.sample_rate, hop_length=self.hop_length, n_bins=72)
        # scale to decibel
        cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)

        if cqt_db.shape[1] > self.max_frames:
            # if longer, cut it
            cqt_db = cqt_db[:, :self.max_frames]
        else:
            # if shorter, add padding with -80dB
            pad_width = self.max_frames - cqt_db.shape[1]
            cqt_db = np.pad(cqt_db, ((0, 0), (0, pad_width)), mode='constant', constant_values=-80.0)

        x_tensor = torch.tensor(cqt_db, dtype=torch.float32).unsqueeze(0)

        y_label = torch.zeros(44, dtype=torch.float32)
        y_label[12] = 1.0

        return x_tensor, y_label

if __name__ == '__main__':
    try:
        dataset = GuitarPitchDataset(audio_dir="data")
        if len(dataset) > 0:
            dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

            for batch_x, batch_y in dataloader:
                print("Input batch (X) size:", batch_x.shape)
                print("Output batch (Y) size:", batch_y.shape)
                break
        else:
            print("'data' folder is empty.")
    except Exception as e:
        print("Error while loading dataset: ", e)