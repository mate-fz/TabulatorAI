import torch
from torch.utils.data import Dataset, DataLoader
from glob import glob
import os

class GuitarDataset(Dataset):
    def __init__(self, data_dir):
        # data loading
        self.data_dir = data_dir
        self.audio_files = sorted(glob(os.path.join(data_dir, '*.wav')))


    def __getitem__(self, idx):
        return self.audio_files[idx]

    def __len__(self):
        return len(self.audio_files)

if __name__ == '__main__':
    dataset = GuitarDataset('./dataset/audio')