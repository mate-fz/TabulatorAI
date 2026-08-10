import random
import torch
from torch.utils.data import Dataset, DataLoader
from glob import glob
import os

class GuitarDataset(Dataset):
    def __init__(self, file_paths):
        self.samples = []

        # data loading to RAM
        print("Loading data to RAM...")
        for path in file_paths:
            data = torch.load(path, weights_only=False)
            feature = data['feature'].unsqueeze(0)
            target = data['target']
            self.samples.append((feature, target))

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)

def get_dataloaders(processed_dir, batch_size=32, val_ratio=0.2, num_workers=2, seed=42):
    all_files = sorted(glob(os.path.join(processed_dir, '*.pt')))

    if not all_files:
        raise FileNotFoundError(f"No data found in directory {processed_dir}")

    songs = {}
    for f in all_files:
        base_song = os.path.basename(f).rsplit('_seg', 1)[0]
        if base_song not in songs:
            songs[base_song] = []
        songs[base_song].append(f)

    song_names = sorted(list(songs.keys()))
    random.seed(seed)
    random.shuffle(song_names)

    val_size = int(len(song_names) * val_ratio)
    val_songs = set(song_names[:val_size])
    train_songs = set(song_names[val_size:])

    train_files = [f for song in train_songs for f in songs[song]]
    val_files = [f for song in val_songs for f in songs[song]]

    print(f"All songs: {len(song_names)} | Train songs: {len(train_songs)} | Val songs: {len(val_songs)}")
    print(f"All slices: {len(all_files)} | Train slices: {len(train_files)} | Val slices: {len(val_files)}")

    train_dataset = GuitarDataset(train_files)
    val_dataset = GuitarDataset(val_files)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


if __name__ == '__main__':
    train_loader, val_loader = get_dataloaders('./dataset/processed', batch_size=32)

    for features, targets in train_loader:
        print(f"\nFeature batch size: {features.shape}")
        print(f"Target batch size: {targets.shape}")
        break