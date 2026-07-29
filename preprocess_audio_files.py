from glob import glob
import os
import librosa
import numpy as np
import torch

def process(data_dir, save_dir):
    for audio_file in glob(os.path.join(data_dir, '*.wav')):
        os.makedirs(save_dir, exist_ok=True)

        audio_signal, sr = librosa.load(audio_file, sr=22050)

        audio_spec = librosa.cqt(y=audio_signal, sr=sr)

        # convert to db spectrum and normalize
        audio_db = (librosa.amplitude_to_db(np.abs(audio_spec), ref=np.max) + 80) / 80

        tensor = torch.tensor(audio_db, dtype=torch.float32)

        torch.save(tensor, os.path.join(save_dir, os.path.basename(audio_file).replace('.wav', '.pt')))

if __name__ == '__main__':
    process('dataset/audio/', 'dataset/processed/')