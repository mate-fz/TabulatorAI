import torch
import librosa
import numpy as np
import os
from model import PitchDetectionCNN

SAMPLE_RATE = 22050
HOP_LENGTH = 512
MAX_FRAMES = 32
STRIDE = 8

def midi_to_note_name(midi_num):
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi_num // 12) - 1
    note_idx = midi_num % 12
    return f"{note_names[note_idx]}{octave}"

def predict_audio(audio_path, model_path="model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # initializing model
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found! Run train.py first.")
        return

    model = PitchDetectionCNN(num_classes=44).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    if not os.path.exists(audio_path):
        print(f"Error: Audio file '{audio_path}' not found!")
        return

    print(f"Loading '{audio_path}' and computing CQT...")
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    cqt = librosa.cqt(y, sr=sr, hop_length=HOP_LENGTH, n_bins=72)
    cqt_db = librosa.amplitude_to_db(np.abs(cqt), ref=np.max)

    total_frames = cqt_db.shape[1]
    print(f"Audio analysis started. Total frames: {total_frames}")
    print("-" * 50)
    print(f"{'Time (s)':<10} | {'Active MIDI Notes':<20} | {'Note Names'}")
    print("-" * 50)

    last_printed_notes = set()

    for start_frame in range(0, total_frames - MAX_FRAMES + 1, STRIDE):
        end_frame = start_frame + MAX_FRAMES
        cqt_slice = cqt_db[:, start_frame:end_frame]

        # just in case
        if cqt_slice.shape[1] < MAX_FRAMES:
            pad_width = MAX_FRAMES - cqt_slice.shape[1]
            cqt_slice = np.pad(cqt_slice, ((0, 0), (0, pad_width)), mode='constant', constant_values=-80.0)

        x_tensor = torch.tensor(cqt_slice, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(x_tensor)
            preds = (outputs > 0.0).float().cpu().squeeze(0)

        active_indices = torch.where(preds == 1.0)[0].tolist()
        active_midi = [idx + 40 for idx in active_indices]
        active_note_names = [midi_to_note_name(midi) for midi in active_midi]

        center_frame = start_frame + (MAX_FRAMES // 2)
        timestamp = (center_frame * HOP_LENGTH) / SAMPLE_RATE

        current_notes = set(active_midi)
        if current_notes and current_notes != last_printed_notes:
            midi_str = ", ".join(map(str, active_midi))
            notes_str = ", ".join(active_note_names)
            print(f"{timestamp:<10.2f} | {midi_str:<20} | {notes_str}")

        last_printed_notes = current_notes

    print("-" * 50)
    print("Inference completed.")

if __name__ == "__main__":
    test_audio = "dataset/audio/01_Funk1-114-Ab_solo_mic.wav"

    predict_audio(test_audio)