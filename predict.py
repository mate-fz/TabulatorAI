import librosa
import numpy as np
import torch
import pretty_midi

from model import GuitarTranscriptionCNN

def process_audio(audio_path, sr=22050, hop_length=512, n_bins=84):
    # load audio
    audio_signal, _ = librosa.load(audio_path, sr=sr)

    # convert to cqt
    cqt = librosa.cqt(
        y=audio_signal,
        sr=sr,
        hop_length=hop_length,
        n_bins=n_bins,
        bins_per_octave=12
    )

    audio_db = (librosa.amplitude_to_db(np.abs(cqt), ref=np.max) + 80) / 80
    audio_db = np.clip(audio_db, 0.0, 1.0)  # security measure

    tensor = torch.tensor(audio_db, dtype=torch.float32)

    return tensor

def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GuitarTranscriptionCNN().to(device)

    # map_location to load both on GPU and CPU
    weights = torch.load('./checkpoints/best_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(weights)

    model.eval()

    return model, device

def predict_audio(model, device, audio_path, segment_frames=129):
    tensor = process_audio(audio_path)
    n_bins, n_frames = tensor.shape

    full_prediction = np.zeros((n_bins, n_frames), dtype=np.float32)

    with torch.no_grad():
        for start_idx in range(0, n_frames - segment_frames + 1, segment_frames):
            end_idx = start_idx + segment_frames
            slice_tensor = tensor[:, start_idx:end_idx]

            # [1, 1, 84, 129]
            model_input = slice_tensor.unsqueeze(0).unsqueeze(0).to(device)

            logits = model(model_input)
            probabilities = torch.sigmoid(logits)

            probabilities_np = probabilities.squeeze().cpu().numpy()

            full_prediction[:, start_idx:end_idx] = probabilities_np

    return full_prediction

def piano_roll_to_midi(prediction_matrix, output_midi_path, sr=22050, hop_length=512, threshold=0.5, min_pitch=24, velocity=100, min_duration=0.03):
    binary_matrix = (prediction_matrix >= threshold).astype(bool)
    n_bins, n_frames = binary_matrix.shape

    midi = pretty_midi.PrettyMIDI()
    guitar_program = pretty_midi.instrument_name_to_program('Acoustic Guitar (steel)')
    guitar = pretty_midi.Instrument(program=guitar_program)

    time_per_frame = hop_length / sr

    for pitch_idx in range(n_bins):
        current_pitch = pitch_idx + min_pitch
        is_active = False
        start_frame = 0

        for frame_idx in range(n_frames):
            frame_active = binary_matrix[pitch_idx, frame_idx]

            if frame_active and not is_active:
                is_active = True
                start_frame = frame_idx

            elif not frame_active and is_active:
                is_active = False
                start_time = start_frame * time_per_frame
                end_time = frame_idx * time_per_frame

                if (end_time - start_time) >= min_duration:
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=current_pitch,
                        start=start_time,
                        end=end_time
                    )
                    guitar.notes.append(note)

        if is_active:
            start_time = start_frame * time_per_frame
            end_time = n_frames * time_per_frame
            if (end_time - start_time) >= min_duration:
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=current_pitch,
                    start=start_time,
                    end=end_time
                )
                guitar.notes.append(note)

    midi.instruments.append(guitar)
    midi.write(output_midi_path)


if __name__ == "__main__":
    audio_file = 'test_audio/test.wav'
    output_midi_path = 'transcription.mid'

    print('Loading model...')
    model, device = load_model()

    print(f'Predicting on {audio_file}...')
    prediction_matrix = predict_audio(model, device, audio_file)

    print(f'Generating MIDI file to {output_midi_path}...')
    piano_roll_to_midi(prediction_matrix, output_midi_path, threshold=0.65, min_duration=0.08)

    print(f'DONE: MIDI file is saved to {output_midi_path}')