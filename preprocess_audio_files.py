from glob import glob
import os
import librosa
import numpy as np
import torch
import jams

def jams_to_piano_roll(jams_file, n_frames, sr=22050, hop_length=512, min_midi=24, num_pitches=84):
    jam = jams.load(jams_file)
    target = np.zeros((num_pitches, n_frames), dtype=np.float32)

    for ann in jam.annotations:
        if ann.namespace.startswith('note'):
            for obs in ann.data:
                onset = obs.time
                duration = obs.duration
                pitch = obs.value

                if isinstance(pitch, str):
                    midi_note = librosa.note_to_midi(pitch)
                elif isinstance(pitch, (int, float)):
                    midi_note = int(round(librosa.hz_to_midi(pitch))) if pitch > 128 else int(round(pitch))
                else:
                    continue

                pitch_idx = midi_note - min_midi

                if 0 <= pitch_idx < num_pitches:
                    start_frame = int(librosa.time_to_frames(onset, sr=sr, hop_length=hop_length))
                    end_frame = int(librosa.time_to_frames(onset + duration, sr=sr, hop_length=hop_length))

                    start_frame = max(0, start_frame)
                    end_frame = min(n_frames, end_frame)

                    target[pitch_idx, start_frame:end_frame] = 1.0

    return target

def process(audio_dir, annotation_dir, save_dir, sr=22050, hop_length=512, segment_duration=3.0):
    os.makedirs(save_dir, exist_ok=True)

    segment_frames = int(librosa.time_to_frames(segment_duration, sr=sr, hop_length=hop_length))

    for audio_file in glob(os.path.join(audio_dir, '*.wav')):
        file_base_name = os.path.splitext(os.path.basename(audio_file))[0]

        jams_base_name = file_base_name.removesuffix('_mic')

        jams_file = os.path.join(annotation_dir, f"{jams_base_name}.jams")

        if not os.path.exists(jams_file):
            print(f"JAMS file not found, skipping: {jams_file}")
            continue

        audio_signal, _ = librosa.load(audio_file, sr=sr)
        audio_spec = librosa.cqt(y=audio_signal, sr=sr, hop_length=hop_length)

        # convert to db spectrum and normalize
        audio_db = (librosa.amplitude_to_db(np.abs(audio_spec), ref=np.max) + 80) / 80
        audio_db = np.clip(audio_db, 0.0, 1.0) # security measure

        # create target matrix
        n_frames = audio_spec.shape[1]
        target_matrix = jams_to_piano_roll(jams_file, n_frames, sr=sr, hop_length=hop_length)

        segment_idx = 0
        for start in range(0, n_frames - segment_frames + 1, segment_frames):
            end = start + segment_frames

            feature_slice = audio_db[:, start:end]
            target_slice = target_matrix[:, start:end]

            feature_tensor = torch.tensor(feature_slice, dtype=torch.float32)
            target_tensor = torch.tensor(target_slice, dtype=torch.float32)

            save_path = os.path.join(save_dir, f"{file_base_name}_seg{segment_idx}.pt")

            torch.save({
                'feature': feature_tensor,
                'target': target_tensor
            }, save_path)

            segment_idx += 1


if __name__ == '__main__':
    process('dataset/audio/', 'dataset/annotation/', 'dataset/processed/')
