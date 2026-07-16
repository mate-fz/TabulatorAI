import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import GuitarPitchDataset
from model import PitchDetectionCNN


def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device in use: ", device)

    audio_dir = "dataset/audio"
    annotation_dir = "dataset/annotation"

    dataset = GuitarPitchDataset(audio_dir, annotation_dir)

    # 80% train, 20% val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

    model = PitchDetectionCNN(num_classes=44).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 30
    best_val_f1 = 0.0
    print("Start training...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
            # import data to VRAM
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            # set gradient to zero
            optimizer.zero_grad()
            # forward pass
            outputs = model(x_batch)
            # calculating loss
            loss = criterion(outputs, y_batch)
            # backward pass
            loss.backward()
            # update weights
            optimizer.step()

            train_loss += loss.item()

        # validation
        model.eval()
        val_loss = 0.0

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(device)
                y_val = y_val.to(device)

                val_outputs = model(x_val)
                loss = criterion(val_outputs, y_val)
                val_loss += loss.item()

                preds = (val_outputs > 0.0).float()

                all_preds.append(preds.cpu())
                all_targets.append(y_val.cpu())

        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        # true positives, false positives, false negatives
        tp = (all_preds * all_targets).sum().item()
        fp = (all_preds * (1 - all_targets)).sum().item()
        fn = ((1 - all_preds) * all_targets).sum().item()

        # calculating statistics
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # avg error
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch + 1:02d}/{epochs} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"Precision: {precision:.4f} | "
              f"Recall: {recall:.4f} | "
              f"F1-Score: {f1:.4f}")

        if f1 > best_val_f1:
            best_val_f1 = f1
            torch.save(model.state_dict(), "model.pth")
            print(f"--> New best model saved with F1-Score: {best_val_f1:.4f}")

    print("Training finished successfully. Model saved as model.pth")


if __name__ == "__main__":
    train_model()