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

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)

    model = PitchDetectionCNN(num_classes=44).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10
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
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(device)
                y_val = y_val.to(device)
                val_outputs = model(x_val)
                loss = criterion(val_outputs, y_val)
                val_loss += loss.item()

        # avg error
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch + 1}/{epochs} - train loss: {avg_train_loss:.4f} - val loss: {avg_val_loss:.4f}")

    torch.save(model.state_dict(), f"model.pth")
    print("Training finished successfully. Model saved as model.pth")


if __name__ == "__main__":
    train_model()