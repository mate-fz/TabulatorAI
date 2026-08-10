import torch
import torch.nn as nn

class GuitarTranscriptionCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding='same',
        )
        self.bn1 = nn.BatchNorm2d(num_features=32)

        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding='same',
        )
        self.bn2 = nn.BatchNorm2d(num_features=64)

        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=32,
            kernel_size=3,
            padding='same',
        )
        self.bn3 = nn.BatchNorm2d(num_features=32)

        self.out_conv = nn.Conv2d(
            in_channels=32,
            out_channels=1,
            kernel_size=1,
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))

        logits = self.out_conv(x)

        return logits.squeeze(1)

if __name__ == "__main__":
    model = GuitarTranscriptionCNN()

    dummy_input = torch.randn(32, 1, 84, 129)
    output = model(dummy_input)

    print('Model test...')
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters: {total_params}")