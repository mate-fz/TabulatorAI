import torch
import torch.nn as nn

class PitchDetectionCNN(nn.Module):
    def __init__(self, num_classes=44):
        super(PitchDetectionCNN, self).__init__()

        # 1st convolutional block
        # input: [Batch, 1, 72, 32]
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)\
        # output: [Batch, 16, 32, 16]

        # 2nd convolutional block
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # output: [Batch, 32, 18, 8]

        self.fc1 = nn.Linear(32 * 18 * 8, 128)
        self.relu3 = nn.ReLU()
        self.drop = nn.Dropout(p=0.3)  # against overfitting

        # 44 neuron for 44 different notes (num_classes)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))

        # flatten: [Batch, 32, 18, 8] -> [Batch, 4608]
        x = x.view(x.size(0), -1)

        x = self.drop(self.relu3(self.fc1(x)))
        x = self.fc2(x)

        return x

if __name__ == "__main__":
    try:
        model = PitchDetectionCNN(num_classes=44)

        fake_input = torch.randn(2, 1, 72, 32)

        output = model(fake_input)

        print("Model initialized successfully!")
        print("Input size: ", fake_input.shape)
        print("Output size: ", output.shape)

    except Exception as e:
        print("Error while running model!")