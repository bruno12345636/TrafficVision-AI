import torch
import torch.nn as nn


class TrafficNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 16, 3, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.head = nn.Conv2d(128, 5, 1)

    def forward(self, x):

        x = self.features(x)
        x = self.head(x)

        return x.permute(0, 2, 3, 1)


if __name__ == "__main__":

    model = TrafficNet()

    x = torch.randn(1, 3, 416, 416)

    print("Salida:", model(x).shape)
    print("Parámetros:", sum(p.numel() for p in model.parameters()))