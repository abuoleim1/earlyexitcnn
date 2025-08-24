import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out,pool=True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2) if pool else nn.Identity()
        )
    def forward(self, x): 
        return self.net(x)

class ExitHead(nn.Module):
    def __init__(self, c_in, n_classes=10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(c_in, n_classes)
    def forward(self, x):
        x = self.pool(x).squeeze(-1).squeeze(-1)
        return self.fc(x)

class EarlyExitCNN(nn.Module):
    def __init__(self, n_classes=10, heavy_tail=False, tail_repeats=2, tail_channels=128):
        super().__init__()
        self.heavy_tail = heavy_tail
        self.b1 = ConvBlock(3, 32)
        self.b2 = ConvBlock(32, 64)

        if not heavy_tail:
            self.b3 = ConvBlock(64, 128)
            self.exit1 = ExitHead(64, n_classes)      # early head
            self.exit2 = ExitHead(128, n_classes)     # final head
        else:
            # make the "after early-exit" path much heavier
            self.b3 = ConvBlock(64, tail_channels,pool=True)
            self.tail = nn.Sequential(*[ConvBlock(tail_channels, tail_channels,pool=False) for _ in range(tail_repeats)])
            self.exit1 = ExitHead(64, n_classes)                  # early head (same spot)
            self.exit2 = ExitHead(tail_channels, n_classes)       # final after heavy tail

    def forward(self, x, return_all=False):
        x1 = self.b1(x)
        x2 = self.b2(x1)
        logit1 = self.exit1(x2)               # early head after block2

        x3 = self.b3(x2)
        if hasattr(self, "tail"):
            x3 = self.tail(x3)                # heavy extra work only if NOT early-exiting
        logit2 = self.exit2(x3)               # final head

        return (logit1, logit2) if return_all else logit2
