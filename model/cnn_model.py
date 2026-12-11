"""Tiny CNN architecture matching the locked project specification."""
import torch
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, kernel_size=3, stride=1, padding=0, bias=True)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(18, 10, bias=True)

    def forward(self, x):
        x = self.conv(x)       # [N, 2, 6, 6]
        x = self.relu(x)
        x = self.pool(x)       # [N, 2, 3, 3]
        x = self.flatten(x)    # [N, 18]
        return self.fc(x)      # [N, 10] logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
