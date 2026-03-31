#!/usr/bin/env python3
"""
CNN Model for Hand Gesture Classification
==========================================
Architecture (input: 1×64×64 grayscale):

    Conv2d(1→16, 3×3, pad=1) → ReLU → MaxPool(2)   → 16×32×32
    Conv2d(16→32, 3×3, pad=1) → ReLU → MaxPool(2)   → 32×16×16
    Flatten                                           → 8192
    Linear(8192→128) → ReLU
    Linear(128→4)                                     → 4 classes

Classes: Up (0), Down (1), Left (2), Right (3)
"""

import torch
import torch.nn as nn


class GestureCNN(nn.Module):
    """Simple 2-conv-layer CNN for 4-class gesture recognition."""

    NUM_CLASSES = 4

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # --- Block 1 ---
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64→32

            # --- Block 2 ---
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32→16
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor of shape (N, 1, 64, 64)

        Returns
        -------
        Tensor of shape (N, 4) — raw logits (no softmax).
        """
        x = self.features(x)
        x = self.classifier(x)
        return x


# Quick sanity check
if __name__ == "__main__":
    model = GestureCNN()
    dummy = torch.randn(1, 1, 64, 64)
    out = model(dummy)
    print(f"Input shape : {dummy.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters  : {sum(p.numel() for p in model.parameters()):,}")
