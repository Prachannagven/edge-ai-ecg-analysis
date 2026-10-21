from __future__ import annotations

import torch
from torch import nn


class ECGLeadCNN(nn.Module):
    """Fixed-budget early-fusion CNN for one or more ECG leads."""

    def __init__(self, num_leads: int, num_labels: int = 71) -> None:
        super().__init__()
        channels = (num_leads, 16, 24, 32, 48, 64)
        kernels = (9, 7, 5, 5, 3)
        layers: list[nn.Module] = []
        for cin, cout, kernel in zip(channels[:-1], channels[1:], kernels):
            layers.extend(
                [
                    nn.Conv1d(cin, cout, kernel, stride=2, padding=kernel // 2, bias=False),
                    nn.BatchNorm1d(cout),
                    nn.ReLU(),
                ]
            )
        self.backbone = nn.Sequential(*layers)
        self.hidden = nn.Linear(72, 32)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(32, num_labels)

    def forward(self, waveform: torch.Tensor, qrs_features: torch.Tensor) -> torch.Tensor:
        embedding = self.backbone(waveform).mean(dim=-1)
        hidden = self.dropout(self.activation(self.hidden(torch.cat((embedding, qrs_features), dim=1))))
        return self.classifier(hidden)

