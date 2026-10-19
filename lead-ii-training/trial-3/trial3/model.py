from __future__ import annotations

import torch
from torch import nn


class LeadIITradeoffCNN(nn.Module):
    """Small 1-D CNN with condition and any-arrhythmia heads."""

    def __init__(self, num_types: int = 12, in_channels: int = 1) -> None:
        super().__init__()
        channels = (in_channels, 16, 24, 32, 48, 64)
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
        self.hidden = nn.Linear(128, 32)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.type_head = nn.Linear(32, num_types)
        self.any_head = nn.Linear(32, 1)

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(waveform)
        embedding = torch.cat((features.mean(dim=-1), features.amax(dim=-1)), dim=1)
        hidden = self.dropout(self.activation(self.hidden(embedding)))
        return self.type_head(hidden), self.any_head(hidden).squeeze(1)
