from __future__ import annotations

import torch
from torch import nn


class LeadIIArrhythmiaCNN(nn.Module):
    """Waveform-only Lead-II CNN with type and any-arrhythmia heads."""

    def __init__(self, num_types: int = 12) -> None:
        super().__init__()
        channels = (1, 16, 24, 32, 48, 64)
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
        self.hidden = nn.Linear(64, 32)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.type_head = nn.Linear(32, num_types)
        self.any_head = nn.Linear(32, 1)

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.backbone(waveform).mean(dim=-1)
        hidden = self.dropout(self.activation(self.hidden(embedding)))
        return self.type_head(hidden), self.any_head(hidden).squeeze(1)
