import numpy as np
import torch

from trial3.metrics import minimum_fpr_at_tpr
from trial3.model import LeadIITradeoffCNN


def test_model_contract():
    model = LeadIITradeoffCNN(12)
    types, binary = model(torch.zeros(2, 1, 2500))
    assert types.shape == (2, 12)
    assert binary.shape == (2,)
    assert sum(p.numel() for p in model.parameters()) < 50_000


def test_minimum_fpr_at_required_tpr():
    target = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
    score = np.asarray([0.1, 0.2, 0.6, 0.9, 0.3, 0.7, 0.8, 1.0], dtype=np.float32)
    point = minimum_fpr_at_tpr(target, score, 0.75)
    assert point["tpr"] >= 0.75
    assert point["fpr"] == 0.25
    assert point["tp"] == 3
    assert point["fp"] == 1
