import numpy as np
import torch

from trial2.metrics import binary_at_threshold, constrained_operating_point
from trial2.model import LeadIILowFPRCNN


def test_model_contract():
    model = LeadIILowFPRCNN(12)
    types, binary = model(torch.zeros(2, 1, 2500))
    assert types.shape == (2, 12)
    assert binary.shape == (2,)
    assert sum(p.numel() for p in model.parameters()) < 50_000


def test_constrained_threshold_respects_fpr_and_maximizes_tpr():
    target = np.asarray([0, 0, 0, 0, 1, 1], dtype=np.float32)
    score = np.asarray([0.1, 0.2, 0.3, 0.9, 0.4, 0.8], dtype=np.float32)
    point = constrained_operating_point(target, score, 0.25)
    result = binary_at_threshold(target, score, point["threshold"])
    assert result["fpr"] <= 0.25
    assert result["sensitivity"] == 1.0
