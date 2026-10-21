import torch

from leadii.model import LeadIIArrhythmiaCNN


def test_two_head_shapes_and_parameter_budget():
    model = LeadIIArrhythmiaCNN(num_types=12)
    type_logits, any_logit = model(torch.zeros(2, 1, 2500))
    assert type_logits.shape == (2, 12)
    assert any_logit.shape == (2,)
    assert sum(parameter.numel() for parameter in model.parameters()) < 50_000
