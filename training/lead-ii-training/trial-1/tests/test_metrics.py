import numpy as np

from leadii.metrics import calculate_metrics


def test_metrics_have_expected_perfect_values():
    type_target = np.asarray([[1, 0], [0, 1]], dtype=np.float32)
    type_score = np.asarray([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    any_target = type_target.any(axis=1).astype(np.float32)
    any_score = np.asarray([0.9, 0.8], dtype=np.float32)
    result = calculate_metrics(type_target, type_score, any_target, any_score)
    assert result["type_label_accuracy"] == 1.0
    assert result["type_exact_accuracy"] == 1.0
    assert result["any_accuracy"] == 1.0
    assert result["any_sensitivity"] == 1.0
