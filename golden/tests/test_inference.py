from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.signal import resample_poly

from golden.infer import HERE, load_bundle, predict, preprocess
from golden.verify import verify


def test_frozen_hashes_and_reference():
    verify()


def test_matches_archived_model_and_preprocessing():
    from trial3.model import LeadIITradeoffCNN
    from leadii.data import TAPS

    model, metadata = load_bundle()
    archived = LeadIITradeoffCNN(12, in_channels=2).eval()
    archived.load_state_dict(model.state_dict())
    raw = np.random.default_rng(23).normal(0, 0.2, (5000, 2))
    processed = resample_poly(raw, 1, 2, axis=0, window=TAPS, padtype="constant")
    processed -= processed.mean(axis=0, keepdims=True)
    scales = np.asarray([metadata["normalization_scales"][lead] for lead in ["II", "I"]])
    expected = np.clip(processed / scales, -8, 8).astype(np.float32).T[None].copy()
    actual = preprocess(raw, metadata)
    np.testing.assert_array_equal(actual, expected)
    with torch.no_grad():
        for frozen, original in zip(model(torch.from_numpy(actual)), archived(torch.from_numpy(expected))):
            torch.testing.assert_close(frozen, original, rtol=0, atol=0)
    result = predict(raw)
    with torch.no_grad():
        _, logit = model(torch.from_numpy(expected))
    score = float(torch.sigmoid(logit).item())
    assert result["binary_score"] == score
    assert result["arrhythmia_present"] == (score >= metadata["binary_threshold"])


@pytest.mark.parametrize("bad", [np.zeros((5000, 1)), np.zeros((5000, 2)), np.full((5000, 2), np.nan)])
def test_invalid_ecg_rejected(bad):
    _, metadata = load_bundle()
    with pytest.raises(ValueError):
        preprocess(bad, metadata)


def test_unsupported_rate_rejected():
    _, metadata = load_bundle()
    with pytest.raises(ValueError):
        preprocess(np.zeros((3600, 2)), metadata, 360)


def test_250_hz_path_and_weight_integrity(tmp_path: Path):
    _, metadata = load_bundle()
    raw = np.random.default_rng(7).normal(0, 0.2, (2500, 2))
    expected = raw - raw.mean(axis=0, keepdims=True)
    expected /= np.asarray([metadata["normalization_scales"][lead] for lead in ["II", "I"]])
    expected = np.clip(expected, -8, 8).astype(np.float32).T[None].copy()
    np.testing.assert_array_equal(preprocess(raw, metadata, 250), expected)
    (tmp_path / "manifest.json").write_bytes((HERE / "manifest.json").read_bytes())
    (tmp_path / "weights.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(tmp_path)
