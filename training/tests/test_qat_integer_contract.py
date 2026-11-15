"""Regression guards for QAT's exact integer forward and RTL arithmetic."""
from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "rtl-implementation/cnn-inference")]
from fp32_bundle import BUNDLE, load_bundle
from reference.integer_model import load_image, quantize_input, round_shift, run

spec = importlib.util.spec_from_file_location(
    "qat_quant_model", ROOT / "training/lead-ii-i-training/qat/quant_model.py")
assert spec is not None and spec.loader is not None
qat_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qat_module)
QATModel = qat_module.QATModel
requantize_exact = qat_module.requantize_exact


def test_requantizer_matches_full_precision_product():
    rng = np.random.default_rng(17)
    acc = rng.integers(-(1 << 46), 1 << 46, 500, dtype=np.int64)
    multiplier = rng.integers(1 << 29, 1 << 30, 500, dtype=np.int64)
    shift = rng.integers(25, 63, 500, dtype=np.int64)
    actual = requantize_exact(torch.from_numpy(acc), torch.from_numpy(multiplier),
                              torch.from_numpy(shift), False).numpy()
    expected = np.array([np.clip(round_shift(int(a) * int(m), int(s)),
                                  -(1 << 31), (1 << 31) - 1)
                         for a, m, s in zip(acc, multiplier, shift)], dtype=np.int64)
    np.testing.assert_array_equal(actual, expected)


def test_initial_qat_forward_matches_packed_image():
    bundle = ROOT / "rtl-implementation/cnn-inference/model/ptq_bringup"
    if not (bundle / "model.bin").exists():
        import pytest
        pytest.skip("calibration image not generated; run make export")
    fp32, _ = load_bundle()
    image = load_image(bundle / "model.bin")
    manifest = json.loads((bundle / "manifest.json").read_text())
    qat = QATModel(fp32, manifest, image).eval()
    with np.load(BUNDLE / "reference.npz") as ref:
        fixture = ref["preprocessed"]
    random = np.random.default_rng(17).normal(0, 1, (1, 2, 2500)).astype(np.float32)
    for waveform in (fixture, random):
        with torch.no_grad():
            typed, binary = qat.forward_codes(torch.from_numpy(waveform))
        actual = np.r_[int(binary[0]), typed[0].numpy().astype(np.int32)]
        expected = run(image, quantize_input(waveform))
        np.testing.assert_array_equal(actual, expected)
