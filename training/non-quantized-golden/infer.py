"""Inference on one physical-mV ECG window, with lead order II, I."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import torch

from .model import LeadIITradeoffCNN

HERE = Path(__file__).resolve().parent


def load_bundle(bundle: Path = HERE, device: str = "cpu"):
    bundle = Path(bundle)
    metadata = json.loads((bundle / "manifest.json").read_text())
    if metadata["schema_version"] != 1 or metadata["leads"] != ["II", "I"]:
        raise ValueError("Unsupported golden schema or lead order")
    weights = bundle / "weights.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata["weights_sha256"]:
        raise ValueError("Golden weights checksum mismatch")
    model = LeadIITradeoffCNN(len(metadata["labels"]), in_channels=2)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval(), metadata


def preprocess(raw: np.ndarray, metadata: dict, sample_rate: int = 500) -> np.ndarray:
    """Return [1, 2, 2500] float32; no statistics are fitted at inference."""
    if sample_rate not in (250, 500):
        raise ValueError("Only the frozen 250 Hz and 500 Hz input paths are supported")
    waveform = np.asarray(raw, dtype=np.float64)
    if waveform.shape != (sample_rate * 10, 2):
        raise ValueError(f"Expected [{sample_rate * 10}, 2] with columns II, I")
    if not np.isfinite(waveform).all():
        raise ValueError("ECG contains non-finite samples")
    if sample_rate == 500:
        waveform = resample_poly(
            waveform, 1, 2, axis=0,
            window=np.asarray(metadata["preprocessing"]["fir_taps"], dtype=np.float64),
            padtype="constant",
        )
    if np.any(np.ptp(waveform, axis=0) == 0):
        raise ValueError("ECG contains a constant channel")
    waveform = waveform - waveform.mean(axis=0, keepdims=True)
    scales = np.asarray([metadata["normalization_scales"][lead] for lead in metadata["leads"]])
    waveform = np.clip(waveform / scales, -8, 8).astype(np.float32).T.copy()
    return waveform[None, :, :]


@torch.no_grad()
def predict(raw: np.ndarray, sample_rate: int = 500, bundle: Path = HERE, device: str = "cpu") -> dict:
    model, metadata = load_bundle(bundle, device)
    waveform = torch.from_numpy(preprocess(raw, metadata, sample_rate)).to(device)
    type_logits, binary_logit = model(waveform)
    binary_score = float(torch.sigmoid(binary_logit).item())
    scores = torch.sigmoid(type_logits)[0].cpu().tolist()
    threshold = metadata["binary_threshold"]
    return {
        "model_id": metadata["model_id"],
        "leads": metadata["leads"],
        "binary_score": binary_score,
        "binary_threshold": threshold,
        "arrhythmia_present": binary_score >= threshold,
        "condition_scores": dict(zip(metadata["labels"], scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ecg", type=Path, help=".npy containing physical ECG values in mV")
    parser.add_argument("--sample-rate", type=int, choices=(250, 500), default=500)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(predict(np.load(args.ecg, allow_pickle=False), args.sample_rate, args.bundle, args.device), indent=2))


if __name__ == "__main__":
    main()
