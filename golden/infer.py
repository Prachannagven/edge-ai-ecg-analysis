"""Integer-image inference on a physical-mV ECG window with columns II, I."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "rtl-implementation/cnn-inference")]
from fp32_bundle import preprocess
from reference.integer_model import load_image, quantize_input, run


def load_bundle(bundle: Path = HERE) -> tuple[dict, dict]:
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest["leads"] != ["II", "I"] or manifest["format"] != "zedboard_w8a16_acc48_q16":
        raise ValueError("Unsupported quantized model")
    image_path = bundle / "model.bin"
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != manifest["image_sha256"]:
        raise ValueError("Quantized model image checksum mismatch")
    return load_image(image_path), manifest


def predict(raw: np.ndarray, sample_rate: int = 500, bundle: Path = HERE) -> dict:
    image, manifest = load_bundle(bundle)
    waveform = preprocess(raw, manifest, sample_rate)
    output = run(image, quantize_input(waveform))
    probability = 1 / (1 + np.exp(-np.clip(output.astype(np.float64) / 65536, -80, 80)))
    return {"model_id": image["model_id"], "method": manifest["method"],
            "release_status": manifest.get("release_status", "QAT candidate; clinical use not validated"),
            "leads": manifest["leads"], "binary_score": float(probability[0]),
            "binary_threshold_q16": image["threshold"],
            "arrhythmia_present": bool(output[0] >= image["threshold"]),
            "condition_scores": dict(zip(manifest["labels"], map(float, probability[1:])))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ecg", type=Path, help=".npy physical-mV ECG, columns II, I")
    ap.add_argument("--sample-rate", type=int, choices=(250, 500), default=500)
    args = ap.parse_args()
    print(json.dumps(predict(np.load(args.ecg, allow_pickle=False), args.sample_rate), indent=2))


if __name__ == "__main__":
    main()
