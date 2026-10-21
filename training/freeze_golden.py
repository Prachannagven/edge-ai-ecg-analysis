#!/usr/bin/env python3
"""Export the agreed II + I epoch-11 checkpoint without modifying a frozen bundle."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training/lead-ii-training/trial-1"))
sys.path.insert(0, str(ROOT / "training/lead-ii-training/trial-3"))
from golden.infer import preprocess
from golden.model import LeadIITradeoffCNN as FrozenModel
from golden.verify import verify
from leadii.data import TAPS, load_metadata
from trial3.metrics import binary_at_threshold
from trial3.model import LeadIITradeoffCNN as TrainingModel
from trial3.multilead_data import MultiLeadDataset


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def evaluate(model, dataset, threshold):
    truth, scores = [], []
    for waveform, target, _ in DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0):
        _, logits = model(waveform)
        truth.append(target.any(dim=1).numpy())
        scores.append(torch.sigmoid(logits).numpy())
    target, score = np.concatenate(truth), np.concatenate(scores)
    return {
        "records": len(target), "positive_records": int(target.sum()),
        "negative_records": int((~target).sum()),
        **binary_at_threshold(target, score, threshold),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "golden")
    args = parser.parse_args()
    output = args.output.resolve()
    if any((output / name).exists() for name in ("weights.pt", "manifest.json", "reference.npz", "SHA256SUMS")):
        raise SystemExit(f"Refusing to overwrite existing golden artifacts: {output}")
    torch.set_num_threads(4)
    trial = ROOT / "training/lead-ii-i-training/trial-1"
    run = trial / "runs/lead_ii_i_tradeoff_seed17"
    config = json.loads((trial / "config.json").read_text())
    selection = json.loads((run / "best_by_tpr.json").read_text())["0.80"]
    if selection["epoch"] != 11 or selection["threshold"] != 0.3040909171104431:
        raise RuntimeError("Validation selection has changed from the agreed epoch-11 operating point")
    source = run / "checkpoints/epoch_011.pt"
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    spec = checkpoint["run_spec"]
    if checkpoint["epoch"] != 11 or spec["leads"] != ["II", "I"]:
        raise RuntimeError("Wrong checkpoint epoch or lead order")
    scales = spec["normalization_scales"]
    if scales != json.loads((trial / "artifacts/lead_scales.json").read_text()):
        raise RuntimeError("Checkpoint and cached normalization scales differ")
    original = TrainingModel(len(spec["labels"]), in_channels=2).eval()
    original.load_state_dict(checkpoint["model"])
    model = FrozenModel(len(spec["labels"]), in_channels=2).eval()
    model.load_state_dict(checkpoint["model"])
    metadata = {
        "schema_version": 1,
        "model_id": "lead-ii-i-epoch11-fp32-v1",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "LeadIITradeoffCNN",
        "precision": "FP32",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "leads": spec["leads"],
        "labels": spec["labels"],
        "sample_rate": 250,
        "samples": 2500,
        "input_shape": [1, 2, 2500],
        "normalization_scales": scales,
        "binary_target": "logical OR of the 12 listed annotation-presence labels",
        "binary_threshold": selection["threshold"],
        "threshold_comparison": ">=",
        "scores_calibrated": False,
        "selection": {"partition": "PTB-XL strat_fold 9", "required_tpr": 0.8, "epoch": 11, "validation_point": selection},
        "preprocessing": {
            "input_units": "mV", "accepted_input_sample_rates": [250, 500],
            "source_sample_rate": 500, "source_samples": 5000,
            "resample_up": 1, "resample_down": 2,
            "fir_taps": TAPS.tolist(), "padtype": "constant",
            "centering": "subtract per-channel window mean after resampling",
            "scaling": "divide by saved training-only channel scales",
            "clip": [-8, 8], "dtype": "float32", "layout": "batch,channel,time",
        },
        "source": {
            "checkpoint": str(source.relative_to(ROOT)), "checkpoint_sha256": sha256(source),
            "best_by_tpr_sha256": sha256(run / "best_by_tpr.json"),
            "history_sha256": sha256(run / "history.json"),
            "epochs_recorded": len(json.loads((run / "history.json").read_text())),
            "training_run_spec": spec,
        },
        "environment": {"python": platform.python_version(), **{
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "scipy", "wfdb", "pandas", "scikit-learn")
        }},
        "evaluation_scope": "Exploratory: fold 10 was previously exposed, and lead configuration was confirmed after its comparison. No test threshold retuning.",
    }
    # Synthetic fixture contains no patient recording; verify the copied topology.
    time = np.arange(5000) / 500
    rng = np.random.default_rng(17)
    raw = np.column_stack((0.2 * np.sin(2 * np.pi * 1.2 * time), 0.15 * np.sin(2 * np.pi * 1.2 * time + 0.4)))
    raw += rng.normal(0, 0.01, raw.shape)
    processed = preprocess(raw, metadata)
    with torch.no_grad():
        types, binary = model(torch.from_numpy(processed))
        expected_types, expected_binary = original(torch.from_numpy(processed))
    torch.testing.assert_close(types, expected_types, rtol=0, atol=0)
    torch.testing.assert_close(binary, expected_binary, rtol=0, atol=0)

    root = (trial / config["dataset_root"]).resolve()
    frame, _ = load_metadata(root)  # Includes metadata checksums and patient-overlap assertions.
    metadata["dataset"] = {
        "name": "PTB-XL", "version": "1.0.3",
        "metadata_sha256": {name: sha256(root / name) for name in ("ptbxl_database.csv", "scp_statements.csv", "SHA256SUMS.txt")},
        "split_membership_sha256": {
            part: hashlib.sha256(frame[frame.partition == part][["patient_id", "strat_fold"]].to_csv().encode()).hexdigest()
            for part in ("train", "validation", "test")
        },
    }
    metadata["metrics"] = {}
    for part in ("validation", "test"):
        print(f"Replaying {part} at frozen threshold {selection['threshold']}", flush=True)
        dataset = MultiLeadDataset(root, frame[frame.partition == part], spec["labels"], spec["leads"], scales)
        metric = evaluate(model, dataset, selection["threshold"])
        if part == "validation" and any(metric[key] != selection[key] for key in ("tp", "fn", "fp", "tn")):
            raise RuntimeError("Export no longer reproduces saved validation confusion counts")
        metadata["metrics"][part] = metric
        print(f"{part}: TPR={metric['sensitivity']:.6f} FPR={metric['fpr']:.6f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    for name in ("__init__.py", "model.py", "infer.py", "verify.py", "README.md"):
        src = ROOT / "golden" / name
        if src.resolve() != (output / name).resolve():
            shutil.copy2(src, output / name)
    torch.save({name: value.detach().cpu().clone() for name, value in model.state_dict().items()}, output / "weights.pt")
    metadata["weights_sha256"] = sha256(output / "weights.pt")
    np.savez_compressed(output / "reference.npz", raw_ecg_mv=raw, preprocessed=processed,
                        type_logits=types.numpy(), binary_logit=binary.numpy())
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    assets = ("weights.pt", "manifest.json", "reference.npz", "model.py", "infer.py")
    (output / "SHA256SUMS").write_text("".join(f"{sha256(output / name)}  {name}\n" for name in assets))
    verify(output)
    print(f"Frozen bundle: {output}", flush=True)


if __name__ == "__main__":
    main()
