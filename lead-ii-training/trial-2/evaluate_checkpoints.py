#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "trial-1"))
from leadii.data import LeadIIDataset, compute_lead_ii_scale, load_metadata  # noqa: E402

from trial2.model import LeadIILowFPRCNN


def minimum_fpr_at_tpr(target: np.ndarray, score: np.ndarray, required_tpr: float) -> dict[str, float | int]:
    fpr, tpr, thresholds = roc_curve(target, score)
    eligible = np.flatnonzero(tpr >= required_tpr)
    minimum_fpr = np.min(fpr[eligible])
    tied = eligible[np.isclose(fpr[eligible], minimum_fpr, rtol=0, atol=1e-12)]
    index = tied[np.argmax(thresholds[tied])]
    prediction = score >= thresholds[index]
    truth = target.astype(bool)
    return {
        "required_tpr": required_tpr,
        "threshold": float(thresholds[index]),
        "tpr": float(tpr[index]),
        "fpr": float(fpr[index]),
        "tp": int(np.sum(prediction & truth)),
        "fn": int(np.sum(~prediction & truth)),
        "fp": int(np.sum(prediction & ~truth)),
        "tn": int(np.sum(~prediction & ~truth)),
    }


@torch.no_grad()
def validation_scores(model: LeadIILowFPRCNN, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, scores = [], []
    for waveform, target, _ in loader:
        _, logit = model(waveform.to(device, non_blocking=True))
        targets.append(target.any(dim=1).numpy().astype(np.int8))
        scores.append(torch.sigmoid(logit).cpu().numpy())
    return np.concatenate(targets), np.concatenate(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved Trial-2 checkpoints at required validation TPRs")
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tpr", nargs="+", type=float, default=(0.80, 0.75, 0.70))
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    root = (config_path.parent / config["dataset_root"]).resolve()
    frame, _ = load_metadata(root)
    scale = compute_lead_ii_scale(root, frame, (config_path.parent / config["shared_scale"]).resolve())
    validation = LeadIIDataset(root, frame[frame.partition == "validation"], list(config["labels"]), scale)
    device = torch.device(args.device)
    loader = DataLoader(
        validation,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["workers"]),
        pin_memory=device.type == "cuda",
    )

    results = []
    for checkpoint_path in args.checkpoints:
        checkpoint_path = checkpoint_path.resolve()
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = LeadIILowFPRCNN(len(config["labels"])).to(device)
        model.load_state_dict(checkpoint["model"])
        target, score = validation_scores(model, loader, device)
        results.append(
            {
                "checkpoint": str(checkpoint_path),
                "epoch": int(checkpoint["epoch"]),
                "validation_positives": int(target.sum()),
                "validation_negatives": int((1 - target).sum()),
                "operating_points": [minimum_fpr_at_tpr(target, score, required) for required in args.tpr],
            }
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
