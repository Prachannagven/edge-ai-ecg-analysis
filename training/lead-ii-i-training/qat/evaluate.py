#!/usr/bin/env python3
"""Evaluate the exported integer image on PTB-XL fold 9 or fold 10.

Run fold 10 only after selecting and exporting the checkpoint/threshold on fold 9.
Earlier project work exposed fold 10, so its result is exploratory evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
IP = ROOT / "rtl-implementation/cnn-inference"
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "training/lead-ii-training/trial-1"),
                 str(ROOT / "training/lead-ii-training/trial-3"), str(IP)]
from leadii.data import load_metadata
from trial3.multilead_data import MultiLeadDataset
from reference.integer_model import load_image, quantize_input, run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partition", choices=("validation", "test"), required=True)
    ap.add_argument("--bundle", type=Path, default=ROOT / "golden")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    image = load_image(args.bundle / "model.bin")
    dataset_root = ROOT / "datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    frame, _ = load_metadata(dataset_root)
    frame = frame[frame.partition == args.partition]
    ds = MultiLeadDataset(dataset_root, frame, manifest["labels"], ["II", "I"],
                          manifest["normalization_scales"])
    logits, labels = [], []
    for index, (x, y, _) in enumerate(ds):
        logits.append(run(image, quantize_input(x.numpy())))
        labels.append(y.numpy())
        if index % 100 == 0:
            print(f"{args.partition} {index + 1}/{len(ds)}", flush=True)
    logits = np.stack(logits)
    labels = np.stack(labels).astype(bool)
    truth = labels.any(axis=1)
    decision = logits[:, 0] >= image["threshold"]
    tp = int(np.sum(decision & truth)); fn = int(np.sum(~decision & truth))
    fp = int(np.sum(decision & ~truth)); tn = int(np.sum(~decision & ~truth))
    condition_ap = [average_precision_score(labels[:, c], logits[:, c + 1])
                    for c in range(labels.shape[1]) if labels[:, c].any()]
    report = {"partition": args.partition, "records": len(ds),
              "method": manifest["method"], "model_id": image["model_id"],
              "threshold_q16": image["threshold"], "tp": tp, "fn": fn, "fp": fp, "tn": tn,
              "accuracy": (tp + tn) / len(ds), "tpr": tp / (tp + fn),
              "fpr": fp / (fp + tn), "binary_auroc": float(roc_auc_score(truth, logits[:, 0])),
              "type_macro_ap": float(np.mean(condition_ap)),
              "fold10_already_exposed": args.partition == "test"}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
