#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank Trial-3 epochs by validation FPR at required TPR")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/lead_ii_tradeoff_seed17"))
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    history = json.loads((args.run_dir / "history.json").read_text())
    targets = list(history[0]["validation"]["required_tpr_points"])
    for target in targets:
        ranked = sorted(
            history,
            key=lambda record: (
                record["validation"]["required_tpr_points"][target]["fpr"],
                -record["validation"]["binary_auroc"],
            ),
        )
        print(f"\nTPR >= {float(target):.0%}")
        print("epoch  achieved_tpr  minimum_fpr  threshold  auroc")
        for record in ranked[: args.top]:
            point = record["validation"]["required_tpr_points"][target]
            print(f"{record['epoch']:5d}  {point['tpr']:12.5f}  {point['fpr']:11.5f}  {point['threshold']:9.6f}  {record['validation']['binary_auroc']:.5f}")


if __name__ == "__main__":
    main()
