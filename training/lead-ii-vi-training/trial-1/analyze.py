#!/usr/bin/env python3
"""Rank this experiment's completed epochs by validation trade-offs."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lead-ii-training" / "trial-3"))
from analyze import main

if __name__ == "__main__":
    if "--run-dir" not in sys.argv:
        sys.argv.extend(["--run-dir", str(HERE / "runs" / "lead_ii_v1_tradeoff_seed17")])
    main()

