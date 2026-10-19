#!/usr/bin/env python3
"""Launch the shared trade-off trainer with this experiment's configuration."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lead-ii-training" / "trial-3"))
from train import main

if __name__ == "__main__":
    main(default_config=HERE / "config.json")

