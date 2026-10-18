#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecgtrain.data import build_manifest, compute_scales


def main() -> None:
    parser = argparse.ArgumentParser(description="Build immutable PTB-XL partitions and normalization metadata")
    parser.add_argument("--config", default="config/experiments.json")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    base = config_path.parent.parent
    root = (base / config["dataset_root"]).resolve()
    artifacts = (base / config["manifest_dir"]).resolve()
    frame, _ = build_manifest(root, artifacts)
    scales = compute_scales(root, frame, artifacts / "scales.json")
    print(f"Prepared {len(frame)} records at {artifacts}")
    print(json.dumps(scales, indent=2))


if __name__ == "__main__":
    main()

