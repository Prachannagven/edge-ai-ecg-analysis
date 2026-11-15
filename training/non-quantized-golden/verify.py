"""Verify bundle hashes and the synthetic FP32 reference, without a dataset."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from .infer import HERE, load_bundle, preprocess


def verify(bundle: Path = HERE) -> None:
    bundle = Path(bundle)
    expected = {"weights.pt", "manifest.json", "reference.npz", "model.py", "infer.py"}
    checksums = {}
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name not in expected or name in checksums:
            raise ValueError(f"Unexpected or duplicate checksum entry: {name}")
        checksums[name] = digest
    if set(checksums) != expected:
        raise ValueError("Incomplete golden checksums")
    for name, digest in checksums.items():
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Golden checksum mismatch: {name}")
    model, metadata = load_bundle(bundle)
    with np.load(bundle / "reference.npz", allow_pickle=False) as reference:
        processed = preprocess(reference["raw_ecg_mv"], metadata)
        np.testing.assert_array_equal(processed, reference["preprocessed"])
        with torch.no_grad():
            types, binary = model(torch.from_numpy(processed))
        np.testing.assert_allclose(types.numpy(), reference["type_logits"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(binary.numpy(), reference["binary_logit"], rtol=1e-5, atol=1e-6)
    print(f"Verified {metadata['model_id']}: checksums, preprocessing and FP32 logits")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE)
    args = parser.parse_args()
    verify(args.bundle)


if __name__ == "__main__":
    main()
