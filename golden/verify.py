"""Check the quantized image and saved reference vector."""
from __future__ import annotations

import numpy as np

from .infer import HERE, load_bundle, quantize_input, run


def verify() -> None:
    image, manifest = load_bundle()
    if image["model_id"] != manifest["model_id"] or image["crc32"] != manifest["image_crc32"]:
        raise ValueError("Model ID or CRC differs from the manifest")
    if image["threshold"] != manifest["binary_threshold_q16"]:
        raise ValueError("Binary threshold differs from the manifest")
    with np.load(HERE / "reference.npz") as ref:
        np.testing.assert_array_equal(quantize_input(ref["preprocessed"]), ref["input_codes"])
        logits, trace = run(image, ref["input_codes"], trace=True)
        np.testing.assert_array_equal(logits, ref["output_codes"])
    with np.load(HERE / "trace_0.npz") as expected:
        for name, values in trace.items():
            np.testing.assert_array_equal(values, expected[name])
        np.testing.assert_array_equal(logits, expected["logits"])


if __name__ == "__main__":
    verify()
    print("Quantized image and reference vector verified")
