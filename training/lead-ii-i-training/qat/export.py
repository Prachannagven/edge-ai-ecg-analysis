#!/usr/bin/env python3
"""Package the exact W8A16 integer image, optionally replacing it with QAT weights.

Without --checkpoint this creates an explicitly provisional PTQ bootstrap bundle.
Only a completed, full-data QAT run may be exported as QAT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
IP = ROOT / "rtl-implementation/cnn-inference"
sys.path[:0] = [str(ROOT / "training"), str(IP)]
from fp32_bundle import BUNDLE, load_bundle, verify
from reference.integer_model import LAYERS, load_image, quantize_input, run
from quant_model import QATModel


def pack_qat(checkpoint: Path, bootstrap: Path, output: Path, calibration: dict) -> tuple[bytes, dict]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    spec = saved["run_spec"]
    if not spec["full_data"] or not (checkpoint.parent.parent / "COMPLETE").exists():
        raise ValueError("Only a completed full-data QAT run can be promoted")
    if spec["calibration_image_sha256"] != calibration["image_sha256"]:
        raise ValueError("QAT checkpoint and calibration image differ")
    fp32, _ = load_bundle()
    model = QATModel(fp32, calibration, load_image(bootstrap)).eval()
    model.load_state_dict(saved["model"])
    data = bytearray(bootstrap.read_bytes())
    weights = np.frombuffer(data, dtype=np.int8, count=8 * 4096).reshape(8, 4096)
    params = np.frombuffer(data, dtype="<u4", offset=8 * 4096)
    for (name, ci, co, _, _, kernel, base, pbase), layer in zip(LAYERS, model.layers):
        if layer.name != name:
            raise ValueError("QAT layer ordering changed")
        ws = layer.weight_scale.detach().numpy()
        w = np.clip(np.rint(layer.weight.detach().numpy().astype(np.float64) /
                             ws.reshape((-1, 1, 1) if kernel > 1 else (-1, 1))), -127, 127).astype(np.int8)
        b = np.rint(layer.bias.detach().numpy().astype(np.float64) /
                    layer.bias_scale.detach().numpy()).astype(np.int64)
        if np.any(b < -(1 << 31)) or np.any(b > (1 << 31) - 1):
            raise OverflowError(f"{name} bias exceeds the QAT/export int32 contract")
        for channel in range(co):
            start = base + (channel // 8) * ci * kernel
            weights[channel % 8, start:start + ci * kernel] = w[channel].reshape(-1)
            if abs(int(b[channel])) + ci * kernel * 32767 * 127 >= 1 << 47:
                raise OverflowError(f"{name} channel {channel} exceeds ACC48")
            raw = int(b[channel]) & ((1 << 64) - 1)
            pos = 16 + (pbase + channel) * 4
            params[pos:pos + 2] = (raw & 0xffffffff, raw >> 32)
    selected = json.loads((checkpoint.parent.parent / "selection.json").read_text())
    if selected["epoch"] != saved["epoch"]:
        raise ValueError("Export only the selected validation checkpoint")
    threshold = int(selected["q16_threshold"])
    params[8] = threshold & 0xffffffff
    model_id = int(hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:8], 16)
    params[9] = model_id
    blob = bytes(data)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.bin").write_bytes(blob)
    # Training and packed image must agree at the reference fixture.
    with np.load(BUNDLE / "reference.npz") as ref:
        waveform = torch.from_numpy(ref["preprocessed"])
        with torch.no_grad():
            typed, binary = model.forward_codes(waveform)
        expected = np.r_[int(binary[0]), typed[0].numpy().astype(np.int32)]
        actual = run(load_image(output / "model.bin"), quantize_input(ref["preprocessed"]))
        np.testing.assert_array_equal(expected, actual)
    return blob, {"method": "QAT_EXACT_INTEGER_FORWARD", "qat_epoch": saved["epoch"],
                  "qat_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  "model_id": model_id, "binary_threshold_q16": threshold,
                  "validation": saved["validation"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, help="selected epoch_NNN.pt from completed full-data run")
    ap.add_argument("--bootstrap", type=Path, default=IP / "model/ptq_bringup/model.bin")
    ap.add_argument("--output", type=Path, default=ROOT / "golden")
    args = ap.parse_args()
    verify()
    bootstrap = args.bootstrap.resolve()
    if not bootstrap.exists():
        subprocess.run([sys.executable, str(IP / "model/export_ptq.py"),
                        "--output", str(bootstrap.parent)], check=True)
    calibration = json.loads((bootstrap.parent / "manifest.json").read_text())
    if hashlib.sha256(bootstrap.read_bytes()).hexdigest() != calibration["image_sha256"]:
        raise ValueError("Bootstrap image checksum mismatch")
    if calibration["synthetic_only"]:
        raise ValueError("Synthetic-only calibration cannot seed a golden bundle")
    _, baseline = load_bundle()
    if calibration["golden_sha256"] != baseline["weights_sha256"]:
        raise ValueError("Bootstrap comes from a different FP32 model")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        image_data, provenance = pack_qat(args.checkpoint.resolve(), bootstrap, output, calibration)
    else:
        image_data = bootstrap.read_bytes()
        (output / "model.bin").write_bytes(image_data)
        provenance = {"method": "PTQ_BOOTSTRAP_ONLY", "model_id": calibration["model_id"],
                      "binary_threshold_q16": calibration["binary_threshold"],
                      "release_status": "provisional; replace with selected full-data QAT export"}
    image = load_image(output / "model.bin")
    with np.load(BUNDLE / "reference.npz") as ref:
        q = quantize_input(ref["preprocessed"])
        logits, trace = run(image, q, trace=True)
        np.savez_compressed(output / "reference.npz", raw_ecg_mv=ref["raw_ecg_mv"],
                            preprocessed=ref["preprocessed"], input_codes=q,
                            output_codes=logits)
    zero = np.zeros((2, 2500), dtype=np.int16)
    impulse = zero.copy(); impulse[0, 0] = 32767; impulse[1, -1] = -32767
    for index, samples in enumerate((q, zero, impulse)):
        result, layer_trace = (logits, trace) if index == 0 else run(image, samples, trace=True)
        packed = samples[0].astype(np.uint16).astype(np.uint32) | (
            samples[1].astype(np.uint16).astype(np.uint32) << 16)
        (output / f"input_{index}.hex").write_text("".join(
            f"{int(value):08x}\n" for value in packed))
        (output / f"expected_{index}.hex").write_text("".join(
            f"{int(value) & 0xffffffff:08x}\n" for value in result))
        np.savez_compressed(output / f"trace_{index}.npz", **layer_trace, logits=result)
        writes = []
        for layer in LAYERS[:5]:
            tensor = layer_trace[layer[0]]
            for group in range(0, tensor.shape[0], 8):
                for t in range(tensor.shape[1]):
                    writes.extend(tensor[group:group + 8, t])
        for channel in range(64):
            writes.extend((layer_trace["pool"][channel], layer_trace["pool"][64 + channel]))
        for name in ("hidden", "types", "binary"):
            writes.extend(layer_trace[name].reshape(-1))
        (output / f"writes_{index}.hex").write_text("".join(
            f"{int(value) & 0xffffffff:08x}\n" for value in writes))
    words = np.frombuffer(image_data, dtype="<u4")
    (output / "model.hex").write_text("".join(f"{int(v):08x}\n" for v in words))
    manifest = {"schema_version": 1, "format": "zedboard_w8a16_acc48_q16",
                "leads": ["II", "I"], "labels": baseline["labels"],
                "sample_rate_hz": 250, "window_samples": 2500,
                "preprocessing": baseline["preprocessing"],
                "normalization_scales": baseline["normalization_scales"],
                "source_fp32_bundle": "training/non-quantized-golden",
                "source_fp32_weights_sha256": baseline["weights_sha256"],
                "calibration_image_sha256": calibration["image_sha256"],
                "image_sha256": hashlib.sha256(image_data).hexdigest(),
                "image_crc32": zlib.crc32(image_data),
                "weight_bits": 8, "activation_bits": 16, "accumulator_bits": 48,
                "logit_fraction_bits": 16, **provenance}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {provenance['method']} image to {output} ({len(image_data)} bytes)")


if __name__ == "__main__":
    main()
