"""Bit-accurate W8A16/ACC48 reference; no PyTorch quantization backend required."""
from __future__ import annotations
import json
from pathlib import Path
import struct
import zlib
import numpy as np

LANES = 8
WEIGHT_WORDS = 8192
PARAM_WORDS = 4096
ARCH_ID = 0x020C0001
MAGIC = 0x314D4345
LAYERS = [
    ("conv1", 2, 16, 2500, 1250, 9, 0, 0),
    ("conv2", 16, 24, 1250, 625, 7, 36, 16),
    ("conv3", 24, 32, 625, 313, 5, 372, 40),
    ("conv4", 32, 48, 313, 157, 5, 852, 72),
    ("conv5", 48, 64, 157, 79, 3, 1812, 120),
    ("hidden", 128, 32, 1, 1, 1, 2964, 184),
    ("types", 32, 12, 1, 1, 1, 3476, 216),
    ("binary", 32, 1, 1, 1, 1, 3540, 228),
]

def round_shift(value: int, shift: int) -> int:
    if not 0 <= shift <= 63:
        raise ValueError("shift outside contract")
    if not shift:
        return int(value)
    negative = value < 0
    q, r = divmod(abs(int(value)), 1 << shift)
    half = 1 << (shift - 1)
    q += int(r > half or (r == half and (q & 1)))
    return -q if negative else q

def requantize(acc, multiplier, shift, relu=True):
    output = np.empty(acc.shape, dtype=np.int64)
    for c in range(acc.shape[-1]):
        for t in range(acc.shape[0]):
            v = round_shift(int(acc[t, c]) * int(multiplier[c]), int(shift[c]))
            lo, hi = (0, 32767) if relu else (-(1 << 31), (1 << 31) - 1)
            output[t, c] = min(hi, max(lo, v))
    return output

def quantize_input(processed):
    x = np.asarray(processed, dtype=np.float32)
    if x.shape == (1, 2, 2500):
        x = x[0]
    if x.shape != (2, 2500) or not np.isfinite(x).all():
        raise ValueError("expected finite normalized [2,2500]")
    return np.clip(np.rint(x.astype(np.float64) / (8 / 32767)), -32767, 32767).astype(np.int16)

def load_image(path):
    data = Path(path).read_bytes()
    if len(data) != (WEIGHT_WORDS + PARAM_WORDS) * 4:
        raise ValueError("wrong image length")
    p = np.frombuffer(data[WEIGHT_WORDS * 4:], dtype="<u4")
    if list(map(int, p[:8])) != [MAGIC, 1, ARCH_ID, 32768, 16384, 2500, 8 | 16 << 8 | 48 << 16, 16]:
        raise ValueError("incompatible model header")
    if int(p[11])!=8 or int(p[12])!=229:
        raise ValueError("incompatible layer/parameter counts")
    weights = np.frombuffer(data[:32768], dtype=np.int8).reshape(8, 4096)
    layers = []
    for name, cin, cout, lin, lout, kernel, base, pbase in LAYERS:
        fan = cin * kernel
        w = np.stack([weights[c % 8, base + (c // 8) * fan:base + (c // 8 + 1) * fan] for c in range(cout)]).astype(np.int64)
        biases, multipliers, shifts = [], [], []
        for c in range(cout):
            entry = p[16 + (pbase + c) * 4:20 + (pbase + c) * 4]
            bias = int(entry[0]) | int(entry[1]) << 32
            if bias & (1 << 63): bias -= 1 << 64
            if not -(1 << 47) <= bias < (1 << 47): raise ValueError("bias overflow")
            if not 0<int(entry[2])<(1<<31) or not 0<=int(entry[3])<=63:
                raise ValueError("invalid requantization parameters")
            if abs(bias)+fan*32767*127 >= (1<<47):
                raise ValueError("accumulator bound exceeds contract")
            biases.append(bias); multipliers.append(int(entry[2])); shifts.append(int(entry[3]))
        layers.append(dict(name=name, cin=cin, cout=cout, lin=lin, lout=lout, kernel=kernel,
                           weights=w, bias=np.array(biases), multiplier=multipliers, shift=shifts))
    threshold = struct.unpack("<i", struct.pack("<I", int(p[8])))[0]
    return dict(layers=layers, threshold=threshold, model_id=int(p[9]), crc32=zlib.crc32(data))

def run(image, x, trace=False):
    x = np.asarray(x, dtype=np.int64)
    if x.shape != (2, 2500): raise ValueError("input shape")
    if np.any(x < -32767) or np.any(x > 32767): raise ValueError("input range")
    tensors = {}
    hidden = None
    logits = []
    for i, layer in enumerate(image["layers"]):
        if i < 5:
            k = layer["kernel"]
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0,0),(k//2,k//2))), k, axis=1)[:, ::2, :]
            matrix = windows.transpose(1,0,2).reshape(layer["lout"], -1)
        elif i == 5:
            sums = x.sum(axis=1)
            # All final conv activations are nonnegative; 79 is odd (no exact ties).
            means = (sums + 39) // 79
            pooled = np.concatenate((means, x.max(axis=1)))
            tensors["pool"] = pooled
            matrix = pooled[None, :]
        else:
            matrix = hidden[None, :]
        acc = matrix @ layer["weights"].T + layer["bias"]
        if np.any(acc < -(1 << 47)) or np.any(acc >= 1 << 47): raise OverflowError("accumulator")
        result = requantize(acc, layer["multiplier"], layer["shift"], i < 6)
        tensors[layer["name"]] = result.T.copy() if i < 5 else result[0].copy()
        if i < 5: x = result.T
        elif i == 5: hidden = result[0]
        else: logits.extend(result[0].tolist())
    # RTL output order is binary first, followed by condition logits.
    out = np.asarray([logits[-1], *logits[:-1]], dtype=np.int32)
    return (out, tensors) if trace else out
