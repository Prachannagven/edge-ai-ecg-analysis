"""Quantization-aware forward path for the fixed ZedBoard W8A16 contract.

Forward convolution accumulates integer-valued operands in float64. Every
integer sum is exact here because the proven ACC48 bound is below 2**53.
The 48x31-bit requantization uses two int64 limbs, retaining the full 80-bit
product and RTL ties-to-even behavior. A float32 surrogate supplies gradients;
the value observed by training is the exact quantized forward result.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


LAYERS = (
    ("conv1", 2, 16, 9), ("conv2", 16, 24, 7),
    ("conv3", 24, 32, 5), ("conv4", 32, 48, 5),
    ("conv5", 48, 64, 3), ("hidden", 128, 32, 1),
    ("types", 32, 12, 1), ("binary", 32, 1, 1),
)


def fake_code(value: torch.Tensor, scale: torch.Tensor, low: int, high: int) -> torch.Tensor:
    """Integer in forward; clipped straight-through derivative in backward."""
    scaled = value.double() / scale.double()
    bounded = scaled.clamp(low, high)
    rounded = bounded.round()
    proxy = bounded.float()
    # Put the exact integer code on the value path. `proxy + (code-proxy)`
    # can suffer a second float32 rounding at the final addition.
    return rounded.float() + (proxy - proxy.detach())


def requantize_exact(acc: torch.Tensor, multiplier: torch.Tensor,
                     shift: torch.Tensor, relu: bool) -> torch.Tensor:
    """Vectorized signed ACC48 x positive multiplier31 -> rounded INT16/32.

    This image uses shifts >= 25. The split prevents INT64 overflow for the
    full 80-bit product; no floating-point multiply decides the output code.
    """
    if acc.dtype != torch.int64:
        raise TypeError("accumulator must be int64")
    if bool(torch.any(shift < 25)) or bool(torch.any(shift > 63)):
        raise ValueError("QAT exact requantizer supports shifts 25..63")
    if bool(torch.any(acc <= -(1 << 47))) or bool(torch.any(acc >= (1 << 47))):
        raise OverflowError("ACC48 bound exceeded")
    magnitude = acc.abs()
    low_mask = (1 << 24) - 1
    high_part = magnitude >> 24
    low_product = (magnitude & low_mask) * multiplier
    product_high = high_part * multiplier + (low_product >> 24)
    product_low = low_product & low_mask
    remaining_shift = shift - 24
    quotient = product_high >> remaining_shift
    remainder_high = product_high & ((torch.ones_like(remaining_shift) << remaining_shift) - 1)
    half_high = torch.ones_like(remaining_shift) << (remaining_shift - 1)
    increment = (remainder_high > half_high) | (
        (remainder_high == half_high) & ((product_low != 0) | ((quotient & 1) != 0))
    )
    signed = torch.where(acc < 0, -(quotient + increment.long()), quotient + increment.long())
    return signed.clamp(0, 32767) if relu else signed.clamp(-(1 << 31), (1 << 31) - 1)


class QuantizedLayer(nn.Module):
    def __init__(self, name: str, weight: torch.Tensor, bias: torch.Tensor,
                 input_scale: float, output_scale: float, weight_scales: list[float],
                 multiplier: list[int], shift: list[int]) -> None:
        super().__init__()
        self.name = name
        self.weight = nn.Parameter(weight.detach().float().clone())
        self.bias = nn.Parameter(bias.detach().float().clone())
        out_channels = weight.shape[0]
        if len(weight_scales) != out_channels or len(multiplier) != out_channels:
            raise ValueError(f"{name}: channel quantizer mismatch")
        self.register_buffer("weight_scale", torch.tensor(weight_scales, dtype=torch.float64))
        self.register_buffer("bias_scale", torch.tensor(weight_scales, dtype=torch.float64) * input_scale)
        self.register_buffer("multiplier", torch.tensor(multiplier, dtype=torch.int64))
        self.register_buffer("shift", torch.tensor(shift, dtype=torch.int64))
        self.register_buffer("output_ratio", (self.multiplier.double() /
            torch.pow(torch.tensor(2., dtype=torch.float64), self.shift)).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        view = (-1, 1, 1) if self.weight.ndim == 3 else (-1, 1)
        weight_code = fake_code(self.weight, self.weight_scale.view(view), -127, 127)
        raw_bias_code = self.bias.double() / self.bias_scale
        if bool(torch.any(raw_bias_code < -(1 << 31))) or bool(torch.any(raw_bias_code > (1 << 31) - 1)):
            raise OverflowError(f"{self.name}: bias exceeds the QAT/export int32 contract")
        bias_code = fake_code(self.bias, self.bias_scale, -(1 << 31), (1 << 31) - 1)
        is_conv = self.weight.ndim == 3
        if is_conv:
            kernel = self.weight.shape[-1]
            surrogate = F.conv1d(x, weight_code, bias_code, stride=2, padding=kernel // 2)
            exact = F.conv1d(x.detach().double(), weight_code.detach().double(),
                             bias_code.detach().double(), stride=2, padding=kernel // 2)
            shape = (1, -1, 1)
        else:
            surrogate = F.linear(x, weight_code, bias_code)
            exact = F.linear(x.detach().double(), weight_code.detach().double(), bias_code.detach().double())
            shape = (1, -1)
        if bool(torch.any(exact.abs() >= (1 << 47))):
            raise OverflowError(f"{self.name}: ACC48 overflow")
        # All operands and sums are integers < 2**53, exactly represented by FP64.
        acc = exact.to(torch.int64)
        relu = self.name not in ("types", "binary")
        code = requantize_exact(acc, self.multiplier.view(shape), self.shift.view(shape), relu)
        if not relu and bool(torch.any(code.abs() > (1 << 24))):
            raise OverflowError(f"{self.name}: Q16 code exceeds exact float32 handoff range")
        lower, upper = (0, 32767) if relu else (-(1 << 31), (1 << 31) - 1)
        proxy = (surrogate * self.output_ratio.view(shape)).clamp(lower, upper)
        return code.float() + (proxy - proxy.detach())


class QATModel(nn.Module):
    def __init__(self, fp32_model: nn.Module, calibration_manifest: dict,
                 reference_image: dict) -> None:
        super().__init__()
        scales = calibration_manifest["scales"]
        if calibration_manifest["method"] != "PTQ_BRINGUP_ONLY" or len(scales) != 7:
            raise ValueError("Expected the fixed training-only calibration contract")
        self.register_buffer("input_scale", torch.tensor(scales[0], dtype=torch.float64))
        folded = []
        with torch.no_grad():
            for i in range(5):
                conv, bn = fp32_model.backbone[i * 3], fp32_model.backbone[i * 3 + 1]
                a = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                folded.append((conv.weight * a[:, None, None], bn.bias - bn.running_mean * a))
            folded.extend((m.weight, m.bias) for m in
                          (fp32_model.hidden, fp32_model.type_head, fp32_model.any_head))
        self.layers = nn.ModuleList()
        for i, ((name, cin, cout, kernel), (weight, bias), desc, packed) in enumerate(
            zip(LAYERS, folded, calibration_manifest["layers"], reference_image["layers"])
        ):
            if name != desc["name"] or name != packed["name"] or tuple(weight.shape[:2]) != (cout, cin):
                raise ValueError(f"Layer {i} disagrees with RTL image")
            input_scale = scales[i] if i < 6 else scales[6]
            output_scale = scales[i + 1] if i < 6 else 1 / 65536
            self.layers.append(QuantizedLayer(name, weight, bias, input_scale,
                output_scale, desc["weight_scales"], packed["multiplier"], packed["shift"]))

    def forward_codes(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if waveform.ndim != 3 or waveform.shape[1:] != (2, 2500):
            raise ValueError("Expected [batch,II/I,2500]")
        x = fake_code(waveform, self.input_scale, -32767, 32767)
        for layer in self.layers[:5]:
            x = layer(x)
        # Final activation codes are nonnegative, and the length is exactly 79.
        integer = x.detach().to(torch.int64)
        mean = ((integer.sum(dim=2) + 39) // 79).float()
        maximum = integer.amax(dim=2).float()
        proxy_pool = torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=1)
        exact_pool = torch.cat((mean, maximum), dim=1)
        pool = exact_pool + (proxy_pool - proxy_pool.detach())
        hidden = self.layers[5](pool)
        return self.layers[6](hidden), self.layers[7](hidden).squeeze(1)

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        condition, binary = self.forward_codes(waveform)
        return condition / 65536, binary / 65536
