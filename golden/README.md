# Quantized Lead II + I image

This directory is the ZedBoard-format **integer** model bundle. Its image uses
INT8 per-output-channel weights, INT16 activation codes, signed 48-bit
accumulators, integer multiplier/shift requantization with ties-to-even, and
Q16.16 binary/condition logits. Inputs are ten-second II + I windows at 250 Hz.

**Current status: full-data QAT candidate**, selected at epoch 1 using fold-9
validation. The manifest records the checkpoint hash, integer threshold and
validation metrics. The trainer and exporter are in
[`../training/lead-ii-i-training/qat/`](../training/lead-ii-i-training/qat/README.md).
Fold 10 was not used for this run's training or selection, but was examined
during earlier experiments. This remains an engineering model, not a clinical release.

The exported image measured 80.08% TPR and 15.39% FPR on fold 9 at the
selected threshold. On the previously examined fold 10 it measured 76.19%
TPR, 16.59% FPR, and 81.76% accuracy (384 TP, 120 FN, 281 FP, 1413 TN).
These results do not meet the original >80% TPR and <5% FPR target.

`model.bin` is the 49,152-byte RTL/DMA image. `model.hex` is its 32-bit word
view. `manifest.json` stores lead order, preprocessing, hashes, provenance and
selection threshold. `reference.npz`, `input_{0,1,2}.hex`, `expected_{0,1,2}.hex`,
traces and write traces are matching reference, zero and impulse regressions.
The model is not sample-rate agnostic:
physical-mV input at 500 Hz is FIR-decimated to 250 Hz by the host, while a
250 Hz input is accepted directly. The two inputs must be in **II, I** order.

```bash
training/.venv/bin/python -m golden.verify
training/.venv/bin/python -m golden.infer /path/to/ecg.npy --sample-rate 500
```

The binary output means one or more of the twelve PTB-XL rhythm labels is
predicted. A negative result does not rule out heart disease, and the twelve
sigmoid scores are not calibrated clinical probabilities. No hospital-triage
decision should be made from this model alone.

The original FP32 epoch-11 software reference, including its checksum file,
is preserved in [`../training/non-quantized-golden/`](../training/non-quantized-golden/README.md).
