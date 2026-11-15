# Frozen software architecture: Lead II + I

The selected FP32 engineering baseline is `lead-ii-i-epoch11-fp32-v1`,
exported from the II + I trial's epoch 11. Its authoritative weights and
numeric contract are in [`non-quantized-golden/`](non-quantized-golden/README.md).
The current integer image is in [`../golden/`](../golden/README.md); see
[`lead-ii-i-training/qat/`](lead-ii-i-training/qat/README.md) for training.
The earlier [Phase 1 proposal](python-training/ARCHITECTURE.md) and the
single-lead LaTeX design document remain historical background.

## Model and preprocessing

- Lead order: II, I. One ten-second window yields `[batch, 2, 2500]` at 250 Hz.
- Source: 500 Hz physical-mV waveforms, 127-tap FIR and 2:1 resampling, then
  per-channel window centering, saved training RMS scaling and clipping [-8, 8].
- Five ordinary Conv1d/BatchNorm/ReLU blocks, stride 2 in every convolution.
  Channels are `2 → 16 → 24 → 32 → 48 → 64`; kernels are `9, 7, 5, 5, 3`.
- Concatenate global temporal mean and maximum, producing 128 features.
- A 32-unit ReLU hidden layer feeds twelve condition logits and one binary
  logit. Dropout 0.2 applies during training only. Total: 28,637 parameters.
- Binary sigmoid score is compared with `0.3040909171104431` using `>=`.
  The binary target is presence of any of the twelve listed rhythm annotations.
  Condition sigmoid scores are uncalibrated and no condition-specific
  clinical thresholds have been frozen.

## Selection and evidence

Train folds 1–8, validation fold 9, patient-separated PTB-XL 1.0.3. The epoch
and primary threshold minimize validation FPR subject to TPR ≥80%. This gives
validation 80.08% TPR / 16.11% FPR and reused fold-10 evaluation 75.60% TPR /
17.89% FPR. Fold 10 was already exposed, and the lead configuration was confirmed
after viewing the comparison. Independent external evaluation is outstanding.

All three recent lead experiments saved 30 epochs. Single II and II + I retained
their planned 50-epoch learning-rate schedules before stopping; II + V1 was run
with a 30-epoch override. This schedule difference and the single seed limit the
strength of cross-configuration conclusions. All historical runs remain local.

## FPGA handoff

The bundle is an FP32 window classifier. Proposed streaming capture maintains
a rolling ten-second history, takes coherent snapshots at a chosen hop, and
updates outputs after each completed window inference. Buffering, hop interval,
fixed-point arithmetic, quantization and RTL are not frozen by this decision.
Use the golden preprocessing, logits and synthetic reference to establish
software parity before quantized/hardware regression. A complete hardware
regression will need many more input, numerical and flow-control cases.
