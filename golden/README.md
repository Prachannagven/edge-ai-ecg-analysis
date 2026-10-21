# Frozen Lead II + I model

This is the software reference for subsequent quantization and FPGA work.
The selected model is **II + I, epoch 11**, with 28,637 parameters. Its binary
threshold is frozen at **0.3040909171104431**. Epoch and threshold were selected
using fold-9 validation at the 80% sensitivity target, consistent with the
project's preference for sensitivity. There is one primary checkpoint here;
the 75% target's different epoch is retained only in the archived experiment.

| Artifact | Purpose |
|---|---|
| `weights.pt` | CPU FP32 state dict, including BatchNorm buffers; no optimizer or pickle-dependent training state |
| `model.py` | Frozen five-convolution, mean/max-pooling, two-head topology |
| `manifest.json` | Lead order, labels, exact FIR taps/scales, threshold, hashes, provenance and measured results |
| `infer.py` | Dataset-independent preprocessing and inference on a NumPy ECG window |
| `reference.npz` | Synthetic raw ECG, preprocessed tensor and expected logits for software/hardware verification |
| `SHA256SUMS` | Integrity checks for the model, preprocessing code and artifacts |
| `verify.py` | Hash and reference-vector verification |

## Input and output contract

Inputs use **physical mV**, ordered **II then I**. The default input is
`[5000, 2]` at 500 Hz. Apply the saved 127-tap FIR/resample-by-two path, subtract
each channel's ten-second mean, divide by the saved training-only scales, clip
to [-8, 8], and cast to float32. The CNN consumes `[batch, 2, 2500]` at 250 Hz.
An already sampled 250 Hz window (`[2500, 2]`) is accepted; its acquisition must
provide appropriate antialiasing. Arbitrary sample rates are unsupported.

The binary head's sigmoid score is compared with the frozen threshold using
`>=`. A positive output means at least one of AFIB, AFLT, SVTAC, PSVT, SVARR,
BIGU, TRIGU, STACH, SBRAD, SARRH, PAC or PVC is predicted. A negative output
does not mean absence of every heart condition. The condition head provides
one sigmoid score per label; these scores have not been probability-calibrated.

```bash
# Run from the repository root; no training directories or dataset are imported.
training/.venv/bin/python -m golden.verify
training/.venv/bin/python -m golden.infer /path/to/ecg.npy --sample-rate 500
```

## Recorded performance and scope

| Partition | TPR | FPR | TP / FN / FP / TN |
|---|---:|---:|---|
| PTB-XL fold 9, validation | 80.08% | 16.11% | 406 / 101 / 270 / 1406 |
| PTB-XL fold 10, reused evaluation | 75.60% | 17.89% | 381 / 123 / 303 / 1391 |

The export replays both partitions at the same frozen threshold. Fold 10 was
already inspected in earlier project trials, and the choice of lead setup was
confirmed after comparing fold-10 results. These figures are exploratory;
independent external evaluation is still needed. This model does not meet the
original combined target of >80% TPR and <5% FPR. It is frozen as an engineering
baseline, not as a clinically validated hospital-triage device.

This model classifies ten-second windows. Continuous rolling acquisition,
snapshot scheduling, fixed-point arithmetic and streaming RTL remain to be
implemented and verified. The bundled synthetic vector contains no patient
recording and supports FP32 parity checks; it is not a complete RTL regression.

The full epoch-11 checkpoint and all other epochs remain locally under
`training/lead-ii-i-training/trial-1/runs/lead_ii_i_tradeoff_seed17/`.
Use `training/freeze_golden.py --output /tmp/ecg-golden-reexport` to reproduce
the export without overwriting this bundle. Changes to weights, lead order,
threshold, topology or preprocessing create a new model version.
