# II + V1 training

Historical comparison. The selected FP32 II + I baseline is in
[`../non-quantized-golden/`](../non-quantized-golden/README.md). This comparison completed 30 epochs
with an explicit override; its original config still records the planned
50-epoch schedule. See [queue limitations](../README.md) before resuming it.

Trial 1 compares this pair against Lead-II Trial 3 using the same seed, folds,
loss, augmentation, dropout, optimizer, and 50-epoch learning-rate schedule.
Only the input channels and their training-derived normalization scales change.
The config channel order is `["II","V1"]`; tensors are
`[batch, 2, 2500]` (10 seconds at 250 Hz).

The directory name uses the requested spelling `vi`; the dataset channel is `V1` (digit one), the standard precordial lead. A modified bipolar chest lead is not equivalent to PTB-XL V1.

## Start / resume

To run II + I followed automatically by II + V1, run from the repository root:

```bash
training/.venv/bin/python -u training/run_paired_training.py --device cuda:0
```

The queue appends each experiment's `train.log`, resumes partial runs, skips
verified completed runs, and requires every epoch checkpoint before moving on.
Use `--dry-run` to inspect the plan. Ctrl+C stops the queue and its active child;
the same launch command resumes it. Both configurations currently specify 50 epochs.

For just this experiment:

From the repository root:

```bash
cd training/lead-ii-vi-training/trial-1
mkdir -p runs/lead_ii_v1_tradeoff_seed17
set -o pipefail
../../.venv/bin/python -u train.py --device cuda:0 --resume \\
  2>&1 | tee -a runs/lead_ii_v1_tradeoff_seed17/train.log
```

First launch computes a separate scale for each channel using folds 1–8 only;
it reports progress and caches these in `trial-1/artifacts/lead_scales.json`.
Run the same command after interruption. Run the two experiments sequentially
on the MX550 rather than competing for its 2 GB of GPU memory.

## Data, model and selection

- Dataset: `datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3` at repository root.
- Training: patient-disjoint folds 1–8; validation: fold 9.
- Fold 10 is not evaluated by training. It has already been inspected during earlier Lead-II development.
- 500 Hz source waveforms are filtered/resampled to 250 Hz, centered per channel, divided by training scales, and clipped to [-8, 8].
- Conditions: AFIB, AFLT, SVTAC, PSVT, SVARR, BIGU, TRIGU, STACH, SBRAD, SARRH, PAC, PVC.
- Binary positive means at least one of these 12 labels. Binary negative means none of these labels; it does **not** guarantee an otherwise healthy ECG.
- CNN: five stride-2 Conv1d/BatchNorm/ReLU blocks, mean/max pooling, 32-unit hidden layer, and condition/binary heads. Two inputs affect the first convolution only.
- Every epoch logs loss, validation accuracy at threshold 0.5, AUROC, AP, and minimum FPR at ≥70/75/80% TPR. No early stopping is configured.
- The shared implementation is in `lead-ii-training/trial-3/train.py` and `trial3/`; this folder owns its config, normalization cache, checkpoints and results. Keep both folders in the repository.

## Outputs and analysis

All outputs are in `trial-1/runs/lead_ii_v1_tradeoff_seed17/`:

| File | Purpose |
|---|---|
| `checkpoints/epoch_001.pt` … `epoch_050.pt` | Weights and optimizer/scheduler/RNG state for every completed epoch |
| `last.pt` | Resume checkpoint |
| `run.json` | Lead order, scales, labels, partition sizes and training settings |
| `history.json` | All validation metrics and thresholds per epoch |
| `validation_tradeoffs.csv` | Spreadsheet comparison across epochs |
| `best_by_tpr.json` | Best epoch and threshold separately for each TPR target |
| `train.log` | Console output when launched with tee |
| `COMPLETE` | Written after all configured epochs finish |

From `trial-1/`:

```bash
../../.venv/bin/python analyze.py --top 10
tail -f runs/lead_ii_v1_tradeoff_seed17/train.log
```

Epochs are one-based. A checkpoint's model can be reconstructed with the shared
`LeadIITradeoffCNN(num_types=12, in_channels=2)`; retain the saved lead order,
normalization scales and the validation-selected threshold during inference.
Select the epoch and threshold on validation before a later test evaluation.

