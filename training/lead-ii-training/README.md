# Lead-II training index

Historical single-lead experiments. The frozen FP32 II + I baseline is in
[`../non-quantized-golden/`](../non-quantized-golden/README.md); repository-level commands now use
the shared `training/.venv/` environment.

Single-lead PTB-XL experiments for the FPGA arrhythmia CNN. Paths below are
relative to this directory unless explicitly described as repository paths.
The older experiment matrix is separately maintained in `../python-training/`.

## Input, labels and split

- Dataset: [PTB-XL 1.0.3](../../datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/).
- Python environment: `../.venv/bin/python`.
- Each input is Lead II, shape `[batch, 1, 2500]`, representing 10 seconds at 250 Hz.
- Preprocessing: 500 Hz source, 127-tap antialiasing filter and 2:1 resampling, per-record centering, division by training-derived standard deviation, clipping to [-8, 8].
- Cached training scale: [trial-1/artifacts/lead_ii_scale.json](trial-1/artifacts/lead_ii_scale.json).
- Metadata loading checks dataset checksums and patient separation across folds.

| Partition | PTB-XL folds | Recordings |
|---|---|---:|
| Training | 1–8 | 17,418 |
| Validation | 9 | 2,183 |
| Test | 10 | 2,198 |

The condition outputs are AFIB, AFLT, SVTAC, PSVT, SVARR, BIGU, TRIGU, STACH,
SBRAD, SARRH, PAC and PVC. These are independent sigmoid outputs, not a mutually
exclusive softmax. The binary target is the logical OR of these 12 labels.
**A binary negative means none of these labels is present; it does not establish
that the ECG or patient is otherwise normal.** The model does not cover every
cardiac condition or directly predict a need for hospital care.

TPR is sensitivity (the fraction of positive recordings detected); FNR = 1 − TPR.
FPR is the fraction of negative recordings incorrectly flagged. Logged accuracy
uses threshold 0.5, while ROC operating points use their own recorded thresholds.
The scores have not been established as calibrated clinical probabilities.

## Trials and saved runs

| Trial | Purpose / selection | Run directory | Current status |
|---|---|---|---|
| [Trial 1](trial-1/) | Initial two-head CNN; select by condition macro AP | `trial-1/runs/lead_ii_two_head_seed17/` | Complete; selected epoch 28 |
| [Trial 2](trial-2/) | Mean/max pooling, binary/ranking loss; maximize TPR at FPR ≤5% | `trial-2/runs/lead_ii_low_fpr_seed17/` | Complete; selected epoch 15 |
| [Trial 3](trial-3/) | Regularization and augmentation; record FPR at ≥70/75/80% TPR for every epoch | `trial-3/runs/lead_ii_tradeoff_seed17/` | Stopped after epoch 30 of a 50-epoch schedule; all 30 checkpoints retained |

Trial 1 and Trial 2 log epochs from zero. Trial 3 logs epochs from one.
Trial 3 stopped because validation trade-offs did not improve after epoch 18;
it deliberately has no `COMPLETE` marker for the configured 50-epoch run.

### Recorded results

| Trial / partition | Binary accuracy | TPR | FPR | Selection / threshold |
|---|---:|---:|---:|---|
| Trial 1 / test | 79.53% | 70.44% | 17.77% | Epoch 28; threshold 0.5 |
| Trial 2 / validation | — | 60.36% | 4.83% | Epoch 15; threshold 0.768641 |
| Trial 2 / test | 86.99% | 58.73% | 4.60% | Same frozen validation threshold |

Trial 2 did not achieve the ≥80% TPR / ≤5% FPR target.
Results are stored in [Trial 1 final metrics](trial-1/runs/lead_ii_two_head_seed17/final_test_metrics.json)
and [Trial 2 final metrics](trial-2/runs/lead_ii_low_fpr_seed17/final_metrics.json).
Fold 10 was viewed in Trial 1, so subsequent fold-10 results are development
evaluations rather than an untouched final estimate. Trial 3 has not evaluated it.

Trial 3's best **validation** trade-offs across its 30 completed epochs:

| Required TPR | Best epoch | Achieved TPR | Minimum FPR | Threshold |
|---|---:|---:|---:|---:|
| ≥70% | 15 | 70.41% | 8.83% | 0.716249 |
| ≥75% | 11 | 75.35% | 11.81% | 0.405726 |
| ≥80% | 18 | 80.08% | 16.41% | 0.295886 |

Source: [best_by_tpr.json](trial-3/runs/lead_ii_tradeoff_seed17/best_by_tpr.json).
Use the [full CSV](trial-3/runs/lead_ii_tradeoff_seed17/validation_tradeoffs.csv)
to compare every epoch before choosing a model.

## Code and artifact locations

| Path | Contents |
|---|---|
| `trial-1/leadii/data.py` | Shared metadata, patient split, Lead-II preprocessing and normalization |
| `trial-1/leadii/model.py` | Original CNN |
| `trial-2/trial2/` | Trial-2 CNN and metrics |
| `trial-2/evaluate_checkpoints.py` | Validation-only trade-off calculation for Trial-2 checkpoints |
| `trial-3/train.py` | Current trainer; defaults to its adjacent config |
| `trial-3/trial3/model.py` | Current CNN; 28,493 parameters with one channel; 28,637 with two |
| `trial-3/trial3/metrics.py` | ROC thresholds, confusion counts, AUROC and AP |
| `trial-3/trial3/multilead_data.py` | Paired-lead preprocessing and scales from training folds only |
| `trial-3/analyze.py` | Rank saved epochs separately for each TPR target |
| `trial-*/config.json` | Dataset/output locations, labels, seed and training settings |
| `trial-*/runs/*/train.log` | Saved console output |
| `trial-*/runs/*/run.json` | Experiment metadata |
| `trial-*/runs/*/history.json` | Per-epoch metrics |
| `trial-*/runs/*/last.pt` | Last resumable checkpoint |
| `trial-1/runs/*/best.pt`, `trial-2/runs/*/best.pt` | Selected historical checkpoint |
| `trial-2/runs/*/weights.pt` | Selected inference weights and frozen threshold |
| `trial-2/runs/*/{validation,test}_predictions.npz` | Saved selected-model scores and targets |
| `trial-3/runs/*/checkpoints/epoch_*.pt` | Every completed epoch, including optimizer/scheduler/RNG state |
| `trial-3/runs/*/validation_tradeoffs.csv` | FPR/threshold/achieved TPR table for every epoch |
| `trial-3/runs/*/best_by_tpr.json` | Best epoch separately at each requested sensitivity |

Run artifacts and normalization caches are ignored by Git; keep separate backups
of weights and experiment metadata. Historical run metadata may contain paths
from before the trials were moved; use the paths in this index for navigation.

## Commands

From the repository root, inspect the current experiment:

```bash
cd training/lead-ii-training/trial-3
../../.venv/bin/python analyze.py --top 10
tail -n 30 runs/lead_ii_tradeoff_seed17/train.log
```

To intentionally continue Trial 3 from epoch 31 toward the configured 50:

```bash
mkdir -p runs/lead_ii_tradeoff_seed17
set -o pipefail
../../.venv/bin/python -u train.py --device cuda:0 --resume \
  2>&1 | tee -a runs/lead_ii_tradeoff_seed17/train.log
```

The trainer saves a checkpoint after each completed epoch. Select an epoch and
freeze its validation threshold before a later test evaluation. Resume using the
same configuration so the saved optimizer and learning-rate schedule stay aligned.

## Related experiments and design

To train both paired experiments consecutively from the repository root:

```bash
training/.venv/bin/python -u training/run_paired_training.py --device cuda:0
```

II + I finishes first, followed by II + V1. The runner resumes partial runs,
skips verified completed runs and verifies all configured epoch checkpoints
before advancing. Each experiment keeps its own log and artifacts. Both are
configured for 50 epochs; no automatic epoch-30 stop is applied by this runner.

- [II + I](../lead-ii-i-training/README.md): separate paired-lead experiment and output directory.
- [II + V1](../lead-ii-vi-training/README.md): separate paired-lead experiment; `vi` is the requested folder spelling, `V1` is the actual channel name.
- Both paired experiments share Trial 3's code and settings; use identical folds, seeds and epoch budgets when comparing.
- [Design document](../docs/single-lead-arrythmia-model/single_lead_arrhythmia_model.tex).
- Training predicts a 10-second window. Continuous overlapping-window scheduling,
  quantization and FPGA RTL deployment are separate implementation steps.
