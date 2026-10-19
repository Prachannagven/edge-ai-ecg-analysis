# Lead-II Trial 3: sensitivity/FPR trade-off sweep

This run trains the lightweight Lead-II two-head 1-D CNN for exactly 50 epochs.
It saves every epoch and records the minimum validation false-positive rate that
achieves at least 70%, 75%, and 80% true-positive rate.

The split remains patient-disjoint PTB-XL folds 1-8 for training and fold 9 for
validation. Fold 10 is deliberately not loaded during training. Choose an epoch
from validation results first, freeze its threshold, and only then evaluate it
once on fold 10.

Compared with Trial 2, Trial 3 uses a complete 50-epoch cosine schedule, dropout
0.2, weight decay 5e-4, and mild gain/noise augmentation. These are training-time
regularizers; the streaming FPGA inference topology remains the same.

## Start or resume

From this directory:

```bash
../../python-training/.venv/bin/python -u train.py --device cuda:0 --resume \
  2>&1 | tee -a runs/lead_ii_tradeoff_seed17/train.log
```

The command is safe after interruption: completed epoch checkpoints and history
are retained, and `--resume` continues from `last.pt`.

## Outputs

- `checkpoints/epoch_001.pt` through `epoch_050.pt`
- `last.pt` for interruption recovery
- `history.json` with complete validation metrics
- `validation_tradeoffs.csv` for spreadsheet analysis
- `best_by_tpr.json` with the current best epoch for each sensitivity target
- `COMPLETE` only after all 50 epochs finish

After training:

```bash
../../python-training/.venv/bin/python analyze.py --top 10
```
