# Lead-II arrhythmia model

This directory contains the single deployment-oriented experiment described in
`docs/single-lead-arrythmia-model/single_lead_arrhythmia_model.tex` at repository root. It is independent of the older
lead-ablation sweep in `python-training/`.

The model consumes a ten-second Lead-II waveform at 250 Hz and has two heads:

- 12 independent rhythm-related condition outputs;
- one binary `any_arrhythmia` output, defined as the OR of those conditions.

PTB-XL folds 1--8 are used for training, fold 9 for validation, and fold 10 is
evaluated once after the best checkpoint is selected.

```bash
# Run tests using the existing environment
../../python-training/.venv/bin/python -m pytest -q

# One-epoch isolated smoke test
../../python-training/.venv/bin/python -u train.py --device cuda --epochs 1 \
  --limit 256 --output-dir smoke-runs/pipeline

# Full run
../../python-training/.venv/bin/python -u train.py --device cuda

# Resume an interrupted full run
../../python-training/.venv/bin/python -u train.py --device cuda --resume
```

The full run writes checkpoints, history, logs, final test metrics, and test
predictions beneath `runs/lead_ii_two_head_seed17/`.
