# Training workspace

The FP32 reference is archived in [`non-quantized-golden/`](non-quantized-golden/README.md).
The selected full-data QAT integer image is in [`../golden/`](../golden/README.md).
The current design is summarized in [ARCHITECTURE.md](ARCHITECTURE.md).
All experiments, schedulers and their local outputs live here. Moving these
directories did not delete any runs, weights, normalization caches or datasets.

| Path | Purpose |
|---|---|
| `python-training/` | Original twelve-lead/lead-ablation experiment matrix |
| `lead-ii-training/trial-{1,2,3}/` | Single-Lead-II experiments and shared paired-lead trainer |
| `lead-ii-i-training/trial-1/` | Selected II + I experiment; epochs 1–30 saved locally |
| `lead-ii-i-training/qat/` | Exact-integer-forward quantization-aware fine-tuning and image export |
| `non-quantized-golden/` | Archived checksum-covered FP32 reference bundle |
| `lead-ii-vi-training/trial-1/` | II + V1 comparison; epochs 1–30 saved locally (`vi` is the historical folder spelling) |
| `run_paired_training.py` | Resumable II + I → II + V1 training queue |
| `freeze_golden.py` | Reproducible re-export of the archived FP32 checkpoint |
| `tests/`, `pytest.ini` | Queue tests and consolidated test configuration |
| `.venv/` | Shared local Python environment; ignored by Git |

Run directories are `<experiment>/trial-N/runs/<run-name>/`. Each contains
checkpoint weights, `history.json`, `run.json` and validation reports. Training
scales live under each trial's `artifacts/`, except that the single-lead trials
share `lead-ii-training/trial-1/artifacts/lead_ii_scale.json`.

## Setup and verification

From the repository root (Python 3.14 on x86-64 Linux for the pinned environment):

```bash
python3.14 -m venv training/.venv
training/.venv/bin/python -m pip install --only-binary=:all: -r training/python-training/requirements.txt
cd training && .venv/bin/python -m pytest -c pytest.ini
cd ..
training/.venv/bin/python -m golden.verify
training/.venv/bin/python training/verify_non_quantized.py
```

Place PTB-XL 1.0.3 at
`datasets/ptb-xl-dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/`.
Configuration paths have been updated for the new layout. The dataset is only
needed for training/evaluation, not golden inference.

## Historical queue

```bash
training/.venv/bin/python training/run_paired_training.py --dry-run
training/.venv/bin/python training/run_paired_training.py --device cuda:0
```

The archived configurations still request 50 epochs, preserving their original
learning-rate schedules. All three trade-off runs were stopped at 30 epochs;
II + V1 used an explicit 30-epoch override. Thus the original queue would resume
II + I toward 50 and will reject II + V1's completed 30-epoch metadata against
its original 50-epoch config. Do not run it expecting to reproduce the already
frozen comparison. New FP32 training is a new experiment and does not update
the archived bundle. See the [QAT guide](lead-ii-i-training/qat/README.md).

The original matrix is run from `training/python-training/` with `../.venv/bin/python`.
The three latest trial histories use folds 1–8 for training and 9 for validation;
fold 10 has been inspected in this project and is reused evaluation evidence.
Changing the lead configuration after viewing its fold-10 comparison also makes
that comparison exploratory.

## Reproduce the golden export

```bash
training/.venv/bin/python training/freeze_golden.py --output /tmp/ecg-golden-reexport
```

This requires the preserved II + I epoch-11 checkpoint and local PTB-XL dataset.
It checks the export against the archived model, replays validation and fold 10
with the frozen threshold, and writes inference-only weights, metadata and
synthetic reference vectors. It refuses to overwrite an existing bundle.

All ordinary runs, caches, virtual environments and datasets are ignored. The
archived FP32 bundle and integer image/reference in `golden/` are tracked.
