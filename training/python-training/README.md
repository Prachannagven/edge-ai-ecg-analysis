# PTB-XL Phase 1 training

Historical lead-ablation matrix. The selected FP32 II + I model is in
[`../non-quantized-golden/`](../non-quantized-golden/README.md); the integer
image is in [`../../golden/`](../../golden/README.md). See the current
[architecture](../ARCHITECTURE.md). Run the commands below from this directory.

```bash
python -m venv ../.venv
../.venv/bin/python -m pip install --upgrade pip
../.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
../.venv/bin/python prepare.py
../.venv/bin/python schedule.py --dry-run
../.venv/bin/python schedule.py --devices cuda:0
```

The pinned environment supports CPython 3.14 on x86-64 Linux. `--only-binary=:all:` is deliberate: if a compatible wheel is unavailable, installation should stop instead of unexpectedly compiling NumPy, SciPy, or PyTorch from source. Recreate `.venv` when changing Python versions.

For two GPUs, use `--devices cuda:0,cuda:1`. The scheduler runs one process per listed device, logs each run, skips completed runs, and resumes interrupted runs from `last.pt`.

```bash
# Short smoke run; does not use the test fold
../.venv/bin/python train.py --lead-config II --variant waveform_only --seed 17 --device cpu --epochs 1 --limit 256

# Inference artifact usage
../.venv/bin/python infer.py runs/II__waveform_only__seed17/weights.pt /path/to/records500/00000/00001_hr
```

Every run saves `best.pt`, resumable `last.pt`, compact `weights.pt`, `run.json`, `history.json`, and `COMPLETE`. The sigmoid outputs are uncalibrated PTB-XL statement scores, not hospital-referral probabilities.
