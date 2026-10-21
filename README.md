# FPGA ECG arrhythmia detection

This project combines ECG signal processing and a compact CNN for local FPGA
inference. The frozen software baseline uses **Lead II + I**, in that channel
order, with ten-second windows at 250 Hz. It predicts twelve rhythm-related
label scores and a separate binary score for the presence of any of those labels.

## Repository layout

| Directory | Contents |
|---|---|
| [`golden/`](golden/README.md) | Frozen epoch-11 weights, model, preprocessing, threshold, results and reference vectors |
| [`training/`](training/README.md) | Training code, schedulers, archived experiments and local run artifacts |
| `datasets/` | Local PTB-XL/MIT-BIH downloads; ignored by Git |
| `docs/` | Design specifications and research proposals |
| `references/` | Reference papers |
| `rtl-implementation/` | FPGA implementation work |

## Verify and run the frozen model

From the repository root, using the shared environment described in
[training setup](training/README.md):

```bash
training/.venv/bin/python -m golden.verify
training/.venv/bin/python -m golden.infer /path/to/ecg.npy --sample-rate 500
training/.venv/bin/python -m pytest -c training/pytest.ini
```

The input is a NumPy array of physical ECG values in mV, shaped `[5000, 2]`
at 500 Hz (or `[2500, 2]` already sampled at 250 Hz), ordered **II, I**.
The original dataset is unnecessary for golden inference and verification.

The primary threshold was selected for at least 80% validation sensitivity.
It measured 80.08% TPR / 16.11% FPR on validation and 75.60% TPR / 17.89% FPR
on the previously examined PTB-XL fold 10. These are research results for the
specified labels. The bundle is FP32; quantization and RTL verification remain
future work. See [golden provenance and limitations](golden/README.md).

Training runs and datasets remain on disk but are excluded from new commits.
Only the curated golden weights are versioned. Changes to the frozen model,
threshold or preprocessing require a new version and an explicit review.

