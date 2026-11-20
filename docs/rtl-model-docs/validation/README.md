# Quantized Python versus RTL validation

Run date: 2026-11-16. Target: XC7Z020, Vivado XSim 2026.1.

`qat-python-vs-xsim.csv` records every Q16.16 logit from the trained QAT
checkpoint, the Python packed-image integer reference and actual RTL output.
All 39 comparisons matched exactly: maximum absolute code error zero.
`qat-python-vs-xsim.json` identifies the model and image hash. The latest XSim
run emitted all three fixtures and the 39 RTL logits, and the Python comparison
passed. The XSim Tcl wrapper then reported an exception instead of its final
PASS marker; `xsim-validation.txt` records that wrapper output. Treat the
logit-by-logit comparison as the evidence for this run, and resolve the wrapper
completion issue before relying on `make xsim` as a clean automated regression.

Inputs are identical quantized II/I windows: the saved synthetic ECG reference,
all zeros and an impulse at opposite channel boundaries. The zero input tests
core arithmetic directly, bypassing host signal-quality rejection. This checks
numerical equivalence for these fixtures, not dataset-wide diagnostic accuracy.

Reproduce from `rtl-implementation/cnn-inference` on the host:

```sh
make xsim
../../training/.venv/bin/python scripts/validate_qat_rtl.py
```

The Python QAT comparison requires the local selected epoch-1 checkpoint and
its bootstrap image under `training/lead-ii-i-training/qat/runs/qat_seed17`.
The RTL and packed-image checks use the versioned `golden/` artifacts.
