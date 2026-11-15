# Lead II + I exact-integer QAT

This experiment fine-tunes the frozen epoch-11 FP32 network into the RTL
W8A16/ACC48/Q16.16 contract. It starts from a 1,024-record training-fold
calibration image. BatchNorm is folded before QAT. Every forward pass rounds
and clips input, weights, biases, convolution outputs, pooling and dense
outputs to their actual integer codes. Accumulations use exact integer-valued
FP64 sums (the bounded sums fit below 2^53); requantization uses split INT64
limbs for the full 80-bit product, signed ties-to-even rounding and saturation.
Only the backward pass uses a straight-through float surrogate. This is QAT,
not a post-training round-off of newly learned FP32 weights. Multiplier/shift
and per-channel scales remain fixed from calibration; the learnable weights and
biases are exported as fixed-point codes.

The model has two input channels, **II then I**, with 2,500 samples each at
250 Hz. PTB-XL folds 1–8 train, fold 9 selects the epoch and integer binary
threshold, and fold 10 is held out of training and selection. A run saves
`checkpoints/epoch_NNN.pt` for every epoch, `last.pt`, `history.json`,
`selection.json`, calibration image, and a `COMPLETE` marker. These run files
are local/ignored; the selected inference image is tracked in root `golden/`.

From repository root, after the NVIDIA driver is working:

```bash
training/.venv/bin/python -u training/lead-ii-i-training/qat/train.py \
  --device cuda:0 2>&1 | tee training/lead-ii-i-training/qat/train.log
```

The default is eight epochs with low learning rate, AdamW, multi-label and
binary BCE plus a ranking term. Review all saved fold-9 trade-offs; the
automatic `selection.json` chooses lowest FPR at at least 80% TPR, then AUROC
and macro average precision. To continue an interrupted run, add `--resume`
to the same command. To start a different run, use a new `--output` path.
Per-epoch logs include train loss, train binary accuracy at logit zero, and
validation TPR/FPR/accuracy at the validation-selected integer threshold;
these accuracies use different thresholds and should not be compared directly.

After a completed full-data run, promote only the selected checkpoint:

```bash
training/.venv/bin/python training/lead-ii-i-training/qat/export.py \
  --checkpoint training/lead-ii-i-training/qat/runs/qat_seed17/checkpoints/epoch_NNN.pt
training/.venv/bin/python -m golden.verify
```

Replace `NNN` with `selection.json`'s epoch. The exporter rejects short-data
smoke checkpoints and checkpoints not selected by validation. It checks QAT
logits against the packed image on the reference vector. After export, run the
integer reference/RTL regressions and report fold-10 evaluation separately.

```bash
training/.venv/bin/python training/lead-ii-i-training/qat/evaluate.py \
  --partition test --output training/lead-ii-i-training/qat/runs/qat_seed17/test.json
```

The test script uses the already selected image and threshold; it does not
retune them. Historical fold-10 exposure still makes these test results
exploratory rather than independent clinical validation.

For a quick CPU plumbing check without promoting it:

```bash
training/.venv/bin/python training/lead-ii-i-training/qat/train.py --device cpu \
  --epochs 1 --limit-train 32 --limit-validation 16 \
  --init-image rtl-implementation/cnn-inference/model/ptq_bringup/model.bin \
  --output /tmp/qat-ii-i-smoke
```

An unavailable CUDA driver must be fixed outside this script; it will not
silently train on CPU when `--device cuda:0` is requested.
