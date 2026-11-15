# Phase 1 ECG classifier: lead-ablation architecture and experimental specification

Historical Phase 1 proposal. The selected II + I model and measured results are
now governed by [the frozen architecture](../ARCHITECTURE.md) and the archived
[`non-quantized-golden/`](../non-quantized-golden/README.md). The integer image
is in [`golden/`](../../golden/README.md). The proposal below is retained as background.

## 1. Objective and scope

Build and compare independently trained, lightweight 1D convolutional neural networks for every standard single lead and a small set of physically useful multi-lead configurations. Each network receives a complete ten-second recording and predicts the recording's PTB-XL statement labels. The objective is to measure the information gained by adding leads under the same training protocol and nearly identical model budget.

The initial use case is an intentional, stationary measurement: the user picks up a device and records an ECG. Assume usable, clean input for this experiment. Do not implement continuous monitoring, a signal-quality network, or a hospital-referral rule in this milestone. Input-integrity checks still apply: a flat, missing, nonfinite, or truncated signal is not a valid clean recording.

Use PTB-XL v1.0.3 exclusively for the first comparison. Other datasets require separate label harmonization and external-validation protocols; do not mix them into this experiment.

This milestone does not assume that the final device will observe only one channel. A single-lead model must never receive another lead, another lead's detected beats, demographic variables, reports, patient identifiers, or diagnosis-derived features. A multi-lead model may receive only the leads named by its experiment configuration. Lead count remains an empirical system decision.

Phase 1 configurations are the twelve individual leads plus `I+II`, `I+V1`, `II+V1`, `I+II+V1`, and a twelve-lead reference. These combinations establish useful performance ceilings and practical comparisons without attempting all 4,095 nonempty lead subsets. The twelve-lead model is a reference ceiling, not a deployment candidate.

The architecture is fixed below. The winning lead, achievable accuracy, usefulness of QRS features, numerical precision, and hardware resource use remain empirical results. Do not describe any candidate as the best before running the comparison.

## 2. Decisions at a glance

| Item | Decision |
|---|---|
| Framework | PyTorch, with dependencies pinned when implementation begins |
| Dataset | PTB-XL v1.0.3 |
| Source waveform | `records500`, physical units converted to mV |
| Model sample rate | 250 Hz, derived through a fixed antialiasing filter |
| Window | Entire ten-second recording: 2,500 samples |
| Input tensor | Float32 `[batch, L, 2500]`, where `L` is configured |
| Task | Multilabel recording classification, independent logits |
| Label vocabulary | All 71 SCP statements from the versioned metadata; verify on load |
| Backbone | Five ordinary Conv1d–BatchNorm1d–ReLU blocks |
| Convolution channels | 1 → 16 → 24 → 32 → 48 → 64 |
| Kernels | 9, 7, 5, 5, 3 |
| Strides | 2 in every block |
| Pooling | Global temporal average after the final block |
| Optional auxiliary input | Eight deterministic QRS/RR summary features from the same lead |
| Classifier | Concatenate → Linear(72,32) → ReLU → Dropout(0.1) → Linear(32,K) |
| Loss | Class-weighted binary cross entropy with logits |
| Training | AdamW, maximum 100 epochs, identical schedule for all leads |
| Primary comparison | Waveform-only models for every lead |
| Auxiliary comparison | Waveform + QRS models for every lead |
| Lead configurations | 12 singles + 4 practical combinations + 12-lead reference |
| Repetitions | Three seeds per configuration: 102 full training runs total |
| Primary selection metric | Validation macro average precision over a fixed supported-label set |
| Initial precision | FP32; optional AMP is an execution setting recorded consistently |
| Hardware direction | Folded batch normalization, INT8 weights/activations, INT32 accumulation |

250 Hz is a design compromise between temporal detail and compute. It is not a claim that this rate preserves every clinically useful feature. The 500 Hz source is retained for provenance and later rate ablations. Do not upsample `records100` and call it equivalent to a 250 Hz recording.

## 3. Dataset and immutable manifests

### 3.1 Inputs

Require `ptbxl_database.csv`, `scp_statements.csv`, the waveform/header pairs referenced by `filename_hr`, and the release's checksum manifest when available. Use a configurable dataset root; never hard-code a developer's home directory.

PTB-XL contains short recordings with diagnostic, form, and rhythm annotations. Its recommended split field is `strat_fold`. Follow the release's patient-separated splits rather than splitting beats or windows randomly. See [the dataset documentation](https://physionet.org/content/ptb-xl/1.0.3/) and [the supplied loading example](https://physionet.org/files/ptb-xl/1.0.3/example_physionet.py).

Create one immutable record manifest before any model is trained. Include:

- ECG ID and patient ID, used only for provenance and splitting.
- Release version, source record path, checksum, source sample rate, units, and channel names.
- Original `strat_fold`, assigned experiment partition, and exclusion reason if any.
- Ordered label vector and original SCP annotation values.
- Preprocessing version and cache key.

Read channel names from WFDB headers. Canonical order is `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`; normalize case through an explicit mapping. Never assume that an arbitrary array column has a particular lead name.

Verify the expected release metadata count (21,799 rows in the checksummed local v1.0.3 artifact) and 71-label vocabulary. The largest ECG identifier is 21,837 because identifiers are not contiguous; do not mistake it for the row count. Halt on unexpected version, checksum, count, or vocabulary changes. Inspect exclusions before training rather than modifying eligibility after seeing scores.

### 3.2 Common cohort

All lead configurations use the same eligible records and partitions. If a required channel is missing, the record cannot participate in the paired comparison. Record exclusions globally and report their number.

For this milestone, require ten seconds, the expected sample count, all finite values, and nonzero signal variation. Flag extreme amplitudes and clipping for the preparation report, but do not invent diagnosis-dependent exclusions. A QRS detector failure alone does not exclude a recording.

Do not discard difficult diagnostic classes or records merely because the selected lead does not visibly exhibit the full-record diagnosis. That limitation is part of what the experiment measures.

### 3.3 Partition contract

| Original folds | Purpose | Permitted uses |
|---|---|---|
| 1–8 | Training | Gradient updates, normalization, class weights, INT8 range calibration |
| 9, selection subset | Model selection | Early stopping, lead ranking, QRS-variant selection |
| 9, calibration subset | Probability/threshold calibration | Fit post-training calibrator and operating thresholds |
| 10 | Final test | Final frozen evaluation only |

Split fold 9 approximately 50/50 by patient using a stable SHA-256 assignment salted with 2026. Persist the patient assignment once and share it across every run. This deterministic split does not optimize label balance; rare-label coverage must be reported rather than repaired by retrying seeds. This subdivision differs from the usual whole-fold-9 validation protocol and must be disclosed when comparing published scores.

If rare-label coverage is imperfect, report it and apply the eligibility rules below. Do not repeatedly regenerate the split to improve a model's result. Assert pairwise patient disjointness across all four partitions. Do not use fold 10 even to select labels, preprocessing, sample rate, thresholds, QRS parameters, or quantization settings.

### 3.4 Why this split is stricter than many included papers

Several papers in `docs/` report random sample-level partitions rather than demonstrably patient-independent evaluation. The duplicated 2022 CNN paper (`2022_CNN_ECG_Detection_FPGA.pdf` and `ts_41.01_14.pdf`) uses 70/20/10 sample counts and reports roughly 99% accuracy. The 2024 cardiologist-level paper describes an 80/20 division of MIT-BIH beats. The 2025 low-cost CNN paper uses 87,554 training beats and 21,892 test beats, matching a commonly redistributed pre-segmented heartbeat dataset. The 2025 HLS paper explicitly discusses randomly selected intra-patient samples. These protocols answer whether a model recognizes held-out samples from a familiar patient distribution; unless grouping is explicitly enforced, they do not establish performance on unseen people.

ECG morphology is strongly patient-specific. Randomly splitting beats or multiple recordings permits a person's characteristic waveform to occur on both sides of the split and can inflate headline accuracy. Class balancing and pre-centered beat datasets also make those results incomparable with an end-to-end, naturally imbalanced ten-second classifier. Results from this project must therefore not be compared using accuracy alone.

PTB-XL provides `strat_fold` for patient-respecting comparisons. This project treats the patient, not the recording or beat, as the indivisible split unit:

- Folds 1–8 contain all gradient fitting, normalization, class-weight and quantizer-range calculations.
- Fold 9 is divided once by patient into selection and calibration subsets. Repeated ECGs from one patient remain together. The persisted assignment is authoritative for every lead and seed.
- Selection chooses epochs, lead configuration, QRS use, supported-label ranking and later architecture decisions.
- Calibration fits score calibration and thresholds only after a checkpoint is selected.
- Fold 10 is opened only after experiment and preprocessing decisions are frozen.

The manifest builder must fail if any patient occurs in more than one partition and must report record, patient and per-label support counts. All 102 runs consume the same persisted manifest, making the lead comparisons paired. When comparing with an included FPGA paper, report its stated split unit and class distribution alongside its metric.

## 4. Labels and interpretation

### 4.1 Full statement task

Construct the ordered vocabulary by sorting the SCP statement identifiers in the versioned `scp_statements.csv`. Save the exact list and its hash. Assert `K == 71` for this experiment, with a descriptive error if the source differs. Definitions and category flags come from [the official statement table](https://physionet.org/files/ptb-xl/1.0.3/scp_statements.csv).

Safely parse the `scp_codes` dictionary; do not use Python `eval`. The initial target policy is statement presence:

```python
y[k] = float(code_k in scp_codes)
```

Do not use `scp_codes[code] > 0` as a universal presence test: annotation values have statement-dependent meaning, and present statements may carry zero values. Keep the original values for audit. They are not automatically valid probability targets. This explicit presence policy includes uncertain annotations and must be documented in the training report.

An absent statement is a benchmark negative, not proof of clinical absence. Normal-related labels, rhythm statements, morphological findings, and disease statements are all retained, but are not interpreted as interchangeable diseases.

Each output has its own sigmoid; outputs need not sum to one. Softmax and single-label cross entropy are inappropriate because findings can coexist. Do not force a normal label to be the complement of every other output.

### 4.2 Label support and masks

Compute training positive and negative counts before training. Labels with no training positives or no training negatives retain their output slot but are masked out of the loss and marked unsupported in reports and inference metadata.

Define the primary ranking label set once: at least 50 training positives and 20 positive and 20 negative examples in the selection subset. These counts are experiment defaults, not medical adequacy criteria. Freeze the set across every lead and seed.

Train all other labels with both positive and negative training examples. Report their results separately as limited-support labels. Never remove a label separately for one lead because its score is poor.

Report diagnostic, form, and rhythm subsets using source category flags, noting that categories can overlap. Also report every individual label with support. Do not hide poor rhythm detection behind good performance on common morphological labels.

### 4.3 No synthetic hospital target

There is no ground-truth hospital-referral label in this experiment. Do not create one by taking `1 - P(NORM)`, the maximum class probability, or the sum of disease probabilities. Such quantities are not validated estimates of urgency or of any heart problem.

Outputs are candidate ECG-statement scores. Probability calibration describes agreement with dataset labels under the evaluation distribution; it does not turn a single-lead model into a general cardiac rule-out test.

## 5. Waveform preprocessing

Use the same deterministic pipeline for every partition. Learn only the explicitly stated normalization constants on training records.

1. Read only the configured leads using WFDB physical values and the header's calibration. Convert units to mV explicitly.
2. Verify a 500 Hz, ten-second source waveform with 5,000 samples.
3. Apply a 127-tap symmetric low-pass FIR designed with `firwin(127, 112.5, fs=500, window=('kaiser', 8.6))`, then decimate by two. This is a proposed reproducible filter, not a measured analog front-end specification.
4. Reference offline implementation: `resample_poly(x, up=1, down=2, window=taps, padtype='constant')`. Assert exactly 2,500 output samples. Freeze coefficients and endpoint conventions in the export bundle.
5. Subtract the mean of the complete 2,500-sample window.
6. Divide every channel by its own fixed scale: the standard deviation across all centered training samples for that named lead, accumulated in float64. Require a finite, strictly positive scale. The same per-lead scale is used wherever that lead occurs.
7. Clip the normalized waveform to `[-8, 8]`. Report the clipped-sample fraction by partition and lead.
8. Convert to contiguous float32 `[1,2500]`.

Per-window mean subtraction removes an arbitrary DC offset. A fixed training-derived scale preserves relative amplitude between recordings; per-record standard-deviation normalization is intentionally not used. Do not fit statistics on the complete dataset.

Do not add a strong high-pass filter, notch filter, beat cropping, or baseline-removal algorithm in the initial clean-signal experiment. Those changes can alter morphology and should be separate, documented ablations.

The model is a buffered window classifier, not a causal sample-by-sample alarm. The FPGA must reproduce offline FIR alignment and boundary padding for the captured window. A physical 500 Hz acquisition implementation has additional FIR and buffering costs; a native 250 Hz front end needs an equivalent antialiasing specification and later validation.

## 6. CNN architecture

### 6.1 Backbone

All convolutions use dilation 1, groups 1, symmetric zero padding `(kernel_size-1)//2`, and no convolution bias during training. Each convolution is followed by BatchNorm1d and ReLU. No residual paths, attention, recurrent units, depthwise groups, or adaptive input sizes are required.

Ordinary convolutions keep the operator set simple. Depthwise separable convolutions could reduce arithmetic, but whether they improve the target FPGA depends on the implementation. They are not assumed to be faster without synthesis evidence.

The table below describes a single-lead model. For `L` input leads, only stage 1 changes from `1→16` to `L→16`; its weights and MACs are multiplied by `L`. All later shapes and the classifier remain fixed. This early-fusion design makes the comparison simple and keeps model growth small. Every configuration is retrained from scratch.

| Stage | Operation | Output excluding batch | Conv weights | MACs/window |
|---|---|---:|---:|---:|
| Input | Normalized ECG | 1 × 2500 | 0 | 0 |
| 1 | Conv 1→16, k9, s2, p4; BN; ReLU | 16 × 1250 | 144 | 180,000 |
| 2 | Conv 16→24, k7, s2, p3; BN; ReLU | 24 × 625 | 2,688 | 1,680,000 |
| 3 | Conv 24→32, k5, s2, p2; BN; ReLU | 32 × 313 | 3,840 | 1,201,920 |
| 4 | Conv 32→48, k5, s2, p2; BN; ReLU | 48 × 157 | 7,680 | 1,205,760 |
| 5 | Conv 48→64, k3, s2, p1; BN; ReLU | 64 × 79 | 9,216 | 728,064 |
| Pool | Mean over 79 time positions | 64 | 0 | See accounting below |
| Fusion | Concatenate eight QRS values | 72 | 0 | 0 |
| Hidden | Linear 72→32; ReLU; Dropout 0.1 | 32 | 2,304 + 32 bias | 2,304 |
| Output | Linear 32→K | K | 32K + K bias | 32K |

At K=71 the single-lead network has **28,615 trainable parameters**, including BN affine parameters and dense biases. Convolution/dense arithmetic is **5,000,320 MACs per window**. Each additional lead adds 144 parameters and 180,000 MACs, so the twelve-lead reference has 30,199 parameters and 6,980,320 MACs. A MAC means one multiplication plus its accumulation, not two separately counted FLOPs.

These counts exclude preprocessing, QRS detection, pooling additions/division, activation operations, BN operations before folding, calibration, and memory movement. Pooling sums 79 values per channel. Parameter counts exclude BN running statistics, which are buffers.

The temporal receptive field of the final convolution is 101 input samples, approximately 404 ms at 250 Hz, and its output spacing is 32 samples. Global pooling aggregates morphology across the entire recording but does not explicitly model arbitrary long beat sequences. The QRS branch supplies coarse longer-duration timing information. If detailed rhythm sequence modeling proves necessary, that is a subsequent architecture revision rather than an unreported change to this comparison.

### 6.2 Waveform-only and QRS variants

Both variants use this exact module and parameter allocation:

- `waveform_only`: the eight auxiliary values are always zero.
- `waveform_qrs`: supply the eight features defined below.

Normalize auxiliary features outside the module. An all-zero auxiliary vector means unavailable/masked QRS features. First run waveform-only models to establish the lead comparison independently of detector behavior. Then train waveform-QRS models from scratch for all twelve leads. Do not fine-tune only favored leads and compare them with baseline runs.

### 6.3 Reference Python module

This is the intended model implementation, not a completed training pipeline. The preparation and training code must enforce the contracts elsewhere in this document.

```python
import torch
from torch import nn


class ECGLeadCNN(nn.Module):
    def __init__(self, num_leads: int = 1, num_labels: int = 71):
        super().__init__()
        channels = (num_leads, 16, 24, 32, 48, 64)
        kernels = (9, 7, 5, 5, 3)
        layers = []
        for cin, cout, kernel in zip(channels[:-1], channels[1:], kernels):
            layers.extend([
                nn.Conv1d(cin, cout, kernel_size=kernel, stride=2,
                          padding=kernel // 2, bias=False),
                nn.BatchNorm1d(cout),
                nn.ReLU(),
            ])
        self.backbone = nn.Sequential(*layers)
        self.hidden = nn.Linear(72, 32)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(32, num_labels)

    def forward(self, waveform, qrs_features):
        # waveform: [B, L, 2500]; qrs_features: [B, 8]
        embedding = self.backbone(waveform).mean(dim=-1)
        fused = torch.cat((embedding, qrs_features), dim=1)
        hidden = self.dropout(self.activation(self.hidden(fused)))
        return self.classifier(hidden)  # logits; no sigmoid in training


# Expected at K=71:
# sum(p.numel() for p in model.parameters()) == 28615
# model(torch.zeros(2, 1, 2500), torch.zeros(2, 8)).shape == (2, 71)
```

## 7. QRS auxiliary features

### 7.1 Detector boundary

Run a frozen detector on the configuration's declared primary QRS lead, using its centered, decimated signal in mV before normalization/clipping. Single-lead configurations use that lead. The primary leads for combinations are II for `I+II`, I for `I+V1`, II for `II+V1` and `I+II+V1`, and II for the twelve-lead reference. It returns sorted unique R-peak sample indices using the same 250 Hz time base as the CNN. The initial eight-feature contract does not perform cross-lead QRS consensus; that is a later ablation.

For the software reference, use WFDB's XQRS detector with its package version and configuration recorded. Do not label XQRS as FPGA-ready. The eventual hardware detector is an interchangeable producer of the same feature contract, but its errors must be tested before deployment. Cache detector outputs by waveform checksum, lead, preprocessing version, and detector version.

QRS detection failure is possible even on a clean ECG. A detector failure or fewer than two detected peaks produces eight zeros and a logged status. Two or more peaks do not prove the detector is correct. Manually inspect a fixed sample of detection plots from training/selection data across leads before freezing the experiment.

### 7.2 Feature definitions

Let `RR = diff(r_peaks) / 250`, in seconds. Mark intervals in `[0.25, 2.5]` seconds as retained for summary computation. This is an engineering guard against extreme detector outputs, not a declaration that intervals outside this range are impossible; it can suppress genuine extreme rhythms. Log the retained fraction and keep the full waveform available to the CNN.

Successive-interval statistics use only pairs that were adjacent in the original RR sequence and for which both intervals were retained. Do not join intervals across a rejected interval.

| Index | Feature | Definition before scaling |
|---|---|---|
| 0 | Mean RR | Mean of retained intervals, seconds |
| 1 | RR standard deviation | Population standard deviation of retained intervals, seconds |
| 2 | RMSSD | Root mean square of eligible successive RR differences, seconds |
| 3 | pNN50 | Fraction of eligible differences with absolute value >0.05 seconds |
| 4 | Peak count | Number of detected peaks divided by 50 |
| 5 | Retained RR fraction | Retained interval count divided by total interval count |
| 6 | RR summary available | 1 when at least one interval is retained, else 0 |
| 7 | Successive summary available | 1 when at least one eligible interval pair exists, else 0 |

Scale features 0–2 by fixed divisors of 2.5, 1.0, and 1.0 respectively; clip them to `[0,1]`. Clip feature 4 to `[0,1]`; features 3 and 5–7 already lie there. Undefined summary values are zero, with availability bits distinguishing missingness. A single retained interval has standard deviation zero and no successive summary unless an eligible pair exists.

If the detector returns at least two peaks but no retained intervals, preserve peak count and retained fraction, set summary values and availability bits to zero. Full detector failure uses all zeros. Record this distinction outside the model as well.

These are ten-second RR summaries, not a validated long-term HRV assessment. R peaks alone do not supply QRS onset, offset, QRS duration, P-wave timing, or QT interval; do not invent those features from R-peak locations.

For the QRS training variant, independently replace the entire feature vector with zeros with probability 0.1 per record. This encourages waveform fallback. Do not apply this dropout during evaluation. Evaluate both normal auxiliary input and forced all-zero auxiliary input for every trained QRS model.

## 8. Training protocol

### 8.1 Loss

For each supported training label, calculate `pos_weight = clip(n_negative / n_positive, 1, 20)` from training records only. Use unreduced binary cross entropy with logits, mask unsupported labels, then average over supported labels and examples. Freeze these weights across every lead and seed. The numerical form is described in [PyTorch's BCEWithLogitsLoss reference](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).

Do not add weighted sampling or focal loss in the baseline; those would change the imbalance strategy. Weighted BCE scores are not assumed to be calibrated probabilities, making the separate calibration stage necessary.

### 8.2 Optimization settings

| Setting | Fixed initial value |
|---|---|
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 on conv/dense weights; zero on biases and BN affine parameters |
| Batch size | 128 |
| Epoch limit | 100 |
| Warmup | Linear from 0.0001 to 0.001 over first five epochs |
| Subsequent schedule | Cosine decay to 0.00001 by epoch 100 |
| Gradient clipping | Global L2 norm at 1.0 |
| Early stopping | Patience 15 epochs after warmup, minimum metric improvement 0.0001 |
| Best checkpoint | Highest selection-set macro AP; tie resolved by earlier epoch |
| Seeds | 17, 29, 43 |
| Batch order | Shuffle training only; deterministic record order in evaluation |

The reference scheduler uses `num_workers=0` for the PyTorch data loader. In this Python 3.14 environment, long-lived fork-server workers exhibited an intermittent deadlock after many epochs. Synchronous loading is slightly less parallel but avoids losing multi-hour runs; waveform preprocessing remains fast enough to keep the small CNN useful on the GPU. Re-enabling workers requires a full-run stability test, not only a short smoke test.

If hardware requires a smaller batch, choose one common batch size before the sweep and log the deviation. Do not let each lead use a different optimization regime.

Use no waveform augmentation in the initial clean-signal comparison. In particular, random polarity inversion can change lead semantics, and arbitrary cropping can remove the event responsible for a recording label. Later gain/noise/shift experiments must be separately named.

Save the best checkpoint and the resumable last checkpoint with optimizer, scheduler, epoch, RNG state, manifest hash, and configuration. Use validation inference with `model.eval()` and disabled gradients. Test data must never update BN running statistics.

At each epoch, log training loss, training label-wise binary accuracy, training exact-match accuracy, selection label-wise binary accuracy, selection exact-match accuracy, and selection macro AP. The training accuracies are accumulated from the batches as they are optimized; selection metrics use `model.eval()`. A score threshold of 0.5 is used only for these progress accuracies. Because negative labels dominate multilabel data, label-wise accuracy can look high for an unhelpful model; macro AP remains the checkpoint-selection metric. Fold 10 is not evaluated per epoch and the word `test` is reserved for the final frozen evaluation.

### 8.3 Run matrix

Run `17 lead configurations × 2 input variants × 3 seeds = 102` configurations with identical partitions and stopping rules. The first completed stage is the 51 waveform-only runs. A one-lead smoke run may precede them, but its test predictions must not be used for tuning.

The checked-in scheduler expands this matrix, executes one sequential queue per worker/GPU, and resumes by skipping run directories with a `COMPLETE` marker. Every run saves `best.pt`, `last.pt`, and an inference-only `weights.pt`, along with its configuration, label vocabulary, preprocessing metadata, history, and validation metrics. `last.pt` contains optimizer, scheduler, epoch, and random-number-generator state and is the resume source. `weights.pt` contains the selected best model state and deployment metadata without optimizer state.

The same seed should produce the same initial model weights and shuffled record ordering for corresponding lead runs where feasible. Record Python, NumPy, and PyTorch seeds, device, precision settings, deterministic-algorithm settings, library versions, and actual wall time. Do not promise bit-identical results across different GPU/software stacks.

## 9. Evaluation and choosing the winner

### 9.1 Metrics

Primary metric is macro average precision (AP) over the fixed label set from section 4. AP refers to the precision-recall step-function metric, not trapezoidal integration with an ambiguous name.

Report additionally:

- Per-label AP and AUROC, with positive/negative support.
- Micro AP and macro AUROC.
- Diagnostic, form, and rhythm subgroup metrics with explicit label membership.
- Per-label sensitivity, specificity, precision, and F1 at frozen thresholds.
- Calibration results: per-label Brier score and reliability summaries where supported.
- Parameter count, MACs, model bytes, measured batch-one latency, and QRS/preprocessing time separately.
- QRS availability and fallback performance by lead.

AUROC is undefined for a partition without both classes. AP is not a useful discrimination summary without positives; mark such cases unavailable rather than replacing them with zero or one. Record denominators for every macro metric.

Use patient-cluster bootstrap resampling, 1,000 replicates, for confidence intervals and paired lead differences. Keep all records from each sampled patient together. Report seed variability separately from patient-bootstrap uncertainty. Drop undefined class contributions per replicate explicitly and disclose unstable rare-label intervals.

### 9.2 Selection sequence

1. Rank waveform-only lead configurations by mean selection macro AP across the three seeds. Report the single-lead ranking separately from multi-lead comparisons.
2. Rank QRS models using the same rule and report each lead's paired improvement versus waveform-only.
3. Select the lead/variant with the highest mean selection macro AP. Differences within 0.005 AP are treated as practical ties for this project: prefer waveform-only, then lower seed variability, then canonical lead order for a deterministic remaining tie. Report this tolerance as a design choice.
4. Select the deployed checkpoint as the seed whose selection score is closest to that configuration's three-seed mean, with the smaller seed as tie-breaker. Do not deploy an ensemble by default.
5. Freeze the selected lead, variant, checkpoint, label metadata, and preprocessing before fitting calibration or inspecting test results.
6. Evaluate all frozen candidates on fold 10 for the research comparison, clearly identifying the preselected winner. Do not switch winners based on this table; further changes require a new external holdout.

The global winner may not win for every condition. Publish the per-label table alongside the overall ranking. The result answers standard single-lead predictive performance on this dataset, not optimal arbitrary two-contact placement.

## 10. Confidence scores and operating thresholds

Fit post-training calibration using only the calibration subset of fold 9. Keep the training and selection subsets out of calibrator fitting for the official comparison.

For each supported label with at least 30 positives and 30 negatives in the calibration subset, fit a regularized affine sigmoid:

```text
p_k = sigmoid(a_k * logit_k + b_k), with a_k > 0
```

Use `a_k = softplus(raw_a_k)` to preserve score ordering. Initialize a=1 and b=0, and minimize unweighted binary cross entropy plus `0.001*((a-1)^2 + b^2)` with a deterministic optimizer. Save convergence status. If fitting fails or support is insufficient, keep identity calibration and mark the output as uncalibrated rather than claiming validated confidence.

Choose per-label research thresholds by maximizing F1 on the calibration subset for labels meeting the same support requirement. If tied, choose the higher threshold. Unsupported thresholds remain null: report scores without an automatic positive/negative decision. No threshold here is a hospital-referral threshold.

Calibration and threshold selection use the same reserved subset; therefore do not report their in-sample performance as validation evidence. Evaluate both on the untouched test set. Calibration does not solve out-of-distribution input or electrode-placement changes.

An inference result should carry the lead, model/configuration hashes, label IDs, raw logits, calibrated scores, calibration support/status, thresholds where available, and QRS status. Do not normalize multilabel scores to sum to 100%, call the maximum score the probability of any heart problem, or suppress all coexisting labels except the largest.

## 11. FPGA deployment design

### 11.1 Scope and budgets

Design targets for the CNN at K=71 are below 50,000 trainable parameters and below 10 million conv/dense MACs per ten-second window. The specified architecture satisfies these analytical targets. They do not establish DSP, BRAM, LUT, power, throughput, or timing closure on an unspecified FPGA.

Deploy only the selected model, not all twelve. Target batch size one and fixed shapes. The current graph needs convolution, addition, multiplication, ReLU, temporal reduction, concatenation, and dense layers. Dropout disappears in evaluation.

Fold BN into convolution before export:

```text
scale[o] = gamma[o] / sqrt(running_var[o] + epsilon)
W_fold[o] = scale[o] * W[o]
b_fold[o] = beta[o] - scale[o] * running_mean[o]
```

Convolutions originally have no bias. Folding creates 184 convolution biases and removes 368 BN affine parameters from the deployed representation.

The CNN has 28,152 weight coefficients after folding and 287 biases. At INT8 weights and INT32 biases, raw coefficient storage is 29,300 bytes (about 28.6 KiB), excluding scales, calibration parameters, alignment, preprocessing constants, and runtime buffers. This is not a bitstream-size estimate.

The largest activation tensor is 16×1250 = 20,000 values, approximately 19.5 KiB at INT8. Two largest adjacent feature maps require 35,000 INT8 values if fully buffered; a streaming implementation can use a different schedule. Add input buffers, line buffers, accumulators, and DMA/alignment overhead separately. The ten-second source buffer alone is 10,000 bytes at 500 Hz and INT16; it is not included in CNN activation figures.

### 11.2 Numeric plan

Start with signed INT8 weights using per-output-channel scales, per-tensor activation scales, and INT32 accumulators/biases. Specify rounding, saturation, zero points, and requantization multipliers explicitly in export metadata. For the initial signed symmetric reference, use zero point zero and the representable range `[-127,127]`; later unsigned ReLU storage is a separate optimization.

Use training-only representative records to estimate activation ranges. Never tune quantizer ranges against test data. Compare FP32 and post-training-quantized models on the selection subset. If macro AP drops by more than 0.01 absolute, run quantization-aware fine-tuning on training data for up to 10 epochs at learning rate 0.00001, selecting by the same selection metric. This tolerance is an engineering target, not a clinical guarantee.

Recalibrate the final quantized model on the reserved calibration subset because logit distributions may change. Evaluate only the frozen quantized artifact on test. Include per-label degradation; an acceptable mean must not conceal a severe drop on a target label.

Check accumulator bounds with actual fan-in, operand ranges, and quantized biases. Folded weights can alter range significantly. Global average pooling over 79 positions requires a defined reciprocal multiply/rounding implementation, not an unspecified floating divide. Verify it against the integer reference.

The ECG embedding and QRS feature vector may have different scales. Requantize them to a common concatenation scale or implement separate input scaling in the dense operation; do not concatenate incompatible integer codes as if their units matched.

Affine calibration can be folded into the final dense weights/biases before final quantization, provided the resulting artifact is revalidated. Sigmoid may run on a host CPU or use a lookup table. Threshold decisions may compare transformed logits against logit thresholds without computing sigmoid; user-visible probabilities still need a defined conversion.

### 11.3 QRS hardware boundary

XQRS is a software reference and its compute is outside the five-million-MAC CNN count. QRS extraction needs its own hardware design if selected: filtering, peak detection, refractory handling, RR summaries, and divisions/square roots all have implementation costs.

Before replacing XQRS, compare peak positions, missed/extra beats, feature differences, and classification deltas using the proposed hardware detector. If detector behavior changes materially, retrain the QRS variant with the deployment detector. A model trained with one detector must not silently receive features from another.

The waveform-only model is a complete deployable candidate if QRS features do not justify their system cost. QRS-only classification may be an optional diagnostic ablation, but is not one of the 72 core runs.

### 11.4 Export and parity

Export a fixed-shape batch-one graph with inputs `[1,L,2500]` and `[1,8]`, output `[1,K]`. If the chosen synthesis tool requires Conv2d, represent time as a single spatial axis and use height-one kernels; verify equivalent padding and strides. Do not assume a particular ONNX or HLS tool accepts every exported operator.

Provide FP32 PyTorch, folded FP32, integer software reference, and hardware outputs for identical golden vectors. Include ordinary, low/high-amplitude, zero-QRS, detector-failure, and padding-boundary cases. Golden vectors should come from training/selection data and synthetic integrity cases, not a tuned test subset.

Require near-equality of folded FP32 logits (initial tolerance `atol=1e-4, rtol=1e-4`, investigating failures), and bit-exact agreement between the defined integer reference and hardware. Classification agreement alone is insufficient to validate the datapath.

## 12. Planned Python project layout

These are implementation targets; this document does not imply they already exist.

```text
python-training/
  ARCHITECTURE.md
  pyproject.toml
  configs/
    single_lead.yaml
  src/ecg_training/
    prepare.py          # release checks, manifests, splits, caches
    dataset.py          # WFDB loading and label tensor construction
    preprocessing.py    # fixed FIR, units, centering, saved scale
    qrs.py              # detector adapter and eight-feature contract
    model.py            # configurable ECGLeadCNN
    losses.py           # class weighting and unsupported-label mask
    train.py            # one configuration; checkpoints and resumption
    sweep.py            # twelve leads, two variants, three seeds
    metrics.py          # metrics and patient-cluster bootstrap
    calibrate.py        # affine calibrators and research thresholds
    evaluate.py         # frozen selection/test reports
    quantize.py         # folding, integer reference, optional QAT
    export.py           # graph, coefficients, golden vectors
  tests/
    test_data_contract.py
    test_preprocessing.py
    test_qrs_features.py
    test_model_contract.py
    test_split_integrity.py
    test_export_parity.py
  artifacts/            # ignored; per-run outputs and export bundles
```

Track source, configuration, small metadata manifests, and dependency locks in Git. Keep downloaded waveforms, preprocessing caches, checkpoints, and large prediction arrays outside Git. Model architecture work does not require recommitting the dataset.

Each run directory should contain resolved configuration, manifest/vocabulary hashes, environment versions, train/selection logs, best/last checkpoints, prediction arrays keyed by ECG ID, per-label metrics, and timing/resource measurements. Checkpoints and prediction caches must include lead and variant identifiers to prevent accidental cross-lead reuse.

## 13. Verification requirements

Before the expensive sweep:

1. Assert channel mapping, units, release version, label ordering, and exact patient separation.
2. Test that a present zero-valued SCP annotation becomes positive under the declared label policy.
3. Verify no calibration/test samples enter training normalization, class weights, or quantization range fitting.
4. Validate all feature shapes and the 28,615 parameter / 5,000,320 MAC calculations independently of the printed model summary.
5. Exercise QRS features with no peaks, one peak, two peaks, constant intervals, irregular intervals, rejected intervals, and missed adjacency.
6. Verify resampling output length, time alignment with an impulse, and sufficient antialias attenuation through a frequency-response check. Freeze tolerances and coefficients before training.
7. Overfit a small training-only batch as a pipeline diagnostic; it is not a reported generalization result.
8. Confirm deterministic checkpoint resumption within the chosen runtime and that evaluation does not update weights or BN state.
9. Verify metric handling for unsupported labels and partition support mismatches.

After training, require the complete paired leaderboard, per-label supports, calibration report, split hashes, and clearly marked preselected winner. Hardware readiness additionally requires numerical parity and synthesis measurements on a named target.

## 14. Expected deliverables and unresolved evidence

The first milestone delivers a reproducible twelve-lead waveform-only leaderboard. The second adds the QRS comparison and a selected single model. The third produces calibrated scores and a quantization/export candidate.

This design makes no accuracy prediction. In particular, short single-lead recordings may predict some full-record labels through correlations without directly showing their defining morphology. Test performance within PTB-XL does not establish performance for arbitrary electrode positions or a new device.

Standard precordial and augmented leads are not all directly realizable with only two conveniently placed contacts. The twelve-way comparison is an information study; final hardware placement requires matching acquisition geometry and device data. Preserve that distinction when interpreting the winner, without delaying the present model experiment.

Remaining empirical questions are: which lead wins, which classes remain useful, whether QRS features help, whether rare-label scores are stable, how much INT8 changes results, and what the selected FPGA can implement. Resolve them through the prescribed experiments rather than changing the architecture independently for each lead.
