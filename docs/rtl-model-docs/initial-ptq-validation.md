# Initial PTQ bring-up validation

Measured on all 2,183 PTB-XL fold-9 validation records. Calibration used 1,024
folds-1–8 training records only. Fold 10 was not evaluated. This is validation,
not a new final-test result and not QAT qualification.

| Metric | FP32, re-evaluated on CPU | Provisional integer W8A16 |
|---|---:|---:|
| Binary accuracy | 82.9592% | 82.5011% |
| TPR | 79.8817% | 79.8817% |
| FPR | 16.1098% | 16.7064% |
| TP / FN | 405 / 102 | 405 / 102 |
| FP / TN | 270 / 1406 | 280 / 1396 |
| Binary AUROC | 0.893790 | 0.893492 |
| Condition macro AP | 0.232360 | 0.233907 |

Thresholds were not tuned: FP32 uses float32 sigmoid >= the frozen
0.3040909171104431; integer inference uses Q16.16 logit >= -54256. Integer
output is evaluated by the bit-accurate Python oracle. Separate RTL regression
proves exact tensor/logit parity for five representative windows, not all
2,183 validation records. Maximum absolute logit deviation across this
validation pass was 0.860272; small aggregate metric loss does not mean zero
quantization error.

The immutable golden manifest records 406 TP / 101 FN (80.0789% TPR). This
single-window CPU re-evaluation records 405 TP / 102 FN. Record 612's FP32
sigmoid score is 0.30409082770347595, only 8.94e-8 below the stored threshold.
This exposes a floating-point decision-boundary sensitivity; the stored
manifest is not rewritten and no threshold is adjusted to hide the difference.

PTQ adds ten false positives in this comparison, a 0.5967 percentage-point FPR
increase. The original <5% FPR objective is not satisfied by either model at
this operating point. These are trained rhythm-label detection results, not
general disease detection or hospital-triage validation.

Reproduce from `rtl-implementation/cnn-inference/`:

```sh
make export evaluate
```

Detailed ignored outputs: `build/ptq_validation.json` and
`build/ptq_validation.npz` (record IDs, FP32/integer logits and targets).
Image ID `0x54327861`, image CRC32 `0x9d9a03fd`, 49,152 bytes.
The image and calibration manifest are under `model/ptq_bringup/`.

QAT is now set up in `training/lead-ii-i-training/qat/`. Its selected full-data
checkpoint must be exported and qualified on integer behavior before replacing
the provisional PTQ image in root `golden/`.
