# Streaming QRS detection and heart rate

`rtl/qrs_heart_rate.sv` is an initial RTL implementation for streaming
QRS event detection and RR-interval heart-rate estimation. It is a standalone
block on the `QRS_Detection` branch; it is not yet connected to the CNN IP or
the ZedBoard AXI/UART design.

## Interface

| Signal | Direction | Meaning |
| --- | --- | --- |
| `clk`, `rst` | in | Synchronous clock and active-high synchronous reset |
| `sample_valid` | in | One ECG sample is present on this clock |
| `sample_in` | in | Signed two's-complement ECG sample |
| `qrs_valid` | out | One-cycle pulse when a QRS candidate is accepted |
| `qrs_sample_interval` | out | Number of valid samples since the preceding accepted QRS |
| `heart_rate_valid` | out | One-cycle pulse when a new BPM estimate is ready |
| `heart_rate_bpm` | out | Integer beats per minute; holds the latest estimate |

The first accepted QRS has no preceding interval, so it does not produce a
heart-rate estimate. Subsequent plausible intervals produce BPM after a
32-clock restoring division. `SAMPLE_RATE_HZ` determines the conversion and
the integration/refractory/RR windows. For example, instantiate at 360 Hz for
MIT-BIH samples or 500 Hz for PTB-XL samples. The clock itself may be faster;
assert `sample_valid` exactly once per ECG sample.

## Processing

1. Difference each sample from the preceding sample.
2. Square the derivative and maintain a configurable moving integration window
   in a circular buffer.
3. Track excursions of the integrated energy against an adaptive threshold;
   accept a local excursion maximum subject to the refractory interval.
4. Measure RR intervals in input samples and calculate
   `BPM = (60 * SAMPLE_RATE_HZ) / RR_samples` with a sequential divider.
5. Ignore RR intervals outside the configured plausible range. The BPM output
   is clamped to `MIN_BPM..MAX_BPM`.

The module assumes reasonably band-limited ECG input. It does not include a
baseline-wander remover, mains notch, or a full Pan-Tompkins bandpass stage.
Filtering should be performed in the upstream acquisition path or added as a
separately validated stage. Threshold behavior and detection latency depend on
the signal scale and filtering.

## Current status and next work

### Vivado simulation

Run the behavioral regression with Vivado 2026.1:

```sh
vivado -mode batch -source sim/run_vivado.tcl
```

The testbench supplies nine synthetic QRS-like pulses at 100 Hz with a
60-sample beat period (100 BPM). Vivado 2026.1 XSim compiled, elaborated, and
passed the regression: all 9 QRS events were detected, all 8 subsequent
heart-rate updates were produced, and the steady-state interval and BPM were
60 samples and 100 BPM. The first interval was 59 samples / 101 BPM while the
adaptive threshold acquired its signal level; the test allows a one-sample and
two-BPM tolerance. The simulation project and logs are written under
`build/vivado_sim/`.

This synthetic test checks basic RTL timing and arithmetic, not detector
accuracy on real ECG. Before hardware or health-related use, replay annotated
MIT-BIH/PTB-XL signals and report sensitivity, positive predictive value,
false detections per hour, and heart-rate error, then run synthesis/timing/
resource analysis for the target FPGA. It must not be used to make care or
hospital decisions until it has undergone appropriate clinical validation and
regulatory review.

### Integrated Lead II + I bring-up update

The current `rtl-model` design instantiates this detector at 250 Hz and feeds
it the post-FIR, normalized, quantized Lead II stream. Real PTB-XL waveforms
exposed a startup defect in the original zero-valued threshold: nonzero
background energy could hold the detector in a single candidate indefinitely.
The detector now initializes a noise estimate while its integration window
fills, gates candidate detection until that baseline exists, and updates the
noise estimate slowly in both directions. The existing synthetic 100 BPM
test and the integrated CNN regression pass with the change.

Ten curated fold-10 PTB-XL reference inputs are under `final_outputs/` at the
repository root. On the exact preprocessed Lead II input used by the board,
RTL simulation produced valid estimates for all ten; each was within 5 BPM of
WFDB XQRS on the raw Lead II recording. This is a small replay smoke test, not
a sensitivity/PPV assessment, and WFDB XQRS is an algorithmic reference rather
than a beat annotation. The updated ZedBoard image must be rebuilt before
physical replay so the board contains this threshold initialization fix.
