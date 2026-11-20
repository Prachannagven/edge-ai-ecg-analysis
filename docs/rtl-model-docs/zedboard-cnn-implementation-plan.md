# Lead II + I CNN: ZedBoard implementation plan

## Decisions and release lifecycle

Implementation lives in `rtl-implementation/cnn-inference/`. Target
`xc7z020clg484-1`, Vivado/Vitis 2026.1, a 50 MHz PL clock, hand-written
SystemVerilog, standalone ARM firmware and USB-UART recorded-ECG replay.
ARM preprocessing comes first; acquisition/AFE hardware is outside this version.

The immutable epoch-11 FP32 reference is in `training/non-quantized-golden/`.
`golden/` now holds the selected full-data QAT integer image. The QAT path is
`training/lead-ii-i-training/qat/`. Do not call the PTQ image a QAT-trained or
clinical release. QAT uses exact integer forward arithmetic and a
straight-through backward approximation; export still encodes integers. It
can compensate for, but does not eliminate, quantization error.

QAT must retain the same topology, memory bounds, INT8 weights, INT16
activations, symmetric zero points, per-output-channel weight scales,
per-tensor activation scales, signed 48-bit accumulators and Q16.16 logits.
Weights, biases, multipliers, shifts, threshold and model ID are reloadable
data. A compatible QAT release changes that data, not the RTL or bitstream.
Bit widths or operators cannot silently change under this compatibility claim.

## Architecture

```mermaid
flowchart LR
    PC[PC replay and display] <-->|USB-UART| PS[ARM control and preprocessing]
    PS <--> DDR[PS DDR sample ring and DMA buffers]
    PS -->|AXI4-Lite loading and control| CNN[Portable CNN IP]
    DDR <--> DMA[AXI DMA through HP0]
    DMA <-->|AXI4-Stream| CNN
    CNN <--> RAM[PL weights and activation BRAM]
```

The PL executes all CNN layers; the ARM receives samples, maintains history,
filters/resamples, normalizes, quantizes and manages DMA. ARM also computes
sigmoid scores from returned logits. Conditions remain uncalibrated scores.

| Stage | Shape: channels × time | Kernel | MACs |
|---|---|---|---:|
| Input | 2 × 2500 | — | — |
| Conv 1 + ReLU | 16 × 1250 | 9 | 360000 |
| Conv 2 + ReLU | 24 × 625 | 7 | 1680000 |
| Conv 3 + ReLU | 32 × 313 | 5 | 1201920 |
| Conv 4 + ReLU | 48 × 157 | 5 | 1205760 |
| Conv 5 + ReLU | 64 × 79 | 3 | 728064 |
| Mean/max concatenate | 128 | — | — |
| Hidden + ReLU | 32 | — | 4096 |
| Condition / binary heads | 12 / 1 | — | 384 / 32 |

Total 5,180,256 MACs per window, excluding pooling/addressing/requantization.
Fold BatchNorm into convolution and remove dropout for inference. Use eight
output-channel MAC lanes and one shared layer sequencer; one activation is
broadcast to eight banked weights. Dense layers reuse the engine.

Allocate eight weight banks, two eight-bank activation buffers (64 KiB each),
two 2500-word input buffers, a 512-beat ingress FIFO and four result packets.
Activation bank = channel mod 8; row = (channel div 8) × time_length + time.
Weights stay in PL BRAM throughout inference; no per-layer DDR weight fetches.
The largest activation is 20000 INT16 elements. The folded model contains
28224 matrix weights and 229 biases. Pad weight storage to 32768 bytes and
parameter storage to 16384 bytes.

## Numeric and model-loading contract

Use round-to-nearest, ties-to-even, symmetric ranges [-127,127] for weights
and [-32767,32767] for activations; ReLU layers clamp to [0,32767]. Input scale
is 8/32767. Calibrate layer ranges on 1024 training records selected with seed
17; freeze their IDs. Bias uses input_scale × weight_scale units. Prove each
accumulator bound fits 48 bits. Requantization uses a full signed 80-bit product
of accumulator and positive signed-32-bit multiplier followed by an exported
right shift and saturation. Mean pooling divides the final-channel sum by 79
with ties-to-even rounding. Means precede maxima in the 128-element vector.

Return signed Q16.16 logits. The initial binary threshold is -54256, derived
by ceiling(logit(0.3040909171104431) × 65536), comparison >=. A later QAT
threshold is selected on validation and loaded as model data.

The image has 8192 little-endian weight words followed by 4096 parameter words.
Weight word address = bank × 1024 + row div 4; each word packs four INT8 rows,
least-significant byte first. Parameter memory starts with 16 header words,
then 229 four-word entries: bias low32, bias high32 (sign extension), multiplier,
shift. Unused words are zero. Header and exact layer offsets are specified by
the exporter manifest and shared RTL configuration package. CRC32 is IEEE,
initial/final XOR 0xffffffff, over the complete 49152-byte image in that order.

At boot JTAG loads FPGA bitstream and ARM ELF. The ELF contains a model image;
ARM writes it through AXI4-Lite, sets its expected CRC and commits it. Only an
idle, empty core permits loading. Partial/malformed/CRC-failed images cannot
enable inference. The active model ID accompanies results. Reload the later
QAT image using this same interface, without synthesizing another bitstream.

## Interfaces and board I/O

Package a reusable IP with one clock/reset, AXI4-Lite (18-bit byte addresses),
32-bit AXI4-Stream input/output and an interrupt. Board peripherals: AXI DMA at
0x40400000 and CNN at 0x43c00000, 256 KiB aperture. Core offsets:

| Offset | Function |
|---|---|
| 0x000 | CONTROL: START bit0, LOAD_BEGIN bit1, LOAD_COMMIT bit2, SOFT_RESET bit3 |
| 0x004 | STATUS: model-valid, busy, job-ready, result-present, loading, error |
| 0x008 / 0x00c | Interface version / active model ID |
| 0x010 / 0x014 / 0x018 | Expected CRC / computed CRC / loaded word count |
| 0x01c | Sticky errors, write-one-to-clear |
| 0x020 / 0x024 / 0x028 | Job ID / final sample sequence low / high |
| 0x02c / 0x030 / 0x034 / 0x038 | Threshold / result count / IRQ enable / cycles |
| 0x10000–0x17fff | Write-only weight image, sequential full-word writes |
| 0x20000–0x23fff | Write-only parameter image, sequential full-word writes |

Input: exactly 2500 beats, II in bits15:0, I in31:16, TKEEP=15, TLAST on the
last beat. START captures window metadata and reserves a free input bank.
Output: 21 words/84 bytes, TLAST on word20: magic 0x52474345, window ID,
sequence low/high, model ID, flags, cycles, binary logit, twelve type logits,
then HR. The last word has BPM in bits15:0 and HR-valid in bit16.
Flags bit0 valid, bit1 binary positive, bit2 malformed frame. Stable data must
be held under backpressure. Short/long/bad-TKEEP frames return invalid results;
the unused symmetric INT16 code -32768 is rejected as out of contract.
a missing TLAST requires firmware timeout and soft reset. Soft reset clears
jobs/results/FIFOs but preserves the loaded image; external reset invalidates it.

Use simple AXI DMA (no scatter/gather, DRE disabled), 32-bit streams and DDR
through PS HP0. ARM control uses GP0. Buffers are cache-line aligned; flush
input before MM2S and invalidate output after S2MM. Arm S2MM for 84 bytes before
START/MM2S for 10000 bytes. Initially poll with timeouts; interrupts remain
available. Connect one 100 MHz FCLK domain and synchronized resets.

USB-UART uses 115200 8N1. PC sends batches of 25 II/I pairs as little-endian
float64 mV at 500 paired samples/s (8 KB/s payload). Packets contain magic,
version, type, length, first sample sequence and CRC. ARM collects 5000 raw
pairs and snapshots every 500 new pairs: first result after ten seconds, then
one per second. Each window independently zero-pads and applies the golden FIR:
y[t] = sum(h[k] × x[2t+63-k]), k=0..126; x outside the window is zero. Center
each resampled channel, divide by saved training scales, clip [-8,8], cast to
float32 as golden does, then quantize. Continuous filtering followed by cropping
is not equivalent at window boundaries. A 250 Hz stream is an explicit future
input mode, not implicit resampling of arbitrary rates.

UART ISR queues bytes; main owns sample history and coherent snapshots.
Acquisition continues while inference runs. Gaps, invalid/flat channels and
overflow invalidate history; collect ten seconds of contiguous valid data again.
Busy at a hop skips the inference request and increments a reported missed-hop
counter, not the sample stream. Bound result queues and report lost results;
never silently reuse stale windows. No live electrode hardware in this milestone.

## Implementation and acceptance sequence

1. Freeze numeric/image/interfaces; verify golden hashes and target part/preset.
2. Export folded/PTQ data and integer oracle. Measure, but do not hide, PTQ loss.
3. Implement memories, eight MAC lanes, requantization, pooling; early OOC synth.
4. Implement all layers and compare every tensor/logit with the integer oracle.
5. Add AXI model loader, stream framing, queues, reset and error regressions.
6. Package IP; scripted PS/DMA/ZedBoard project; synthesis/place/route/bitstream.
7. Standalone firmware plus PC replay: first prequantized windows to isolate DMA.
8. Add real-time raw input and ARM preprocessing, including boundary parity.
9. Measure sustained board parity, latency, timing/resources and error recovery.
10. Later QAT: fine-tune golden under the same numeric contract; select on the
    exported integer model's validation metrics, saving every epoch/quantizer.
11. Promote validated QAT image as quantized_golden, reload the existing IP and
    rerun the same oracle/RTL/board regressions. Preserve FP32 golden unchanged.

QAT code/checkpoints belong in training/lead-ii-i-training/qat, not the RTL
tree. Use folds1–8 for fitting/calibration and fold9 for selection. Fold10 is
previously exposed and must not guide QAT choices. No QAT training in initial
bring-up. A change in operators, widths or memory limits requires design review.

Regression chain: FP32 → folded FP32 → integer oracle → RTL → board. Use
cocotb/Verilator for blocks, random ready/valid and end-to-end simulation;
Vivado/XSim for vendor integration and focused netlist checks. Cover zero,
impulse, extrema, negative bias, ties, saturation, odd lengths/padding, FIFO
wrap, malformed framing, independent AW/W arrival, reset mid-job, output
stalls, model CRC/order/header errors and compatible model replacement.

Gates: exact RTL/integer tensor and logit agreement; implemented 100 MHz with
nonnegative setup/hold slack, no unconstrained paths/critical DRC; ≤80 BRAM36,
≤64 DSP and ≤30000 LUT; CNN <250ms and end-to-end <1s; 30-minute real-time board
replay without normal-operation lost samples or missed hops. PTQ is provisional.
QAT promotion additionally limits loss vs FP32 to 0.01 AUROC/macro AP and one
percentage point TPR loss/FPR increase at the original threshold. Separately
report any newly validation-selected threshold. These preserve a research
baseline, not the original clinical >80% TPR/<5% FPR goal.

## Implementation status (2026-10-21)

The QRS detector is now tapped onto accepted lead-II AXI input beats after
window-local FIR/downsampling. The stream is 250 Hz. Sequence tracking drops
the duplicated overlap between sliding windows, preserving continuous QRS/RR
state across the unique samples and resetting it on a sequence discontinuity.
HR is snapshotted per CNN input bank and attached to that result's 21st output
word. The host result payload is consequently 84 bytes. Existing P&R reports
and boot artifacts predate this QRS integration and must be regenerated before
using the updated bitstream on the board.

The initial source implementation is under `rtl-implementation/cnn-inference/`.
Implemented: PTQ export with training-only calibration, integer oracle,
eight-lane SystemVerilog engine, model loading/CRC, banked input/activation
memories, AXI-Lite/AXI-Stream wrapper, C preprocessing, interrupt-driven UART
firmware, DMA control, PC replay and scripted ZedBoard/Vitis builds.

Verified locally: five complete RTL windows (two real training records) with
exact agreement for every intermediate tensor and all logits; eight Python/C
tests; 100,000 RTL arithmetic cases; cocotb AXI-Lite smoke. Extended native
regression covers short/long/bad-TKEEP frames, backpressure, CRC rejection,
reset during receive/compute, double buffering, full result-queue wrap/order
and compatible image reload.
The optimized RTL reports 2,832,351 inference cycles for each 2500-sample
fixture in the Verilator regression, about 28.32 ms at the routed 100 MHz
clock. This is a simulated cycle count, not a hardware measurement, and it
excludes acquisition and AXI/DMA upload of the samples. The regression matches
all 13 logits and 57,781 intermediate tensor writes exactly for each fixture,
and the queue-stress tests pass.

Vivado 2026.1 synthesis, ZedBoard block-design packaging, routing, timing,
DRC, bitstream generation and XSA export have completed. The latest full-system
timing is setup WNS +0.014 ns and hold WHS +0.024 ns, with zero failing setup
or hold endpoints. Utilization is 8,378 LUTs, 10,762 registers, 54 BRAM tiles
and 16 DSPs. Vectorless power is estimated at 1.830 W (medium confidence),
but no design power budget or switching-activity file is configured. Reports
are in `docs/rtl-model-docs/pnr-reports/`; generated `.bit` and `.xsa` files
are under `rtl-implementation/cnn-inference/build/zedboard/`.

Physical-board programming, ARM runtime tests and hardware latency still need
to be completed. Vitis 2026.1 has now built the standalone Cortex-A9/BSP
application and FSBL, and Bootgen produced the combined SD boot image at
`rtl-implementation/cnn-inference/build/zedboard-package/BOOT.BIN`. The
application includes the model image and the host replay/regression tools are
ready. The first physical session must verify boot, UART, CRC/model load, DMA,
exact board logits and sustained replay. The RTL fixture checks are not
dataset-wide diagnostic accuracy or clinical validation. QAT and model
accuracy are separate from these implementation checks.

## Sources

- [ZedBoard hardware guide](https://files.digilent.com/resources/programmable-logic/zedboard/ZedBoard_HW_UG_v2_2.pdf)
- [AMD AXI DMA PG021](https://docs.amd.com/r/en-US/pg021_axi_dma/Core-Overview)
- [AMD IP packaging UG1118](https://docs.amd.com/r/2024.2-English/ug1118-vivado-creating-packaging-custom-ip)
- [PyTorch QAT](https://docs.pytorch.org/ao/stable/workflows/qat.html)
