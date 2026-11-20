# Lead II + I portable CNN inference

Hand-written SystemVerilog implementation of the frozen golden CNN, with a
provisional W8A16 integer image, exact Python oracle, AXI interfaces, ZedBoard
project scripts, standalone ARM firmware and PC replay tools.

**Bring-up implementation, not a validated medical device or final QAT model.**
The binary target means presence of any of the twelve trained rhythm labels,
not every possible heart problem. Sigmoid outputs are uncalibrated scores.
This project does not decide whether a person should go to hospital.

## Current verification status

- Verilator lint passes without warnings.
- Five end-to-end vectors: golden synthetic, zero, boundary impulses, and two
  actual PTB-XL training records. All 13 logits and 57,781 intermediate tensor
  values **per vector** agree exactly with the integer Python model.
- Ten curated PTB-XL fold-10 replay samples are in `../../final_outputs/`.
  The exact integer model returns YES for five target-arrhythmia records and NO
  for five NORM/no-target-code references. After fixing QRS threshold startup,
  RTL simulation gives valid BPM for all ten, within 5 BPM of WFDB XQRS on the
  raw Lead II. This is a curated smoke-test set, not an accuracy evaluation;
  see `final_outputs/instructions.md` and its manifest for selection details.
- Eight Python/C tests cover ties-to-even, quantization, image decoding,
  protocol/CRC and exact ARM-algorithm preprocessing parity.
- 100,000 RTL arithmetic cases exercise signed 48×31 multiplication, all shifts,
  half-way rounding and ReLU/int32 saturation against a 128-bit C++ oracle.
- Independent cocotb test covers AXI-Lite AW/W skew, readback and loader errors.
- Native Verilator regression also covers framing, backpressure, model CRC,
  reset, multiple windows, full result-queue wrap/order and compatible model
  replacement; see `tb/regression.cpp` for the executable cases.
- The optimized CNN RTL inference takes 2,832,351 cycles per ten-second window in
  simulation (56.647 ms at the 50 MHz PL clock, excluding capture, ARM
  preprocessing, DMA setup and UART transfer). This is modeled latency, not a
  physical board measurement.
- ZedBoard synthesis, place/route, timing checks and bitstream generation
  completed for the combined CNN + QRS design at 50 MHz, including the QRS
  threshold-startup fix. Final reports are in
  `../../docs/rtl-model-docs/pnr-reports/`: WNS +0.235 ns, WHS +0.013 ns,
  zero setup/hold violations, 10,296 LUTs, 12,640 FFs, 54 BRAMs and 18 DSPs.
  Vectorless power estimate is 1.770 W at medium confidence; no power budget
  was configured. The 100 MHz attempt failed setup timing and is not used.
- Vitis 2026.1 built the standalone Cortex-A9 app and FSBL, and Bootgen
  created an updated SD-card `BOOT.BIN` at
  `build/zedboard-package/BOOT.BIN` (4,233,396 bytes) with the QRS threshold
  fix. No physical board has been programmed or
  tested yet, so UART, DMA, cache behavior and on-board inference remain
  bring-up checks.

Full fold-9 validation comparison is recorded in
[initial PTQ validation](../../docs/rtl-model-docs/initial-ptq-validation.md):
TPR 79.88% for both re-evaluated FP32 and PTQ; FPR 16.11% vs 16.71%.
The report explains the one-record FP32 boundary difference from the historical
golden manifest. This is not a claim that the <5% FPR objective is met.

The step-by-step design and acceptance gates are in
[the implementation plan](../../docs/rtl-model-docs/zedboard-cnn-implementation-plan.md).
Do not treat source-file availability as passing the hardware release gates.

## Layout

| Directory | Purpose |
|---|---|
| `rtl/` | Eight-lane shared MAC engine, banked memories, requantization, pooling, FIFOs and AXI wrapper |
| `reference/` | Integer image decoder and bit-accurate inference oracle |
| `model/` | PTQ exporter, validation comparison, firmware constants generator |
| `tb/`, `tests/` | Native Verilator, cocotb and Python/C regressions |
| `software/common/` | Portable C preprocessing and UART framing |
| `software/ps/` | Bare-metal Cortex-A9 control, interrupt-driven UART capture and DMA |
| `software/host/` | UART protocol and real-time replay client |
| `scripts/` | Out-of-context synthesis, IP packaging/ZedBoard build, Vitis build |
| `build/` | Ignored tool outputs, generated constants and reports |
| `model/ptq_bringup/` | Ignored, reproducible temporary image and test vectors |

The archived FP32 input to calibration is `training/non-quantized-golden/`.
QAT code and local checkpoints live under `training/lead-ii-i-training/qat/`.
Root `golden/` contains the selected full-data QAT integer image and matching
regression fixtures; its manifest records the checkpoint and numeric contract.

## Reproduce model and simulation

Vivado Simulator 2026.1 regression against the QAT golden image:

```sh
make xsim
```

This invokes standalone `xvlog`, `xelab` and `xsim` from
`/opt/Xilinx/2026.1/Vivado/bin`. It loads the complete model through AXI-Lite
and checks all 13 result logits for the reference, zero and impulse windows.
Logs are under `build/xsim/stage_*.log`; the runner requires the regression
PASS marker, since XSim can exit with status zero after an internal error.
The run passed on the host on 2026-11-16. Restricted sandbox execution raised
an internal XSim exception; use a normal host terminal. Batch synthesis and
board builds use `scripts/vivado2026.sh`, which reproduces the environment
setup in the user's `vivado2026` alias. License detection succeeds on the host
with this setup (BASIC license active through 2027-09-22). Board testing remains pending.

`scripts/sim_xsim.tcl` provides the project-based Vivado alternative:

```sh
bash scripts/vivado2026.sh -mode batch -source scripts/sim_xsim.tcl
```

From this directory, using the repository's configured training environment:

```sh
make export             # deterministic 1024-record TRAIN-only calibration
make firmware-data      # build/generated/model_data.h
make lint test numeric sim
make evaluate           # FP32 vs PTQ on fold9 validation; never selects on fold10
```

Requires NumPy/PyTorch/SciPy/pandas/scikit-learn/wfdb from the existing training
environment, PTB-XL at the repository's existing dataset path, GCC, Make and
Verilator. `PYTHON=/absolute/path/to/python` overrides the model environment.
Use `model/evaluate_ptq.py --limit 64 --output build/smoke.json` for a short
smoke evaluation; a subset is not an accuracy qualification.

The exported image is 49,152 bytes. Current deterministic export uses model ID
`0x54327861`, CRC32 `0x9d9a03fd`; regenerated manifests are authoritative.
Calibration records and all scales are recorded in `manifest.json`.
`input_N.hex`, `expected_N.hex`, `writes_N.hex` and `trace_N.npz` make arithmetic
tests independent of PyTorch during RTL execution.

For cocotb, use a **separate Python 3.12/3.13 environment**:

```sh
python3.13 -m venv build/sim-venv
build/sim-venv/bin/python -m pip install -r requirements.txt
make cocotb
```

On this machine the available compatible interpreter is AMD's Python at
`/opt/Xilinx/2026.1/tps/lnx64/python-3.13.0/bin/python3.13`. Its libraries require:

```sh
LD_LIBRARY_PATH=/opt/Xilinx/2026.1/tps/lnx64/python-3.13.0/lib make cocotb
```

That environment has already been created and tested. A normal system Python
3.13 does not need this vendor-library workaround. The C++ full inference
regression (`make sim`) has no cocotb/Python-version dependency.

## Build and deploy to ZedBoard

1. Install/activate an appropriate Vivado license and the ZedBoard board files.
   The installed AMD 2026.1 board store includes Digilent's preset; the script
   uses it for DDR and MIO instead of inventing board pin/DDR settings.
2. Run `make synth`. Inspect `build/ooc/utilization.rpt` and
   `timing_synth.rpt`. This is an early sanity check, not routed closure.
3. `make board` builds the reusable IP, ZedBoard block design, bitstream and
   XSA at `build/zedboard/ecg_zedboard.xsa`.
4. `make board-package` builds the Cortex-A9 firmware/BSP, embeds the exact
   exported integer weights, then creates `build/zedboard-package/BOOT.BIN`
   with FSBL + PL bitstream + application. It also keeps separate `.bit`,
   `.elf` and `.xsa` files for JTAG use. `make firmware` rebuilds the app
   against the existing BSP after source or weight changes.
5. For SD boot, copy `build/zedboard-package/BOOT.BIN` to the root of a
   FAT32 SD card, set the ZedBoard boot-mode jumpers to SD, insert it and
   power-cycle. For JTAG, program the copied `.bit`, initialize the PS, and
   download/run the copied `.elf` on `ps7_cortexa9_0` in Vitis. Connect the
   ZedBoard USB-UART; use 115200 baud, 8N1, no flow control.
6. Run the prequantized fixture regression first, then the raw II/I replay
   regression below. It checks exact integer logits, sequence and job IDs.
   Measure hardware latency and sustained streaming behavior during physical
   bring-up; simulation is not a substitute.

After a fresh ELF launch, run the repeatable board parity test:

```sh
../../training/.venv/bin/python software/host/board_regression.py \
  --port /dev/ttyUSB0 --raw-golden
```

It checks all five prequantized fixtures and a ten-second raw golden replay
against integer logits, including model/sequence/job identities. It has **not**
been executed on hardware here. Restart the ELF before repeating it because
window IDs count from boot. Use `replay.py` below for longer sustained recordings.

Build scripts target Vivado/Vitis **2026.1** and `xc7z020clg484-1`. The
generated boot image is ready to load, but has not been run on a physical board.

## PC replay

Install `pyserial==3.5` in the model/host Python environment. Inputs are `.npy`:
raw `[N,2]` float64 physical **mV**, columns **II, I**, 500 paired samples/s;
or prequantized `[2,2500]` int16. Never interchange V1 and I or mV and ADC codes.

```sh
../../training/.venv/bin/python software/host/replay.py \
  --port /dev/ttyUSB0 --input /path/to/raw_ii_i_mv.npy
../../training/.venv/bin/python software/host/replay.py \
  --port /dev/ttyUSB0 --input /path/to/quantized.npy --quantized
```

Replace `/dev/ttyUSB0` with the device created by the board's USB-UART adapter
on the host. A raw recording needs at least 5,000 paired samples (ten seconds)
to produce its first inference result.

Raw packets carry 25 float64 II/I pairs, every 50 ms. Header is 24 bytes:
`"ECG1"`, version:u8=1, type:u8, length:u16, first-sample-sequence:u64,
packet-id:u32, CRC32:u32, all little endian. CRC covers header bytes0–19 and
payload. Types: HELLO=1, RAW=2, WINDOW=3, RESULT=0x80, ERROR=0x81, STATUS=0x82.
WINDOW is an offline isolation mode, not real-time raw replay.

Firmware buffers UART bytes in an interrupt-owned 8192-byte ring, owns raw
sample history in main, and snapshots ten-second windows with one-second hops.
It continues receiving during PL inference and reports missed hops, invalid
windows, sequence gaps, UART faults and hardware errors. RX loss/gaps invalidate
history and require ten fresh seconds. DMA has a one-second timeout/recovery.
Firmware cache handling and board ISR behavior still require hardware tests.

ARM preprocessing is exact window-local zero-padded FIR downsampling,
centering/scaling/clipping and float32-to-INT16 quantization. It is not a
continuously filtered stream cropped at arbitrary boundaries. C preprocessing
parity is tested on the host, not yet on Cortex-A9.

CNN input is 2500 AXIS beats with II low16/I high16 and TLAST on the last beat.
The QRS detector taps accepted low16 lead-II samples at 250 Hz. Since input
windows overlap, sequence tracking skips repeated samples and carries QRS/RR
state over the unique samples; a sequence discontinuity resets that state.
Heart rate is snapshotted per input bank, so every result carries the estimate
associated with its input window. The 21-word/84-byte AXIS/UART result is:
magic, job ID,
sequence low/high, model ID, flags, cycles, binary Q16.16 logit, twelve
condition Q16.16 logits, and a final heart-rate word. In that last word,
bits15:0 are integer BPM and bit16 indicates a valid estimate; zero/clear means
unavailable. TLAST is on word20. Full register map and numerical layout are in
the implementation plan. START is required before every input frame. Weights
remain in PL BRAM across windows.

The combined QRS/CNN path is a research prototype. The CNN input FIR is not
currently a separately validated QRS bandpass, and heart-rate output must be
checked against annotated ECG before interpreting it clinically.

## Later QAT release

The initial image uses calibrated rounding and saturation for bring-up only.
QAT now optimizes under this exact integer forward contract and exports weights,
biases, scales/multipliers, shifts, threshold and model ID. If topology,
operators, widths and layout remain unchanged, reload the image through AXI;
the RTL architecture and bitstream need not change. A changed numeric contract
does require a hardware review. Preserve FP32 golden and re-run integer/RTL/
board regressions before promoting the root `golden/` image to a QAT candidate.
