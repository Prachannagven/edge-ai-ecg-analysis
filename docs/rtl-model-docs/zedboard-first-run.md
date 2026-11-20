# ZedBoard first inference run

## Prepared artifacts

The ZedBoard target is `xc7z020clg484-1`, built with Vivado/Vitis 2026.1.
`make board-package` creates these generated files:

| File | Use |
|---|---|
| `rtl-implementation/cnn-inference/build/zedboard-package/BOOT.BIN` | SD-card boot image: FSBL, PL bitstream, Cortex-A9 application |
| `.../ecg_zedboard.bit` | FPGA configuration for a Vitis/JTAG session |
| `.../ecg_replay.elf` | Standalone ARM application for a Vitis/JTAG session |
| `.../ecg_zedboard.xsa` | Hardware handoff and bitstream for Vitis |

The application includes the generated quantized model image. At boot it loads
that image into the CNN's AXI-Lite weight/parameter memories, validates CRC and
model ID, and waits for host commands. Weights stay in PL BRAM during inference.
Each CNN result also carries HR in its 21st 32-bit word: bits15:0 are BPM and
bit16 marks the estimate valid. The estimate uses the unique lead-II samples in
the rolling stream, with overlapping portions of successive ten-second windows
counted only once. The host replay reports the HR field with each result.

## SD-card boot

1. Format an SD card with a FAT32 partition and copy `BOOT.BIN` to its root.
2. Set the ZedBoard boot-mode jumpers to SD boot, insert the card, then power
   cycle the board. The app runs from the boot image; there is no Linux image.
3. The `DONE` LED indicates that the FPGA configuration loaded. It does not
   confirm that the ARM application finished loading the model. The firmware
   does not print a text ready banner; the host sends a framed binary `HELLO`
   packet and expects a `STATUS` response. Do not have a serial terminal or
   another host program open on the UART at the same time as the regression.
4. Connect the board's USB-UART at J14 and find its serial device on the host:

   ```sh
   dmesg --follow
   ls -l /dev/serial/by-id /dev/ttyACM* /dev/ttyUSB*
   ```

   On Linux it may appear as `/dev/ttyACM0` or `/dev/ttyUSB0`; use the device
   reported when the adapter is connected.
5. From a fresh boot, run the complete regression. It checks the prequantized
   fixtures and then streams the ten-second raw golden recording through the
   ARM preprocessing and DMA path:

   ```sh
   cd rtl-implementation/cnn-inference
   ../../training/.venv/bin/python software/host/board_regression.py \
     --port /dev/ttyUSB0 --raw-golden
   ```

   A passing run checks all five bundled windows and exact 13-logit equality
   against the integer reference, then checks raw paired physical-mV columns
   `[II, I]` at 500 samples/second against the integer golden logits. If you
   run the quick fixtures-only command first (omit `--raw-golden`), reboot the
   board before a separate raw-golden run because the firmware job counter
   starts at zero.

## JTAG alternative

In Vitis Hardware Manager, connect to the board, program the copied
`ecg_zedboard.bit`, initialize the Zynq PS from the exported platform, then
download and run `ecg_replay.elf` on `ps7_cortexa9_0`. Keep the USB-UART connected
for the Python host commands above.

## Host replay

Install host dependencies with:

```sh
python3 -m pip install -r software/host/requirements.txt
```

For a live replay, provide a NumPy `.npy` array shaped `[N,2]`, `float64`, in
physical mV with columns II then I, sampled at 500 paired samples/second:

```sh
../../training/.venv/bin/python software/host/replay.py \
  --port /dev/ttyUSB0 --input /path/to/ii_i_millivolts.npy
```

The first inference needs 5,000 contiguous samples (10 seconds); later results
are requested on one-second hops. Prequantized isolation input is one `[2,2500]`
`int16` array:

```sh
../../training/.venv/bin/python software/host/replay.py \
  --port /dev/ttyUSB0 --input /path/to/window.npy --quantized
```

The returned binary and condition values are sigmoid scores from logits, not
calibrated probabilities. They are for research bring-up only and must not be
used for medical or hospital decisions.

## What is not yet established

The current `build/zedboard-package/BOOT.BIN` and routed reports include the
combined CNN + QRS design. XSim passed the CNN golden fixtures and an
integrated synthetic 60 BPM QRS case. The board regression checks exact board
logits and the heart-rate result field; fixture windows may correctly report
HR as unavailable when they do not contain a detected rhythm. Physical SD
boot, UART, DMA/cache behavior, QRS accuracy on real ECG and sustained
one-second-hop behavior still require testing. These checks are not a clinical
performance or patient-safety evaluation.
