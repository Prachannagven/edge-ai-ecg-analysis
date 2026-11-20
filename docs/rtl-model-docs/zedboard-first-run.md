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
3. Connect the board's USB-UART and find its serial device on the host. On Linux
   it is commonly `/dev/ttyUSB0`; use the device reported by `dmesg` if it differs.
4. Run a prequantized regression. Replace the example device as needed:

   ```sh
   cd rtl-implementation/cnn-inference
   ../../training/.venv/bin/python software/host/board_regression.py \
     --port /dev/ttyUSB0
   ```

   A passing run checks all five bundled windows and exact 13-logit equality
   against the integer reference. Relaunch/reboot the firmware before repeating
   the full run because its job counter starts at zero.

5. Also check ARM preprocessing using the ten-second raw golden recording:

   ```sh
   ../../training/.venv/bin/python software/host/board_regression.py \
     --port /dev/ttyUSB0 --raw-golden
   ```

   This streams paired physical-mV columns `[II, I]` at 500 samples/second and
   compares the result with the integer golden logits.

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

The existing image and firmware compile and the CNN RTL is bit-exact against
the integer software model, but those generated artifacts and P&R reports
predate the QRS integration. Regenerate the image, firmware, and routed reports
before programming the board. No physical ZedBoard has yet run the combined
design. The first session must still verify SD/JTAG boot, USB-UART
enumeration, model-load status, DMA/cache behavior, exact board logits, real
latency and sustained one-second-hop behavior. The board regression is not a
clinical performance or patient-safety evaluation.
