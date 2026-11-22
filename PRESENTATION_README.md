# ZedBoard presentation and fallback

The two tags include matching SD boot images and Python host tools.

| Tag | Commit | Demo |
| --- | --- | --- |
| `cnn-and-qrs` | `ae422d4` | Arrhythmia screening, condition scores, and QRS heart rate |
| `cnn-only` | `0162609` | Arrhythmia screening and condition scores |

## 1. Choose a version

From the repository root:

```sh
cd /home/pranav/Documents/4-2-notes/fpga-lab/fpga-project
git switch --detach cnn-and-qrs
```

For the CNN-only fallback, use `git switch --detach cnn-only` instead.
Keep the boot image and Python scripts from the same checkout. The CNN-only
image returns 80-byte results. The combined image returns 84-byte results.

## 2. Boot the board

1. Copy `releases/zedboard/BOOT.BIN` from the selected checkout to the root
   of the FAT32 SD card, replacing the previous image.
2. Safely eject the card, insert it into the ZedBoard, and power-cycle in SD boot mode.
3. Connect USB to the board's J14 UART port. Close any serial monitor and use
   the actual serial device in the commands below, typically `/dev/ttyACM0`.
4. The DONE LED shows that the FPGA is configured. The host's board response
   confirms that the ARM firmware is communicating.

## 3. Check exact CNN logits

Run once after a fresh boot, before running other replay commands:

```sh
training/.venv/bin/python \
  rtl-implementation/cnn-inference/software/host/board_regression.py \
  --port /dev/ttyACM0 --raw-golden
```

Check for `PASS` on each fixture and `PASS raw golden`. Both tags compare
CNN logits against the integer reference. With the combined image,
`HR=not available` on a golden fixture can accompany a passing CNN check.
Use the recorded ECGs below for the BPM demonstration.

## 4. Replay real ECGs

From the repository root:

```sh
training/.venv/bin/python \
  rtl-implementation/cnn-inference/software/host/replay.py \
  --port /dev/ttyACM0 \
  --input final_outputs/reference_arrythmia/reference_arrythmia_01_ecg00240.npy
```

Expect a result after about ten seconds. For a negative example, repeat the
command with
`--input final_outputs/reference_good/reference_good_01_ecg00009.npy`.

| Sample | Expected CNN decision | Combined image BPM reference |
| --- | --- | --- |
| ECG 00240 | YES | 49 BPM |
| ECG 00009 | NO | 60 BPM |

The BPM values are RTL simulation references. The board run checks whether
the combined image reproduces them. The CNN-only script shows the decision as
`positive: true` or `positive: false` and displays condition scores.

## Switch to the fallback

Stop replay, switch to `cnn-only`, copy that checkout's `BOOT.BIN` to the
card, and power-cycle the board. Repeat the regression and replay commands.
Return to the branch afterward with `git switch rtl-model`.
