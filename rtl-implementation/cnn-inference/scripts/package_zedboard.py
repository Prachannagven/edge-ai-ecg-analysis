#!/usr/bin/env python3
"""Package the ZedBoard PL bitstream and Cortex-A9 app into an SD BOOT.BIN."""
from pathlib import Path
import os
import shutil
import subprocess

root = Path(__file__).resolve().parents[1]
build = root / "build"
fsbl = build / "vitis/ecg_platform/export/ecg_platform/sw/boot/fsbl.elf"
bit = build / "vitis/ecg_platform/export/ecg_platform/hw/sdt/ecg_zedboard.bit"
app = build / "vitis/ecg_replay/build/ecg_replay.elf"
out = build / "zedboard-package"
bootgen = os.environ.get(
    "BOOTGEN",
    "/opt/Xilinx/2026.1/gnu/aarch32/lin/gcc-arm-none-eabi/"
    "x86_64-oesdk-linux/usr/bin/bootgen",
)

for artifact in (fsbl, bit, app):
    if not artifact.is_file():
        raise SystemExit(f"Missing {artifact}; run `make firmware` first")
if not Path(bootgen).is_file():
    raise SystemExit(f"bootgen not found at {bootgen}; set BOOTGEN to its installed path")

out.mkdir(parents=True, exist_ok=True)
bif = out / "zedboard.bif"
bif.write_text(
    "the_ROM_image:\n"
    "{\n"
    f"  [bootloader] {fsbl.resolve()}\n"
    f"  {bit.resolve()}\n"
    f"  {app.resolve()}\n"
    "}\n"
)
subprocess.run(
    [bootgen, "-arch", "zynq", "-image", str(bif), "-o", str(out / "BOOT.BIN"), "-w"],
    check=True,
)
shutil.copy2(bit, out / "ecg_zedboard.bit")
shutil.copy2(app, out / "ecg_replay.elf")
shutil.copy2(build / "zedboard/ecg_zedboard.xsa", out / "ecg_zedboard.xsa")
print(f"SD boot image: {out / 'BOOT.BIN'} ({(out / 'BOOT.BIN').stat().st_size} bytes)")
print(f"JTAG bitstream: {out / 'ecg_zedboard.bit'}")
print(f"JTAG ARM ELF: {out / 'ecg_replay.elf'}")
