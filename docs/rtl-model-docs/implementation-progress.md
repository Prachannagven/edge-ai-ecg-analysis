# ZedBoard synthesis and timing progress

## 2026-11-16: validation before synthesis

The trained QAT forward, packed integer Python reference and Vivado XSim RTL
match exactly for 39 logits across three identical input windows. Results and
reproduction commands are in [validation](validation/README.md).

Vivado 2026.1 detects the BASIC license when launched on the host through
`scripts/vivado2026.sh`, matching the user's shell alias environment.
The installed ZedBoard board definition is version 1.3.

## Initial synthesis findings

The first out-of-context synthesis exposed a RAM inference problem: banked
multidimensional arrays were expanded as registers, including 524,288-bit
activation arrays. This run was stopped. The memories were restructured into
separate generated banks with explicit address widths, preserving their
contents, interfaces and cycle behavior. Synthesis and numerical simulation
are being repeated after this correction.

Target clock is 100 MHz (10 ns). Synthesis estimates do not establish routed
timing closure; full board implementation, setup/hold reports and DRC must
pass before claiming a usable bitstream.

After the RAM correction, OOC synthesis completed with 6,639 LUTs, 6,779
registers, 52 BRAM tiles and 17 DSPs. Initial estimated WNS was -13.324 ns;
the worst path was the combinational division by 79 in mean pooling. An exact
22-step restoring divider now computes `(sum + 39) / 79` using small subtracts.
This adds 23 cycles per pooled channel and preserves the integer result.

The board integration script also needed two corrections found by Vivado:
the CNN register segment is named `reg0` by inferred IP packaging, so its
generated segment is resolved by an asserted unique wildcard; the memory
interconnect explicitly uses two slave ports and one master port to avoid an
unused second master with an unconnected clock.

## First full routed result

Board routing completed with worst setup slack -7.285 ns at 100 MHz. The
critical path runs from kernel-index decoding through activation selection and
the MAC to an accumulator register. The report is preserved as
`validation/initial-routed-timing.rpt`. The timing gate rejected this build;
the bitstream produced by that original run must not be used. Future builds
now stop after routing and only generate a bitstream after timing/DRC pass.

The MAC has been split into operand selection, registered 16x8-bit product,
and signed 48-bit accumulation stages. All three XSim fixtures still match the
golden outputs exactly after this change. A core-only routed iteration is
running to identify remaining critical paths before repeating the full build.

Subsequent core-only routing identified wide requantization rounding at
-4.254 ns, activation-memory address generation at -2.145 ns, and then the
fixed-point multiply at -0.527 ns. Rounding now uses registered
magnitude/shift/guard/sticky, ties-to-even increment and sign-restoration
steps. Channel/tap counters replace division of the flattened kernel index,
and memory read addresses are registered before FETCH. The exact signed
48-by-32 multiply is split into registered low and high 16-bit partial
products, followed by a registered accumulator-plus-bias sum. This adds
pipeline cycles without changing the integer product.

## Optimized ZedBoard PNR: 2026-11-16

Three inference changes were made and checked against the golden regression:

1. Requantization uses a six-stage conditional barrel shift while carrying
   guard/sticky bits for the same ties-to-even result.
2. MAC preparation and address generation are overlapped. The packed weight
   word address increments at each four-byte boundary instead of recalculating
   the full layer/group row for every tap.
3. Bias, multiplier and shift parameters are cached per output lane and reused
   over each time dimension. A single synchronous parameter-memory read port
   preserves BRAM inference.

Timing closure also required replacing the activation row-base multiplication
with a layer/channel-group lookup. This removed the runtime multiply from the
activation BRAM address path.

The complete Verilator suite passes after these changes. For each of three
golden fixtures it checks all 13 logits and 57,781 intermediate tensor writes
exactly. It also passes AXI-Lite skew, loader ordering/CRC, stream gaps/stalls,
malformed frames, reset mid-receive/compute, double buffering, result queue
backpressure/wrap ordering and model replacement. Each 2500-sample fixture
uses 2,832,351 inference cycles (about 28.32 ms at 100 MHz), measured from the
completed input window through inference; acquisition and DMA upload time are
excluded. This is a simulation cycle count, not a hardware latency measurement.

The latest full ZedBoard implementation targets 100 MHz and completes routing,
DRC, bitstream generation and XSA export. The final routed timing report shows
setup WNS +0.014 ns, TNS 0, hold WHS +0.024 ns and THS 0, with zero failing
setup or hold endpoints. Full-system utilization is 8,378 LUTs (15.75%),
10,762 slice registers (10.11%), 54 BRAM tiles (38.57%) and 16 DSPs (7.27%).
The DRC report has warnings/advisories only and no errors or critical
warnings. These are below Zynq-7020 resource capacities.

The routed vectorless power estimate is 1.830 W total (1.679 W dynamic,
0.151 W static), with medium confidence. The project has no design power
budget set, and no SAIF/VCD activity file was supplied. This is therefore an
estimate, not a pass/fail comparison against a board-level power limit; a
power budget and representative switching activity are still needed for that
claim.

Generated outputs are under `rtl-implementation/cnn-inference/build/zedboard/`:

- `ecg_zedboard.xsa` includes the fixed hardware platform and bitstream.
- `ecg_zedboard.runs/impl_1/system_wrapper.bit` is the standalone bitstream.
- `docs/rtl-model-docs/pnr-reports/zedboard-timing.rpt`,
  `zedboard-utilization.rpt`, `zedboard-power.rpt`, and `zedboard-drc.rpt` are
  the final full-system signoff reports.

`make board` rebuilds from source. If a Vivado run was interrupted after the
block design and IP repository were generated, `make board-resume` resumes the
existing project and retains the same routed timing and DRC gates before it
writes the bitstream and XSA.

## Standalone software and boot package: 2026-11-16

Vitis 2026.1 generated and built the standalone PS7 Cortex-A9 BSP, FSBL and
`ecg_replay.elf`. The ELF contains the exported integer model data. At boot the
application writes all 12,288 words into the CNN AXI-Lite memories, checks the
model version/ID/CRC and then accepts framed USB-UART commands. Raw II/I mV
samples arrive as 25-sample frames; the ARM maintains a rolling 10-second
window, preprocesses it and submits one DMA inference job per one-second hop.
The host scripts support raw streaming and prequantized exact-fixture checks.

Bootgen successfully created `build/zedboard-package/BOOT.BIN` containing
FSBL, PL bitstream and ARM application. Separate `.bit`, `.elf` and `.xsa`
files are included for a Vitis/JTAG load. Reproduce the firmware and package
with `make board-package`; detailed first-run steps are in
`zedboard-first-run.md`.

The C application and host Python protocol/preprocessing checks compile/pass,
and the package builds. No physical ZedBoard has yet been programmed, so USB
serial framing, FSBL startup, DMA/cache behavior, exact on-board logits and
hardware latency remain to be verified. These implementation checks are
separate from dataset-wide diagnostic performance or clinical validation.

## CNN + QRS ZedBoard image: 2026-11-21 update

The streaming QRS detector is integrated into the CNN AXI stream. The output
frame carries the heart-rate estimate alongside the binary and subtype logits.
The original detector initialized its adaptive threshold to zero, which could
leave it stuck on nonzero real ECG baseline energy. It now learns a noise
floor while its integration window fills and tracks the registered integrated
envelope, avoiding a long sample-to-noise combinational path. RTL simulation
passes the CNN fixtures, synthetic QRS regression, and ten curated PTB-XL
fold-10 samples; the estimated BPM is within 5 BPM of WFDB XQRS for those
examples (see `../../final_outputs/samples_manifest.json`).

The first full-system implementation at 100 MHz routed but failed setup
timing: WNS -8.083 ns, with the critical path through the QRS integrated
energy and detection feedback logic. The ZedBoard PS fabric clock was reduced
to 50 MHz; the CNN inference workload remains 2,832,351 PL cycles (about
56.65 ms at that clock), below the one-second input-window hop interval.

At 50 MHz, Vivado 2026.1 synthesis, place/route, setup/hold checks, DRC,
bitstream generation and XSA export passed after the QRS threshold fix. Routed
setup WNS is +0.235 ns and hold WHS is +0.013 ns, with no failing setup/hold
endpoints. Utilization is 10,296 LUTs, 12,640 slice registers, 54 BRAM tiles
and 18 DSPs. Vectorless power is estimated at 1.770 W with medium confidence; it is not a board
measurement and there is no configured power budget. Full reports are in
`pnr-reports/`.

Vitis 2026.1 built the standalone Cortex-A9 firmware and FSBL against this XSA.
Bootgen created `rtl-implementation/cnn-inference/build/zedboard-package/BOOT.BIN`
(4,233,396 bytes), including the PL bitstream and application. This is the
current image containing the QRS threshold fix. Companion
`.bit`, `.elf`, and `.xsa` are in the same package directory. The files are
generated outputs and are not committed. Physical SD boot, UART, DMA, QRS
estimation on real ECG and full board inference are still to be checked.
