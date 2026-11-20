# ZedBoard Vivado implementation reports

Generated from the routed CNN + QRS `system_wrapper` implementation for
`xc7z020clg484-1` with Vivado 2026.1 on 2026-11-21. The PL clock is 50 MHz;
the 100 MHz trial failed setup timing in the QRS energy/detection feedback path.
Recreate them from
`rtl-implementation/cnn-inference` with:

```sh
make reports-zedboard
```

- `zedboard-utilization.rpt`: routed design resource utilization.
- `zedboard-timing.rpt`: routed setup/hold and timing path summary.
- `zedboard-power.rpt`: Vivado vectorless power estimate.
- `zedboard-drc.rpt`: routed design rule checks.

The routed design uses 10,296 LUTs, 12,640 slice registers, 54 BRAM tiles,
and 18 DSPs. At 50 MHz, setup WNS is +0.235 ns and hold slack is +0.013 ns;
there are no failing setup or hold endpoints. Timing closure was rerun after
adding QRS baseline initialization and using the registered integration
envelope for noise tracking.

Vivado estimates 1.770 W total on-chip power (1.622 W dynamic, 0.149 W
static) and 45.4 C junction temperature under its default 25 C ambient
environment assumptions. This is a vectorless, medium-confidence estimate,
not a board measurement: no SAIF/VCD switching-activity file was supplied,
and fewer than 25% of internal nodes have user-provided activity. The PS7
accounts for 1.562 W of this estimate, so the total should not be read as
power consumed by the CNN accelerator alone.

The DRC report has warnings and advisories only; it has no errors or critical
warnings.
