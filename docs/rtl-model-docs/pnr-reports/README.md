# ZedBoard Vivado implementation reports

Generated from the routed `system_wrapper` implementation for
`xc7z020clg484-1` with Vivado 2026.1 on 2026-11-16. Recreate them from
`rtl-implementation/cnn-inference` with:

```sh
make reports-zedboard
```

- `zedboard-utilization.rpt`: routed design resource utilization.
- `zedboard-timing.rpt`: routed setup/hold and timing path summary.
- `zedboard-power.rpt`: Vivado vectorless power estimate.
- `zedboard-drc.rpt`: routed design rule checks.

The routed design uses 8,550 LUTs, 10,746 slice registers, 54 BRAM tiles,
and 17 DSPs. Setup WNS is +0.346 ns and hold slack is +0.020 ns at the
100 MHz fabric clock; neither has failing endpoints.

Vivado estimates 1.827 W total on-chip power (1.677 W dynamic, 0.150 W
static) and 46.1 C junction temperature under its default 25 C ambient
environment assumptions. This is a vectorless, medium-confidence estimate,
not a board measurement: no SAIF/VCD switching-activity file was supplied,
and fewer than 25% of internal nodes have user-provided activity. The PS7
accounts for 1.562 W of this estimate, so the total should not be read as
power consumed by the CNN accelerator alone.

The DRC report has warnings and advisories only; it has no errors or critical
warnings.
