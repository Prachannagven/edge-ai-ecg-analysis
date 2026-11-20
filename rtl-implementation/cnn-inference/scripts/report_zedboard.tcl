# Regenerate signoff reports from the completed, routed ZedBoard implementation.
set root [file normalize [file join [file dirname [info script]] ..]]
set out [file normalize [file join $root ../../docs/rtl-model-docs/pnr-reports]]
file mkdir $out
open_project [file join $root build zedboard ecg_zedboard.xpr]
open_run impl_1
report_utilization -file [file join $out zedboard-utilization.rpt]
report_timing_summary -max_paths 20 -routable_nets -report_unconstrained \
    -file [file join $out zedboard-timing.rpt]
report_power -file [file join $out zedboard-power.rpt]
report_drc -file [file join $out zedboard-drc.rpt]
close_design
