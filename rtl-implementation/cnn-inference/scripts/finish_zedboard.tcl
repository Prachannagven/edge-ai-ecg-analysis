# Resume the generated ZedBoard project after IP synthesis has already started.
set root [file normalize [file join [file dirname [info script]] ..]]
set out [file join $root build zedboard]
open_project [file join $out ecg_zedboard.xpr]
reset_run impl_1
launch_runs impl_1 -to_step route_design -jobs 2
wait_on_run impl_1
if {[get_property STATUS [get_runs impl_1]] ne "route_design Complete!"} {
    error "Implementation failed: [get_property STATUS [get_runs impl_1]]"
}
open_run impl_1
report_utilization -file [file join $out utilization.rpt]
report_timing_summary -file [file join $out timing_routed.rpt]
report_drc -file [file join $out drc.rpt]
check_timing -verbose -file [file join $out check_timing.rpt]
set paths [get_timing_paths -delay_type max -max_paths 1]
if {[llength $paths] && [get_property SLACK [lindex $paths 0]] < 0} {
    error "Routed setup timing failed; do not release this bitstream"
}
set paths [get_timing_paths -delay_type min -max_paths 1]
if {[llength $paths] && [get_property SLACK [lindex $paths 0]] < 0} {
    error "Routed hold timing failed"
}
if {[llength [get_drc_violations -quiet -filter {SEVERITY == "Error" || SEVERITY == "Critical Warning"}]]} {
    error "Critical DRC violations; inspect drc.rpt"
}
close_design
launch_runs impl_1 -to_step write_bitstream -jobs 2
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "Bitstream generation failed"
}
open_run impl_1
write_hw_platform -fixed -include_bit -force -file [file join $out ecg_zedboard.xsa]
