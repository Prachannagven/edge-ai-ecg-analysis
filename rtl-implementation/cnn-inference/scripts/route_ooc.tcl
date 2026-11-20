set root [file normalize [file join [file dirname [info script]] ..]]
file mkdir $root/build/ooc_route
cd $root/build/ooc_route
read_verilog -sv [list $root/rtl/cnn_config_pkg.sv $root/rtl/axis_fifo.sv $root/../qrs-complex/rtl/qrs_heart_rate.sv $root/rtl/cnn_inference_core.sv $root/rtl/cnn_inference_ip.sv]
read_xdc $root/scripts/ooc_clock.xdc
synth_design -top cnn_inference_ip -part xc7z020clg484-1 -mode out_of_context
opt_design
place_design
phys_opt_design
route_design
report_timing_summary -max_paths 20 -file timing_routed.rpt
report_utilization -file utilization.rpt
write_checkpoint -force routed.dcp
