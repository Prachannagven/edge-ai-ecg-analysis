set here [file normalize [file join [file dirname [info script]] ..]]
file mkdir $here/build/ooc
cd $here/build/ooc
read_verilog -sv [list $here/rtl/cnn_config_pkg.sv $here/rtl/axis_fifo.sv $here/../qrs-complex/rtl/qrs_heart_rate.sv $here/rtl/cnn_inference_core.sv $here/rtl/cnn_inference_ip.sv]
synth_design -top cnn_inference_ip -part xc7z020clg484-1 -mode out_of_context
create_clock -name aclk -period 10 [get_ports aclk]
report_utilization -file utilization.rpt
report_timing_summary -file timing_synth.rpt
write_checkpoint -force cnn_inference_ip.dcp
puts "OOC synthesis complete; this is not routed timing closure."
