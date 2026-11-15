# Run from cnn-inference: vivado -mode batch -source scripts/sim_xsim.tcl
set project_root [file normalize [file join [file dirname [info script]] ..]]
set fixtures [file normalize [file join $project_root ../.. golden]]
create_project -in_memory -part xc7z020clg484-1
add_files [list $project_root/rtl/cnn_config_pkg.sv $project_root/rtl/axis_fifo.sv $project_root/rtl/cnn_inference_core.sv $project_root/rtl/cnn_inference_ip.sv]
add_files -fileset sim_1 $project_root/tb/test_xsim.sv
set_property top test_xsim [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]
set_property xsim.simulate.xsim.more_options "-testplusarg FIXTURES=$fixtures" [get_filesets sim_1]
set_property directory $project_root/build/xsim_project [current_project]
launch_simulation
close_sim
