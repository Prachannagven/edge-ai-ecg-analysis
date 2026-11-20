# Batch Vivado behavioral simulation for qrs_heart_rate.
set here [file dirname [file normalize [info script]]]
set project_root [file normalize [file join $here ..]]
set build_root [file normalize [file join $project_root build vivado_sim]]

create_project -force qrs_heart_rate_sim $build_root -part xc7z020clg484-1
set_property target_language Verilog [current_project]
add_files -fileset sim_1 [file join $project_root rtl qrs_heart_rate.sv]
add_files -fileset sim_1 [file join $project_root tb tb_qrs_heart_rate.sv]
set_property top tb_qrs_heart_rate [get_filesets sim_1]
set_property xsim.simulate.runtime all [get_filesets sim_1]

launch_simulation -simset sim_1 -mode behavioral
run all
close_sim
exit
