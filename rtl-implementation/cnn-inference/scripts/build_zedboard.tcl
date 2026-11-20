# Run from any working directory. Requires a licensed Vivado installation.
set root [file normalize [file join [file dirname [info script]] ..]]
set out $root/build/zedboard
file mkdir $out
set boardrepo [file normalize [file join $::env(XILINX_VIVADO) ../data/xhub/boards/XilinxBoardStore/boards/Xilinx]]
if {[file isdirectory $boardrepo]} {set_param board.repoPaths [list $boardrepo]}
create_project ecg_zedboard $out -part xc7z020clg484-1 -force
set boards [get_board_parts -quiet *:zedboard:*]
if {[llength $boards]==0} {error "Install the Digilent ZedBoard board files before building; no DDR/MIO assumptions are made."}
set_property board_part [lindex $boards end] [current_project]
add_files [list $root/rtl/cnn_config_pkg.sv $root/rtl/axis_fifo.sv $root/../qrs-complex/rtl/qrs_heart_rate.sv $root/rtl/cnn_inference_core.sv $root/rtl/cnn_inference_ip.sv]
set_property top cnn_inference_ip [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $root/build/ip_repo/cnn_inference -vendor ecg.local -library user -taxonomy /UserIP -import_files -set_current true
set core [ipx::current_core]
set_property name cnn_inference $core
set_property version 1.0 $core
ipx::infer_bus_interfaces xilinx.com:interface:aximm_rtl:1.0 $core
ipx::infer_bus_interfaces xilinx.com:interface:axis_rtl:1.0 $core
ipx::infer_bus_interfaces xilinx.com:signal:clock_rtl:1.0 $core
ipx::infer_bus_interfaces xilinx.com:signal:reset_rtl:1.0 $core
ipx::infer_bus_interfaces xilinx.com:signal:interrupt_rtl:1.0 $core
set clkif [ipx::get_bus_interfaces aclk -of_objects $core]
set bp [ipx::add_bus_parameter ASSOCIATED_BUSIF $clkif]
set_property value s_axi:s_axis:m_axis $bp
set bp [ipx::add_bus_parameter ASSOCIATED_RESET $clkif]
set_property value aresetn $bp
set mm [ipx::get_memory_maps -of_objects $core]
if {[llength $mm]==0} {
 set mm [ipx::add_memory_map s_axi $core]
 set_property slave_memory_map_ref s_axi [ipx::get_bus_interfaces s_axi -of_objects $core]
 set block [ipx::add_address_block registers $mm]
 set_property range 262144 $block
 set_property width 32 $block
} else {set_property range 262144 [ipx::get_address_blocks -of_objects $mm]}
ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity -quiet $core
ipx::save_core $core
ipx::unload_core $core
remove_files [get_files -quiet $root/rtl/*.sv]
set_property ip_repo_paths $root/build/ip_repo [current_project]
update_ip_catalog
create_bd_design system
proc add_ip {name pattern} {
 set defs [get_ipdefs -all -quiet $pattern]
 if {[llength $defs]==0} {error "Missing installed IP: $pattern"}
 create_bd_cell -type ip -vlnv [lindex $defs end] $name
}
add_ip ps7 xilinx.com:ip:processing_system7:*
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} [get_bd_cells ps7]
set_property -dict [list CONFIG.PCW_USE_M_AXI_GP0 {1} CONFIG.PCW_USE_S_AXI_HP0 {1} CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {50} CONFIG.PCW_USE_FABRIC_INTERRUPT {1} CONFIG.PCW_IRQ_F2P_INTR {1}] [get_bd_cells ps7]
create_bd_cell -type ip -vlnv ecg.local:user:cnn_inference:1.0 cnn
add_ip dma xilinx.com:ip:axi_dma:*
set_property -dict [list CONFIG.c_include_sg {0} CONFIG.c_include_mm2s_dre {0} CONFIG.c_include_s2mm_dre {0} CONFIG.c_m_axis_mm2s_tdata_width {32} CONFIG.c_s_axis_s2mm_tdata_width {32} CONFIG.c_sg_length_width {23}] [get_bd_cells dma]
add_ip control xilinx.com:ip:axi_interconnect:*
set_property CONFIG.NUM_MI 2 [get_bd_cells control]
add_ip memory xilinx.com:ip:axi_interconnect:*
set_property -dict [list CONFIG.NUM_SI 2 CONFIG.NUM_MI 1] [get_bd_cells memory]
add_ip reset xilinx.com:ip:proc_sys_reset:*
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins reset/slowest_sync_clk]
connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins reset/ext_reset_in]
set_property CONFIG.C_EXT_RESET_HIGH {0} [get_bd_cells reset]
add_ip clock_locked xilinx.com:ip:xlconstant:*
set_property CONFIG.CONST_VAL 1 [get_bd_cells clock_locked]
connect_bd_net [get_bd_pins clock_locked/dout] [get_bd_pins reset/dcm_locked]
foreach pin {ps7/M_AXI_GP0_ACLK ps7/S_AXI_HP0_ACLK cnn/aclk dma/s_axi_lite_aclk dma/m_axi_mm2s_aclk dma/m_axi_s2mm_aclk control/ACLK control/S00_ACLK control/M00_ACLK control/M01_ACLK memory/ACLK memory/S00_ACLK memory/S01_ACLK memory/M00_ACLK} {connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins $pin]}
foreach pin {cnn/aresetn dma/axi_resetn control/ARESETN control/S00_ARESETN control/M00_ARESETN control/M01_ARESETN memory/ARESETN memory/S00_ARESETN memory/S01_ARESETN memory/M00_ARESETN} {connect_bd_net [get_bd_pins reset/peripheral_aresetn] [get_bd_pins $pin]}
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] [get_bd_intf_pins control/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins control/M00_AXI] [get_bd_intf_pins cnn/s_axi]
connect_bd_intf_net [get_bd_intf_pins control/M01_AXI] [get_bd_intf_pins dma/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_MM2S] [get_bd_intf_pins memory/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM] [get_bd_intf_pins memory/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins memory/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP0]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins cnn/s_axis]
connect_bd_intf_net [get_bd_intf_pins cnn/m_axis] [get_bd_intf_pins dma/S_AXIS_S2MM]
# Polling software first; expose the portable core IRQ for later interrupt-driven use.
add_ip irq_concat xilinx.com:ip:xlconcat:*
set_property -dict [list CONFIG.NUM_PORTS 2 CONFIG.IN0_WIDTH 1 CONFIG.IN1_WIDTH 15] [get_bd_cells irq_concat]
add_ip irq_zero xilinx.com:ip:xlconstant:*
set_property -dict [list CONFIG.CONST_WIDTH 15 CONFIG.CONST_VAL 0] [get_bd_cells irq_zero]
connect_bd_net [get_bd_pins cnn/irq] [get_bd_pins irq_concat/In0]
connect_bd_net [get_bd_pins irq_zero/dout] [get_bd_pins irq_concat/In1]
connect_bd_net [get_bd_pins irq_concat/dout] [get_bd_pins ps7/IRQ_F2P]
assign_bd_address
set cnn_segment [get_bd_addr_segs -quiet ps7/Data/SEG_cnn_*]
if {[llength $cnn_segment] != 1} {error "Expected exactly one CNN control segment: $cnn_segment"}
set_property offset 0x43C00000 $cnn_segment
set_property range 256K $cnn_segment
set_property offset 0x40400000 [get_bd_addr_segs ps7/Data/SEG_dma_Reg]
validate_bd_design
save_bd_design
generate_target all [get_files system.bd]
set wrapper [make_wrapper -files [get_files system.bd] -top]
add_files -norecurse $wrapper
set_property top system_wrapper [current_fileset]
launch_runs impl_1 -to_step route_design -jobs 2
wait_on_run impl_1
if {[get_property STATUS [get_runs impl_1]] ne "route_design Complete!"} {error "Implementation failed: [get_property STATUS [get_runs impl_1]]"}
open_run impl_1
report_utilization -file $out/utilization.rpt
report_timing_summary -file $out/timing_routed.rpt
report_drc -file $out/drc.rpt
check_timing -verbose -file $out/check_timing.rpt
set paths [get_timing_paths -delay_type max -max_paths 1]
if {[llength $paths] && [get_property SLACK [lindex $paths 0]]<0} {error "Routed timing failed; do not release this bitstream"}
set paths [get_timing_paths -delay_type min -max_paths 1]
if {[llength $paths] && [get_property SLACK [lindex $paths 0]]<0} {error "Routed hold timing failed"}
if {[llength [get_drc_violations -quiet -filter {SEVERITY == "Error" || SEVERITY == "Critical Warning"}]]} {error "Critical DRC violations; inspect drc.rpt"}
close_design
launch_runs impl_1 -to_step write_bitstream -jobs 2
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {error "Bitstream generation failed"}
open_run impl_1
write_hw_platform -fixed -include_bit -force -file $out/ecg_zedboard.xsa
