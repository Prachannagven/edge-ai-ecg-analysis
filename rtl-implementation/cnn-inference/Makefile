ROOT := ../..
PYTHON ?= $(abspath $(ROOT)/training/.venv/bin/python)
VIVADO ?= bash scripts/vivado2026.sh
SIM_PYTHON ?= $(abspath build/sim-venv/bin/python)
RTL := rtl/cnn_config_pkg.sv rtl/axis_fifo.sv ../qrs-complex/rtl/qrs_heart_rate.sv rtl/cnn_inference_core.sv rtl/cnn_inference_ip.sv
.PHONY: export lint sim test synth board board-resume reports-zedboard clean firmware-data firmware board-package cocotb evaluate numeric
numeric: build/numeric/Vnumeric_unit
	$<
build/numeric/Vnumeric_unit: rtl/cnn_config_pkg.sv tb/numeric_unit.sv tb/numeric.cpp
	mkdir -p build/numeric
	verilator --cc --exe --build -j 4 --top-module numeric_unit --Mdir build/numeric rtl/cnn_config_pkg.sv tb/numeric_unit.sv $(abspath tb/numeric.cpp)
cocotb:
	$(SIM_PYTHON) tb/run_cocotb.py
evaluate:
	$(PYTHON) model/evaluate_ptq.py
firmware-data:
	$(PYTHON) model/generate_firmware_data.py
firmware: firmware-data
	XILINX_VITIS=/opt/Xilinx/2026.1/Vitis XILINX_VITIS_DATA_DIR="$(CURDIR)/build/vitis-data" /opt/Xilinx/2026.1/Vitis/bin/vitis -s scripts/build_firmware.py
board-package: firmware
	$(PYTHON) scripts/package_zedboard.py
export:
	$(PYTHON) model/export_ptq.py
xsim:
	$(PYTHON) scripts/sim_xsim.py
lint:
	verilator --lint-only --timing --top-module cnn_inference_ip $(RTL)
build/sim/Vcnn_inference_ip: $(RTL) tb/regression.cpp
	mkdir -p build/sim
	verilator --cc --exe --build -j 4 -DCNN_SIM --top-module cnn_inference_ip --Mdir build/sim $(RTL) $(abspath tb/regression.cpp)
sim: build/sim/Vcnn_inference_ip
	$< $(ROOT)/golden
test: firmware-data
	$(PYTHON) -m unittest discover -s tests -v
synth:
	mkdir -p build
	$(VIVADO) -mode batch -nojournal -log build/synth.log -source scripts/synth_ooc.tcl
board:
	mkdir -p build
	$(VIVADO) -mode batch -nojournal -log build/board.log -source scripts/build_zedboard.tcl
board-resume:
	$(VIVADO) -mode batch -nojournal -log build/board-resume.log -source scripts/finish_zedboard.tcl
reports-zedboard:
	$(VIVADO) -mode batch -nojournal -log build/reports-zedboard.log -source scripts/report_zedboard.tcl
clean:
	@echo 'Generated files are under build/; remove selectively after inspecting them.'
