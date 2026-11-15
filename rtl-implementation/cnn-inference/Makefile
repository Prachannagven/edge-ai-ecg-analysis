ROOT := ../..
PYTHON ?= $(abspath $(ROOT)/training/.venv/bin/python)
VIVADO ?= /opt/Xilinx/2026.1/Vivado/bin/vivado
SIM_PYTHON ?= $(abspath build/sim-venv/bin/python)
RTL := rtl/cnn_config_pkg.sv rtl/axis_fifo.sv rtl/cnn_inference_core.sv rtl/cnn_inference_ip.sv
.PHONY: export lint sim test synth board clean firmware-data cocotb evaluate numeric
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
clean:
	@echo 'Generated files are under build/; remove selectively after inspecting them.'
