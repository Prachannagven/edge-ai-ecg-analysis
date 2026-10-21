#!/usr/bin/env python3
from pathlib import Path
import sys
from cocotb_tools.runner import get_runner
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'tb'))
r=get_runner('verilator')
r.build(sources=[P/'rtl'/f for f in ['cnn_config_pkg.sv','axis_fifo.sv','cnn_inference_core.sv','cnn_inference_ip.sv']],
        hdl_toplevel='cnn_inference_ip',build_dir=P/'build/cocotb',build_args=['-Wno-fatal'])
r.test(hdl_toplevel='cnn_inference_ip',test_module='test_cocotb',test_dir=P/'tb')
