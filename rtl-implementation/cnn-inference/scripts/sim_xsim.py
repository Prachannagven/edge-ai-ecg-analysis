#!/usr/bin/env python3
"""Run the installed Vivado simulator directly, checking its regression marker."""
from pathlib import Path
import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin', type=Path, default=Path('/opt/Xilinx/2026.1/Vivado/bin'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    build = root / 'build/xsim'
    build.mkdir(parents=True, exist_ok=True)
    sources = [root / 'rtl' / name for name in
               ('cnn_config_pkg.sv', 'axis_fifo.sv', 'cnn_inference_core.sv', 'cnn_inference_ip.sv')]
    sources.insert(2, root.parent / 'qrs-complex' / 'rtl' / 'qrs_heart_rate.sv')
    commands = [
        [str(args.bin / 'xvlog'), '-sv', *map(str, sources), str(root / 'tb/test_xsim.sv')],
        [str(args.bin / 'xelab'), 'test_xsim', '-s', 'qat_sim'],
        [str(args.bin / 'xsim'), 'qat_sim', '-runall', '-testplusarg',
         f'FIXTURES={root.parents[1] / "golden"}'],
    ]
    for index, command in enumerate(commands):
        with (build / f'stage_{index}.log').open('w') as log:
            result = subprocess.run(command, cwd=build, stdout=log, stderr=subprocess.STDOUT)
        output = (build / f'stage_{index}.log').read_text()
        print(output, end='', flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
        if index == 2 and 'PASS XSim QAT regression' not in output:
            raise SystemExit('XSim did not reach the regression PASS marker')

if __name__ == '__main__':
    main()
