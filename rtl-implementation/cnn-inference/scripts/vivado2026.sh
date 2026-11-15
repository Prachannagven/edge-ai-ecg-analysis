#!/usr/bin/env bash
# Match the user's vivado2026 environment for batch builds.
set -e
source /opt/Xilinx/2026.1/Vivado/settings64.sh
export LD_LIBRARY_PATH=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v Xilinx | grep -v Vitis | paste -sd:)
exec /opt/Xilinx/2026.1/Vivado/bin/vivado "$@"
