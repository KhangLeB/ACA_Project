#!/usr/bin/env bash
# Compile a CV-Wally configuration with Verilator (no wsim/uv needed).
# Usage: rtl_build_verilator.sh [CONFIG] [CVW_DIR]   (defaults: rv64imc, ~/riscv-tools/cvw)
# JOBS defaults to 3: the WSL VM has ~3.7 GB RAM.
set -euo pipefail

CONFIG="${1:-rv64imc}"
export WALLY="${2:-$HOME/riscv-tools/cvw}"
JOBS="${JOBS:-3}"

make -C "$WALLY/sim/verilator" WALLYCONF="$CONFIG" TESTBENCH=testbench JOBS="$JOBS" 2>&1 | tail -n 40
ls -l "$WALLY/sim/verilator/wkdir/${CONFIG}_testbench/Vtestbench"
