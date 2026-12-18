#!/usr/bin/env bash
# Build a bare-metal test for CV-Wally and run it on the Verilator model.
# Usage: rtl_run_test.sh <main.c> <name> [extra gcc flags, e.g. -DXQMAC_USE_INSN] [-- extra Vtestbench plusargs]
# The ELF goes to $ARTIFACTS/<name>.elf; pass/fail = tohost store (1 = pass), exit code 0 on pass.
# Env: CONFIG (default rv64imc), WALLY (default ~/riscv-tools/cvw), EXTRA_SRC (colon-separated extra .c files).
set -euo pipefail

MAIN_C="$1"; NAME="$2"; shift 2
GCC_FLAGS=(); SIM_ARGS=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--" ]; then shift; SIM_ARGS=("$@"); break; fi
    GCC_FLAGS+=("$1"); shift
done

CONFIG="${CONFIG:-rv64imc}"
export WALLY="${WALLY:-$HOME/riscv-tools/cvw}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"
ARTIFACTS="${ARTIFACTS:-$HOME/riscv-tools/artifacts/wally}"
GCC="$HOME/riscv-tools/xpack-riscv-none-elf-gcc-14.2.0-3/bin/riscv-none-elf-gcc"
VSIM="$WALLY/sim/verilator/wkdir/${CONFIG}_testbench/Vtestbench"
ELF="$ARTIFACTS/$NAME.elf"

mkdir -p "$ARTIFACTS"
IFS=: read -r -a EXTRA <<< "${EXTRA_SRC:-}"

"$GCC" -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -Wall -O2 \
    -fno-section-anchors -fno-builtin -fno-tree-loop-distribute-patterns \
    -nostdlib -nostartfiles -Wl,--no-warn-rwx-segments -I "$SRC_DIR" \
    -T "$SRC_DIR/common/link_wally.ld" \
    "${GCC_FLAGS[@]}" \
    "$SRC_DIR/common/crt0.S" "$MAIN_C" "${EXTRA[@]}" \
    -o "$ELF"

python3 "$ROOT_DIR/scripts/elf2memfile.py" "$ELF"

cd "$WALLY/sim/verilator"
mkdir -p logs
"$VSIM" +ElfFile="$ELF" "${SIM_ARGS[@]}" 2>&1 | tee "$ARTIFACTS/$NAME.log" | tail -n 25
grep -q "succeeded" "$ARTIFACTS/$NAME.log"
