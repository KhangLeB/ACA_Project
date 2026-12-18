#!/usr/bin/env bash
# Randomized equivalence test of the software-optimized kernels (B2 depthwise, fused bias+requantize)
# against the reference kernels, under Spike: once with the scalar/C-model build, once with the real
# Xqmac8/Xqrequant instructions (-DXQMAC_USE_INSN, needs scripts/build_spike_ext.sh first). Exit 0 = identical.
# zicclsm lets Spike run the misaligned weight-row loads of the odd c_in test shapes instead of trapping.
set -euo pipefail

TOOLCHAIN_BIN="$HOME/riscv-tools/xpack-riscv-none-elf-gcc-14.2.0-3/bin"
SPIKE="$HOME/riscv-tools/spike-install/bin/spike"
GCC="$TOOLCHAIN_BIN/riscv-none-elf-gcc"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT_DIR/src"

build() { # $1 = output ELF, rest = extra gcc flags
    local out="$1"; shift
    "$GCC" -march=rv64imc -mabi=lp64 -mcmodel=medany -Wall -O2 \
        -fno-section-anchors -fno-builtin -fno-tree-loop-distribute-patterns \
        -nostdlib -nostartfiles -Wl,--no-warn-rwx-segments -DTEST_MISALIGNED "$@" \
        -I "$SRC_DIR" -T "$SRC_DIR/common/link.ld" \
        "$SRC_DIR/common/crt0.S" "$SRC_DIR/kernels/kernels.c" "$SRC_DIR/kernel_test/main.c" -o "$out"
}

build "$SRC_DIR/kernel_test/kernel_test.elf"
"$SPIKE" --isa=rv64imc_zicclsm "$SRC_DIR/kernel_test/kernel_test.elf"
echo "scalar build: Spike exit code 0"

build "$SRC_DIR/kernel_test/kernel_test_insn.elf" -DXQMAC_USE_INSN
"$SPIKE" --isa=rv64imc_zicclsm --extension=xqnn "$SRC_DIR/kernel_test/kernel_test_insn.elf"
echo "Xqnn instruction build: Spike exit code 0"

# Incremental variant: Xqmac8 only, scalar requantization in the fused 1x1 kernel (-DXQ_MACONLY).
build "$SRC_DIR/kernel_test/kernel_test_macsonly.elf" -DXQMAC_USE_INSN -DXQ_MACONLY
"$SPIKE" --isa=rv64imc_zicclsm --extension=xqnn "$SRC_DIR/kernel_test/kernel_test_macsonly.elf"
echo "XQ_MACONLY build (Xqmac8 without Xqrequant): Spike exit code 0"

# X2 experiment B (repacked weights, Xqld8pi): all three XQ_PK_MODE variants must match the reference too.
for mode in 1 2 3; do
    build "$SRC_DIR/kernel_test/kernel_test_pk$mode.elf" -DXQMAC_USE_INSN -DXQ_PK_MODE=$mode
    "$SPIKE" --isa=rv64imc_zicclsm --extension=xqnn "$SRC_DIR/kernel_test/kernel_test_pk$mode.elf"
    echo "XQ_PK_MODE=$mode (repacked weights): Spike exit code 0"
done
