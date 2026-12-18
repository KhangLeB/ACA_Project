#!/usr/bin/env bash
# Regenerate the project's CV-Wally configs under Project/rtl/config from the stock rv64i config:
#   rv64imc    = rv64i + M, C, Zicsr, Zicntr/Zihpm counters      (B0 / B1 hardware baseline)
#   rv64imc_xq = rv64imc + Xqnn (Xqmac8, Xqrequant)               (X1 hardware)
# ZICCLSM stays off: Wally only supports hardware misaligned access together with a D-cache.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CVW="${1:-$HOME/riscv-tools/cvw}"
OUT="$ROOT_DIR/rtl/config"
XQNN_LINE='localparam logic XQNN_SUPPORTED    = 0; // Xqnn custom extension (Xqmac8, Xqrequant)'

mkdir -p "$OUT/rv64imc" "$OUT/rv64imc_xq"
sed -E \
  -e 's/^(localparam logic ZICSR_SUPPORTED +=) 0/\1 1/' \
  -e 's/^(localparam logic M_SUPPORTED +=) 0/\1 1/' \
  -e 's/^(localparam logic ZMMUL_SUPPORTED =) 0/\1 1/' \
  -e 's/^(localparam logic ZCA_SUPPORTED =) 0/\1 1/' \
  -e 's/^(localparam logic ZICNTR_SUPPORTED =) 0/\1 1/' \
  -e 's/^(localparam logic ZIHPM_SUPPORTED +=) 0/\1 1/' \
  -e "s/^localparam COUNTERS = 12'd3;/localparam COUNTERS = 12'd13; \/\/ mcycle, time, minstret, mhpmcounter3-12 (12 = store stalls)/" \
  "$CVW/config/rv64i/config.vh" > "$OUT/rv64imc/config.vh"
grep -q XQNN_SUPPORTED "$OUT/rv64imc/config.vh" || \
  sed -i "/^localparam logic ZICOND_SUPPORTED/a $XQNN_LINE" "$OUT/rv64imc/config.vh"

sed -E 's/^(localparam logic XQNN_SUPPORTED +=) 0/\1 1/' "$OUT/rv64imc/config.vh" > "$OUT/rv64imc_xq/config.vh"
echo "Generated $OUT/rv64imc and $OUT/rv64imc_xq"
