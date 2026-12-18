#!/usr/bin/env bash
# Phase 6 end-to-end driver for the CV-Wally RTL evaluation (Verilator, no workstation needed).
#   1. generate configs, apply Project/rtl to the CV-Wally checkout, build rv64imc (B0/B1) and rv64imc_xq (X1)
#   2. functional verification: Xqnn RTL test (directed/random/hazard), xqmac kernel test with the real instructions
#   3. cycle benchmarks: 8x8 kernels (conv1x1, requantize, depthwise) and the complete 56x56 block3 with the
#      golden-output comparison, for B0, B1, B2 (optimized software), X1 and X1o (X1 + optimized software)
#   4. write results/phase6_rtl_cycles.csv
# Exit code 0 only if every functional check and every golden comparison passed.
# Usage: rtl_run_all.sh [--quick]    (--quick skips the three full-block runs, ~10 min total otherwise)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(cd .. && pwd)"
K="$ROOT/src/kernels/kernels.c"
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1

# A full run must not pick up logs of an older run (rtl_collect_results.py reads every <name>.log it finds);
# --quick keeps the old block3 logs because it does not regenerate them.
if [ "$QUICK" = 0 ]; then rm -f "${ARTIFACTS:-$HOME/riscv-tools/artifacts/wally}"/*.log; fi

./rtl_gen_configs.sh
./rtl_sync_cvw.sh > /dev/null
for c in rv64imc rv64imc_xq; do
    echo "== build $c"
    ./rtl_build_verilator.sh "$c" > /dev/null
done

echo "== Xqnn RTL test (rv64imc_xq)"
CONFIG=rv64imc_xq ./rtl_run_test.sh "$ROOT/src/xqnn_rtl_test/main.c" xqnn_rtl | grep -E "XQNN-RTL|FAIL|succeeded|failed"
echo "== xqmac kernel test, scalar model on rv64imc (B0 core)"
EXTRA_SRC="$K" CONFIG=rv64imc ./rtl_run_test.sh "$ROOT/src/xqmac_test/main.c" xqmac_b0 | grep -E "succeeded|failed"
echo "== xqmac kernel test, real instructions on rv64imc_xq"
EXTRA_SRC="$K" CONFIG=rv64imc_xq ./rtl_run_test.sh "$ROOT/src/xqmac_test/main.c" xqmac_x1 -DXQMAC_USE_INSN -DXQNN_NO_LD8PI | grep -E "succeeded|failed"
echo "== B2 depthwise / fused bias+requantize equivalence test (rv64imc, rv64imc_xq)"
EXTRA_SRC="$K" CONFIG=rv64imc ./rtl_run_test.sh "$ROOT/src/kernel_test/main.c" kerneltest_b0 | grep -E "succeeded|failed"
EXTRA_SRC="$K" CONFIG=rv64imc_xq ./rtl_run_test.sh "$ROOT/src/kernel_test/main.c" kerneltest_x1 -DXQMAC_USE_INSN | grep -E "succeeded|failed"

echo "== 8x8 kernel benchmarks"
EXTRA_SRC="$K" CONFIG=rv64imc ./rtl_run_test.sh "$ROOT/src/wally_bench/main.c" bench_b0 | grep -E "BENCH|succeeded|failed"
EXTRA_SRC="$K" CONFIG=rv64imc_xq ./rtl_run_test.sh "$ROOT/src/wally_bench/main.c" bench_x1 -DXQMAC_USE_INSN | grep -E "BENCH|succeeded|failed"

if [ "$QUICK" = 0 ]; then
    M="$ROOT/src/block3_test/main.c"
    echo "== full block3 (56x56, golden compare)"
    EXTRA_SRC="$K" CONFIG=rv64imc ./rtl_run_test.sh "$M" block3_b0 -DWALLY_PERF | grep -E "STAGE|succeeded|failed"
    EXTRA_SRC="$K" CONFIG=rv64imc ./rtl_run_test.sh "$M" block3_b1 -DWALLY_PERF -DBLOCK3_B1 | grep -E "STAGE|succeeded|failed"
    EXTRA_SRC="$K" CONFIG=rv64imc ./rtl_run_test.sh "$M" block3_b2 -DWALLY_PERF -DBLOCK3_B2 | grep -E "STAGE|succeeded|failed"
    EXTRA_SRC="$K" CONFIG=rv64imc_xq ./rtl_run_test.sh "$M" block3_x1 -DWALLY_PERF -DBLOCK3_X1 -DXQMAC_USE_INSN | grep -E "STAGE|succeeded|failed"
    EXTRA_SRC="$K" CONFIG=rv64imc_xq ./rtl_run_test.sh "$M" block3_x1o -DWALLY_PERF -DBLOCK3_X1O -DXQMAC_USE_INSN | grep -E "STAGE|succeeded|failed"
    # incremental evaluation: Xqmac8 only (scalar requantize), same optimized software as X1o
    EXTRA_SRC="$K" CONFIG=rv64imc_xq ./rtl_run_test.sh "$M" block3_x1m -DWALLY_PERF -DBLOCK3_X1M -DXQ_MACONLY -DXQMAC_USE_INSN | grep -E "STAGE|succeeded|failed"
fi

python3 rtl_collect_results.py
