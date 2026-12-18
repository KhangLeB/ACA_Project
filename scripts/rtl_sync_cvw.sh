#!/usr/bin/env bash
# Apply the project's CV-Wally changes (Project/rtl) to a CV-Wally checkout.
# Usage: rtl_sync_cvw.sh [CVW_DIR]   (default: ~/riscv-tools/cvw)
# Idempotent. Besides copying Project/rtl/{config,src} it
#   1. adds `XQNN_SUPPORTED = 0` to every stock config.vh that lacks it (derivlist overrides need the line), and
#   2. appends the derived synthesis config syn_sram_rv64gc_noAtomic_xqnn to config/derivlist.txt.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CVW="${1:-$HOME/riscv-tools/cvw}"
XQNN_LINE='localparam logic XQNN_SUPPORTED    = 0; // Xqnn custom extension (Xqmac8, Xqrequant)'

[ -d "$CVW/src" ] || { echo "CV-Wally checkout not found: $CVW" >&2; exit 1; }

for d in config src; do
    [ -d "$ROOT_DIR/rtl/$d" ] && cp -r "$ROOT_DIR/rtl/$d/." "$CVW/$d/"
done

for f in "$CVW"/config/*/config.vh; do
    grep -q XQNN_SUPPORTED "$f" || sed -i "/^localparam logic ZICOND_SUPPORTED/a $XQNN_LINE" "$f"
done

if ! grep -q syn_sram_rv64gc_noAtomic_xqnn "$CVW/config/derivlist.txt"; then
    printf '\n# Xqnn (Xqmac8/Xqrequant) variant of the synthesis reference configuration, for the B0-vs-X1 area/timing comparison\nderiv syn_sram_rv64gc_noAtomic_xqnn syn_sram_rv64gc_noAtomic\nXQNN_SUPPORTED      1\n' >> "$CVW/config/derivlist.txt"
fi

# Synthesis configs that match the evaluated core as closely as the course flow allows.
# syn_sram_rv64gc_noAtomic (the course reference) is NOT the core whose cycles were measured: it has no M extension,
# but has I/D caches, Zb*/Zk*/Zicond, a branch predictor and TLB entries.
# syn_sram_imc = that same (working) bus-based frame (BUS_SUPPORTED=1, so the core keeps its external ports; deriving
# from syn_sram_rv64i instead made IROM/DTIM the only memory, nothing drove them, and DC optimised the whole core
# away: "zero cell area") with M enabled and cache/Zb*/Zk*/Zcb/Zicbo*/Zicond/BPRED/TLB switched off = rv64imc.
if ! grep -q "deriv syn_sram_imc " "$CVW/config/derivlist.txt"; then
    cat >> "$CVW/config/derivlist.txt" <<'DERIV'

# Evaluated-core synthesis configs (rv64imc, no caches, no predictor; bus-based like the course reference)
deriv syn_sram_imc syn_sram_rv64gc_noAtomic
M_SUPPORTED         1
ZMMUL_SUPPORTED     1
ZICOND_SUPPORTED    0
ZBA_SUPPORTED       0
ZBB_SUPPORTED       0
ZBS_SUPPORTED       0
ZBC_SUPPORTED       0
ZBKB_SUPPORTED      0
ZBKC_SUPPORTED      0
ZBKX_SUPPORTED      0
ZKND_SUPPORTED      0
ZKNE_SUPPORTED      0
ZKNH_SUPPORTED      0
ZCB_SUPPORTED       0
ZICBOM_SUPPORTED    0
ZICBOZ_SUPPORTED    0
ZICBOP_SUPPORTED    0
ZICNTR_SUPPORTED    1
ZIHPM_SUPPORTED     1
COUNTERS            12'd13
ICACHE_SUPPORTED    0
DCACHE_SUPPORTED    0
ITLB_ENTRIES        32'd0
DTLB_ENTRIES        32'd0
BPRED_SUPPORTED     0
INSTR_CLASS_PRED    0
deriv syn_sram_imc_xqnn syn_sram_imc
XQNN_SUPPORTED      1
DERIV
fi
echo "Synced $ROOT_DIR/rtl -> $CVW"
