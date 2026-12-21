# Synthesis evidence (Synopsys DC X-2025.06, SAED32 RVT, ws24, 1 GHz constraint, MAXOPT=1, USESRAM=1)

`old_pair/` = raw reports copied from ws24 (`runs/*/reports`, `synth.out`).
Runs that produced the numbers used in the report:

| Config | Run dir (2026-12-16) | Total cell area (um^2) | Crit. path (ns) | Slack (ns) | Leaf cells |
|---|---|---|---|---|---|
| syn_sram_rv64gc_noAtomic (stock) | ...15-36 | 3,381,216.583887 | 1.968328 | -0.994830 | 114,124 |
| syn_sram_rv64gc_noAtomic_xqnn    | ...23-55 | 3,390,499.702759 | 2.379758 | -1.410340 | 118,685 |

Delta: area +9,283.12 um^2 (+0.27%), crit. path +20.9%, Fmax 508 -> 420 MHz, leaf cells +4.0%.
Failed runs were not kept: 2026-12-02 and 2026-12-16 20:16 (48-byte empty reports) and 2026-12-17 21:58 (killed by an SSH disconnect during retiming). Raw `synth.out` logs are not committed (.gitignore) because they contain the account name.

## Round 2 (2026-12-18): evaluated core rv64imc, `round2/`

`syn_sram_imc` / `syn_sram_imc_xqnn` = rv64imc (M, Zca, Zicntr/Zihpm, no I/D caches, no branch predictor, no TLB) on the
course's bus-based frame, same flow settings (`USESRAM=1 MAXOPT=1 FREQ=1000`). Runs `...2026-12-18-09-21__c78e9d2`.

| Config | Total cell area (um^2) | Comb. | Seq. | Crit. path (ns) | Slack (ns) | Leaf cells | Seq. cells |
|---|---|---|---|---|---|---|---|
| syn_sram_imc      | 163,562.504565 | 126,046.78 | 37,515.72 | 1.931079 | -0.962058 | 54,620 | 5,588 |
| syn_sram_imc_xqnn | 183,956.035652 | 145,950.32 | 38,005.71 | 2.333359 | -1.362041 | 61,227 | 5,653 |

Delta: area +20,393.53 um^2 (+12.47%), crit. path +20.8%, Fmax 517.8 -> 428.6 MHz (-17.2%), leaf cells +12.1%.
Time-adjusted speedup X1/B1 (CSV labels X1o/B2) = 3.7157 x 1.931079/2.333359 = 3.075; per area 3.30 (cycles) / 2.73 (time).
Macro area is 0 in both. The Xqnn critical path has 5 consecutive FADD cells (multiplier tree); the stock path has none.
(`syn_rv64imc`, derived from `syn_rv64i` with IROM/DTIM, synthesized to an empty design - "zero cell area" - and is not kept.)
