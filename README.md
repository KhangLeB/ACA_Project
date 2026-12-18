# Quantized NN Acceleration on RV64IMC

Term project: design and evaluate architectural extensions (packed INT8 MAC `Xqmac8` +
requantization instruction, plus optional memory/pipeline extensions) for accelerating
quantized neural-network inference on a bare-metal RV64IMC RISC-V core (CV-Wally).

**Midterm scope (submitted):** ISA-level evaluation only, via the Spike functional simulator (dynamic
instruction count / mix). **Final scope:** CV-Wally RTL implementation (Phase 6): cycle count, CPI and
speedup from the RTL (done, below), area and critical path from Synopsys DC on the course workstation
(done, below), plus one architecture extension (`Xqld8pi`: negative as first tried, positive at ISA level with repacked weights; Spike only, no RTL).

## Status

- [x] Toolchain setup — RV64IMC GCC (xPack prebuilt) + Spike (built from source) verified end-to-end
      via a bare-metal smoke test (see `scripts/build_and_run_smoke.sh`)
- [x] Phase 1 — Model selected (MobileNetV3-Large, real pretrained weights), one representative
      block (`features[3]`) quantized W8A8, exported to static C headers, golden reference
      generated (see `scripts/model_prep/`, `DESIGN.md`)
- [x] Phase 2 (partial) — Bare-metal INT8 kernels (pointwise conv, depthwise conv, requantization)
      implemented and verified bit-exact against the golden reference under Spike
      (`scripts/build_and_run_block3.sh`); more blocks/full model still TBD
- [x] Phase 3 — Spike workload profiling (`scripts/profile_phase3.sh`), top-3 bottlenecks
      identified: (1) scalar per-MAC overhead (GEMM kernels: ~7.6-8.7 instr/MAC, only 11-13% are the `mul` itself; depthwise/requantize ~18-20 instr/mul),
      (2) depthwise boundary-check branch overhead (28% branch vs 13-16% in the GEMM kernels, 20-23% in requantize/whole block), (3) unpacked
      byte-at-a-time loads with no reuse (12-26% of instructions) — see EXPERIMENTS.md 2026-09-12
- [x] Phase 4 — `Xqmac8` + `Xqrequant` designed, implemented as a real Spike extension
      (`src/spike_ext/xqnn.cc`, custom-0 opcode 0x0b), verified bit-exact (directed + randomized
      tests, `scripts/build_and_run_xqmac_insn.sh`). Measured dynamic-instruction reduction:
      conv1x1 (GEMM/FC) **4.13×** (970k→235k), requantize **1.55×**, depthwise B1 software split
      **1.21×** — meets the required ≥2× target. See `scripts/measure_phase4.sh`,
      `results/phase4_instruction_mix.csv`, EXPERIMENTS.md 2026-10-07.
- [x] Phase 5 — Midterm report + presentation (submitted)
- [x] Phase 6a — `Xqmac8` + `Xqrequant` in CV-Wally RTL (`rtl/`), verified on Verilator: 14,575-check
      RTL test, complete 56×56 block3 bit-exact vs the golden output for B0/B1/X1, cycle counts and
      stall counters (`scripts/rtl_run_all.sh`, `results/phase6_rtl_cycles.csv`, EXPERIMENTS.md
      2026-12-01). Complete block: **2.52×** fewer cycles than B0 (conv1x1 4.67×, requantize 2.06×).
- [x] Phase 6a+ — software-optimized kernels (B2 = scalar, X1o = with Xqmac8/Xqrequant): fused 1×1 layers, fused
      bias+requantize, register-resident depthwise, residual add, and an Xqmac8 depthwise kernel; bit-identical to the
      reference (Spike test + golden block3 on RTL). Complete block: B2 is **2.98×** and X1o **11.07×** faster than B0;
      the instruction extension alone is **3.72×** over the optimized scalar code (X1o vs B2). Design notes in
      DESIGN.md, numbers in EXPERIMENTS.md (2026-12-01, steps 2 and 3).
- [x] Phase 6b — area / critical path of the Xqnn core vs. the stock core with Synopsys DC on the
      course workstation, evaluated rv64imc core: **+12.5% area, +20.8% critical path** (Fmax 518 → 429 MHz) — see results below.
- [x] Phase 6c — architecture extension (X2) attempted: `Xqld8pi` post-increment load (custom-0
      `funct7=2`), designed, implemented (Spike extension + software model), verified bit-exact
      (`src/xqmac_test/main.c`). **Experiment A (negative)**: dropping it into the conv1x1 inner loop made
      the kernel +1.6% slower (extra pointer setup). **Experiment B (positive, Spike only)**: with weights repacked offline
      per 4-channel group (`conv1x1_pack_w4`), the weight-stream variant needs 93,186 instructions vs 105,952 for the
      shipped X1o kernel (−12.0%; −8.2% attributable to the instruction, the rest to repacking). Instruction counts
      only: **not implemented in the RTL** (needs a second register-file write port; area/Fmax cost unmeasured), so the
      cycle and hardware-cost evaluation is explicitly left as future work — see DESIGN.md "X2: Xqld8pi",
      EXPERIMENTS.md 2026-12-15 and 2026-12-17 (late), REPORT.md Section 8.
- [x] Final report — `REPORT.md` (full draft) + `report/main.tex` (IEEEtran conference, 6 pages, `report/main.pdf`). Still to do: author names, round-2 synthesis table, slides.
- [x] Full re-run on 2026-12-17: Spike + RTL numbers reproduced exactly (see REPORT.md §9); the Design Compiler
      numbers were measured on the course workstation (ws24) and are kept as measured.

## Model

MobileNetV3-Large (torchvision pretrained, real ImageNet weights, 5.48M params). First
bare-metal target: `features[3]` (InvertedResidual block, no SE). See [DESIGN.md](DESIGN.md).

## Repository structure

```
docs/         background notes and concept write-ups
experiments/  Spike run configs/scripts per configuration (B0/B1/X1/X2), raw logs
results/      processed metrics (CSV/tables) and plots
scripts/      quantization/export scripts, trace-parsing, Spike extension build, measurement, RTL flow
rtl/          CV-Wally changes: configs rv64imc/rv64imc_xq and the modified/new RTL files (Xqnn)
slides/       presentation slides (5-6min midterm talk)
src/          bare-metal C kernels, Spike ISA extension (spike_ext/), verification and RTL tests
DESIGN.md     Xqmac/requantization instruction semantics, encoding, rationale
EXPERIMENTS.md running lab notebook: date, config, command, metrics
AI_USAGE.md   disclosure of AI-assisted work
```

## Build & run — script, purpose, expected result

Toolchain: RV64IMC bare-metal GCC (xPack prebuilt `riscv-none-elf-gcc`) + Spike (built from source),
set up under WSL2 Ubuntu. See [docs/toolchain_setup.md](docs/toolchain_setup.md) for install steps.

**Running from a Linux/WSL shell already at the repo root:**
```bash
./scripts/build_and_run_smoke.sh
```

**Running from Windows PowerShell** (WSL2 Ubuntu installed, PowerShell's current directory is
already this repo's `Project` folder) — every script must be invoked through `wsl.exe`; WSL
inherits PowerShell's current directory, so no `cd` is needed:
```powershell
wsl -d Ubuntu -- bash -lc "./scripts/build_and_run_smoke.sh"
```
Replace `build_and_run_smoke.sh` with any script name from the table below; the same
`wsl -d Ubuntu -- bash -lc "./scripts/<name>.sh"` pattern runs all of them. All commands below are
written in this exact form since that is how this project was actually built and verified.

| # | Script | Full command (from Windows, via WSL) | Purpose | Expected result |
|---|---|---|---|---|
| 1 | `build_and_run_smoke.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/build_and_run_smoke.sh"` | Toolchain sanity check (minimal bare-metal ELF, M-extension multiply) | `Spike exit code: 0` |
| 2 | `build_and_run_block3.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/build_and_run_block3.sh"` | Build the scalar (B0) kernels at the **real 56×56** block size and compare every output byte against the Python golden reference | `Spike exit code: 0` (bit-exact match) |
| 3 | `build_and_run_xqmac.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/build_and_run_xqmac.sh"` | Verify the `Xqmac8`/`Xqrequant` **software model** (plain C, no custom opcode yet) against the scalar kernels: 5 directed + 3 saturation + randomized tests | `Spike exit code: 0` |
| 4 | `build_spike_ext.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/build_spike_ext.sh"` | Install `src/spike_ext/xqnn.cc` into the Spike source tree and rebuild Spike with the real `Xqmac8`/`Xqrequant` custom-0 instructions | ends with `Spike rebuilt with xqnn extension -> .../spike-install/bin/spike` |
| 5 | `build_and_run_xqmac_insn.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/build_and_run_xqmac_insn.sh"` | Same test suite as #3, but now emitting the **real** `.insn` custom instructions, executed by the Spike extension from #4 | `Spike exit code: 0` |
| 6 | `profile_phase3.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/profile_phase3.sh"` | B0 baseline instruction-mix profiling (load/store/alu/mul/branch) for 5 kernels at 8×8 spatial size | writes `results/phase3_instruction_mix.csv` (5 rows) |
| 7 | `measure_phase4.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/measure_phase4.sh"` | Spike instruction-mix comparison (adds the `custom` opcode category): B0 vs B1 vs X1 for conv1x1, requantize, depthwise, plus the improved B2/X1o kernels and the harness-setup baseline | writes `results/phase4_instruction_mix.csv` (20 rows incl. the X2 `Xqld8pi` experiments A and B, see tables below) |
| 8 | `rtl_run_all.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/rtl_run_all.sh"` | **CV-Wally RTL evaluation** (Verilator): builds `rv64imc` and `rv64imc_xq`, runs the Xqnn RTL test, the xqmac kernel test, the 8×8 kernel benchmarks and the full 56×56 block3 with golden comparison for B0/B1/B2/X1/X1o. Needs the CV-Wally checkout at `~/riscv-tools/cvw` and Verilator (`apt install verilator`); `--quick` skips the five full-block runs | prints PASS lines, exit code 0, writes `results/phase6_rtl_cycles.csv` (40 rows) |
| 9 | `rtl_run_test.sh` | `wsl -d Ubuntu -- bash -lc "CONFIG=rv64imc_xq ./scripts/rtl_run_test.sh src/xqnn_rtl_test/main.c xqnn_rtl"` | Build one bare-metal program and run it on the RTL (also used by #8) | `... succeeded.  Brilliant!!!` |
| 10 | `build_and_run_kernel_test.sh` | `wsl -d Ubuntu -- bash -lc "./scripts/build_and_run_kernel_test.sh"` | Randomized equivalence of the software-optimized kernels (B2 depthwise, fused bias+requantize, fused 1x1 layers, scalar and Xqnn versions) against the reference kernels under Spike (needs #4 first for the Xqnn build) | `scalar build: Spike exit code 0` and `Xqnn instruction build: Spike exit code 0` |

If PowerShell's current directory is NOT already the `Project` folder, `cd` into it first (or add
`cd '/mnt/<drive>/path/to/Project' &&` before `./scripts/...` inside the `bash -lc "..."` string).
Every script was re-run end-to-end on 2026-11-03 using exactly this invocation form; all 7
produced the expected result above with no deviation. Scripts 8-9 were run on 2026-12-01 in the same
form (exit code 0). **All of scripts 1-10 were re-run from scratch on 2026-12-17**: exit code 0, and both
`results/phase4_instruction_mix.csv` and `results/phase6_rtl_cycles.csv` were reproduced row for row. That re-run
exposed that `rtl_run_all.sh` had been failing since the X2 work (the RTL test executed `Xqld8pi`, which only
Spike implements); fixed with `-DXQNN_NO_LD8PI` for the RTL build of `src/xqmac_test/main.c`.
Tip: with a Windows Git-Bash/MSYS shell, quote paths that contain `VAR=/path` carefully (MSYS rewrites them);
PowerShell or a script file avoids the problem.

Note on scale: #2 runs the real 56×56 block size (correctness only). #6/#7 use a reduced 8×8
 spatial size with real channel counts, because logging every retired instruction (`--log-commits`)
 at the full 56×56 size is impractically slow; instruction *mix* (the % breakdown) is
 size-invariant for these fixed-trip-count loops, so the 8×8 numbers are a valid proxy — see
 EXPERIMENTS.md (2026-09-12 entry) for the full justification.

## Results summary (from `results/phase4_instruction_mix.csv`)

| Kernel | B0 (scalar) | X1/B1 (Xqmac8/Xqrequant/B1) | Reduction | Custom-instr retired |
|---|---:|---:|---:|---:|
| conv1x1 (GEMM/FC, 24→72ch) | 970,000 instr | 235,000 instr | **4.13×** | 13,824 `xqmac8` |
| requantize (72ch, per-channel) | 85,000 instr | 55,000 instr | **1.55×** | 4,608 `xqrequant` |
| depthwise (72ch, 3×3, B1 = software interior/border split, no new instruction) | 840,000 instr | 695,000 instr | **1.21×** | — |

conv1x1 meets the spec's required ≥×2 dynamic-instruction-reduction target for a major GEMM/FC
kernel. Full load/store/alu/multiply/custom breakdown: `results/phase4_instruction_mix.csv`.

Measurement note (found 2026-12-01): the raw `total` above is rounded up to a multiple of 5,000 because crt0 spins
on `j .` until Spike notices the exit; the `spin` and `total_net` columns separate that. Net of the spin loop
the same kernels are conv1x1 966,809 → 231,072 (**4.18×**), requantize 84,096 → 51,825 (**1.62×**), depthwise
838,092 → 692,370 (**1.21×**). Every row also contains the harness data fill (49,358 net instructions in the
`fill_only` row), so kernel-only counts are net minus that for rows that use the filled buffers.

Improved kernels on Spike (8×8, kernel-only = net − 49,358, same data layout as above):

| Kernel | Old | Improved | Reduction |
|---|---:|---:|---:|
| depthwise 72ch 3×3 (B1 → B2 scalar) | 643,012 | 174,045 | 3.69× |
| depthwise with Xqmac8 (B2 → `depthwise_conv3x3_xq`) | 174,045 | 66,928 | 2.60× |
| 1×1 layer fused with bias+requantize (B2 → X1o) | 445,787 | 105,952 | 4.21× |
| residual add, 1,536 elements (reference loop → `residual_add_requant`) | 56,473 | 30,400 | 1.86× |

These kernel-only counts agree with the RTL `minstret` of the same kernels (e.g. 105,952 vs 105,967).

## Results summary, CV-Wally RTL (from `results/phase6_rtl_cycles.csv`)

Cycle-accurate on the RTL (ideal 1-cycle memory, no caches, no branch predictor). Complete block3,
56×56, every variant reproduces the golden output byte for byte. B1 and X1 are the midterm kernels; B2 and
X1o apply the same software techniques (fused layers, register-resident depthwise) to the scalar and the
Xqnn code, so the instruction extension is measured against optimized software:

| Variant | Cycles | Instructions | CPI | Speedup vs B0 |
|---|---:|---:|---:|---:|
| B0 (scalar RV64IMC) | 176,082,316 | 142,846,308 | 1.233 | 1.00× |
| B1 (B0 + software depthwise split) | 166,860,704 | 130,912,170 | 1.275 | 1.06× |
| B2 (optimized scalar software) | 59,093,939 | 50,870,617 | 1.162 | 2.98× |
| X1 (Xqmac8 + Xqrequant + B1 depthwise) | 69,839,352 | 53,843,942 | 1.297 | 2.52× |
| X1m (Xqmac8 only, optimized software, scalar requantize) | 23,048,596 | 18,730,835 | 1.231 | 7.64× |
| X1o (Xqmac8 + Xqrequant + optimized software) | 15,903,974 | 13,971,880 | 1.138 | **11.07×** |

ISA gain against matching software: X1o vs B2 = **3.72×** (expand 4.60×, project 4.89×, depthwise 2.66×; the
residual add runs the same scalar code). The midterm X1 is slower than the optimized scalar B2 (0.85×), so the
midterm X1 vs B1 figures mixed software and ISA gains. Kernels at 8×8: conv1x1 1,139,164 → 243,804 cycles with X1
(4.67×); the fused 1×1 layer 519,209 (B2) → 123,016 (X1o) = 4.22×; depthwise 183,805 (B2) → 73,376 (Xqmac8) = 2.50×.
After X1o the cycles split: expand 34%, depthwise 27%, project 27%, residual add 12%; 12.1% of cycles are lost beyond
one per instruction (mostly taken-branch flushes, 0.36M store→load stalls). Area and Fmax are below; combining both
gives an effective (time-domain) speedup of 3.07× (2.73× per unit area) instead of the 3.72× cycle-only figure.

## Workstation synthesis (Phase 6b, done 2026-12-16 and 2026-12-18)

Followed `EDA_tool/scripts/Workstation_EDA_Tutorial.md` (course-provided). Clone CV-Wally and check out the
RTL base commit **before** applying the tutorial's file edits, then, up to and including the Design
Compiler setup of the tutorial, and with `WALLY` set as in the tutorial:
```
cd ~/cvw && git checkout c78e9d24a5eb6e825d63a83e1f2e94560d632db1   # the RTL base used here
# ... apply the tutorial's edits (.synopsys_dc.setup, synth.tcl, wrapperGen.py, Makefile, SRAM wrappers) ...
<copy Project/rtl and Project/scripts/rtl_sync_cvw.sh to the workstation>
bash rtl_sync_cvw.sh ~/cvw                 # applies the Xqnn RTL, adds the derived configs
rm -rf $WALLY/config/deriv; perl $WALLY/bin/derivgen.pl   # derivgen refuses to overwrite config/deriv
cd $WALLY/synthDC
# evaluated core (rv64imc, no caches): main result
make synth DESIGN=wallypipelinedcore CONFIG=syn_sram_imc      TECH=saed32psyn FREQ=1000 USESRAM=1 MAXOPT=1 SAIFPOWER=0
make synth DESIGN=wallypipelinedcore CONFIG=syn_sram_imc_xqnn TECH=saed32psyn FREQ=1000 USESRAM=1 MAXOPT=1 SAIFPOWER=0
# course reference core (has caches, no M): secondary
make synth DESIGN=wallypipelinedcore CONFIG=syn_sram_rv64gc_noAtomic      TECH=saed32psyn FREQ=1000 USESRAM=1 MAXOPT=1 SAIFPOWER=0
make synth DESIGN=wallypipelinedcore CONFIG=syn_sram_rv64gc_noAtomic_xqnn TECH=saed32psyn FREQ=1000 USESRAM=1 MAXOPT=1 SAIFPOWER=0
```
Each run takes 1–3.5 h; start it with `nohup`/`tmux` (an SSH disconnect kills it). Reports are in `runs/<run>/reports/`; raw
copies are in `results/synth/` (`round2/` main pair, `old_pair/` reference pair, see `results/synth/README.md`).

**Results** (SAED32 RVT, 1000 MHz target; all runs violate the 1 GHz constraint, so Fmax is read from the reported
critical path):

| Configuration | Total cell area ($\mu m^2$) | Critical path (ns) | Fmax |
|---|---:|---:|---:|
| **rv64imc, stock** | 163,562.50 | 1.931079 | ≈518 MHz |
| **rv64imc + Xqnn** | 183,956.04 | 2.333359 | ≈429 MHz |
| Delta | **+20,393.53 (+12.47%)** | +0.402 ns (+20.8%) | −17.2% |
| reference core, stock | 3,381,216.58 | 1.968328 | ≈508 MHz |
| reference core + Xqnn | 3,390,499.70 | 2.379758 | ≈420 MHz |
| Delta | +9,283.12 (+0.27%) | +0.411 ns (+20.9%) | −17.3% |

On the evaluated core the two custom instructions cost +12.5% area (+19.9k µm² combinational, +65 flops) and their
single-cycle Execute-stage datapaths (`xqmac8`'s 8-lane MAC tree, `xqrequant`'s multiply/round/shift/saturate) become the
new critical path (the Xqnn path shows a 5-deep full-adder chain, the stock path none), cutting Fmax by about a sixth. The
3.72× cycle speedup (REPORT.md 6.2) becomes **3.07×** in time and **2.73×** per unit area (3.30× in cycles). The
reference core shows the same +20.9% timing cost; its +0.27% area is only small because caches dominate its area.
Caveat: the synthesis frame is bus-based with caches off, not the on-chip IROM/DTIM of the Verilator runs.
The obvious first attempt, `syn_rv64imc` (derived from `syn_rv64i`, IROM/DTIM, `USESRAM=0`), synthesizes to an
empty design ("zero cell area": nothing drives the memories); the shipped `syn_sram_imc` derives from the working course frame.

## Reference

Project spec: [rv64imc_quantized_nn_term_project.md](rv64imc_quantized_nn_term_project.md)

Incremental evaluation (Xqmac8 first, then Xqrequant): B2 59.09 M → X1m 23.05 M (2.56×) → X1o 15.90 M (a further 1.45×); see REPORT.md 6.2.
