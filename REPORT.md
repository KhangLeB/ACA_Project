# Quantized Neural-Network Acceleration on RV64IMC: Xqmac8 and Xqrequant

**Term Project — Final Report (Phase 6)**
**Scope:** ISA design (Spike), CV-Wally RTL implementation, software optimization, quantitative evaluation.
**Status note:** all planned phases are done, including Phase 6b (Design Compiler area/Fmax on the course
workstation) and Phase 6c (the extra architectural extension, "X2" = `Xqld8pi`: a negative first attempt, then a
positive ISA-level result with repacked weights; evaluated on Spike only, not implemented in the RTL).
**Verification status (re-run 2026-12-17):** every Spike and CV-Wally RTL number below was regenerated from
scratch with the scripts in `scripts/` and matched `results/*.csv` exactly (all block3 variants byte-exact
vs. the golden output). The Design Compiler numbers in §6.3 were measured by the team on the course workstation
(ws24, Synopsys DC X-2025.06, SAED32 RVT; commands in README "Workstation synthesis"); that flow cannot run on the
local Windows/WSL machine, so it was not repeated in this audit and the numbers are kept as measured
(see EXPERIMENTS.md 2026-12-17).

**Configuration names (as required by the project spec).** B0 = baseline RV64IMC (naive scalar kernels);
B1 = software-optimized RV64IMC; X1 = B1's software + `xqmac8` + `xqrequant`; X1⁻ = X1 without `xqrequant`
(incremental step); X2 = X1 + `xqld8pi` (Spike only). "Midterm split" and "midterm Xq" are the midterm kernels
(depthwise border split; plain kernels with the instructions), kept only for kernel-level rows. In the scripts and
CSV files the same configurations are labelled: B1 = `B2`, X1 = `X1o`, X1⁻ = `X1m`, midterm split = `B1`,
midterm Xq = `X1`.

## 1. Workload and Quantization

The target workload is `features[3]` of MobileNetV3-Large (real ImageNet weights, torchvision): an
inverted-residual block — expand 1×1 conv (24→72 channels) → depthwise 3×3 conv (72 channels) → project
1×1 conv (72→24) → residual add, at the real 56×56 spatial size. The model is quantized W8A8, TFLite-style:
weights INT8 symmetric per-output-channel (zero-point 0), activations INT8 asymmetric per-tensor,
requantization = accumulate in int32 → fixed-point multiply → round → shift → add zero-point → saturate.
A Python reference produces golden integer outputs used to check every kernel bit-exact, in both Spike and
the RTL.

## 2. Bottleneck Analysis (Phase 3)

Spike `--log-commits` traces, cross-referenced against `objdump` disassembly and classified into
load/store/ALU/multiply/branch, showed three bottlenecks in the naive scalar baseline (B0). Per-kernel figures
(8×8 proxy size, spin-loop corrected, `results/phase3_instruction_mix.csv`):

| Kernel | `mul` share | instr / `mul` | branch share | load share |
|---|---:|---:|---:|---:|
| gemm32 | 13.1% | 7.6 | 16.3% | 26.2% |
| conv1×1 (GEMM) | 11.4% | 8.7 | 13.3% | 22.9% |
| depthwise 3×3 | 4.9% | 20.2 | **28.0%** | 12.0% |
| requantize | 5.5% | 18.2 | 23.2% | 16.4% |
| whole block | 8.3% | 12.0 | 20.1% | 18.1% |

1. In the GEMM-type kernels only 11–13% of retired instructions are the actual `mul` and 7.6–8.7 instructions
   retire per useful multiply (sign-extension, zero-point subtraction, address computation). Depthwise and
   requantize are worse (18–20 instructions per `mul`); across the whole block it is 12.
   *(An earlier draft stated "11–13% / 7–9" for all kernels; that only holds for the GEMM kernels.)*
2. Depthwise 3×3 has the highest branch share, 28.0% of its instructions, from per-tap boundary-check branches
   that the naive kernel evaluates even for interior pixels. The GEMM kernels sit at 13–16%, but requantize
   (23%) and the whole block (20%) are also branch-heavy, so this is the largest, not the only, branch hot spot.
3. 12–26% of instructions are unpacked byte-at-a-time loads with no reuse across output channels (26% in
   gemm32, 23% in conv1×1).

These three findings directly motivated the two custom instructions below.

## 3. ISA Design

**`Xqmac8`** (custom-0, `funct3=111`, `funct7=0`): `rd = rd + Σ rs1[i]·rs2[i]` over 8 signed INT8 lanes
packed in two 64-bit GPRs, 32-bit read-modify-write accumulator in `rd`. The activation zero-point is
folded out algebraically (`Σ(a-z)w = Σaw - z·Σw`, weights are symmetric so only the activation term needs
correction), so operands stay true INT8 without widening. `conv1x1_xqmac` gathers each pixel's `c_in`
activations into a contiguous buffer once and reuses it across all output channels, so both operands feed
packed 64-bit loads.

**`Xqrequant`** (custom-0, `funct3=111`, `funct7=1`): fuses accumulate→multiply→round→shift→zero-point→
saturate into one instruction. Purpose: after the multiply-accumulates every output holds an int32 accumulator,
and the next layer needs INT8; in scalar code this conversion costs 19.2 instructions and 27.2 cycles per output
element on the RTL (Section 6.2), with `xqrequant` 11.2 and 13.2. `rs1[31:0]` is the int32 accumulator; `rs2` packs `q_fixed[31:0]`,
`shift[39:32]`, `zero_point[47:40]`, `relu[48]`. Supported range `31-shift ∈ [1,62]` (all block3 channels
use 35–42). Both instructions are specified first as plain C functions (`src/kernels/xqmac.h`), then as a
real Spike ROCC-style extension (`src/spike_ext/xqnn.cc`), then as CV-Wally RTL (below) — each level
checked bit-exact against the previous one.

## 4. CV-Wally RTL Implementation (Phase 6a)

Implemented in the 5-stage in-order Wally core (`rtl/src/ieu/xqnn.sv`, plus edits to `controller.sv`,
`datapath.sv`, `ieu.sv`, `regfile.sv`, `cvw.sv`), gated by a config flag `XQNN_SUPPORTED` (0 = stock core,
cycle-identical to baseline). Both instructions execute combinationally in the Execute stage. A
standard R-type instruction reads two registers, so the register file has two read ports; `xqmac8` reads three
(`rs1` = 8 activations, `rs2` = 8 weights, and the old `rd` = the running sum it adds to). The read-modify-write
accumulator therefore needs a **third register-file read port** (`a4 = rd`), which is the main hardware cost of
this design versus a dedicated accumulator register (no third port, but new architectural state, extra
instructions to clear/move it and a kernel rewrite) or a second-cycle read of `rd` (a stall on every `xqmac8`);
`xqrequant` reads only two registers. The third port gets its own forwarding mux
(`ForwardCE`, from M/W) and its own load-use stall check (`MatchDE` also compares `RdD` against a decoded
`xqmac8`'s accumulator). Base commit: `openhwgroup/cvw` `c78e9d24a5eb6e825d63a83e1f2e94560d632db1`.

**Verification:** `src/xqnn_rtl_test/main.c` — 14,575 directed + randomized checks (accumulator chains,
aliased registers, `x0`, flushed wrong-path instructions) against an independent scalar reference,
mutation-checked (disabling forwarding/stall/sign-extension/rounding individually makes the test fail).
The complete 56×56 block3 reproduces the Python golden output byte-for-byte for every variant below.

**Confirmed risk (Phase 6b synthesis, Section 6.3):** the `xqrequant` path (32×32 multiply + 64-bit add +
shift + clamp) and the `xqmac8` path (8 multipliers + adder tree) both live in the single-cycle Execute
stage. Synthesis is consistent with this: the critical path is 20.8% longer than the stock core and contains a
multiplier-tree full-adder chain, although the retimed register names do not identify which instruction it belongs to. The documented fallback, not implemented here, is a two-cycle `xqrequant` reusing the existing MDU
stall mechanism.

## 5. Software Optimization and Fair Comparison

The midterm kernels (midterm split: depthwise interior/border split, no new instruction; midterm Xq: + Xqmac8/Xqrequant) only
gave only 1.06× (split) and 2.52× (Xq) over the scalar baseline B0 on the complete block (RTL cycles; the split's 1.21× is the
instruction reduction of the depthwise kernel alone on Spike), because the split only removed branches and left the inner loops
naive. To isolate the ISA's real contribution, the same optimization techniques (register-resident
windows, loop unrolling, kernel fusion, activation gathering) were applied to **both** the scalar code (B1)
and the Xqnn code (X1), so the instruction extension is measured against an equally optimized baseline:
- `depthwise_conv3x3_int_b2` / `..._xq`: zero-point folded into the padding value (so out-of-bounds taps
  read as the zero-point for free, no per-tap branch), 3× pixel unroll; the Xqmac8 version computes one
  kernel row per `xqmac8` (3 taps in lanes 0–2, zero-padded lanes 3–7), built from byte shifts of 8-byte
  aligned rows (needs `w_dim % 8 == 0`, else it falls back to the B1 kernel).
- `conv1x1_int_requant` / `conv1x1_xqmac_requant`: the whole 1×1 layer (conv + bias + requantize) fused
  into one pass with no intermediate int32 buffer; 4 output channels × 2 pixels per inner iteration;
  `xqmac8_64` keeps the 64-bit accumulator between instructions (no `sext.w`); early volatile loads remove
  load-use stalls in the dependent `xqmac8` chain.
- `bias_requantize_per_channel[_xq]`, `residual_add_requant`: fuse bias-add with requantization and
  hoist the shift/rounding constants out of the loop (26 cycles/element vs. 62 in the naive reference).

## 6. Results

### 6.1 Spike instruction counts (8×8 proxy size, spin-loop corrected)

| Kernel | B0 | Optimized | Reduction |
|---|---:|---:|---:|
| conv1×1 (GEMM), incl. 49,358-instr harness fill | 966,809 | midterm Xq 231,072 | **4.18×** |
| conv1×1 (GEMM), kernel-only | 917,451 | midterm Xq 181,714 | **5.05×** |
| requantize | 84,096 | midterm Xq 51,825 | **1.62×** |
| depthwise 3×3, incl. harness fill | 838,092 | midterm split 692,370 | **1.21×** (software only) |
| depthwise 3×3 (kernel-only) | midterm split 643,012 | B1 174,045 → X1 66,928 | 3.69× then 2.60× |
| fused 1×1 layer (kernel-only) | B1 445,787 | X1 105,952 | **4.21×** |
| residual add (kernel-only) | 56,473 | 30,400 | **1.86×** |

*Kernel-only = net count minus the 49,358-instruction data-fill of the test harness, which every row that uses
the filled buffers contains; it agrees with the RTL `minstret` (e.g. conv1×1 917,834 → 182,097). The headline
"4.13×/4.18×" of the midterm includes the fill in both columns and therefore understates the instruction
reduction of the kernel itself (5.05×). Both clear the ≥2× target.*

**Required ISA-level metrics** (8×8 proxy, kernel-only, from `results/phase4_instruction_mix.csv`; MACs = 110,592
for the 1×1 layers, 41,472 for depthwise):

| Kernel | MAC / instr | load+store / MAC | custom instr (share of kernel instr) |
|---|---:|---:|---:|
| conv1×1 B0 → midterm Xq | 0.121 → 0.609 | 2.04 → 0.376 | 13,824 `xqmac8` (7.6%) |
| fused 1×1 B1 → X1 | 0.248 → 1.044 | 1.00 → 0.406 | 18,432 (17.4%) |
| depthwise split → B1 → X1 | 0.064 → 0.238 → 0.620 | 2.38 → 1.19 → 0.291 | 13,824 (20.7%) |

**Code size** (function `.text` bytes in the X1 ELF, `nm -S`): `conv1x1_int` 176 → `conv1x1_xqmac` 440;
fused 1×1 layer `conv1x1_int_requant` (B1, unrolled 4 channels × 2 pixels) 6,112 → `conv1x1_xqmac_requant`
2,188; `depthwise_conv3x3_int_b2` 1,060 → `depthwise_conv3x3_xq` 1,134; `requantize_per_channel` 224 →
`..._xq` 158; `bias_requantize_per_channel` 298 → `..._xq` 288. The whole-program `.text` of the complete block3
ELF is 19,382 B (B0, all kernels linked), 19,076 B (B1), 15,154 B (midterm Xq), 14,848 B (X1); `.rodata`
(weights) is 156,800 B in every variant. The packed instructions shrink the code, except the unfused
`conv1x1_xqmac` which pays for its activation-gather buffer logic.

### 6.2 CV-Wally RTL cycles, complete block3, 56×56, every variant byte-exact vs. golden

| Variant | Cycles | Instructions | CPI | Speedup vs B0 |
|---|---:|---:|---:|---:|
| B0 (scalar) | 176,082,316 | 142,846,308 | 1.233 | 1.00× |
| midterm split (B0 + depthwise split) | 166,860,704 | 130,912,170 | 1.275 | 1.06× |
| B1 (optimized scalar software) | 59,093,939 | 50,870,617 | 1.162 | 2.98× |
| midterm Xq (Xqmac8/Xqrequant, plain kernels) | 69,839,352 | 53,843,942 | 1.297 | 2.52× |
| X1⁻ (Xqmac8 only + optimized software, scalar requantize) | 23,048,596 | 18,730,835 | 1.231 | 7.64× |
| X1 (Xqmac8/Xqrequant + optimized software) | 15,903,974 | 13,971,880 | 1.138 | **11.07×** |

**The honest ISA gain is X1 vs. B1 = 3.72× in cycles** (expand 4.60×, project 4.89×, depthwise 2.66×,
residual 1.00× — same scalar code on both sides). The midterm Xq kernels are in fact *slower* than the optimized
scalar B1 (0.85×), showing that most of their apparent gain over B0 came from the software restructuring,
not the instructions; B1 vs. the midterm split alone is 2.82×.

**Incremental evaluation (Xqmac8 first, then Xqrequant).** X1⁻ is X1 without the `xqrequant` instruction (same optimized
software, requantization in scalar code; build flags `-DBLOCK3_X1M -DXQ_MACONLY`, kernel `-DXQ_MACONLY`):

| Layer (cycles ×10⁶) | B1 | + Xqmac8 (X1⁻) | + Xqrequant (X1) | B1 / X1⁻ | X1⁻ / X1 |
|---|---:|---:|---:|---:|---:|
| expand 1×1 | 25.02 | 8.75 | 5.44 | 2.86× | 1.61× |
| depthwise (+ bias/requant) | 11.27 | 6.97 | 4.24 | 1.62× | 1.64× |
| project 1×1 | 20.85 | 5.37 | 4.27 | 3.88× | 1.26× |
| residual | 1.96 | 1.96 | 1.96 | 1.00× | 1.00× |
| **total** | **59.09** | **23.05** | **15.90** | **2.56×** | **1.45×** |

`xqmac8` alone gives 2.56× over B1, `xqrequant` adds 1.45× (2.56 × 1.45 = 3.72). Of the 43.19 M cycles saved vs. B1, 83.5%
come from `xqmac8` and 16.5% from `xqrequant` in this order of introduction. Kernel level (Spike, fused 1×1, kernel-only):
445,787 (B1) → 158,024 (X1⁻, 2.82×) → 105,952 (X1, a further 1.49×). X1⁻ CPI 1.231, 0.558 MAC/cycle.

**Requantization cost per output element** (RTL, 8×8 kernel, 4,608 outputs, from `results/phase6_rtl_cycles.csv`):

| Kernel | Instructions / element | Cycles / element |
|---|---:|---:|
| requantize, scalar (B0) | 19.2 | 27.2 |
| requantize, `xqrequant` (midterm Xq) | 11.2 | 13.2 |
| bias + requantize fused, scalar (B1) | 13.3 | 18.3 |
| bias + requantize fused, `xqrequant` (X1) | 5.8 | 6.9 |

Note: for the plain requantize kernel the Spike count (84,096 → 51,825, 1.62×) is 4.8% lower than the RTL `minstret`
(88,331 → 51,453, 1.72×); the harnesses fill the accumulator buffer differently and the saturation branches are data dependent,
but this was not isolated. The RTL counts are the authoritative ones. For the conv kernels Spike and RTL agree within 0.2%.

### 6.3 Synthesis: area and critical path (Phase 6b, Synopsys DC, SAED32 RVT, course workstation)

Design Compiler topographical mode (`dc_shell-xg-t`, X-2025.06, SAED32 RVT std-cell + SRAM libraries),
`wallypipelinedcore`, 1000 MHz target, `MAXOPT=1`, `USESRAM=1`, run on ws24. Two pairs of runs (stock vs. Xqnn):

* **Main pair — the evaluated core.** `syn_sram_imc` / `syn_sram_imc_xqnn` (2026-12-18): rv64imc = M, Zca,
  Zicntr/Zihpm (13 counters), **no I/D caches, no branch predictor, no TLB**, bus-based frame (BUS_SUPPORTED=1) of the
  course flow, no memory macros (macro area = 0).
* **Reference pair.** `syn_sram_rv64gc_noAtomic` / `..._xqnn` (2026-12-16), the course reference core: no M
  extension, no FPU/MMU, **with** I/D caches, Zb\*/Zk\*/Zicond and a branch predictor.

| Configuration | Total cell area ($\mu m^2$) | Critical path (ns) | Fmax | Slack @1 ns | Leaf cells |
|---|---:|---:|---:|---:|---:|
| rv64imc, stock | 163,562.50 | 1.931079 | ≈ 518 MHz | −0.962 | 54,620 |
| rv64imc + Xqnn | 183,956.04 | 2.333359 | ≈ 429 MHz | −1.362 | 61,227 |
| **Delta** | **+20,393.53 (+12.47%)** | **+0.402 ns (+20.8%)** | **−17.2%** | | +12.1% |
| reference core, stock | 3,381,216.58 | 1.968328 | ≈ 508 MHz | −0.995 | 114,124 |
| reference core + Xqnn | 3,390,499.70 | 2.379758 | ≈ 420 MHz | −1.410 | 118,685 |
| Delta | +9,283.12 (+0.27%) | +0.411 ns (+20.9%) | −17.3% | | +4.0% |

Raw reports: `results/synth/round2/` (main pair) and `results/synth/old_pair/` (reference pair; see `results/synth/README.md`).

**Area.** On the evaluated core Xqnn adds 20,394 µm² (+12.5%): +19,904 µm² combinational (eight 8×8 multipliers,
adder tree, requantize datapath, third read port, forwarding mux) and +490 µm² sequential (+65 flops, 5,588 → 5,653).
On the reference core the same hardware looks like +0.27% only because caches dominate that core's area, so the
reference pair is **not** used for the area figure.

**Timing.** Both pairs agree: the critical path grows by 20.8% / 20.9%, Fmax falls by about a sixth. In the Xqnn
critical path five `FADD` (full-adder) cells appear in a row (the carry-save tree of the multiplier array) followed by a
carry chain and clamp logic (~1.4 ns after the adder tree); the stock critical path has no full-adder cell. This is
consistent with the single-cycle `xqmac8`/`xqrequant` datapath becoming critical (the risk flagged in Section 4), but
start/end points are retimed registers (`clk_r_REG…`), so the report does not prove which instruction. The straightforward
fix (not implemented) is the two-cycle `xqrequant` fallback, or pipelining the MAC tree.

**Effective speedup and cost.** Cycle speedup X1 vs. B1 = 59,093,939 / 15,903,974 = 3.716×. Time-adjusted:
3.716 × 1.931079 / 2.333359 = **3.075×**. Speedup per area (area ratio 1.1247): **3.30×** in cycles, **2.73×** in time. Against the
naive B0 baseline the end-to-end gain is 11.07 × 0.8276 = **9.16×** in time.

**Caveats.**
- The synthesized frame uses the course's external bus interface (caches off), while the Verilator runs use on-chip
  IROM/DTIM; the pipeline logic is the same. A first attempt with IROM/DTIM in synthesis (`syn_rv64imc`, derived from
  `syn_rv64i`) failed with "design has zero cell area": nothing drove the memories, so Design Compiler removed the whole
  core. `syn_sram_imc` is therefore derived from `syn_sram_rv64gc_noAtomic` (a working frame) with M enabled and
  caches, Zb\*/Zk\*/Zcb/Zicbo\*/Zicond, branch predictor and TLBs switched off (`scripts/rtl_sync_cvw.sh`).
- All four runs violate the 1 GHz constraint (slack −0.96 … −1.41 ns) and use `MAXOPT=1` (flatten + retime), so the tool traded
  area and timing differently in each run; absolute numbers depend on that. No per-module area was extracted. Fmax = 1 /
  critical path is used for both sides.
- A run of 2026-12-17 21:58 (reference core re-run) was killed by an SSH disconnect during retiming and is not used;
  two earlier directories (2026-12-02, 2026-12-16 20:16) have empty reports.

### 6.4 Where the cycles go after optimization (X1, 15.90M total)

Expand 34.2%, depthwise 26.7%, project 26.8%, residual add 12.3%. 1.93M cycles (12.1%) are lost beyond one
cycle per instruction: 11,955 load-use stalls, 357,650 store→load stalls, the remainder (~1.56M) inferred
to be taken-branch flushes (no branch predictor in this core configuration). B1 still carries ~2M cycles of
load-use stalls in its two 1×1 layers that were not tuned further, so the 3.72× figure is conservative
rather than an upper bound.

## 7. Discussion: What Is the Next Bottleneck?

After X1, the 1×1 layers (expand + project) are 61% of the remaining cycles. Their inner loop still pays
per-pixel address generation for the activation gather, and the `xqrequant` write is immediately followed
by a dependent load in the next iteration (the store→load stalls above). Depthwise is now a secondary
bottleneck (26.7%) even with a dedicated `xqmac8` mapping, because 5 of its 8 lanes are wasted on a 3-tap
reduction. A post-increment load (Section 8) was tried against the first observation: a small net loss on the
original kernel (+1.6% instructions), but −8.2% instructions once the weights are repacked offline (ISA-level
only). Remaining candidates are a dedicated 9-tap depthwise instruction or a hardware-loop construct.

## 8. Status and Remaining Work

- **Done:** Spike ISA + extension, CV-Wally RTL for Xqmac8/Xqrequant, full verification (Spike and RTL),
  optimized scalar (B1) and Xqnn (X1) kernels, complete cycle-accurate measurement of block3 56×56 for
  all variants, reproducible scripts (`scripts/rtl_run_all.sh`, `scripts/measure_phase4.sh`).
- **Done — Phase 6b (synthesis):** area and critical path for both the stock core and the Xqnn core,
  via Synopsys Design Compiler on the course workstation (Section 6.3), on the evaluated rv64imc core: +12.5% area,
  +20.8% critical path, Fmax 518 → 429 MHz. Effective time speedup after accounting for Fmax: 3.07× (vs. 3.72× in
  cycles alone), 2.73× per unit area.
- **Tried — Phase 6c, X2 (post-increment load), experiment A, measured and rejected:** a third instruction, `Xqld8pi`
  (`rd = mem64[rs1]; rs1 += 8`, custom-0 `funct7=2`: a packed 8-byte load and its pointer increment, `ld` + `addi`, in
  one instruction; it writes two registers, so an RTL version needs a second register-file write port), was designed, implemented as a real Spike
  instruction (`src/spike_ext/xqnn.cc`), given a software model, verified directed/random bit-exact
  (`src/xqmac_test/main.c`), and substituted into the conv1x1 gather loop in place of the manual
  address+load pattern, exactly as proposed in Section 7. **Measured result (re-run 2026-12-17): it made
  the kernel slightly *worse*, not better** — Spike instruction count 155,310 → 156,974 for the 8×8 fused 1×1
  layer (kernel-only 105,952 → 107,616, +1.6%; an earlier run of the same experiment gave 156,980, the
  few-instruction difference is not significant). It is now reproducible: build `conv1x1_xq_core` with
  `-DXQ_X2_LD8PI` (row `conv1x1_fused_x2` of `scripts/measure_phase4.sh`). Per category: loads 34,858 →
  17,833 (converted into `custom`, +17,280), ALU +4,610, stores +255, branches −3,456 (the loop-spin counts are
  excluded here). Load+store per MAC drops from 0.406 to 0.255, but the instruction total rises. The ALU
  increase is ≈ 4 pointer copies per 4-channel group (1,152 groups × 4 = 4,608) that the post-increment form
  needs to keep independent per-row pointers; the disassembly also shows a save/restore of live values around
  the loop. The original explanation "register pressure forces spills" is therefore only partly supported: the
  store increase is just 255, so spill traffic is small, and the dominant cost is the extra pointer setup
  relative to a loop that is only 3 chunks long (`c_in = 24`). The change was kept out of the shipped kernel
  (the shipped X1 kernel is the 155,310 baseline); the instruction itself stays implemented and tested in
  Spike (not in the RTL) as a negative result. **This is the kind of finding the project asks for explicitly** (measure, don't
  assume): a plausible-looking ISA extension can lose to loop-setup overhead and compiler register allocation, and the
  fix is not obvious without further investigation (e.g. applying it only where fewer registers are
  live, such as the single-output-channel tail loop or the depthwise kernel, or pairing it with an
  instruction that reduces live accumulators instead).
- **X2, experiment B (2026-12-17): repacked weights turn `Xqld8pi` into a net win at the ISA level.** The failure
  above came from needing one pointer per weight row. Repacking the weights offline (the 4 rows of an output-channel
  group stored chunk by chunk, `conv1x1_pack_w4`) lets a single pointer stream a group's weights. On the 8×8 fused
  1×1 layer (kernel + per-layer prep, repack excluded because it is offline; Spike instruction counts):

  | Variant | Instructions | vs shipped X1 | vs packed plain loads |
  |---|---:|---:|---:|
  | X1 as shipped | 105,952 | 1.00× | — |
  | packed weights, plain loads | 101,504 | −4.2% | 1.00× |
  | packed + `Xqld8pi` on activations and weights | 96,897 | −8.5% | −4.5% |
  | packed + `Xqld8pi` on the weight stream only | **93,186** | **−12.0%** | **−8.2%** |

  Of the −12.0%, 4.2 points come from the software repacking alone and 8.2 points are attributable to the
  instruction (loads 34,031 → 19,055, ALU 69,820 → 63,806, custom 18,432 → 32,256). Correctness: all three modes equal
  the scalar reference (`test_conv_pk`, Spike); two deliberate corruptions of `conv1x1_pack_w4` (row order, byte order) are both caught in all three modes. **Caveats:** instruction counts only, not cycles; the instruction
  writes two registers and the CV-Wally register file has one write port, so the RTL needs a second write port
  with forwarding/hazard logic whose area and Fmax cost has **not** been measured; gain applies to `c_in` = 24/72
  1×1 layers only. Whether the 8.2% survives in cycles and justifies that cost is the open question (see next steps).
- **Not yet tried:** a 9-tap depthwise-specific dot-product instruction, or a hardware loop / zero-overhead
  loop construct, both still viable per the bottleneck analysis in Section 7.

## 9. Reproducibility

Re-run on 2026-12-17 from a clean state (all `.elf`, logs and CSVs regenerated): `build_and_run_smoke/block3/
xqmac/xqmac_insn/kernel_test` all exit 0; `measure_phase4.sh` and `rtl_run_all.sh` reproduce
`results/phase4_instruction_mix.csv` and `results/phase6_rtl_cycles.csv` row for row (40 rows; RTL test 14,575
checks = 0x38ef PASS; block3 golden match for every variant). Two defects were found and fixed during the
re-run: (1) `rtl_run_all.sh` had been broken since the X2 work, because `src/xqmac_test/main.c` executes
`Xqld8pi`, which the RTL does not implement (the core trapped at PC 0 and the script aborted); the RTL build of
that test now passes `-DXQNN_NO_LD8PI`. (2) The collector would silently reuse stale `*.log` files from an
older run if a step was skipped; a full `rtl_run_all.sh` now deletes `~/riscv-tools/artifacts/wally/*.log`
before it starts (`--quick` keeps the old block3 logs).

All scripts referenced above are in `scripts/`; `scripts/rtl_run_all.sh` builds both RTL configs
(`rv64imc`, `rv64imc_xq`), runs the Xqnn RTL unit test, the kernel-equivalence tests, the 8×8 kernel
benchmarks and the full block3 for every variant with a golden comparison, and writes
`results/phase6_rtl_cycles.csv`. `scripts/measure_phase4.sh` reproduces the Spike instruction-mix table in
`results/phase4_instruction_mix.csv`. See `README.md` for the full command list and `EXPERIMENTS.md` for
the complete dated experiment log.
