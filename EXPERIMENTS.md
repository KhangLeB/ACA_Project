# Experiment Log

Append-only running log. One entry per experiment/measurement run. This is the raw evidence
base for the final report's measurement -> architecture -> evaluation narrative.

## Template

```
### YYYY-MM-DD — <short title>
- Config: B0 / B1 / X1 / X2
- Command: <exact command used>
- Metrics: <dynamic instr count, instr mix, MAC/instr, cycles, etc.>
- Observation: <what this tells us>
- Next step: <what this motivates>
```

---

### 2026-09-10 — Toolchain setup + end-to-end smoke test
- Config: N/A (environment setup, not a kernel benchmark)
- Command: `./scripts/build_and_run_smoke.sh` (WSL2 Ubuntu; xPack riscv-none-elf-gcc 14.2.0 + Spike
  built from source, see docs/toolchain_setup.md)
- Metrics: Spike exit code 0 (bare-metal rv64imc ELF built, HTIF tohost exit worked, multiply
  (M-extension) sanity check 6*7==42 passed)
- Observation: Full pipeline (GCC cross-compile -> link -> Spike execution) is functional.
- Next step: Phase 1 — model selection + W8A8 quantization + static C export.

### 2026-09-10 — Model selection + block3 quantization + bare-metal kernel verification
- Config: N/A (Phase 1/2 functional verification, not yet a Spike instruction-count measurement)
- Command: `scripts/model_prep/export_block3.py` -> `export_to_c.py` -> `scripts/build_and_run_block3.sh`
- Model: MobileNetV3-Large (torchvision pretrained), block `features[3]` (InvertedResidual,
  no SE): expand 1x1 conv (24->72) -> depthwise 3x3 conv (72ch) -> project 1x1 conv (72->24)
  -> residual add, at 56x56 spatial resolution.
- Metrics: INT8 quantized (Python reference) vs float model: max_abs_err=4.93, rel_err=4.87%
  (expected — synthetic Gaussian calibration data, not representative images; irrelevant to
  kernel-correctness grading). Bare-metal C kernel output vs Python golden reference: **bit-exact
  match** (Spike exit code 0).
- Observation: Quantization scheme (per-channel symmetric weights, per-tensor asymmetric
  activations, TFLite-style multiplier+shift requantization) is implemented consistently in both
  Python and C. Required `-mcmodel=medany` for the C build (RAM base 0x80000000 overflows the
  default `medlow` model's absolute addressing for large static arrays).
- Next step: Phase 3 — profile this block (and a simple GEMM microbenchmark) under Spike for
  dynamic instruction count / mix; then Phase 4 — design Xqmac8 informed by that profiling.

### 2026-09-12 — Phase 3: Spike instruction-mix profiling (B0 baseline)
- Config: B0 (baseline RV64IMC, no Xqmac)
- Command: `scripts/profile_phase3.sh` (builds 5 targets, runs each under
  `spike -l --log-commits`, joins the PC trace against `objdump -d` static disassembly via
  `scripts/parse_spike_log.py`, writes `results/phase3_instruction_mix.csv`)
- Methodology notes (important, affects how these numbers should be read):
  - Spike's `--log-commits` on this build prints only `pc` + raw encoding, no mnemonic — the
    parser builds a `pc -> mnemonic` map from `objdump -d` of the same ELF and joins it against
    the dynamic PC trace to get the *dynamic* instruction mix.
  - A direct `--log-commits` run of the real block3 size (56x56, i.e. ~100M+ instructions) was
    attempted first and is impractically slow (many minutes, multi-GB log) — killed after no
    progress. Switched to reduced spatial size (8x8 = 64 "pixels") profiling harnesses
    (`src/profile_test/main.c`, `src/microbench/gemm_bench.c`) that call the *real* kernel
    functions from `kernels.c` with the real channel counts (24/72) but synthetic filler data.
    This is valid because instruction *mix* for these fixed-trip-count loops depends on the code
    path and loop structure, not on operand values (except the depthwise boundary-padding branch,
    which depends on position, not value, and is fully exercised at 8x8). Absolute counts scale
    to the real 56x56 size via the known iteration-count formulas below (loops have no
    data-dependent trip counts).
  - `/tmp` inside WSL is not reliable across separate `wsl.exe` invocations (can reset) — logs are
    written under `experiments/logs/` on the mounted drive instead.
  - Bash arrays (not string variables) must be used for compiler flags/sources because the repo
    path contains spaces (`Advanced Computer Architecture`) — a plain `"$CFLAGS"` string re-splits
    on those spaces.
  - `-fno-builtin -fno-tree-loop-distribute-patterns` needed: without them GCC turns some
    zero-init loops into `memset` calls, which don't exist in this `-nostdlib` build (link error).
  - The GEMM microbenchmark's output array must be `volatile`, otherwise `-O2` proves the result
    is unused (single translation unit) and deletes the entire triple-nested loop (measured only
    15,000 instructions instead of the expected ~250k before this fix).
- Targets profiled (8x8 spatial internally, real channel counts, real kernel code):
  | Target | Total instr | load | store | alu | multiply | branch | MACs (theory) | instr/MAC | (load+store)/MAC |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | gemm32 (32x32x32 microbenchmark) | 255,000 | 65,536 (25.7%) | 3,073 (1.2%) | 112,886 (44.3%) | 32,768 (12.9%) | 40,732 (16.0%) | 32,768 | 7.78 | 2.09 |
  | conv1x1 (expand, 24→72, 1x1) | 970,000 | 221,190 (22.8%) | 14,407 (1.5%) | 495,547 (51.1%) | 110,592 (11.4%) | 128,259 (13.2%) | 110,592 | 8.77 | 2.13 |
  | depthwise (72ch, 3x3) | 840,000 | 100,669 (12.0%) | 34,142 (4.1%) | 428,663 (51.0%) | 41,473 (4.9%) | 235,048 (28.0%) | 41,472 | 20.26 | 3.25 |
  | requantize (per-channel, 72ch) | 85,000 | 13,831 (16.3%) | 4,760 (5.6%) | 42,311 (49.8%) | 4,608 (5.4%) | 19,485 (22.9%) | n/a (0 MAC; 1 fixed-point mul/output elem) | n/a | n/a |
  | block3_full (expand→requant→depthwise→requant) | 1,935,000 | 349,518 (18.1%) | 48,127 (2.5%) | 988,177 (51.1%) | 161,281 (8.3%) | 387,892 (20.0%) | — | — | — |
  - Cross-check: measured `multiply` count equals the theoretical scalar-MAC count almost exactly
    in every kernel (conv1x1: 110,592 = 110,592; depthwise: 41,473 ≈ 41,472; requantize:
    4,608 = 72×64 fixed-point multiplies; gemm32: 32,768 = 32,768) — confirms the naive C kernels
    compile to exactly one `mul` instruction per MAC/multiply, with no instruction-level reuse.
  - Code size (`riscv-none-elf-size`, .text bytes): gemm32 198, requantize 924, depthwise 940,
    conv1x1 942, block3_full 1118.
- **Three largest bottlenecks identified (ranked by evidence):**
  1. **Per-MAC scalar overhead dominates over the multiply itself.** Only 11–13% of instructions
     in the GEMM/conv1x1 kernels are the actual `mul`; ALU ops (sign-extension of INT8 operands,
     zero-point subtraction, address computation) are 44–51% of all instructions, i.e. ~7–9 total
     instructions retired per useful MAC. This is exactly what a packed `Xqmac8` targets: folding
     8 loads + 8 sign-extends + 8 muls + 8 adds into one instruction removes the dominant category.
  2. **Branch/loop overhead is concentrated in depthwise conv (28.0% branch vs 13.2–16.0%
     elsewhere)**, caused by the per-tap zero-padding boundary check (`iy<0||iy>=h||ix<0||ix>=w`)
     evaluated at every one of the 9 taps regardless of whether the pixel is actually a border
     pixel. This motivates either a hardware-loop extension or restructuring the kernel to
     separate interior/border passes (software optimization for B1) before any hardware fix.
  3. **Load instructions are a large, unreduced fraction (12–26%) with no data reuse** — every
     operand is loaded individually as a single byte with no packing, register blocking, or
     reuse across output pixels (e.g. conv1x1's weight row is reloaded from memory for every
     spatial position `p`). This is a secondary target for either `Xqmac8`'s packed-load operand
     format or a small scratchpad/register-blocking software optimization (B1).
  - Requantization overhead (18.4 instr per output element for a conceptually "single" operation)
    is real but smaller in absolute weight than (1)-(3) at this point; still a strong case for the
    required requantization instruction, to be quantified further once Xqmac8 changes the mix.
- Next step: Phase 4 — design `Xqmac8` (packed 8×INT8 MAC) and the requantization instruction
  informed directly by bottleneck (1) above; implement B1 (loop restructuring for bottleneck 2)
  and X1 in Spike; re-measure with the same `profile_phase3.sh` methodology for a B0 vs B1 vs X1
  comparison.

### 2026-10-07 — Phase 4 step 1: Xqmac8/Xqrequant software models + bit-exact kernel rewrite
- Config: X1 (algorithm model only; not yet a real custom instruction in Spike — that is step 2)
- Command: `scripts/build_and_run_xqmac.sh`
- What was built: software functional models of both proposed instructions in
  `src/kernels/xqmac.h` (`xqmac8`: acc += dot product of 8 packed signed-INT8 lanes, 32-bit
  accumulator; `xqrequant`: fixed-point multiply→round→shift→+zero-point→saturate). Rewrote
  conv1x1 as `conv1x1_xqmac` in `src/kernels/kernels.c` using `xqmac8`, with two design
  decisions that resolve the two main Phase-4 risks:
  1. **Zero-point folding** — `sum((a-z)*w) = sum(a*w) - z*sum(w)`, applied once per output
     channel (weights symmetric, zp_w=0), so Xqmac8 operands stay true 8-bit (never widened to
     9-bit by subtracting zp inside the loop).
  2. **Gather-once-per-pixel** — each output pixel's c_in activations are gathered into a
     contiguous buffer once and reused across all c_out channels; weights are already contiguous
     in the reduction dim, so both operands feed packed 64-bit loads despite the CHW layout. This
     also attacks Phase-3 bottleneck #3 (no activation reuse).
- Metrics: Spike exit code 0. Verification coverage: 5 directed Xqmac8 edge cases (max positive
  product 8·127·127, double-negative 8·128·128, mixed sign, accumulate-onto-acc, zero operand),
  3 directed Xqrequant saturation cases, and a randomized bit-exact comparison of `conv1x1_xqmac`
  vs `conv1x1_int` over three block3-shaped configs (24→72, 72→72, 72→24) × five activation
  zero-points (−10…+10). All passed.
- Observation: the Xqmac8 algorithm (packing + zero-point correction + layout) is proven correct
  under the normal toolchain before touching Spike's C++ — de-risks the decoder work. Instruction
  *count* reduction is not measured yet because `xqmac8()` still expands to scalar ops here; that
  number comes in step 2 once it is a single retired instruction in Spike.
- Next step: Phase 4 step 2 — add Xqmac8 + Xqrequant as real custom instructions in the Spike C++
  source (decoder + execute), rebuild Spike, re-run `profile_phase3.sh` to get the X1 instruction
  mix, and produce the B0 vs B1 vs X1 comparison. Also still pending: implement B1 (depthwise
  interior/border loop split) and push Phase 3 + Phase 4 artifacts to GitHub. [Done later: see Phase 4 entries.]

### 2026-10-07 — Phase 4 step 2: Xqmac8/Xqrequant as real Spike instructions + X1 vs B0 count
- Config: X1 (RV64IMC + Xqmac8/Xqrequant) vs B0 (baseline RV64IMC)
- Commands: `scripts/build_spike_ext.sh` (install+build the extension into Spike),
  `scripts/build_and_run_xqmac_insn.sh` (functional verify), `scripts/measure_x1_vs_b0.sh` (counts)
- Implementation: `src/spike_ext/xqnn.cc` — a ROCC-style extension on custom-0 opcode 0x0b
  (funct3=0b111 so ROCC supplies rs1/rs2 and writes rd; funct7=0 → xqmac8, funct7=1 → xqrequant).
  xqmac8 reads the old rd via `state->XPR[insn.rd]` to implement a 32-bit read-modify-write
  accumulator entirely in a GPR (no internal accumulator file). The kernels emit the instructions
  via `.insn r` inline asm behind `-DXQMAC_USE_INSN` in `src/kernels/xqmac.h`, so the exact same
  `conv1x1_xqmac` source is bit-exact in both the pure-C and real-instruction builds.
- Build gotcha (recorded for reproducibility): this Spike's `--extension` path dlopens
  libcustomext.so, which statically bundles libriscv.a and re-runs the built-in MMIO device
  registrars → aborts with `Plugin "imsic_mmio" already registered` (happens even with the stock
  dummy_rocc). Fixed by linking `xqnn.o` straight into the spike binary via `spike_main_LDFLAGS`
  so the extension registers itself at startup and `find_extension()` never dlopens. The Makefile
  does not track LDFLAGS objects as prerequisites, so the build script force-removes the stale
  `spike` binary to trigger a relink.
- Functional: Spike exit 0 on the real-instruction build — 5 directed xqmac8 edge cases, 3
  xqrequant saturation cases, and randomized `conv1x1_xqmac` (now emitting real xqmac8) vs scalar
  `conv1x1_int` over {24→72,72→72,72→24} × zp{−10..+10} all pass. Satisfies the spec's "Xqmac
  passes directed and randomized verification tests" and "kernel output matches the reference".
- Performance (conv1x1 24→72, 8×8 spatial, real kernel, dynamic instruction count via
  `--log-commits`, one retire line per instruction):
  | Config | Dynamic instrs | instr/MAC | note |
  |---|---:|---:|---|
  | B0 scalar  | 970,000 | 8.77 | matches the Phase-3 B0 number exactly |
  | X1 Xqmac8  | 235,000 | 2.13 | **4.13× fewer instructions** |
  - MACs = 24×72×64 = 110,592. Retired xqmac8 instructions = **13,824** = 72×64×(24/8), i.e. each
    8-lane instruction does exactly 8 MACs (confirmed against the log), and custom-instruction
    frequency = 13,824 / 235,000 = **5.9%** of X1's dynamic instructions.
  - **Meets the required target** (≥2× dynamic-instruction reduction for a major GEMM/FC kernel),
    comfortably at 4.13×.
  - Codegen note (important for reproducibility): the packed operand load `xq_ld8()` MUST compile
    to a single `ld`. An initial `__builtin_memcpy` version made the xPack GCC emit conservative
    bytewise (misaligned-safe) loads, inflating X1 to 475k (only 2.04×); switching to a direct
    `*(const uint64_t*)` access (RV64 permits misaligned; Spike executes it) restored the single
    `ld` and the full 4.13×. Still bit-exact.
  - This 8×8 number is itself conservative: the per-output-channel column-sum and per-pixel gather
    are fixed/low-order costs that amortize far better at the real 56×56 size (hw=3136 vs 64).
- X1 instruction mix vs B0 (`scripts/measure_phase4.sh` → `results/phase4_instruction_mix.csv`):
  | kernel | total | load | store | alu | multiply | branch | custom |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | conv1x1 B0 | 970,000 | 22.8% | 1.5% | 51.1% | 11.4% | 13.2% | 0% |
  | conv1x1 X1 | 235,000 | 15.1% | 6.8% | 51.2% | 2.0% | 19.1% | 5.9% |
  - The scalar `mul` collapses from 11.4%→2.0% (110,592→4,608; the residual muls are address and
    the `zp·colsum` correction), replaced by 13,824 packed `xqmac8`. Loads drop 6.2× (221k→35.5k)
    from packed 64-bit operand loads. **New dominant category is ALU (51%)** — address generation,
    loop control, and the per-output `raw − zp·colsum` — which is what the next extensions
    (hardware loops, post-increment load/store, fused ops) should target.
- Requantize with Xqrequant (per-channel, 72ch, 8×8): **85,000 → 55,000 = 1.55×**. The fixed-point
  multiply→round→shift→+zp→saturate collapses into one `xqrequant`: `multiply` 4,608→0 and `branch`
  22.9%→14.4%; 4,608 custom instructions (8.4% of X1). Directed saturation + randomized per-channel
  tests pass (both ReLU and linear), bit-exact vs `requantize_per_channel`.
- B1 software optimization — depthwise interior/border split (no new instruction, `depthwise_
  conv3x3_int_b1`): **840,000 → 695,000 = 1.21×**, with `branch` 235,048 (28.0%) → 147,642 (21.2%),
  i.e. ~37% fewer branches, directly removing the per-tap boundary check on the 36/64 interior
  pixels (bottleneck #2). Bit-exact vs the baseline depthwise. This isolates a software-only gain,
  keeping the ISA (X1) and microarchitecture gains separable as the spec requires.
- Next step: implement B1 for the pointwise path too if useful, then push Phase 3 + Phase 4 to
  GitHub (remote only has up to Phase 1), and write the midterm report from these numbers.

### 2026-12-01 — Phase 6 step 1: Xqmac8/Xqrequant in CV-Wally RTL (Verilator), cycle-level B0/B1/X1
- Config: hardware B0/B1 = CV-Wally `rv64imc` (stock core); hardware X1 = `rv64imc_xq`
  (`XQNN_SUPPORTED = 1`). Both: 5-stage in-order RV64IMC + Zicsr/Zicntr/Zihpm, 8 MB DTIM/IROM at
  0x80000000 with 1-cycle access, no caches, no branch predictor. RTL base: `openhwgroup/cvw` commit
  `c78e9d24a5eb6e825d63a83e1f2e94560d632db1`; project changes in `rtl/` (see DESIGN.md, "CV-Wally RTL
  implementation"). Simulator: Verilator 5.032.
- Command: `./scripts/rtl_run_all.sh` (all steps below, exit 0 only if every check passes; `--quick`
  skips the three full-block runs), results in `results/phase6_rtl_cycles.csv`. Counters come from the
  core itself (`mcycle`, `minstret`, `mhpmcounter3/4/5/11/12` read around each kernel through
  `src/common/wally_perf.h`), so the numbers are cycle-accurate for this RTL, not estimates.
- Functional verification (all PASS):
  - `src/xqnn_rtl_test/main.c`: 14,575 checks on `rv64imc_xq` — directed edge cases, 4,000 random cases
    per instruction with garbage in the ignored register bits, accumulator chains at distance 1/2/3,
    load/mul/ALU producer into the accumulator, `rd == rs1`, `rd == rs2`, `rd = x0`, and a flushed
    wrong-path instruction. Each case is computed with the real instruction and with a scalar reference
    in the same program.
  - Mutation check of that test: removing the accumulator forwarding, removing the `rd` load-use stall,
    dropping the sign extension, and dropping the rounding term each made it fail (4 of 4 detected);
    the unmodified RTL passes.
  - `src/xqmac_test` (directed + randomized `conv1x1_xqmac` vs `conv1x1_int`) passes with the real
    instructions on `rv64imc_xq` and with the scalar model on `rv64imc`.
  - The complete 56x56 block3 (real weights, expand -> depthwise -> project -> residual) reproduces the
    Python golden output byte for byte on RTL with the B0, B1 and X1 kernels.
  - With `XQNN_SUPPORTED = 0` the modified RTL gives the same cycle counts as the stock core (first
    run before the counters were widened: conv1x1 1,139,152 cycles in both).
- Kernel results, 8x8 spatial, real channel counts (kernel call only, equal checksums B0 vs X1):
  | kernel | B0 cycles / instr (CPI) | X1 cycles / instr (CPI) | cycle speedup | instr reduction |
  |---|---:|---:|---:|---:|
  | conv1x1 24->72 | 1,139,164 / 917,834 (1.24) | 243,804 / 182,097 (1.34) | **4.67x** | 5.04x |
  | requantize 72ch | 125,205 / 88,331 (1.42) | 60,677 / 51,453 (1.18) | **2.06x** | 1.72x |
  | depthwise (B1 vs B0, software only) | 898,705 / 789,117 (1.14) | 783,653 / 643,395 (1.22) | 1.15x | 1.23x |
  The instruction counts agree with the Spike numbers of 2026-10-07 once the harness setup code is
  excluded: Spike counted the whole program (970k and 235k), a constant ~52k instructions more than the
  kernel-only count here for both B0 and X1 (917,834 and 182,097).
- Complete block3, 56x56 (cycles; stage = kernel + bias + requantize):
  | stage | B0 | B1 | X1 | X1 vs B0 |
  |---|---:|---:|---:|---:|
  | expand (24->72) | 63,576,204 | 63,576,204 | 15,936,786 | 3.99x |
  | depthwise 3x3 | 50,487,683 | 41,266,071 | 37,966,808 | 1.33x |
  | project (72->24) | 57,351,977 | 57,351,977 | 11,269,306 | 5.09x |
  | residual add | 4,666,391 | 4,666,391 | 4,666,391 | 1.00x |
  | **total cycles** | **176,082,255** | **166,860,643** | **69,839,291** | **2.52x** |
  | total instructions | 142,846,261 | 130,912,123 | 53,843,895 | 2.65x |
  | CPI | 1.233 | 1.275 | 1.297 | |
  X1 is 2.52x faster than B0 and 2.39x faster than B1 (B1 = software-only depthwise split, 1.055x over
  B0). This meets the spec's "≥1.5x end-to-end" target on the complete block and the "≥2x kernel-level
  cycle speedup" target for conv1x1 (4.67x). Depthwise uses the B1 kernel in X1 and gains only through
  the Xqrequant inside its stage.
- Where the cycles go in X1 (total 69.84M): depthwise 54.4%, expand 22.8%, project 16.1%, residual
  6.7%. Of the 16.0M cycles beyond one per instruction (22.9% of the total), 1,354,754 are load-use
  stalls: exactly one per `xqmac8` (677,377 in each 1x1 stage = the 677,376 retired `xqmac8`, 72x3136x3
  for expand and 24x3136x9 for project, plus one). The B0 and B1 kernels have zero load-use stalls: in
  the `conv1x1_int` disassembly GCC schedules the loads away from their uses, but it cannot move
  instructions across the `.insn` inline asm, so the X1 loop `ld; ld; xqmac8` stalls once per iteration. The remaining ~14.6M lost cycles are control-flow flushes (Wally flushes two
  instructions for every taken branch when there is no predictor; B0 conv1x1 loses 221,330 cycles for
  115,417 retired branches, i.e. about two per branch; the counters do not separate taken from
  not-taken, so the split is an inference).
- New bottlenecks after Xqmac8/Xqrequant (answers "what is next"): (1) depthwise, which Xqmac8 does not
  accelerate (54% of X1 cycles); (2) loop overhead — branches, pointer increments, a redundant
  `sext.w` on the accumulator each iteration — in the inner loops, which a hardware loop and/or
  post-increment load would remove; (3) the scalar residual add (6.7%, 150,528 calls to
  `multiply_by_quantized_multiplier`). One cheap software item is left before any hardware extension:
  unrolling the `xqmac8` loop hides the load-use stall and halves the loop overhead.
- Caveats: ideal 1-cycle memory, no caches and no branch predictor, so these numbers isolate core
  effects; each measured region includes ~9-12 cycles of counter-read overhead (negligible at these
  sizes). No area, Fmax or power result exists yet: DC/RTL Architect has not been run, so the
  "speedup per area" metric is still open.
- Next step: workstation synthesis for area and critical path of the stock core vs the Xqnn core
  (configs `syn_sram_rv64gc_noAtomic` and `syn_sram_rv64gc_noAtomic_xqnn`, see README), then choose and
  implement an extension aimed at bottleneck (1)/(2).

### 2026-12-01 — Phase 6 step 2: software-optimized kernels (B2, X1o) and the ISA gain against fair software
- Why: the midterm B1 gave only 1.21x (Spike instruction count; 1.22x on the RTL depthwise stage) because it
  removed branches but left the inner loops naive, and X1 (4.13x/2.52x) compared Xqmac8 code against that naive
  scalar code. To report the gain of the instructions themselves, the same software techniques are applied to
  both sides: **B2** = scalar RV64IMC, optimized; **X1o** = Xqmac8/Xqrequant code, optimized. B1 and X1 are
  unchanged (midterm numbers stay reproducible); X2 stays reserved for the hardware extension.
- What changed (details in DESIGN.md, "Software-optimized kernels"): `depthwise_conv3x3_int_b2` (register-resident
  weights and sliding window, zero point subtracted once, padding through a zero-point row);
  `bias_requantize_per_channel[_xq]` (one pass); `conv1x1_int_requant` (2 channels x 2 pixels per pass) and
  `conv1x1_xqmac_requant` (4 channels per pass, 64-bit accumulators, `xqrequant` to int8, `c_in` 24/72 compiled
  as constants, volatile loads kept ahead of the asm). Block3 variants: `-DBLOCK3_B2`, `-DBLOCK3_X1O`.
- Verification (all PASS): `scripts/build_and_run_kernel_test.sh` — randomized equivalence against the reference
  kernels under Spike, scalar build and real-instruction build (depthwise shapes down to 1x2 and up to 56x56,
  fused bias+requantize incl. the generic-shift path, fused 1x1 layers with remainder shapes); the same test on
  both RTL cores (`kerneltest_b0`, `kerneltest_x1`); the complete 56x56 block3 reproduces the golden output on
  the RTL for B2 and X1o. Mutation check: breaking each new kernel in a temp copy made the test fail in 9 of
  9 cases. The 14,575-check Xqnn RTL test and the xqmac kernel tests still pass.
- Command: `./scripts/rtl_run_all.sh` (exit 0), results in `results/phase6_rtl_cycles.csv` (39 rows). This run
  also re-measured B0/B1/X1: +61 cycles each versus the previous entry (176,082,316; 166,860,704; 69,839,352),
  from the bias/requantize helper added to the block3 test; the earlier numbers stay valid for that run.
- 8x8 kernels, cycles (instructions), kernel call only:
  | kernel | scalar | with Xqnn | note |
  |---|---:|---:|---|
  | conv1x1 24->72, old (B0 / X1), no bias/requantize | 1,139,164 (917,834) | 243,804 (182,097) | 4.67x |
  | conv1x1 24->72 fused with bias+requantize (B2 / X1o) | 620,719 (546,802) | 123,016 (105,967) | 5.05x; checksums equal |
  | bias+requantize pass | 84,238 (61,189) | 31,624 (26,861) | one pass, same checksum as requantize alone |
  | depthwise B0 / B1 / B2 | 898,705 / 783,653 / **194,532** | same code on the Xqnn core | B2 = 4.03x over B1, 4.62x over B0 |
- Complete block3, 56x56 (cycles; stage = kernel + bias + requantize):
  | stage | B0 | B1 | B2 | X1 | X1o |
  |---|---:|---:|---:|---:|---:|
  | expand (24->72) | 63,576,226 | 63,576,226 | 29,994,119 | 15,936,808 | 5,440,653 |
  | depthwise 3x3 | 50,487,705 | 41,266,093 | 12,703,236 | 37,966,830 | 9,968,847 |
  | project (72->24) | 57,351,994 | 57,351,994 | 26,329,689 | 11,269,323 | 4,266,638 |
  | residual add | 4,666,391 | 4,666,391 | 4,666,388 | 4,666,391 | 4,666,388 |
  | **total cycles** | **176,082,316** | **166,860,704** | **73,693,432** | **69,839,352** | **24,342,526** |
  | total instructions | 142,846,308 | 130,912,170 | 63,632,564 | 53,843,942 | 21,088,802 |
  | CPI | 1.233 | 1.275 | 1.158 | 1.297 | 1.154 |
  | speedup vs B0 | 1.00x | 1.06x | 2.39x | 2.52x | **7.23x** |
  Software alone (B2 vs B0) gives 2.39x; the midterm X1 against B2 is only 1.06x, i.e. most of its advantage over
  the naive baseline could also be had in software. The honest gain of the instructions is X1o against B2:
  **3.03x** in cycles and 3.02x in instructions (expand 5.51x, project 6.17x; depthwise and residual run the same
  scalar code, the depthwise stage gains 1.27x only from Xqrequant in the fused pass). B1 -> B2 on the depthwise
  stage: 41.27M -> 12.70M cycles (3.25x).
- Where the cycles go in X1o (24.34M): depthwise 41.0%, residual add 19.2%, expand 22.4%, project 17.5%. 3.25M
  cycles (13.4%) are lost beyond one per instruction: load-use stalls are gone from the 1x1 layers (1 each,
  was 677,377 per layer in X1; the cure was keeping the loads ahead of the asm with volatile loads), 24,266
  remain in depthwise, 361,756 are store-to-load structural stalls (gather loop and output stores), and the
  rest (about 2.9M) is control-flow flushes by inference (the counters do not split taken branches).
- New bottlenecks after X1o: (1) depthwise, still scalar at about 4.4 instructions per MAC; (2) the residual add
  (150,528 calls to `multiply_by_quantized_multiplier`, 19% of cycles now), which a fused or table-free version
  would shrink; (3) the 1x1 layers' gather and store-to-load stalls; (4) loop and address overhead that a
  hardware loop or post-increment access would remove (the extension candidates).
- Caveats: B2 is one reasonable optimization of the scalar code, not a proven optimum, so 3.03x is relative to
  this B2 (further scalar tuning could shrink B2 and raise the ratio). The Xqmac8 1x1 kernel is specialised for
  `c_in` 24 and 72 and needs 8-byte aligned weight rows on this core. Same memory-model caveats as the previous
  entry (ideal memory, no caches, no predictor); no area/Fmax result yet.

### 2026-12-01 — Phase 6 step 3: more kernel work (Xqmac8 depthwise, blocked scalar conv, residual) and a corrected Spike measurement
- Why: the team judged that the midterm B1 and X1 levels could still improve; this step supersedes the B2/X1o
  numbers of step 2 (same kernels, plus the changes below). B1 and X1 are still unchanged.
- Changes (DESIGN.md, "Software-optimized kernels"):
  - `conv1x1_int_requant` (B2): 4 output channels x 2 pixels per pass with `c_in` 24/72 compiled as constants.
  - `depthwise_conv3x3_int_b2`: three pixels per iteration, so the window rotates once per three outputs.
  - `residual_add_requant` (B2 and X1o): shift and rounding hoisted, no per-element function call (the old loop took 62 cycles per element: 4,666,388 cycles / 75,264 elements; now 26).
  - `depthwise_conv3x3_xq` (X1o): Xqmac8 is a dot product, so one `xqmac8` computes one kernel row of one output
    (window in lanes 0..2, weights `[w0 w1 w2 0 0 0 0 0]`, ignored lanes multiply zeros). Windows come from byte
    shifts of aligned 64-bit words and their neighbours (`x = c<<8 | p>>56`, `y = c>>8 | n<<56`), so there is no
    misaligned access; padding words are all-zp and the accumulator starts at `-zp*sum(w)`. Needs `w_dim % 8 == 0`
    (56 here), otherwise it falls back to the B2 kernel. This reverses the earlier statement that Xqmac8 does not
    help depthwise.
  - Tried and rejected: loading the per-channel constants first and storing last (volatile) in the 1x1 epilogue
    removed the store-to-load stalls but added instructions: 123,016 -> 127,485 cycles at 8x8.
- Verification (PASS): `scripts/build_and_run_kernel_test.sh` (now also covers the blocked conv, the residual add and
  `depthwise_conv3x3_xq` incl. fallback widths) under Spike scalar and with the real instructions, on both RTL cores,
  and the complete block3 golden comparison on the RTL for B2 and X1o. `scripts/rtl_run_all.sh` exit 0, CSV 40 rows.
- Complete block3, 56x56, cycles (stage = kernel + bias + requantize):
  | stage | B2 (step 2) | **B2** | X1o (step 2) | **X1o** |
  |---|---:|---:|---:|---:|
  | expand (24->72) | 29,994,119 | 25,020,417 | 5,440,653 | 5,440,653 |
  | depthwise 3x3 | 12,703,236 | 11,268,637 | 9,968,847 | 4,239,755 |
  | project (72->24) | 26,329,689 | 20,847,956 | 4,266,638 | 4,266,637 |
  | residual add | 4,666,388 | 1,956,929 | 4,666,388 | 1,956,929 |
  | **total cycles** | 73,693,432 | **59,093,939** | 24,342,526 | **15,903,974** |
  | total instructions | 63,632,564 | 50,870,617 | 21,088,802 | 13,971,880 |
  | CPI | 1.158 | 1.162 | 1.154 | 1.138 |
  | speedup vs B0 (176,082,316) | 2.39x | **2.98x** | 7.23x | **11.07x** |
  Against matching software: X1o vs B2 = **3.72x** in cycles (3.64x in instructions): expand 4.60x, project 4.89x,
  depthwise 2.66x, residual 1.00x (same code). The midterm X1 (69.84M) is slower than B2 (59.09M): its 2.52x over B0
  was mostly software, which is why B2 and X1o are the fair pair. B2 is now 2.98x over B0 and 2.82x over B1.
- 8x8 kernels on the RTL (cycles / instructions): fused 1x1 layer 519,209 / 445,802 (B2) -> 123,016 / 105,967 (X1o);
  depthwise 183,805 / 174,428 (B2) -> 73,376 / 67,311 (Xqmac8) vs 783,653 / 643,395 (B1); at 8x8 each row is one
  64-bit word, so the 56x56 gain is larger (the block3 depthwise stage went 11.27M -> 4.24M).
- X1o time split (15.90M): expand 34.2%, depthwise 26.7%, project 26.8%, residual 12.3%. 1.93M cycles (12.1%) are
  lost beyond one per instruction: 11,955 load-use stalls, 357,650 store-to-load stalls, the rest (about 1.56M) is
  control flow by inference. B2 still has 1.36M + 0.68M load-use stalls in its two 1x1 layers (the compiler does not
  software-pipeline the blocked loop), so B2 could still shrink by a few percent: the 3.72x is against this B2.
- Spike measurement correction: `scripts/measure_phase4.sh` totals were rounded up to a multiple of 5,000 because crt0
  spins on `j .` until Spike's next interleave boundary notices the exit; `parse_spike_log.py` now reports `spin` and
  `total_net` (self-jump instructions removed) and `results/phase4_instruction_mix.csv` has 14 rows (the original
  six raw totals are unchanged). Net of the spin loop: conv1x1 966,809 -> 231,072 (4.18x), requantize 84,096 ->
  51,825 (1.62x), depthwise 838,092 -> 692,370 (1.21x). Every row contains the harness data fill (`fill_only` row:
  49,358 net instructions), so kernel-only = net - 49,358 for rows that use the filled buffers; that makes Spike and
  RTL agree to within the CSR-read overhead (X1o conv 105,952 vs 105,967; Xqmac8 depthwise 66,928 vs 67,311).
  Improved kernels on Spike, kernel-only: depthwise B1 643,012 -> B2 174,045 (3.69x) -> Xqmac8 66,928 (2.60x);
  fused 1x1 layer B2 445,787 -> X1o 105,952 (4.21x); residual add 56,473 -> 30,400 (1.86x).
- Next bottlenecks: the 1x1 layers (gather per pixel, 4 channels per pass, store-to-load stalls) now take 61% of X1o;
  then depthwise and the residual add; remaining loop and address overhead would be the hardware-loop /
  post-increment extension targets. Still no area or Fmax result (workstation).

### 2026-12-15 — Phase 6c (X2): `Xqld8pi` post-increment load, designed, implemented, measured negative
- Why: user asked to do everything not blocked on the workstation; chose "post-increment load/store" from the
  candidates listed above, since the 1x1 layers (61% of X1o) still pay a separate address-increment instruction per
  packed operand per 8-byte chunk.
- Design: `Xqld8pi rd, rs1` (custom-0, `funct3=111`, `funct7=2`, `rs2` unused/`x0`): `rd = mem64[rs1]; rs1 += 8`.
  Implemented at all three levels like Xqmac8/Xqrequant: software model (`xq_ld8pi` macro in
  `src/kernels/xqmac.h` — a macro, not a function taking `T**`, so `"+r"` ties directly to the caller's pointer
  variable instead of forcing a memory round-trip through a double indirection), a real Spike instruction
  (`src/spike_ext/xqnn.cc` case 2, writing the incremented address straight into `XPR[insn.rs1]` via
  `p->get_state()->XPR.write()`, guarded against `rs1==x0`), and a directed test
  (`src/xqmac_test/main.c::directed_xqld8pi`, passes under `-DXQMAC_USE_INSN`).
- Build gotchas hit along the way (new, worth keeping): (1) `p->get_mmu()->load<uint64_t>(addr)` needs
  `#include "mmu.h"` in the Spike extension (class is only forward-declared via `rocc.h`/`processor.h`); (2) this
  Spike's `mmu_t::load<T>` takes an `xlate_flags_t` (not a `bool`) as its second argument, and its default `{}`
  already means `require_alignment=false` (misaligned access permitted), matching a plain `ld` under Zicclsm — no
  extra argument needed.
- Measured (rejected): substituted into `conv1x1_xq_core`'s inner loop (5 operand loads per 8-byte chunk: the
  gathered activation vector + 4 weight rows) in place of 5 `xq_ld8_early(&buf[k])` calls. Spike instruction count
  for the 8x8 fused 1x1 layer went from 155,310 to 156,980 — **worse**. `load` dropped 34,858 -> 17,897 (those
  became `custom`, as expected), but `alu` rose 64,995 -> 69,483 and `store` rose 20,019 -> 20,338, for a net
  increase. Likely cause: register pressure — the loop already carries 4 live 64-bit accumulators plus loop/channel
  counters; 5 more live pointers (one per operand, since each needs independent post-increment) appears to force
  spills that cost more than the address-increment instructions removed.
- Disposition: reverted in the shipped kernel (`conv1x1_xqmac_requant` keeps the 155,310 version); `Xqld8pi` itself
  stays implemented and tested in the repo as a documented negative result (not wired into CV-Wally RTL, since
  there is no point synthesizing hardware for an instruction that regresses the one kernel it targeted). This is
  exactly the kind of finding the project spec asks for: measure, don't assume — a plausible ISA idea can lose to
  compiler register-allocation effects, and the fix (if any) is not obvious without more investigation (e.g.
  applying it only where fewer registers are live: the single-output-channel tail loop, or `depthwise_conv3x3_xq`
  which carries fewer live accumulators).
- Verification: `scripts/build_and_run_xqmac_insn.sh` and `scripts/build_and_run_kernel_test.sh` both exit 0
  (scalar and real-instruction builds) with `Xqld8pi` present but unused in the shipped kernel.
- STILL TODO at that time: Phase 6b workstation synthesis (area/Fmax), a different X2 if desired, final report polish, slides
  `.pptx`, git commit. [Resolved: synthesis 2026-12-16/18, X2 experiments A/B, report + slides in LaTeX, commit 2026-12-18.]

### 2026-12-17 — Phase 6b: Design Compiler synthesis, stock core vs Xqnn core
- Config: baseline (stock `wallypipelinedcore`, `CONFIG=syn_sram_rv64gc_noAtomic`) vs Xqnn
  (`CONFIG=syn_sram_rv64gc_noAtomic_xqnn`, derived config with `XQNN_SUPPORTED=1` via `bin/derivgen.pl`)
- Command (course workstation `ws24`, from `$WALLY/synthDC`):
  `make synth DESIGN=wallypipelinedcore CONFIG=<cfg> TECH=saed32psyn FREQ=1000 USESRAM=1 MAXOPT=1 SAIFPOWER=0`
  (Synopsys DC X-2025.06, `dc_shell-xg-t -64bit -topographical_mode`, SAED32 RVT std-cell + SRAM libraries)
- Setup issues fixed before the Xqnn run succeeded: derived config initially missing
  (`config/deriv/syn_sram_rv64gc_noAtomic_xqnn` did not exist until `derivlist.txt` was updated and
  `bin/derivgen.pl` rerun); `XQNN_SUPPORTED` was missing from all 7 stock `config/*/config.vh` files
  (derivgen silently fell back to 0) until added via a one-line `sed` insertion after the
  `ZICOND_SUPPORTED` line in each; RTL (`xqnn.sv`, `controller.sv` decode/forward/stall changes,
  `cvw.sv`, `datapath.sv`, `ieu.sv`, `config/shared/parameter-defs.vh`) had to be copied from the local
  repo to `~/cvw` via a two-hop `scp` (local -> bigbird -> ws24; direct `scp -J` broke on the bigbird
  login banner).
- Metrics (`$R/reports/area.rep`, `timing.rep`, FREQ=1000 MHz target, both runs timing-violated at
  that constraint):

  | Configuration | Total cell area (um^2) | Critical path (ns) | Fmax (1/critical path) |
  |---|---:|---:|---:|
  | Baseline (stock) | 3,381,216.58 | 1.968328 | ~508 MHz |
  | Xqnn | 3,390,499.702759 | 2.379758 (slack -1.410340, VIOLATED) | ~420 MHz |
  | Delta | +9,283.12 (+0.27%) | +0.411430 ns (+20.9%) | -17.3% |

- Observation: area overhead of `Xqmac8`+`Xqrequant` is negligible (+0.27%), but their single-cycle
  Execute-stage combinational datapaths (8-lane MAC tree, fixed-point multiply/round/shift/saturate)
  become the new critical path, cutting Fmax by about a sixth. Folding Fmax into the RTL cycle-count
  result (X1o vs B2 = 3.72x, EXPERIMENTS.md 2026-12-01) gives an effective wall-clock speedup of
  ~3.72 x 0.827 ~= 3.08x — still a clear net win, but smaller than the cycle-only figure suggests.
  No separate slack/Fmax extraction was done for the baseline beyond the reported critical path
  (1.968328 ns), so the comparison uses 1/critical_path for both sides rather than mixing slack-derived
  and critical-path-derived Fmax.
- Next step: none required (all mandatory spec items are now measured); optional future work is the
  documented two-cycle `xqrequant` fallback (DESIGN.md) to recover Fmax, or a different X2 extension
  (hardware loop / dual issue) targeting the remaining expand+project bottleneck (61% of X1o cycles).
  REPORT.md Section 6.3, README.md "Workstation synthesis", and STATUS.md row 6b updated with these
  numbers on this date.

### 2026-12-17 (evening) — Full re-run / audit of every result, with corrections
- Goal: do not trust the written reports; regenerate everything from the scripts and compare.
- Spike side (WSL Ubuntu): `build_and_run_smoke`, `build_and_run_block3`, `build_and_run_xqmac`, `build_spike_ext`
  (Spike rebuilt), `build_and_run_xqmac_insn`, `build_and_run_kernel_test`, `profile_phase3`, `measure_phase4` — all exit 0.
  `results/phase4_instruction_mix.csv` reproduced row for row. `results/phase3_instruction_mix.csv` on disk was
  an older format (no `spin`/`total_net`); regenerated, it now has the spin-corrected columns.
- RTL side: `rtl_run_all.sh` full run (Verilator 5.032, cvw base c78e9d2). XQNN-RTL test 0x38ef = 14,575 checks PASS;
  kernel tests PASS; block3 golden match for B0/B1/B2/X1/X1o; `results/phase6_rtl_cycles.csv` (40 rows) is
  byte-identical to the 2026-12-01 file (B0 176,082,316; X1o 15,903,974 cycles; ...).
- **Defect found #1 — `rtl_run_all.sh` was broken**: `src/xqmac_test/main.c` gained a directed `Xqld8pi` test on
  2026-12-15; the RTL core has no Xqld8pi, so the "xqmac kernel test, real instructions on rv64imc_xq" step trapped at PC 0
  (watchdog livelock) and the script aborted. Fix: the test is guarded by `#ifndef XQNN_NO_LD8PI`, and the RTL build
  passes `-DXQNN_NO_LD8PI`. Spike builds still run it.
- **Defect found #2 — stale logs**: `rtl_collect_results.py` reads every `<name>.log` in the artifact dir, so an aborted
  run silently reused 2026-12-01 logs. A full `rtl_run_all.sh` now clears `*.log` first.
- **Claim corrected — Phase 3 bottleneck statements**: "11-13% of instructions are `mul`, 7-9 instr per MAC" only holds for
  GEMM kernels (gemm32 13.1%/7.6, conv1x1 11.4%/8.7); depthwise is 4.9%/20.2, requantize 5.5%/18.2, whole block 8.3%/12.0.
  "Branches 13-16% elsewhere" holds only for the GEMM kernels (requantize 23.2%, whole block 20.1%; depthwise 28.0%).
- **Claim refined — conv1x1 reduction**: the midterm 4.13x/4.18x includes the harness data fill (49,358 instr) in both
  columns; kernel-only it is 917,451 -> 181,714 = 5.05x (matches RTL minstret 917,834 -> 182,097).
- **Claim refined — X2 `Xqld8pi`**: made reproducible (`-DXQ_X2_LD8PI`, row `conv1x1_fused_x2`, now 15 rows in the CSV):
  net 155,310 -> 156,974 (+1.1%; kernel-only 105,952 -> 107,616, +1.6%). Per-category deltas: load -17,025,
  custom +17,280, alu +4,610 (= 4 pointer copies x 1,152 output-channel groups), store +255, branch -3,456
  (spin-adjusted). The "register pressure / spills" explanation is only weakly supported (stores +255 only).
- New required metrics computed (REPORT.md 6.1): MAC/instr, load+store/MAC, custom-instruction share, code size
  (`nm -S` of the X1o block3 ELF).
- Not repeated here: Design Compiler synthesis (measured by the team on workstation ws24 on 2026-12-17; numbers kept as measured; raw reports copied into `results/synth/` on 2026-12-18), and the
  four RTL mutation experiments (re-run, 4/4 caught); the kernel mutation check was also re-run (2026-12-18, 12/12 caught, `scripts/kernel_mutation_check.py`). Arithmetic of every derived ratio in
  REPORT.md (3.72x, 2.82x, 0.85x, 11.07x, 34.2/26.7/26.8/12.3 %, 1.93M lost cycles, +0.27%, +20.9%, 3.08x) was recomputed
  from the CSV/reported values and is consistent.
- Caveat for the synthesis comparison: synthesis used `syn_sram_rv64gc_noAtomic`. CORRECTION (clean-room audit, later the same day): that config is NOT
  "rv64gc with FPU" as written above; derivlist chain noPriv->noFPU->noMulDiv->noAtomic gives M=0 (no multiplier), F=D=0, S=U=0,
  no MMU, no counters, but I/D caches and Zb*/Zk*/Zicond ON. The cycle counts use rv64imc (M=1, Zca, counters, no caches). The
  two cores differ, so the area/Fmax numbers do not describe the evaluated core. Matching configs `syn_rv64imc[_xqnn]` and
  `syn_sram_rv64imc[_xqnn]` were added to `scripts/rtl_sync_cvw.sh` (derivgen output checked) and must be synthesized.
  [Superseded 2026-12-18: those configs synthesize to an empty design; `syn_sram_imc[_xqnn]` replaced them, see the 2026-12-18 entry.]

### 2026-12-17 (late) — X2 experiment B: repacked weights + Xqld8pi (Spike, instruction counts)
- Why: experiment A (EXPERIMENTS 2026-12-15 / re-run above) lost because every operand needed its own pointer and the
  3-chunk loop (`c_in = 24`) could not amortize the per-group pointer copies. Idea B: repack the weights offline so the
  4 weight rows of an output-channel group are contiguous per 8-byte chunk (`conv1x1_pack_w4`), then one pointer walks
  the whole weight stream of a group (parameters are static data, so offline repacking is legitimate).
- Code: `conv1x1_pack_w4`, `conv1x1_xqmac_requant_pk` (`XQ_PK_MODE` 1 = plain loads, immediate offsets; 2 = Xqld8pi for
  activations+weights; 3 = Xqld8pi for the weight stream only), bench rows `pk_packonly`, `pk_mode1..3` in
  `scripts/measure_phase4.sh` (CSV now 20 rows). Correctness: `test_conv_pk` in `src/kernel_test/main.c` compares all three
  modes with the scalar reference (`build_and_run_kernel_test.sh`, exit 0 for modes 1-3). Mutation check: reordering the 4 rows or flipping a byte index in `conv1x1_pack_w4` makes the test fail (Spike exit 145 = 400+n mod 256) for all three modes.
- Method: every bench row contains the data fill; `pk_packonly` = fill + repack (59,954), so
  kernel(+prep) = row - 59,954, compared with the shipped X1o kernel = 155,310 - 49,358 = 105,952.
- Result (8x8 proxy, fused 1x1 layer, instructions, kernel + per-layer prep, repack excluded because it is offline):

  | Variant | Instr | vs shipped X1o | vs packed plain loads (mode 1) |
  |---|---:|---:|---:|
  | X1o shipped (separate rows, `xq_ld8_early`) | 105,952 | 1.00x | - |
  | packed, plain loads (mode 1) | 101,504 | -4.2% | 1.00x |
  | packed + Xqld8pi on activations and weights (mode 2) | 96,897 | -8.5% | -4.5% |
  | packed + Xqld8pi on weights only (mode 3) | **93,186** | **-12.0%** | **-8.2%** |

  Mode 3 per category vs mode 1 (net counts incl. fill): loads 34,031 -> 19,055, custom 18,432 -> 32,256, ALU 69,820 ->
  63,806. So Xqld8pi becomes a net win once the weights are repacked: -8.2% instructions attributable to the instruction
  (the other -4.2% is the software repacking alone). Mode 2 is worse than mode 3 because the activation pointer
  costs a copy per group while an immediate-offset load is free.
- Caveats: instruction counts only (Spike), not cycles. In the RTL Xqld8pi writes two registers (rd and rs1) and the
  CV-Wally register file has one write port, so a real implementation needs a second write port, its forwarding and hazard
  logic; area/Fmax impact unknown. Expected best case is below the instruction saving (load-use and flush stalls
  unchanged). Gain is for c_in = 24/72 only, 8x8 proxy size.
- Decision (user, 2026-12-17): keep X2 at the ISA level (option 1). No RTL for Xqld8pi; cycles and area/Fmax for it are future work.

### 2026-12-17 (night) — Clean-room audit, second pass
- Clean state: removed every `.elf`, all artifact logs, `results/*.csv`, the Verilator `wkdir` (both cores rebuilt from scratch),
  and reset the CV-Wally checkout to c78e9d2 (our changes saved as a patch, then re-applied by `rtl_sync_cvw.sh`).
  Ran scripts 01-09 in order, all exit 0. `phase3/phase4/phase6` CSVs byte-identical to the previous run and to 2026-12-01.
- Pristine-core check (previously only asserted): copied cvw, `git checkout` to c78e9d2, removed `xqnn.sv`, the XQNN lines and
  `rv64imc_xq`, built `rv64imc` with Verilator, ran `bench_b0` and `block3_b0`. Cycles/instret/stalls are **identical** to the
  XQNN_SUPPORTED=0 core (e.g. block3 B0 expand 63,576,226 / depthwise 50,487,705 / project 57,351,994 / residual 4,666,391), so adding
  Xqnn does not change the stock core's timing.
- RTL mutation tests re-run (4/4 caught by the 14,575-check test): no accumulator forwarding (FAIL chain-d1/d2), no accumulator
  load-use stall (FAIL load-use, mul-use), unsigned lanes (FAIL mac8-directed), no rounding (FAIL requant-directed); the real RTL
  was restored and passes again. Kernel mutation check re-run on 2026-12-18 with `scripts/kernel_mutation_check.py`: baseline passes; 12 deliberate single-line bugs (11 distinct sites: depthwise B2 edge/window rotation, bias+requantize bias and rounding, `xq_off` zero-point sign, 1x1 scalar 4x2 block, Xqnn 1x1 gather (two copies) and tail, Xqnn depthwise init sign / pixel shift / padding word) were all caught (12/12; exit codes 44-209). The list of the 2026-12-01 nine was not kept, so this is a fresh set.
- FINDING: `syn_sram_rv64gc_noAtomic` is not "rv64gc with FPU" (see the correction above): M=0, no FPU/MMU/counters, with caches.
  Added `syn_rv64imc[_xqnn]` / `syn_sram_rv64imc[_xqnn]` to `scripts/rtl_sync_cvw.sh`; derivgen output verified (M=1, Zca=1, Zicntr/Zihpm=1,
  COUNTERS=13, caches off, XQNN toggled). Synthesis of these on the workstation: PENDING. [Superseded 2026-12-18, see the last entry.]

## 2026-12-18 — synthesis of the evaluated core (rv64imc) and kernel mutation re-run
- `syn_rv64imc[_xqnn]` (derived from `syn_rv64i`, IROM/DTIM, `USESRAM=0`) and the `syn_sram_rv64imc[_xqnn]` variants failed in Design
  Compiler with `DCT-239 The design has zero cell area` / `OPT-1424` / `OPT-100`: elaboration was fine (all modules present) but
  `syn_(sram_)rv64i` sets IROM/DTIM on and BUS_SUPPORTED=0, nothing drives the memories, and the whole core was optimized away
  (also ZICSR=0 there). `diff` of `config.vh` against `syn_sram_rv64gc_noAtomic` showed the cause.
- Fix: `scripts/rtl_sync_cvw.sh` now defines `syn_sram_imc` / `syn_sram_imc_xqnn`, derived from `syn_sram_rv64gc_noAtomic` (working
  bus-based frame) with M=1, ZMMUL=1, ICACHE=DCACHE=0, ITLB/DTLB=0, BPRED=0, INSTR_CLASS_PRED=0, Zb*/Zk*/Zcb/Zicbo*/Zicond off,
  Zicntr/Zihpm on, COUNTERS=13. Run on ws24 with `FREQ=1000 USESRAM=1 MAXOPT=1 SAIFPOWER=0` (3.5 h; the xqnn run slightly longer),
  `nohup`/`disown` because a 2026-12-17 run died of an SSH disconnect during retiming.
- Result (raw in `results/synth/round2/`, summary in `results/synth/README.md`): stock 163,562.50 um^2 / 1.931079 ns; Xqnn 183,956.04 um^2 /
  2.333359 ns => **+12.47% area, +20.8% critical path, Fmax 518 -> 429 MHz**; leaf cells 54,620 -> 61,227; macro area 0. Time-adjusted
  speedup X1o/B2 = 3.7157 x 1.931079/2.333359 = 3.075; per area 3.30 (cycles) / 2.73 (time); vs. B0 in time 9.16.
  The earlier "+0.27% area" was a property of the reference core (caches dominate its area) and is no longer used for the area figure;
  its +20.9% critical path agrees with the new +20.8%. The old pair's raw reports were copied to `results/synth/old_pair/`
  (areas/critical paths match the reported numbers exactly: 3,381,216.583887 / 1.968328, 3,390,499.702759 / 2.379758).
- Xqnn critical path: 5 consecutive FADD cells (multiplier tree) then carry chain + clamp (~1.4 ns after the tree); the stock path has no FADD.
  Start/end points are retimed registers, so the instruction is not named.
- Kernel mutation check re-run (see the entry above): 12/12 caught. Report, slides, README, REPORT, DESIGN, STATUS updated with the new numbers.

## 2026-12-18 (evening) — incremental evaluation X1m and requantize per-element table
- New variant X1m = X1o without the `xqrequant` instruction: `conv1x1_xq_core` calls scalar `rq_scalar` (`-DXQ_MACONLY`), bias+requantize
  and residual stay scalar, depthwise uses `xqmac8` (`-DBLOCK3_X1M -DXQ_MACONLY -DXQMAC_USE_INSN`). `build_and_run_kernel_test.sh` now also
  checks the `XQ_MACONLY` build against the reference (exit 0); `rtl_run_all.sh` runs `block3_x1m` (golden-exact on RTL); `measure_phase4.sh` row
  `conv1x1_fused_x1m`. Full re-run of `rtl_run_all.sh` + `measure_phase4.sh`: every old row unchanged (B0 176,082,316; B1 166,860,704;
  B2 59,093,939; X1 69,839,352; X1o 15,903,974), `phase6_rtl_cycles.csv` now 45 rows.
- X1m: 23,048,596 cycles, 18,730,835 instructions, CPI 1.231 (7.64x vs B0). B2 -> X1m 2.564x, X1m -> X1o 1.449x (product 3.716x). Saved cycles vs B2:
  43,189,965, of which 36,045,343 (83.5%) by `xqmac8` and 7,144,622 (16.5%) by `xqrequant`. Per stage (B2 / X1m / X1o, Mcycles): expand 25.02 / 8.75 / 5.44;
  depthwise(+bias requant) 11.27 / 6.97 / 4.24; project 20.85 / 5.37 / 4.27; residual 1.96 / 1.96 / 1.96. Spike fused 1x1 kernel-only: 445,787 / 158,024 / 105,952.
- Requantize per output element (RTL, 4,608 outputs): instructions 19.2 (scalar) / 11.2 (xqrequant) / 13.3 (fused scalar) / 5.8 (fused xqrequant);
  cycles 27.2 / 13.2 / 18.3 / 6.9. Cross-check Spike vs RTL kernel instruction counts: conv/depthwise/fused rows agree within 383 instr (0.2%);
  requantize B0 differs by 4.8% (Spike 84,096 vs RTL 88,331), cause not isolated (suspected data-dependent saturate branches), RTL counts used.

## 2026-12-22 — configuration names aligned with the project spec; report, slides and figures simplified
- The final report, slides and front documents now use the spec's required configuration names: B0 = baseline RV64IMC,
  B1 = software-optimized RV64IMC, X1 = B1 software + Xqmac8 + Xqrequant, X2 = X1 + Xqld8pi (Spike only), plus
  X1⁻ = X1 without Xqrequant for the incremental evaluation. Mapping to the labels used in this log, the scripts and the
  CSV files: B1 = `B2`, X1 = `X1o`, X1⁻ = `X1m`; the midterm kernels `B1` and `X1` are called "midterm split" and
  "midterm Xq". No measurement was re-run or changed; only labels.
- `report/figures/pipeline.tex` redrawn as a simplified diagram (5 stages, register file with the added rd read port,
  forwarding with ForwardCE, Xqnn unit beside the ALU, XqE result mux, hazard unit); stock details (MDU, CSRs, branch
  compare, immediate extend, store-data path, internal Xqnn datapath) were removed. `report/figures/cycles.tex` now shows
  B0, B1, X1⁻, X1.
- Report: references section removed (user request), IEEE keywords and PDF metadata added, Table "Design-space summary"
  added, 6 pages. Slides: `slides/final_slides.pptx` added (speaker notes), title page shows the student ID.

## 2026-12-23 — slides: explanations added, author name
- Slides (`final_slides.tex`/`.pdf` and `final_slides.pptx`, now 10 pages: title + 9 content slides) gained two explanation
  slides: "Why a third register-file read port?" (`xqmac8` reads rs1, rs2 and the old rd; alternatives: dedicated
  accumulator register, two-cycle read) and "Instruction evaluation: xqmac8 and xqrequant" (per-instruction table:
  Spike kernel instructions, MAC/instr and per-output costs, RTL kernel cycles, block-level 2.56x / 1.45x, and the fused 1x1
  layer step by step 445,787 -> 158,024 -> 105,952). The X2 slide now explains
  `xqld8pi` (semantics, motivation, +1.6% / -12.0% result, second write port). The chart caption states why X2 has no bar
  (no RTL, no cycle count); the report's Fig. 2 caption says the same. "Thank you / Questions" removed.
- Author shown as 黎家康 in report, slides and script. The "replaces ~18 scalar instructions" phrase was dropped from the
  slides in favour of the measured per-element numbers (Spike B0 requantize is 18.2 instructions per output, RTL 19.2).
- Presenter script re-timed for the 9 content slides (sum 8:00). No measurement changed.
- Report (`report/main.tex`, now 7 pages) and `REPORT.md` received the same explanations: why `xqmac8` needs a third
  register-file read port (it reads rs1, rs2 and the old rd; alternatives and their costs), the purpose of `xqrequant`
  (19.2 instructions / 27.2 cycles per output in scalar code), and what `xqld8pi` replaces (`ld` + `addi`; 5 operands per
  8-byte chunk). The report's author block now shows the student ID instead of the university name, as on the slides.
  `REPORT.md` §4 no longer says synthesis "confirms" which instruction limits the clock: the retimed register names do
  not identify it, so it now says the result is consistent with the single-cycle datapath, as the report does.
- Slides restructured around midterm -> final (beamer and pptx, 11 pages: title + 10 content slides):
  1 midterm recap (Spike instruction counts from `slides/MidtermProject.pptx` / `results/phase4_instruction_mix.csv`,
  column `total`: conv 1x1 970K -> 235K 4.13x and requantize 85K -> 55K 1.55x with "X1 (midterm)", depthwise
  840K -> 695K 1.21x with "B1 (midterm)", with a box defining the midterm labels), 2 the two instructions, 3 final-phase
  goals and a configuration table that puts the midterm labels (RTL `B1` 166.9 M, `X1` 69.8 M cycles) next to the spec
  ones (B1 59.1 M, X1- 23.0 M, X1 15.9 M) to show why B1/X1 follow the spec in the final phase, 4 third read port,
  5 microarchitecture, 6 RTL cycles + verification box, 7 instruction evaluation, 8 cost, 9 X2, 10 conclusion. The
  "Problem" slide was folded into slides 1 and 3. Each data slide names its source file. Presenter script rewritten for
  the new order (about 7:25). No measurement changed.
- Slides trimmed (10 pages: title + 9 content slides): the separate "third read port" slide was folded into a short box
  on the microarchitecture slide, the RTL-results slide now comes before the microarchitecture slide, the midterm-label
  note and all per-slide source lines were removed (sources stay in `slides/presenter_script_final.md`). Script
  re-timed to about 7:10. No measurement changed.
- Slide text corrected: "X1 (midterm)" uses `xqmac8` only in the 1x1 layers and keeps the midterm split kernel for
  depthwise (with `xqrequant` in its requantize step), as recorded in the Phase 6 block table above; it is no longer
  described as "B0 kernels with no other change". Midterm table rows now name the layer (expand 24->72, depthwise 72 ch,
  requantize 72 ch). Slides 6-8 (instruction evaluation, cost, X2) simplified to the main numbers only.
- Slide 1 gained a small diagram of the four layers of the block (expand 24->72, depthwise 72 ch, project 72->24,
  residual add; requantize at the end of each layer). The conclusion no longer repeats the midterm number or the
  "co-design" line. Script re-timed to about 7:20.
- Instruction evaluation moved before the microarchitecture slide (order: result -> instruction evaluation ->
  microarchitecture). Slide 3 no longer lists the midterm B1/X1 rows or the "why redefined" note; the midterm labels
  stay on slide 1 only. Hand edits made in `final_slides.pptx` (slide 1 "skip connection", slide 3 X2/8x8 mentions,
  slide 4 caption and "midterm's open issue") copied to the beamer source. Script re-timed to about 7:05.
- X1⁻ removed from the slides (configuration table, cycle chart, instruction-evaluation slide, notes, scripts and the
  related Q&A); the slides compare B1 and X1 directly. The slide chart is `slides/cycles_slides.tex` (copy of
  `report/figures/cycles.tex` without the X1⁻ bar); the report and its figure keep X1⁻. Slide 3 gained one note:
  the final B1 is not the midterm B1 (midterm: depthwise branch removal only; final: every layer optimized, per
  DESIGN.md "Software-optimized kernels"). No measurement changed.
- Slides 6-9 (microarchitecture, cost, X2, conclusion) simplified to one message each: the third read port in two
  sentences; area and Fmax only (critical path, per-area 2.73x and the fix moved to the script/Q&A); X2 as what it
  does, its result and why it is not in RTL; conclusion as three numbers plus next step. Script re-timed to about 6:35.
- `final_slides.pptx` restyled to the look of the beamer PDF (seahorse colours sampled from the PDF: D6D6EF title bar,
  257DE0 frame titles, 3333B3 block titles, red alert title, booktabs tables, no block backgrounds); the conclusion
  uses the same bullets as the PDF. The cost table again shows the critical path (1.931 -> 2.333 ns, +20.8 %), in
  both the PDF and the PPTX, since the 3.07x time speedup is computed from it. Checked by exporting the PPTX to PDF
  with PowerPoint.
- `final_slides.pptx` theme changed again to a clean light theme (white slides, navy titles, light-grey content
  cards, navy table header, light-red card for "Not built in RTL", navy title slide); content unchanged and equal to
  the PDF. Checked by exporting the PPTX to PDF with PowerPoint.
- Slide 6 uses a simpler pipeline figure, `slides/pipeline_slides.tex`, limited to what DESIGN.md ("CV-Wally RTL
  implementation") states: five stages, the custom-0 decode (XqE), the third register-file read port (rd), the Xqnn
  unit next to the ALU (one cycle) and the XqE result mux; Memory/Writeback drawn as unchanged. The detailed figure
  stays in the report (`report/figures/pipeline.tex`).
- The "Instruction evaluation" slide was removed (beamer, pptx, notes, scripts); slides renumbered, now 9 pages
  (title + 8 content slides), script about 5:55. The per-instruction kernel numbers stay in the report and README.

## 2026-12-24 — course name removed from the title pages
- The line "Advanced Computer Architecture" was removed from the report's author block (`report/main.tex`, now
  "Student ID ... / Term Project, Final Report"; `main.pdf` rebuilt, still 7 pages), from the header of `REPORT.md`
  and from the title page of the slides (`final_slides.tex`/`.pdf`, `final_slides.pptx`). Midterm files and folder
  paths are unchanged.
