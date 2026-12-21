# ISA Extension Design

Configuration names follow the project spec (B0 baseline, B1 software-optimized, X1 = B1 + Xqmac8/Xqrequant,
X1⁻ = X1 without Xqrequant, X2 = X1 + Xqld8pi); "midterm split" and "midterm Xq" are the midterm kernels.
Scripts and CSV files use the older labels; see the mapping table in README.md.

## Model & Quantization Scheme (Phase 1, decided 2026-09-10)

- **Model**: MobileNetV3-Large (torchvision pretrained, ImageNet1K_V2 weights), 5.48M params —
  matches spec's recommended candidate table. Real pretrained weights (not synthetic).
- **Representative unit chosen for first bare-metal port**: `features[3]`, an `InvertedResidual`
  block with no squeeze-excite (simplest complete block covering 2 major operator types):
  expand pointwise conv (24->72, 1x1) -> depthwise conv (72ch, 3x3, pad1) -> project pointwise
  conv (72->24, 1x1) -> residual add. Operates on a 56x56 spatial feature map.
  Satisfies the spec's minimum "Evaluation Coverage": 2 major operators (pointwise conv ~=
  GEMM, depthwise conv) + 1 complete CNN block.
- **BatchNorm folding**: each Conv2dNormActivation's BN is folded into the preceding conv's
  weight/bias analytically (`W' = W * gamma/sqrt(var+eps)`, `b' = beta - gamma*mean/sqrt(var+eps)`)
  so inference is pure conv+bias, no separate BN op needed at runtime.
- **Weight quantization**: INT8, per-output-channel symmetric (zero_point = 0). scale[oc] =
  max(abs(W[oc])) / 127.
- **Activation quantization**: INT8, per-tensor asymmetric (nonzero zero-point), calibrated from
  observed min/max over a synthetic calibration batch (16 random ImageNet-shaped Gaussian images
  run through the real pretrained float model). Using synthetic (non-photographic) calibration
  data is a known limitation — it widens activation ranges vs real images and increases
  quantization error (~4.9% max relative error vs the float model for this block) — but this is
  irrelevant to the project's grading, which verifies bit-exact kernel correctness against our
  own quantized reference, not ImageNet classification accuracy.
- **Requantization** (TFLite/gemmlowp-style, matches the project's required pipeline exactly):
  `accumulator (int32) -> multiply by fixed-point multiplier (int64) -> round -> right-shift ->
  add zero_point -> saturate to [-128,127]` (or `[zero_point,127]` when fused with ReLU).
  Multiplier decomposition: `real_multiplier = q_fixed * 2^(shift-31)`, `q_fixed` in `[2^30,2^31)`,
  computed via `math.frexp` (see `multiply_by_quantized_multiplier` in both the Python reference
  and `src/kernels/kernels.c` — implementations are numerically identical, verified bit-exact
  under Spike).
- **Residual add**: both branches (project-conv output and original block input) are rescaled to
  a common domain via their own multiplier/shift, added as int64, then requantized once to the
  output scale/zero-point.
- **Reproducibility**: `scripts/model_prep/export_block3.py` (extraction + quantization + Python
  integer golden reference) -> `scripts/model_prep/export_to_c.py` (writes
  `src/model_data/block3_params.h` and `block3_golden.h`) -> `src/kernels/kernels.c` +
  `src/block3_test/main.c` (bare-metal C reproduction) -> `scripts/build_and_run_block3.sh`
  (build + run under Spike, exit code 0 = bit-exact match). Python env: WSL venv at
  `~/riscv-tools/pyenv` (torch/torchvision CPU-only, see docs/toolchain_setup.md).
- **Known toolchain requirement**: bare-metal code with large static arrays must be compiled with
  `-mcmodel=medany` (RAM base 0x80000000 is right at the edge of the default `medlow` model's
  absolute-addressing range, causing `R_RISCV_HI20 relocation truncated to fit` otherwise).

## Status
The ISA extension is implemented and verified at three levels: C software models (`src/kernels/xqmac.h`),
a Spike extension (`src/spike_ext/xqnn.cc`) and CV-Wally RTL (`rtl/`, Phase 6). The semantics below were
chosen from the Phase 3 bottleneck profile (see EXPERIMENTS.md).

**Phase 4 step 1 done (2026-10-07):** instruction semantics locked and validated as C software
models (`src/kernels/xqmac.h`); `conv1x1_xqmac` rewritten to use them and proven bit-exact
against the scalar `conv1x1_int` reference plus directed edge-case tests
(`scripts/build_and_run_xqmac.sh`, Spike exit 0).

**Phase 4 step 2 done (2026-10-07):** both instructions implemented as a real Spike extension
(`src/spike_ext/xqnn.cc`, custom-0 opcode 0x0b) and emitted from the kernel via `.insn` inline asm
(`-DXQMAC_USE_INSN`). Functionally verified bit-exact (`scripts/build_and_run_xqmac_insn.sh`) and
measured **4.13× dynamic-instruction reduction** for conv1x1 (B0 970k → midterm Xq 235k; 13,824 retired
xqmac8 = 8 MACs each), **1.55×** for requantize (Xqrequant), and **1.21×** for depthwise from the
midterm interior/border software split (branches 28%→21%) — meets the required ≥2× GEMM/FC target
(`scripts/measure_phase4.sh`, `results/phase4_instruction_mix.csv`, EXPERIMENTS.md 2026-10-07).
With the midterm Xq kernels the new dominant category is ALU (51%: address generation, loop control, `zp·colsum` correction),
motivating hardware-loop / post-increment / fused extensions next. Remaining before midterm: push
Phase 3+4 to GitHub and write the report; then CV-Wally RTL.

## `Xqmac8` — packed INT8 multiply-accumulate

- **Purpose**: confirmed by Phase 3 Spike profiling (EXPERIMENTS.md, 2026-09-12): in the naive
  scalar GEMM kernels only ~11-13% of dynamic instructions are the actual `mul` (depthwise 4.9%, requantize 5.5%), while ~7.6-8.7 total
  instructions retire per useful MAC (sign-extension, zero-point subtraction, address
  computation, load/store). Folding 8 loads + 8 sign-extends + 8 muls + 8 adds into one packed
  instruction directly targets this dominant overhead category.
- **Semantics**: `acc += A0*W0 + A1*W1 + ... + A7*W7` over 8 packed INT8 lanes. Reference
  implementation: `xqmac8()` in `src/kernels/xqmac.h` (validated bit-exact, 2026-10-07).
- **Operand/accumulator model** (locked 2026-10-07):
  - Two 64-bit GPR source operands `rs1`, `rs2`, each holding 8 **signed INT8** lanes
    (lane i = bits [8i+7:8i], little-endian).
  - Accumulator is a 32-bit GPR, read-modify-write: `rd = rd + dot8(rs1, rs2)`. 32 bits is
    sufficient — worst case is 8*128*128 = 131072 per instruction, and a full K=512 reduction
    stays below 2^24, far inside int32. This avoids a wider/second accumulator register.
  - **Zero-point handling (resolves the "packed INT8 is broken by (a-zp)" risk):** Xqmac8 does
    NOT subtract the activation zero-point. The kernel folds it out of the inner loop once per
    output channel using `sum((a-z)*w) = sum(a*w) - z*sum(w)` (weights are symmetric, zp_w=0,
    so only the activation term needs correction). The packed operands therefore stay true INT8
    and the 8-lane packing is never widened to 9 bits.
  - **Data layout (resolves the CHW packed-load risk):** `conv1x1_xqmac` gathers each output
    pixel's `c_in` activations into a contiguous scratch buffer once, then reuses it across all
    `c_out` channels. Weights `w[oc*c_in+ic]` are already contiguous in the reduction dimension,
    so after the gather BOTH operands feed packed 64-bit loads. The gather also directly attacks
    Phase-3 bottleneck #3 (no activation reuse across output channels).
  - Tail handling: `c_in` not a multiple of 8 falls back to scalar MACs for the remainder (all
    block3 configs have c_in in {24,72}, both divisible by 8, but the kernel stays general).
- **Encoding** (final): custom-0 opcode `0001011`, R-type, `funct3 = 111`, `funct7 = 0000000`;
  emitted as `.insn r 0x0b, 7, 0, rd, rs1, rs2`. `rd` is both the accumulator input and the result, so
  the instruction reads three registers (`rs1`, `rs2`, `rd`) and writes one. Bits 63:32 of the old `rd`
  are ignored; the 32-bit sum is sign-extended into `rd`.

## Requantization instruction

- **Purpose**: fuse `accumulator -> fixed-point multiply -> round -> shift -> zero-point add ->
  saturate` into one op (Phase-3 showed ~18 instr per output element for this "single" operation).
- **Semantics**: `xqrequant()` in `src/kernels/xqmac.h` — `real_multiplier = q_fixed * 2^(shift-31)`,
  round-half-up on the right shift, add zero-point, saturate to `[lo, hi]` (lo = zero_point when
  fused with ReLU, else -128; hi = 127). Numerically identical to
  `multiply_by_quantized_multiplier()` + clamp in `src/kernels/kernels.c` (so it stays bit-exact
  against the Phase-1 golden reference).
- **Encoding** (final): custom-0 opcode `0001011`, R-type, `funct3 = 111`, `funct7 = 0000001`;
  `.insn r 0x0b, 7, 1, rd, rs1, rs2`. `rs1[31:0]` = int32 accumulator. `rs2` packs the parameters that
  would not fit in one R-type operand set: `q_fixed` in bits 31:0, `shift` (int8) in 39:32, `zero_point`
  (int8) in 47:40, `relu` in bit 48 (bits 63:49 ignored). Saturation bounds are implied: `hi = 127`,
  `lo = -128`, or `lo = zero_point` when `relu = 1`. `rd` = saturated INT8 sign-extended to 64 bits.
  Supported range: `n = 31 - shift` in [1, 62] (all block3 channels have `n` in 35..42); outside
  it the Spike model and the RTL are not required to agree.

## CV-Wally RTL implementation (Phase 6)

Files: `rtl/src/ieu/xqnn.sv` (new execution unit) and small edits to `regfile.sv`, `controller.sv`,
`datapath.sv`, `ieu.sv`, `cvw.sv`, `parameter-defs.vh` (all under `rtl/`, applied to a CV-Wally checkout by
`scripts/rtl_sync_cvw.sh`; base: `openhwgroup/cvw` commit `c78e9d24a5eb6e825d63a83e1f2e94560d632db1`).
The extension is a config switch: `XQNN_SUPPORTED` (0 = stock core, cycle
identical to the baseline; 1 = Xqmac8 + Xqrequant). RV64 only.

Configs (generated by `scripts/rtl_gen_configs.sh` from the stock `rv64i`): `rv64imc` = RV64IMC + Zicsr +
Zicntr/Zihpm counters, 8 MB DTIM/IROM at 0x80000000, no caches, no branch predictor (B0/B1 hardware);
`rv64imc_xq` = the same with `XQNN_SUPPORTED = 1` (X1 hardware). For the workstation synthesis the sync
script also appends the derived config `syn_sram_rv64gc_noAtomic_xqnn` (Xqnn on top of the course's
reference config `syn_sram_rv64gc_noAtomic`) to `config/derivlist.txt`.

Microarchitecture (5-stage in-order pipeline, F D E M W):
- **Decode** (`controller.sv`): opcode `0001011`, `funct3 = 111`, `funct7[6:1] = 0`. The instruction is
  decoded as an R-type that writes `rd` from the ALU result path; a pipelined `XqE` bit selects the Xqnn
  result instead of the ALU result. Any other custom-0 encoding stays an illegal instruction.
- **Third register read**: Wally's register file has two read ports. A third combinational read port
  (`a4 = InstrD[11:7]`, i.e. `rd`) feeds `R3D -> R3E`. This is the main hardware cost of keeping the
  accumulator in a GPR (read-modify-write) instead of a dedicated accumulator register.
- **Forwarding**: the accumulator gets its own 3-input mux (`ForwardCE`: register file / W / M), driven
  like `ForwardAE/BE` but comparing `RdE` (the accumulator register) with `RdM`/`RdW`. Dependent
  `xqmac8` chains therefore run back to back (result available at the end of E, forwarded from M).
- **Hazards**: `MatchDE` also compares `RdD` with `RdE` for a decoded `xqmac8`, so a load, `mul` or CSR
  read that produces the accumulator stalls one cycle exactly like it does for `rs1`/`rs2`.
- **Execute**: `xqnn.sv` is purely combinational in E. `xqmac8`: eight signed 8x8 multipliers, an adder
  tree and a 32-bit add with the accumulator. `xqrequant`: one 32x32 signed multiplier, +2^(n-1), a
  64-bit arithmetic right shift by `n`, +zero_point and a saturating clamp.

Verification (Verilator, `scripts/rtl_run_all.sh`):
- `src/xqnn_rtl_test/main.c`: every case runs on the real instruction and on an independent scalar reference
  in the same program: directed edge cases, 4000 random cases per instruction (with garbage in the
  ignored register bits), accumulator chains at distance 1/2/3, load/mul/ALU -> accumulator,
  `rd == rs1`, `rd == rs2`, `rd = x0`, a flushed wrong-path instruction. Mutating the forwarding, the
  stall, the sign extension or the rounding in the RTL makes this test fail (checked).
- `conv1x1_xqmac`/`requantize_per_channel_xq` produce byte-identical results to the scalar kernels on the
  core, and the complete 56x56 block3 reproduces the Python golden output with every kernel variant.

Known limits and open risks (measured in Phase 6b, 2026-12-16/18, Design Compiler on the course workstation; raw
reports in `results/synth/`):
- Timing: the `xqrequant` path (32x32 multiply, 64-bit add, shift, clamp) and the `xqmac8` path (8
  multipliers + adder tree) are both in the single-cycle Execute stage and the critical path grew
  1.931 ns -> 2.333 ns (+20.8%, Fmax ~518 -> ~429 MHz) on the evaluated rv64imc core (reference core: +20.9%). The Xqnn path
  contains a 5-deep full-adder chain; registers are retimed so the instruction is not named in the report. The fallback, not
  implemented, is a two-cycle `xqrequant` that reuses the MDU stall mechanism (one more stall cycle, no new forwarding paths).
- Area: +12.5% on the rv64imc core without caches (163,562.50 -> 183,956.04 um^2: +19.9k combinational, +65 flops). The reference
  core `syn_sram_rv64gc_noAtomic` (no M, with caches) shows only +0.27% because its caches dominate the area, so it is not used
  for the area figure. The synthesis frame is bus-based (caches off), not IROM/DTIM. No per-module area of the added hardware (third
  read port, forwarding mux, 8 multipliers, requantize datapath) was extracted because `MAXOPT=1` flattens the design.
- The cycle numbers use the ideal-memory `rv64imc` config (1-cycle DTIM/IROM, no caches, no branch
  predictor), so they isolate core effects; cache and memory effects are a separate extension.

## Software-optimized kernels (B1 and X1)

The midterm split (interior/border depthwise split, 1.21x on Spike) only removed boundary-check branches and left
the inner loops naive. To measure the ISA gain against a fair software baseline, the same techniques are applied
to the scalar kernels (B1, no new instruction) and to the kernels using Xqmac8/Xqrequant (X1). The midterm kernels are
kept unchanged so the midterm numbers stay reproducible. All new kernels are bit-identical to the reference
kernels (`src/kernel_test/main.c`, `scripts/build_and_run_kernel_test.sh`, plus the golden block3 comparison).

- `depthwise_conv3x3_int_b2` (B1 and X1): the 9 weights and the 3x3 window stay in registers, so each output
  costs 3 loads and 9 multiplies. The zero point is subtracted once: `sum((a-z)w) = sum(a*w) - z*sum(w)`, which
  also makes padding free (a padded tap reads as `z` and contributes `z*w - z*w = 0`): missing rows come from a
  zero-point row, the first and last column start/end the sliding window at `z`. No per-tap boundary test.
  Three output pixels are produced per loop iteration.
- `bias_requantize_per_channel[_xq]`: bias add and requantize in one pass over the accumulator instead of two;
  the scalar version computes the shift and rounding constant once per channel, the Xqrequant version packs the
  `rs2` parameters once per channel and issues two loads before the two instructions that use them (the
  compiler cannot schedule loads across the inline asm, so a single load stalls the consumer every iteration).
- `conv1x1_int_requant` (B1): the whole 1x1 layer as one kernel (conv + bias + requantize, no int32 buffer):
  4 output channels x 2 pixels per pass (8 live accumulators), `c_in` = 24 and 72 specialised as constants, and
  `off[oc] = bias[oc] - zp_in*sum(w[oc])` folded in once.
- `conv1x1_xqmac_requant` (X1): same fusion with Xqmac8. Per pixel the activations are gathered once; four
  output channels are computed per pass (one activation load and four weight loads feed four `xqmac8`),
  accumulators stay in 64-bit registers (`xqmac8_64`, no `sext.w` between instructions), `xqrequant` writes int8
  directly, and `c_in` = 24 and 72 are compiled as constants so the weight-row offsets become immediates.
  `xq_ld8_early` (volatile load) keeps the loads ahead of the asm.
- `depthwise_conv3x3_xq` (X1): `xqmac8` is a dot product, so one instruction computes one kernel row of one
  output (3 taps in lanes 0..2, weights packed as `[w0 w1 w2 0 0 0 0 0]`; the unused lanes multiply zero), three
  instructions per output. The windows are built from byte shifts of aligned 64-bit words and their neighbours
  (`c<<8 | p>>56`, `c>>8 | n<<56`), so there are no misaligned loads; the border words are filled with the zero
  point, and the accumulator starts at `-zp*sum(w)` like the scalar version. Requires `w_dim % 8 == 0` and 8-byte
  aligned rows; otherwise it calls the B1 kernel.
- `residual_add_requant` (B1 and X1): the shift and rounding are hoisted out of the loop and the two rescalings
  are inlined (the original per-element helper calls cost 62 cycles per element, now 26).
- Limits: `2 <= w_dim <= 256` for the B1 depthwise kernel; `c_out <= 512` and `c_in <= 512` for the fused 1x1
  kernels; the Xqmac8 kernels need 8-byte aligned weight rows on a core without misaligned loads (`c_in % 8 == 0`
  and an aligned `w`), as the CV-Wally config here; the Xqrequant versions need `31 - shift` in [1, 62].

## X2: `Xqld8pi` post-increment load (Phase 6c, tried and measured negative)

**Motivation**: after B1/X1, the fused 1x1 layers are 61% of X1's cycles (EXPERIMENTS.md 2026-12-01 step 3);
their inner loop still issues one address-increment instruction per packed operand per 8-byte chunk (5 operands
in `conv1x1_xq_core`: the activation vector and 4 weight rows).

- **Semantics**: `rd = mem64[rs1]; rs1 = rs1 + 8` (a post-increment packed load), custom-0 `funct3=111`,
  `funct7=2`, `rs2` unused (encoded as `x0`). Implemented at all three levels like Xqmac8/Xqrequant: software
  model (`xq_ld8pi` in `src/kernels/xqmac.h`, a macro so `"+r"` binds directly to the caller's pointer variable
  instead of going through a `T**` indirection), a real Spike instruction
  (`src/spike_ext/xqnn.cc`, `case 2`, writing the incremented address straight into `XPR[insn.rs1]`), and a
  directed/randomized test (`src/xqmac_test/main.c`, `directed_xqld8pi`).
- **Measured result (rejected)**: substituting it into `conv1x1_xq_core`'s inner reduction loop (replacing the
  5 `xq_ld8_early(&buf[k])` calls with 5 `xq_ld8pi` calls on persistent pointers) was measured on Spike at the
  8x8 proxy size: instruction count went from 155,310 to 156,974 (**worse**, not better; an earlier run printed
  156,980). Re-run and made reproducible on 2026-12-17: build with `-DXQ_X2_LD8PI` (row `conv1x1_fused_x2` in
  `scripts/measure_phase4.sh`). `load` dropped from 34,858 to 17,833 (those loads became `custom`, +17,280, as
  expected), but `alu` rose by 4,610 and `store` by only 255 — a net loss of 1,664 (kernel-only 105,952 ->
  107,616, +1.6%). The ALU rise is ~4 pointer copies per 4-channel output group (1,152 groups x 4 = 4,608) needed
  to give each operand its own post-incrementing pointer; with `c_in = 24` the loop has only 3 chunks, so the
  setup is not amortized. The earlier hypothesis "register pressure forces spills" is only weakly supported: the
  disassembly shows a save/restore of a few live values around the loop, but the store count rose by just 255.
- **Disposition**: the change was reverted in the shipped kernel (`conv1x1_xqmac_requant` keeps the 155,310
  `xq_ld8_early` version); `Xqld8pi` itself stays implemented and tested as a documented negative result, not
  wired into any CV-Wally RTL. Candidates for a follow-up: apply it only where fewer registers are live (the
  single-output-channel tail loop, or `depthwise_conv3x3_xq` which carries fewer live accumulators), or measure
  whether a compiler flag / manual register hinting avoids the spill before concluding the instruction itself is
  not useful.

**X2 experiment B (2026-12-17) — repacked weights, positive at the ISA level.** `conv1x1_pack_w4` stores the 4 weight rows
of an output-channel group chunk by chunk (`wp[(g*(c_in/8)+j)*32 + r*8 + b] = w[(4g+r)*c_in + 8j + b]`), so one pointer
walks a group's weight stream. `conv1x1_xqmac_requant_pk` reads it with `XQ_PK_MODE` 1 (plain immediate-offset loads),
2 (`Xqld8pi` for activations and weights) or 3 (`Xqld8pi` for the weight stream only; activations by offset).
Instruction counts for the 8x8 fused 1x1 layer: shipped 105,952 -> mode 1 101,504 -> mode 2 96,897 -> mode 3
**93,186** (-12.0% vs shipped, -8.2% vs mode 1, i.e. attributable to `Xqld8pi`). Cost not yet measured: the instruction
writes `rd` and `rs1`, and the CV-Wally register file has a single write port, so an RTL implementation needs a second
write port, forwarding and hazard logic (area/Fmax unknown). Details: EXPERIMENTS.md 2026-12-17 (late).

## Design alternatives considered

- **Accumulator location (RTL)**: (a) rd as read-modify-write source with a third read port (chosen:
  no ISA or compiler change, kernels unchanged between Spike and RTL); (b) a dedicated accumulator
  register inside the unit (no third read port, but needs extra instructions to clear/move it and a
  compiler/kernel rewrite); (c) two-cycle read through the existing two ports (stalls every MAC).
- **Zero-point inside the MAC vs folded out**: subtracting the activation zero-point inside the packed
  MAC would widen the lanes to 9 bits and break the 8-lane packing; folding it out per output channel
  (`sum(a*w) - z*sum(w)`) keeps true INT8 operands.
- **Requantization in one instruction vs several**: one R-type instruction with `rs2` carrying the
  packed parameters (chosen) vs a multiply/shift instruction pair that needs extra registers and a
  rounding/saturation sequence in software.

## Verification plan

- Directed tests: hand-computed input/output pairs covering edge cases (saturation, zero, max/min INT8).
- Randomized tests: random operand vectors compared against a software reference model.
- Kernel-level verification: kernel output using the new instruction matches the golden reference
  produced in Phase 1/2.
