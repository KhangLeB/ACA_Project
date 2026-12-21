# Final presentation script (about 8 minutes) — `final_slides.pdf` / `final_slides.pptx`

Speaker: 黎家康. Target: title + 8 content slides, about 5:55 in total (section times below). Numbers are from `results/` and `results/synth/` (file names are given below, for questions; they are not on the slides). The same text is in the speaker notes of `final_slides.pptx`.

**Labels.** B0 means the same thing everywhere. *B1 (midterm)* and *X1 (midterm)* appear only on slide 1 and are the midterm kernels; from slide 3 on, **B1** and **X1** follow the project spec (B1 = optimized software, X1 = the same software + `xqmac8` + `xqrequant`).

## Title (0:10)
- "My project accelerates quantized neural-network inference on a bare-metal RV64IMC CV-Wally core with two custom instructions. I first recap the midterm, then the final phase."

## Slide 1 — Midterm recap: instruction counts on Spike (1:05)
- Diagram at the top: "First, the block itself. It has four layers. Expand 1×1 takes 24 channels to 72 by mixing the channels of each pixel. Depthwise 3×3 filters each of the 72 channels with its own 3×3 window. Project 1×1 compresses back to 24 channels. The residual add adds the block input to the output. Every layer ends with requantize, from int32 back to INT8."
- "At the midterm I worked on Spike, at the ISA level, on an 8×8 test size. Profiling showed only 11–13% of the instructions were multiplies, depthwise was 28% branches, and 12–26% were single-byte loads."
- Table: "These are standalone kernels with the real channel counts; conv 1×1 is the expand layer, 24 to 72 channels. B0 is the naive scalar code. For conv 1×1, X1 at the midterm — the B0 kernel with the inner loop replaced by `xqmac8` — needed 4.13× fewer instructions; requantize with `xqrequant` 1.55×. For depthwise I only had a software change, B1 at the midterm: split into interior and border so the boundary branch disappears, 1.21×."
- Labels box: "In the full block, X1 at the midterm uses `xqmac8` only in the two 1×1 layers; depthwise keeps the split kernel of B1 at the midterm, with `xqrequant` for its requantize step; residual is unchanged."
- "So depthwise stayed the second bottleneck."
- "These B1 and X1 are the midterm labels. In the final phase they follow the project spec, as on slide 3."
- If asked: the midterm counts are whole Spike runs (`total` column of `results/phase4_instruction_mix.csv`); without the harness fill and exit loop conv 1×1 is 917,451 → 181,714 = 5.05×.

## Slide 2 — The two custom instructions (0:40)
- "`xqmac8`: eight signed INT8 activations in rs1, eight weights in rs2, each in one 64-bit register; multiply lane by lane and add to the running sum in rd. Eight MACs in one instruction. It targets the midterm bottlenecks: few multiplies and byte-wise loads."
- "`xqrequant`: rs1 is the int32 accumulator, rs2 packs scale, shift, zero point and a ReLU flag. Multiply, round, shift, add zero point, saturate: the whole requantize chain in one instruction, needed for every output."
- "Both are R-type in custom-0, emitted with `.insn`: no compiler change."

## Slide 3 — Final phase: goals and configurations (0:40)
- "The final phase changes four things: the full 56×56 block, 12.87 million MACs; cycles on the CV-Wally RTL instead of Spike instructions; both instructions in the pipeline; optimized software for every layer. I also measure area and timing, and add X2."
- "The configurations follow the spec. B1 is now the best scalar software for every layer, without new instructions. X1 is exactly that software plus the two instructions. X2 adds `xqld8pi`."
- "Because X1 and B1 share the same software, X1 over B1 is the gain of the ISA alone."
- Note at the bottom: "This B1 is not the midterm B1. The midterm B1 only removed the branches in depthwise. The final B1 optimizes every layer: values kept in registers, several outputs per loop, and requantize fused into the same pass."
- Source: `results/phase6_rtl_cycles.csv`, rows `block3_56x56 total`; CSV labels B1 = `B2`, X1 = `X1o`.

## Slide 4 — Result: cycles on RTL and verification (1:10)
- "Cycles for the full block on the RTL, configurations as on slide 3. X2 has no bar because it is not built in RTL."
- "X1 is 11.07× faster than B0; software alone, B1, gives 2.98×. The fair number is X1 against B1, same software: 3.72×."
- "Per stage, B1 to X1: expand 4.6×, depthwise 2.7×, project 4.9×. Depthwise, the midterm's open issue, goes from 50.49 million cycles in B0 to 4.24 million in X1."
- "Verification: every configuration is bit-exact with the golden output; the RTL test has 14,575 directed and random checks; deliberate bugs, 4 of 4 in RTL and 12 of 12 in the kernels, are caught."

## Slide 5 — Microarchitecture (0:45)
- Point at the figure: "This is the five-stage pipeline; orange is what I added. Both new instructions take one cycle, next to the ALU."
- Box: "The one unusual part is a third read port. `xqmac8` computes rd = rd + dot8(rs1, rs2), so it reads three registers: the activations, the weights and the old sum. The register file had only two read ports, so I added one."

## Slide 6 — Cost: area and clock speed (0:40)
- "Area grows 12.5%, almost all new arithmetic logic; only 65 more flip-flops."
- "The bigger cost is the clock: 17% slower, 518 to 429 MHz, because the new one-cycle multiply is now the critical path, 20.8% longer."
- "So 3.72× fewer cycles on a slower clock gives 3.07× faster in real time."
- "Both cores are synthesized the same way — Synopsys DC, SAED32, no caches — so I compare them relatively."
- If asked: critical path 1.931 → 2.333 ns (+20.8%); 3.72 × 1.931 / 2.333 = 3.07; per unit area 2.73×.

## Slide 7 — X2: one more instruction, `xqld8pi` (0:30)
- "`xqld8pi` loads 8 bytes and moves the pointer by 8: `ld` plus `addi` in one instruction."
- "On Spike, for the 1×1 layer, it saves 12% of the instructions once the weights are repacked; without repacking it is 1.6% worse."
- "It is not built in RTL: it writes two registers, but the core can write only one per cycle."

## Slide 8 — Conclusion (0:15)
- "11.07× fewer cycles than the naive code on the full block; 3.72× over the same optimized software, for 12.5% more area; the clock is 17% slower, so 3.07× faster in real time. Next: a two-cycle MAC and requantize to win back the clock. Thank you."

---

# Likely questions and short answers

1. **Why did Fmax drop 17%?** The single-cycle `xqmac8` and `xqrequant` datapaths became the critical path; in the report the path shows five consecutive full-adder cells (multiplier tree). Registers are retimed, so the report cannot name the instruction; the fix is a two-cycle `xqrequant` using the existing MDU stall.
2. **Do the instructions help without software changes?** The plain midterm kernels with the instructions reach only 2.52× over B0, slower than B1: the depthwise stage stays scalar and the gather overhead stays. Rewriting the kernels for the instructions (register-resident windows, fused bias+requantize, 4 channels × 2 pixels) gives the rest. Isolating the ISA: X1 vs B1 = 3.72×.
3. **Is the area figure fair?** On the evaluated rv64imc core (no caches) it is +12.5%. The course reference core, with caches, gives +0.27% only because caches dominate its area; that is why I do not use it for area. Its critical-path increase (+20.9%) agrees with the main pair.
4. **Why does the synthesized core differ from the Verilator core?** The synthesis frame uses the course bus interface with caches off; Verilator uses on-chip IROM/DTIM. The pipeline logic is the same. Using IROM/DTIM in synthesis produced "zero cell area": nothing drove the memories.
5. **Why not synthesize at a relaxed clock?** All runs miss 1 GHz, so areas include timing repair. Both sides are under the same constraint, and the critical-path increase agrees across two different cores. A relaxed-clock run is listed as future work.
6. **Why only one block, not the full model?** The assignment allows one complete CNN block. The block is bit-exact at real size; extending to all layers needs more kernels (hardswish, squeeze-excite) but no new instruction.
7. **How do you know the kernels are correct?** Bit-exact against a Python golden output at the real size, a randomized equivalence test under Spike, the 14,575-check RTL test, and mutation tests (4 RTL + 12 kernel mutants, all caught).
8. **Why is `xqld8pi` not in RTL?** It needs a second register-file write port (rd and rs1 both written), which is a larger change; I measured the benefit at ISA level only (−12.0% instructions with repacked weights).
9. **What is the next bottleneck?** In X1: expand 34%, depthwise 27%, project 27%, residual 12%. 12% of cycles are lost beyond one per instruction, mostly taken-branch flushes; address generation and gather in the 1×1 kernels, and the under-used lanes in depthwise (3 of 8).
10. **Why does Spike differ from RTL for requantize?** For the conv kernels instruction counts agree within 0.2%; for the requantize benchmark Spike is 4.8% lower (84,096 vs 88,331), probably data-dependent saturate branches; the RTL count is the one I report as authoritative.
11. **What is MACs per cycle?** 0.073 for naive, 0.809 for X1 on the complete block.
12. **Why is the midterm 4.13× but the final kernel number 5.05×?** The midterm counted the whole Spike run, including the harness that fills the inputs and the exit spin loop. Counting only the kernel gives 5.05× for the same conv 1×1.
