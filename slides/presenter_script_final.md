# Final presentation script (about 8 minutes) — `final_slides.pdf`

Speaker: Li Jia-Kang. Target: 7 content slides, 8 minutes. Numbers are from `results/` and `results/synth/`.

## Slide 1 — Problem (1:00)
- "I accelerate one MobileNetV3-Large block, `features[3]`, at its real 56×56 size: expand 1×1, depthwise 3×3, project 1×1, residual add. It is 12.87 million INT8 MACs, W8A8, on a bare-metal RV64IMC CV-Wally core."
- "The naive scalar version needs 176 million cycles on the RTL."
- "I profiled it with Spike before designing anything. Only about 8% of the instructions are multiplies; 12 instructions retire for every `mul`. Depthwise has 28% branches. So the cost is loads, address arithmetic, branches and the requantize chain, not the multiplier."
- Transition: "Two levers: software and ISA. I measured both, separately."

## Slide 2 — ISA (1:30)
- "`xqmac8`: eight signed INT8 multiply-accumulates in one instruction, accumulator in the destination GPR. No new register file, only a third read port."
- "`xqrequant`: multiply by the fixed-point scale, round, shift, add zero point, saturate: about 18 scalar instructions become one."
- "`xqld8pi`, a post-increment load, I evaluated only on Spike. It needs a second register-file write port, so I did not build it in RTL."

## Slide 3 — Microarchitecture (1:00)
- Point at the pipeline figure. "Both instructions execute in one Execute cycle. The third operand needs its own forwarding mux and its own load-use check; I mutation-tested both."

## Slide 4 — Cycles on RTL (2:00)
- "Five configurations. B0 naive; B1 only splits the depthwise border; B2 is the best scalar code I could write; X1 uses the instructions with the midterm kernels; X1o is the instructions with software rewritten for them."
- "X1o is 11.07× faster than B0. But the honest number is X1o against B2: 3.72×, because both are optimized."
- "X1 alone is only 2.52×, even slower than B2: hardware without matching software is not enough."
- "Output is bit-exact with the golden reference; the RTL test has 14,575 directed and random checks."
- Incremental: "Xqmac8 alone gives 2.56× over B2 (59.1 M → 23.0 M cycles); adding Xqrequant gives another 1.45× (→ 15.9 M). 83% of the saved cycles come from Xqmac8, 17% from Xqrequant."

## Slide 5 — Cost (1:30)
- "Synopsys Design Compiler, SAED32, on the same rv64imc core without caches: +12.5% area and +20.8% critical path; Fmax drops from 518 to 429 MHz."
- "So 3.72× in cycles becomes 3.07× in time, and 2.73× per unit area."
- "The Xqnn critical path has a chain of five full adders, the multiplier tree. The fix is a two-cycle `xqrequant` or a pipelined MAC; I did not implement it."
- "Honest caveats: the synthesis frame is bus-based without caches; the first IROM/DTIM attempt was optimized away to an empty design; every run misses 1 GHz, so I use the numbers relatively."

## Slide 6 — `xqld8pi` experiment (1:00)
- "Using it for the pointer walk made the kernel 1.6% worse. Repacking the weights offline so the loads become sequential saved 12.0% of the instructions. A real gain, but it needs RTL support I did not build, so I report it as future work."
- "Validation: Spike versus RTL instruction counts agree within 0.2%; 4 of 4 RTL mutations and 12 of 12 kernel mutations are caught."

## Slide 7 — Conclusion (0:30)
- "11× over naive, 3.72× over optimized scalar, for +12.5% area and −17% frequency: 3.07× in wall-clock. The lesson: ISA gain only appears with matching kernels, and timing, not area, is the real price."
- "Next: two-cycle `xqrequant`, hardware loops, a per-module area breakdown."

---

# Likely questions and short answers

1. **Why did Fmax drop 17%?** The single-cycle `xqmac8` and `xqrequant` datapaths became the critical path; in the report the path shows five consecutive full-adder cells (multiplier tree). Registers are retimed, so the report cannot name the instruction; the fix is a two-cycle `xqrequant` using the existing MDU stall.
2. **Why is X1 only 2.52× but X1o 11.07×?** X1 keeps the midterm kernels: the depthwise stage stays scalar and gather overhead stays. Rewriting kernels for the instructions (register-resident windows, fused bias+requantize, 4 channels × 2 pixels) gives the rest. Isolating the ISA: X1o vs B2 = 3.72×.
3. **Is the area figure fair?** On the evaluated rv64imc core (no caches) it is +12.5%. The course reference core, with caches, gives +0.27% only because caches dominate its area; that is why I do not use it for area. Its critical-path increase (+20.9%) agrees with the main pair.
4. **Why does the synthesized core differ from the Verilator core?** The synthesis frame uses the course bus interface with caches off; Verilator uses on-chip IROM/DTIM. The pipeline logic is the same. Using IROM/DTIM in synthesis produced "zero cell area": nothing drove the memories.
5. **Why not synthesize at a relaxed clock?** All runs miss 1 GHz, so areas include timing repair. Both sides are under the same constraint, and the critical-path increase agrees across two different cores. A relaxed-clock run is listed as future work.
6. **Did you evaluate the instructions incrementally?** Yes: block-level variant X1m (Xqmac8 only, scalar requantize, same optimized software) on RTL: B2 59.09 M → X1m 23.05 M (2.56×) → X1o 15.90 M (1.45×). 83.5% of the saved cycles come from Xqmac8, 16.5% from Xqrequant in this order.
7. **Why only one block, not the full model?** The assignment allows one complete CNN block. The block is bit-exact at real size; extending to all layers needs more kernels (hardswish, squeeze-excite) but no new instruction.
8. **How do you know the kernels are correct?** Bit-exact against a Python golden output at the real size, a randomized equivalence test under Spike, the 14,575-check RTL test, and mutation tests (4 RTL + 12 kernel mutants, all caught).
9. **Why is `xqld8pi` not in RTL?** It needs a second register-file write port (rd and rs1 both written), which is a larger change; I measured the benefit at ISA level only (−12.0% instructions with repacked weights).
10. **What is the next bottleneck?** In X1o: expand 34%, depthwise 27%, project 27%, residual 12%. 12% of cycles are lost beyond one per instruction, mostly taken-branch flushes; address generation and gather in the 1×1 kernels, and the under-used lanes in depthwise (3 of 8).
11. **Why does Spike differ from RTL for requantize?** For the conv kernels instruction counts agree within 0.2%; for the requantize benchmark Spike is 4.8% lower (84,096 vs 88,331), probably data-dependent saturate branches; the RTL count is the one I report as authoritative.
12. **What is MACs per cycle?** 0.073 for naive, 0.809 for X1o on the complete block.
