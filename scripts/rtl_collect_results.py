#!/usr/bin/env python3
"""Collect the CV-Wally RTL run logs (BENCH/STAGE lines) into results/phase6_rtl_cycles.csv.

Usage: rtl_collect_results.py [ARTIFACT_DIR] [OUT_CSV]
Logs are the <name>.log files written by rtl_run_test.sh; each run is tagged with the variant it measures.
"""
import csv
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/riscv-tools/artifacts/wally")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results", "phase6_rtl_cycles.csv")

# log name -> (core config, variant label, workload kind)
RUNS = {
    "bench_b0":  ("rv64imc",    "B0", "kernel_8x8"),
    "bench_x1":  ("rv64imc_xq", "X1", "kernel_8x8"),
    "block3_b0": ("rv64imc",    "B0", "block3_56x56"),
    "block3_b1": ("rv64imc",    "B1", "block3_56x56"),
    "block3_b2": ("rv64imc",    "B2", "block3_56x56"),
    "block3_x1": ("rv64imc_xq", "X1", "block3_56x56"),
    "block3_x1o": ("rv64imc_xq", "X1o", "block3_56x56"),
    "block3_x1m": ("rv64imc_xq", "X1m", "block3_56x56"),
}
LINE = re.compile(r"^(BENCH|STAGE) (\S+) cycles=(\d+) instret=(\d+) branch=(\d+) jump=(\d+) ret=(\d+) "
                  r"ldstall=(\d+) ststall=(\d+)(?: checksum=(\d+))?")
FIELDS = ["core", "variant", "workload", "item", "cycles", "instret", "cpi",
          "branch", "jump", "ret", "load_stall", "store_stall", "checksum", "golden_match"]


def main():
    rows = []
    for name, (core, variant, kind) in RUNS.items():
        path = os.path.join(ART, name + ".log")
        if not os.path.exists(path):
            continue
        text = open(path).read()
        passed = "succeeded" in text
        stages = []
        for m in map(LINE.match, text.splitlines()):
            if not m:
                continue
            c, i, br, jp, rt, ld, st = (int(x) for x in m.groups()[2:9])
            stages.append((m.group(2), c, i, br, jp, rt, ld, st, m.group(10) or ""))
        if kind == "block3_56x56" and stages:
            total = [sum(s[k] for s in stages) for k in range(1, 8)]
            stages.append(("total", *total, ""))
        for item, c, i, br, jp, rt, ld, st, chk in stages:
            rows.append(dict(core=core, variant=variant, workload=kind, item=item, cycles=c, instret=i,
                             cpi=f"{c / i:.3f}", branch=br, jump=jp, ret=rt, load_stall=ld, store_stall=st,
                             checksum=chk, golden_match=("yes" if passed and kind.startswith("block3") else "")))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
