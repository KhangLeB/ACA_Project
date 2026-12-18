# Kernel mutation check: copies src/ to ~/mut_tmp, applies ONE deliberate bug at a time to src/kernels/kernels.c and runs
# scripts/build_and_run_kernel_test.sh; every mutant must make the test fail (non-zero exit). Run under WSL/Linux:
#   python3 scripts/kernel_mutation_check.py <path-to-Project>
import sys, os, shutil, subprocess
proj = sys.argv[1]
work = os.path.expanduser("~/mut_tmp")
muts = [
 ("M1 b2 right-edge: drop zp*w2", "src/kernels/kernels.c", "+ zp_in * w2 + l1 * w3", "+ w2 + l1 * w3"),
 ("M2 b2 window rotation l2=q2 -> p2", "src/kernels/kernels.c", "l2 = q2; m2 = s2;", "l2 = p2; m2 = s2;"),
 ("M3 bias_requant: drop bias add", "src/kernels/kernels.c", "(((int64_t)(a[p] + b) * q + rounding) >> trs) + zp_out", "(((int64_t)(a[p]) * q + rounding) >> trs) + zp_out"),
 ("M4 rq_scalar: drop rounding", "src/kernels/kernels.c", "r = ((int64_t)v * q + ((int64_t)1 << (trs - 1))) >> trs;", "r = ((int64_t)v * q) >> trs;"),
 ("M5 conv1x1_prep: sign of zp*colsum", "src/kernels/kernels.c", "xq_off[oc] = bias[oc] - zp_in * cs;", "xq_off[oc] = bias[oc] + zp_in * cs;"),
 ("M6 int_core 4x2: s31 uses a0", "src/kernels/kernels.c", "s30 += a0 * x3; s31 += a1 * x3;", "s30 += a0 * x3; s31 += a0 * x3;"),
 ("M7a xq_core gather: avec[ic+2]=t1 (1st occurrence)", "src/kernels/kernels.c", "xq_avec_o[ic + 2] = t2;", "xq_avec_o[ic + 2] = t1;", 0),
 ("M7b repacked pk core gather: avec[ic+2]=t1 (2nd occurrence)", "src/kernels/kernels.c", "xq_avec_o[ic + 2] = t2;", "xq_avec_o[ic + 2] = t1;", 1),
 ("M8 xq_core tail: r1 uses w0", "src/kernels/kernels.c", "r0 += a * w0[k]; r1 += a * w1[k];", "r0 += a * w0[k]; r1 += a * w0[k];"),
 ("M9 depthwise_xq: init sign", "src/kernels/kernels.c", "const int64_t init = -(int64_t)(zp_in * wsum);", "const int64_t init = (int64_t)(zp_in * wsum);"),
 ("M10 dw_xq_block: pixel 3 shift", "src/kernels/kernels.c", "DW_PIX(3, x0 >> 24, x1 >> 24, x2 >> 24)", "DW_PIX(3, x0 >> 16, x1 >> 24, x2 >> 24)"),
 ("M11 depthwise_xq: padding word", "src/kernels/kernels.c", "0x0101010101010101ull * (uint8_t)zp_in", "0x0101010101010101ull * (uint8_t)0"),
]
def prep():
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work + "/scripts")
    shutil.copytree(proj + "/src", work + "/src")
    shutil.copy(proj + "/scripts/build_and_run_kernel_test.sh", work + "/scripts/")
def run():
    r = subprocess.run(["bash", work + "/scripts/build_and_run_kernel_test.sh"], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)[-300:]
prep()
rc, out = run()
print("BASELINE exit", rc, "(expect 0)", flush=True)
if rc != 0: print(out); sys.exit(1)
caught = 0
for m in muts:
    name, f, old, new = m[:4]; nth = m[4] if len(m) > 4 else 0
    prep()
    p = work + "/" + f
    data = open(p, newline="").read()
    if nth == 0 and len(m) == 4 and data.count(old) != 1:
        print(name, "-> SKIP, pattern count", data.count(old), flush=True); continue
    idx = -1
    for _ in range(nth + 1): idx = data.find(old, idx + 1)
    open(p, "w", newline="").write(data[:idx] + new + data[idx + len(old):])
    rc, out = run()
    ok = rc != 0
    caught += ok
    print(f"{name}: exit {rc} -> {'CAUGHT' if ok else 'NOT CAUGHT  <<<<'}", flush=True)
print("caught", caught, "of", len(muts))
