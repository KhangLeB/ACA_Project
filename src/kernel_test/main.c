/* Randomized equivalence test for the software-optimized kernels (B2 depthwise, fused bias+requantize)
 * against the reference kernels they replace. Exit code 0 = all cases identical. Builds three ways:
 * scalar under Spike, with -DXQMAC_USE_INSN under Spike (xqnn extension), and on the CV-Wally RTL. */
#include "kernels/kernels.h"
#include <stdint.h>

#define MAXC 3
#define MAXHW (56 * 56)

static int8_t in_buf[MAXC * MAXHW] __attribute__((aligned(8)));
static int8_t w_buf[MAXC * 9];
static int32_t ref_acc[MAXC * MAXHW], got_acc[MAXC * MAXHW];
static int32_t tmp_acc[MAXC * MAXHW];
static int8_t ref_out[MAXC * MAXHW], got_out[MAXC * MAXHW];
static int32_t bias[MAXC], qf[MAXC], sh[MAXC];

static uint64_t rng_state = 0x2545f4914f6cdd1dull;
static uint64_t rng(void) {
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return rng_state * 0x9e3779b97f4a7c15ull;
}

/* fused 1x1 layer tests: up to 72 input and 8 output channels, 8 pixels */
static int8_t cin_buf[72 * 8] __attribute__((aligned(8)));
static int8_t cw_buf[8 * 72] __attribute__((aligned(8)));
static int32_t cacc[8 * 8];
static int8_t cref[8 * 8], cgot[8 * 8];
static int32_t cbias[8], cq[8], csh[8];

/* Xqmac8 needs 8-byte aligned weight rows on the CV-Wally core (no misaligned loads), i.e. c_in % 8 == 0;
 * the Spike build defines TEST_MISALIGNED to cover the remainder path as well. */
static int test_conv(int use_xq) {
    static const int cins[] = {8, 16, 24, 72, 3, 9, 13};
    static const int couts[] = {1, 2, 3, 4, 5, 8};
    static const int hws[] = {1, 2, 3, 7, 8};
    int n = 0;
    for (unsigned a = 0; a < sizeof cins / sizeof cins[0]; a++)
        for (unsigned b = 0; b < sizeof couts / sizeof couts[0]; b++)
            for (unsigned c = 0; c < sizeof hws / sizeof hws[0]; c++) {
                const int c_in = cins[a], c_out = couts[b], hw = hws[c];
#ifndef TEST_MISALIGNED
                if (use_xq && (c_in % 8)) continue;
#endif
                for (int rep = 0; rep < 3; rep++, n++) {
                    const int zp_in = (int)(int8_t)rng(), zp_out = (int)(int8_t)rng(), relu = (int)(rng() & 1);
                    for (int i = 0; i < c_in * hw; i++) cin_buf[i] = (int8_t)rng();
                    for (int i = 0; i < c_out * c_in; i++) cw_buf[i] = (rep == 0) ? (int8_t)-128 : (int8_t)rng();
                    for (int oc = 0; oc < c_out; oc++) {
                        cbias[oc] = (int32_t)(rng() % (1u << 20)) - (1 << 19);
                        cq[oc] = (int32_t)(1u << 30) + (int32_t)(rng() % (1u << 30));
                        csh[oc] = -(int)(rng() % 12) - 1;
                        if (!use_xq && (rep == 2) && (oc & 1)) csh[oc] = (int)(rng() % 4) + 30; /* generic shift path */
                    }
                    conv1x1_int(cin_buf, zp_in, cw_buf, c_in, c_out, hw, cacc);
                    for (int oc = 0; oc < c_out; oc++)
                        for (int p = 0; p < hw; p++) cacc[oc * hw + p] += cbias[oc];
                    requantize_per_channel(cacc, c_out, hw, cq, csh, zp_out, relu, cref);
                    if (use_xq) conv1x1_xqmac_requant(cin_buf, zp_in, cw_buf, c_in, c_out, hw, cbias, cq, csh, zp_out, relu, cgot);
                    else        conv1x1_int_requant(cin_buf, zp_in, cw_buf, c_in, c_out, hw, cbias, cq, csh, zp_out, relu, cgot);
                    for (int i = 0; i < c_out * hw; i++)
                        if (cref[i] != cgot[i]) return 300 + n;
                }
            }
    return 0;
}

static int test_depthwise(void) {
    static const int shapes[][2] = {{1, 2}, {2, 2}, {3, 3}, {1, 9}, {4, 5}, {8, 8}, {13, 7}, {56, 56},
                                    {1, 8}, {3, 16}, {4, 24}, {2, 32}};
    int n = 0;
    for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        int h = shapes[s][0], wd = shapes[s][1];
        for (int rep = 0; rep < 6; rep++, n++) {
            int ch = (h * wd > 1500) ? 1 : MAXC;
            int zp = (int)(int8_t)rng();
            if (rep == 0) zp = -128;
            if (rep == 1) zp = 127;
            for (int i = 0; i < ch * h * wd; i++) in_buf[i] = (int8_t)rng();
            for (int i = 0; i < ch * 9; i++) w_buf[i] = (rep == 2) ? (int8_t)-128 : (int8_t)rng();
            depthwise_conv3x3_int(in_buf, zp, w_buf, ch, h, wd, ref_acc);
            depthwise_conv3x3_int_b2(in_buf, zp, w_buf, ch, h, wd, got_acc);
            for (int i = 0; i < ch * h * wd; i++)
                if (ref_acc[i] != got_acc[i]) return 100 + n;
            depthwise_conv3x3_xq(in_buf, zp, w_buf, ch, h, wd, got_acc);
            for (int i = 0; i < ch * h * wd; i++)
                if (ref_acc[i] != got_acc[i]) return 150 + n;
        }
    }
    return 0;
}

static int test_fused(int use_xq) {
    int n = 0;
    for (int rep = 0; rep < 200; rep++, n++) {
        int c = 2, hw = 7 + (int)(rng() % 20);
        int relu = (int)(rng() & 1);
        int zp = (int)(int8_t)rng();
        for (int oc = 0; oc < c; oc++) {
            bias[oc] = (int32_t)(rng() % (1u << 22)) - (1 << 21);
            qf[oc] = (int32_t)(1u << 30) + (int32_t)(rng() % (1u << 30));
            int sft = -(int)(rng() % 12) - 1;                 /* 31 - shift in [32, 43]: all real models */
            if (!use_xq && (rep % 5 == 0)) sft = (int)(rng() % 4) + 30; /* 31 - shift in [-2, 1]: generic path */
            sh[oc] = sft;
        }
        for (int i = 0; i < c * hw; i++) {
            int32_t a = (int32_t)(rng() % (1u << 28)) - (1 << 27);
            got_acc[i] = a;
            tmp_acc[i] = a + bias[i / hw];
        }
        requantize_per_channel(tmp_acc, c, hw, qf, sh, zp, relu, ref_out);
        if (use_xq) bias_requantize_per_channel_xq(got_acc, c, hw, bias, qf, sh, zp, relu, got_out);
        else        bias_requantize_per_channel(got_acc, c, hw, bias, qf, sh, zp, relu, got_out);
        for (int i = 0; i < c * hw; i++)
            if (ref_out[i] != got_out[i]) return 200 + n;
    }
    return 0;
}

static int8_t ra_buf[64], rb_buf[64], r_ref[64], r_got[64];

static int test_residual(void) {
    static const int ns[] = {1, 5, 17, 64};
    for (unsigned k = 0; k < sizeof ns / sizeof ns[0]; k++)
        for (int rep = 0; rep < 20; rep++) {
            const int n = ns[k];
            const int zpa = (int)(int8_t)rng(), zpb = (int)(int8_t)rng(), zpo = (int)(int8_t)rng();
            const int32_t ma = (int32_t)(1u << 30) + (int32_t)(rng() % (1u << 30));
            const int32_t mb = (int32_t)(1u << 30) + (int32_t)(rng() % (1u << 30));
            int sa = -(int)(rng() % 4), sb = -(int)(rng() % 4);
            if (rep % 5 == 0) sa = 31 + (int)(rng() % 3); /* generic path: 31 - shift <= 0 */
            for (int i = 0; i < n; i++) { ra_buf[i] = (int8_t)rng(); rb_buf[i] = (int8_t)rng(); }
            for (int i = 0; i < n; i++) {
                int64_t v = multiply_by_quantized_multiplier((int64_t)(ra_buf[i] - zpa), ma, sa)
                          + multiply_by_quantized_multiplier((int64_t)(rb_buf[i] - zpb), mb, sb) + zpo;
                if (v < -128) v = -128;
                if (v > 127) v = 127;
                r_ref[i] = (int8_t)v;
            }
            residual_add_requant(ra_buf, zpa, ma, sa, rb_buf, zpb, mb, sb, zpo, n, r_got);
            for (int i = 0; i < n; i++)
                if (r_ref[i] != r_got[i]) return 400 + (int)k * 20 + rep;
        }
    return 0;
}

/* X2 experiment B: fused 1x1 layer on repacked weights (conv1x1_pack_w4 + conv1x1_xqmac_requant_pk) must equal the
 * scalar reference for every XQ_PK_MODE it is built with (-DXQ_PK_MODE=1/2/3). c_in % 8 == 0, c_out % 4 == 0. */
static int8_t wp_test[8 * 72] __attribute__((aligned(8)));
static int test_conv_pk(void) {
    static const int cins[] = {8, 16, 24, 72};
    static const int couts[] = {4, 8};
    static const int hws[] = {1, 2, 7, 8};
    int n = 0;
    for (unsigned a = 0; a < sizeof cins / sizeof cins[0]; a++)
        for (unsigned b = 0; b < sizeof couts / sizeof couts[0]; b++)
            for (unsigned c = 0; c < sizeof hws / sizeof hws[0]; c++)
                for (int rep = 0; rep < 3; rep++, n++) {
                    const int c_in = cins[a], c_out = couts[b], hw = hws[c];
                    const int zp_in = (int)(int8_t)rng(), zp_out = (int)(int8_t)rng(), relu = (int)(rng() & 1);
                    for (int i = 0; i < c_in * hw; i++) cin_buf[i] = (int8_t)rng();
                    for (int i = 0; i < c_out * c_in; i++) cw_buf[i] = (rep == 0) ? (int8_t)-128 : (int8_t)rng();
                    for (int oc = 0; oc < c_out; oc++) {
                        cbias[oc] = (int32_t)(rng() % (1u << 20)) - (1 << 19);
                        cq[oc] = (int32_t)(1u << 30) + (int32_t)(rng() % (1u << 30));
                        csh[oc] = -(int)(rng() % 12) - 1;
                    }
                    conv1x1_int(cin_buf, zp_in, cw_buf, c_in, c_out, hw, cacc);
                    for (int oc = 0; oc < c_out; oc++)
                        for (int p = 0; p < hw; p++) cacc[oc * hw + p] += cbias[oc];
                    requantize_per_channel(cacc, c_out, hw, cq, csh, zp_out, relu, cref);
                    conv1x1_pack_w4(cw_buf, c_in, c_out, wp_test);
                    conv1x1_xqmac_requant_pk(cin_buf, zp_in, cw_buf, wp_test, c_in, c_out, hw, cbias, cq, csh, zp_out, relu, cgot);
                    for (int i = 0; i < c_out * hw; i++)
                        if (cref[i] != cgot[i]) return 400 + n;
                }
    return 0;
}

int main(void) {
    int r = test_depthwise();
    if (r) return r;
    r = test_fused(0);
    if (r) return r;
    r = test_fused(1);
    if (r) return r;
    r = test_conv(0);
    if (r) return r;
    r = test_conv(1);
    if (r) return r;
    r = test_conv_pk();
    if (r) return r;
    return test_residual();
}
