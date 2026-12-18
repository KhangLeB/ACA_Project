#include "kernels.h"
#include "xqmac.h"

void conv1x1_int(const int8_t *in, int zp_in, const int8_t *w,
                  int c_in, int c_out, int hw, int32_t *acc) {
    for (int oc = 0; oc < c_out; oc++) {
        for (int p = 0; p < hw; p++) {
            int64_t sum = 0;
            for (int ic = 0; ic < c_in; ic++) {
                sum += (int64_t)(in[ic * hw + p] - zp_in) * (int64_t)w[oc * c_in + ic];
            }
            acc[oc * hw + p] = (int32_t)sum;
        }
    }
}

/* Xqmac8-based conv1x1, bit-identical to conv1x1_int. Zero-point is folded out of the inner
 * loop via sum((a-z)*w) = sum(a*w) - z*sum(w), so Xqmac8 sees true packed INT8. For each output
 * pixel the c_in activations are gathered once into a contiguous buffer and reused across all
 * c_out channels, so both operands feed packed 64-bit loads (weights are already contiguous). */
static int32_t xq_colsum[XQMAC_MAX_CH];
static int8_t  xq_avec[XQMAC_MAX_CH];

void conv1x1_xqmac(const int8_t *in, int zp_in, const int8_t *w,
                   int c_in, int c_out, int hw, int32_t *acc) {
    for (int oc = 0; oc < c_out; oc++) {
        int32_t cs = 0;
        for (int ic = 0; ic < c_in; ic++)
            cs += w[oc * c_in + ic];
        xq_colsum[oc] = cs;
    }
    for (int p = 0; p < hw; p++) {
        for (int ic = 0; ic < c_in; ic++)
            xq_avec[ic] = in[ic * hw + p];
        for (int oc = 0; oc < c_out; oc++) {
            const int8_t *wrow = &w[oc * c_in];
            int32_t raw = 0;
            int ic = 0;
            for (; ic + 8 <= c_in; ic += 8)
                raw = xqmac8(raw, xq_ld8(&xq_avec[ic]), xq_ld8(&wrow[ic]));
            for (; ic < c_in; ic++)
                raw += (int32_t)xq_avec[ic] * (int32_t)wrow[ic];
            acc[oc * hw + p] = raw - zp_in * xq_colsum[oc];
        }
    }
}

void depthwise_conv3x3_int(const int8_t *in, int zp_in, const int8_t *w,
                            int channels, int h, int w_dim, int32_t *acc) {
    for (int c = 0; c < channels; c++) {
        const int8_t *wc = &w[c * 9];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w_dim; x++) {
                int64_t sum = 0;
                for (int kh = 0; kh < 3; kh++) {
                    int iy = y + kh - 1;
                    for (int kw = 0; kw < 3; kw++) {
                        int ix = x + kw - 1;
                        int8_t v = (iy < 0 || iy >= h || ix < 0 || ix >= w_dim)
                                       ? (int8_t)zp_in
                                       : in[c * h * w_dim + iy * w_dim + ix];
                        sum += (int64_t)(v - zp_in) * (int64_t)wc[kh * 3 + kw];
                    }
                }
                acc[c * h * w_dim + y * w_dim + x] = (int32_t)sum;
            }
        }
    }
}

int64_t multiply_by_quantized_multiplier(int64_t acc, int32_t q_fixed, int32_t shift) {
    int total_right_shift = 31 - shift;
    int64_t scaled = acc * (int64_t)q_fixed;
    if (total_right_shift > 0) {
        int64_t rounding = (int64_t)1 << (total_right_shift - 1);
        return (scaled + rounding) >> total_right_shift;
    } else if (total_right_shift < 0) {
        return scaled << (-total_right_shift);
    }
    return scaled;
}

void requantize_per_channel(const int32_t *acc, int c, int hw,
                             const int32_t *q_fixed, const int32_t *shift,
                             int zp_out, int relu, int8_t *out) {
    for (int oc = 0; oc < c; oc++) {
        int lower = relu ? zp_out : -128;
        for (int p = 0; p < hw; p++) {
            int64_t scaled = multiply_by_quantized_multiplier(acc[oc * hw + p], q_fixed[oc], shift[oc]);
            int64_t v = scaled + zp_out;
            if (v < lower) v = lower;
            if (v > 127) v = 127;
            out[oc * hw + p] = (int8_t)v;
        }
    }
}

/* Xqrequant-based requantization, bit-identical to requantize_per_channel. */
void requantize_per_channel_xq(const int32_t *acc, int c, int hw,
                                const int32_t *q_fixed, const int32_t *shift,
                                int zp_out, int relu, int8_t *out) {
    for (int oc = 0; oc < c; oc++) {
        int lower = relu ? zp_out : -128;
        for (int p = 0; p < hw; p++) {
            out[oc * hw + p] = xqrequant(acc[oc * hw + p], q_fixed[oc], shift[oc],
                                         zp_out, lower, 127);
        }
    }
}

/* B1 software-optimized depthwise: bit-identical to depthwise_conv3x3_int, but the interior
 * pixels (all 9 taps in-bounds) run with no per-tap boundary check; only the one-pixel border
 * ring pays the zero-padding test. Targets Phase-3 bottleneck #2 (28% branch in depthwise). */
void depthwise_conv3x3_int_b1(const int8_t *in, int zp_in, const int8_t *w,
                               int channels, int h, int w_dim, int32_t *acc) {
    for (int c = 0; c < channels; c++) {
        const int8_t *wc = &w[c * 9];
        const int8_t *inc = &in[c * h * w_dim];
        int32_t *accc = &acc[c * h * w_dim];
        for (int y = 1; y < h - 1; y++) {
            for (int x = 1; x < w_dim - 1; x++) {
                int64_t sum = 0;
                for (int kh = 0; kh < 3; kh++)
                    for (int kw = 0; kw < 3; kw++)
                        sum += (int64_t)(inc[(y + kh - 1) * w_dim + (x + kw - 1)] - zp_in)
                             * (int64_t)wc[kh * 3 + kw];
                accc[y * w_dim + x] = (int32_t)sum;
            }
        }
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w_dim; x++) {
                if (y != 0 && y != h - 1 && x != 0 && x != w_dim - 1)
                    continue; // interior pixel already computed above
                int64_t sum = 0;
                for (int kh = 0; kh < 3; kh++) {
                    int iy = y + kh - 1;
                    for (int kw = 0; kw < 3; kw++) {
                        int ix = x + kw - 1;
                        int8_t v = (iy < 0 || iy >= h || ix < 0 || ix >= w_dim)
                                       ? (int8_t)zp_in
                                       : inc[iy * w_dim + ix];
                        sum += (int64_t)(v - zp_in) * (int64_t)wc[kh * 3 + kw];
                    }
                }
                accc[y * w_dim + x] = (int32_t)sum;
            }
        }
    }
}

/* B2 software-optimized depthwise, bit-identical to depthwise_conv3x3_int. Padding taps read as the
 * zero point, so sum((a - zp) * w) = sum(a * w) - zp * sum(w) holds for every pixel and the border
 * needs no per-tap test: out-of-range rows come from a zero-point row, the left column starts the
 * sliding window at zp and the last column ends it at zp. The 9 weights and the 3x3 window live in
 * registers; each output costs 3 loads and 9 multiplies. All sums fit in int32 (|sum| < 2^19). */
static int8_t dw_zrow[DW_MAX_W] __attribute__((aligned(8)));

void depthwise_conv3x3_int_b2(const int8_t *in, int zp_in, const int8_t *w,
                               int channels, int h, int w_dim, int32_t *acc) {
    for (int x = 0; x < w_dim; x++) dw_zrow[x] = (int8_t)zp_in;
    for (int c = 0; c < channels; c++) {
        const int8_t *wc = &w[c * 9];
        const int w0 = wc[0], w1 = wc[1], w2 = wc[2];
        const int w3 = wc[3], w4 = wc[4], w5 = wc[5];
        const int w6 = wc[6], w7 = wc[7], w8 = wc[8];
        const int zpw = zp_in * (w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8);
        const int8_t *inc = &in[c * h * w_dim];
        int32_t *out = &acc[c * h * w_dim];
        for (int y = 0; y < h; y++, out += w_dim) {
            const int8_t *r0 = (y > 0) ? inc + (y - 1) * w_dim : dw_zrow;
            const int8_t *r1 = inc + y * w_dim;
            const int8_t *r2 = (y < h - 1) ? inc + (y + 1) * w_dim : dw_zrow;
            int l0 = zp_in, m0 = r0[0];
            int l1 = zp_in, m1 = r1[0];
            int l2 = zp_in, m2 = r2[0];
            int x = 0;
            /* three pixels per iteration: the window rotates once per three outputs instead of once per output */
            for (; x + 3 <= w_dim - 1; x += 3) {
                const int p0 = r0[x + 1], q0 = r0[x + 2], s0 = r0[x + 3];
                const int p1 = r1[x + 1], q1 = r1[x + 2], s1 = r1[x + 3];
                const int p2 = r2[x + 1], q2 = r2[x + 2], s2 = r2[x + 3];
                out[x]     = l0 * w0 + m0 * w1 + p0 * w2 + l1 * w3 + m1 * w4 + p1 * w5
                           + l2 * w6 + m2 * w7 + p2 * w8 - zpw;
                out[x + 1] = m0 * w0 + p0 * w1 + q0 * w2 + m1 * w3 + p1 * w4 + q1 * w5
                           + m2 * w6 + p2 * w7 + q2 * w8 - zpw;
                out[x + 2] = p0 * w0 + q0 * w1 + s0 * w2 + p1 * w3 + q1 * w4 + s1 * w5
                           + p2 * w6 + q2 * w7 + s2 * w8 - zpw;
                l0 = q0; m0 = s0; l1 = q1; m1 = s1; l2 = q2; m2 = s2;
            }
            for (; x < w_dim - 1; x++) {
                int n0 = r0[x + 1], n1 = r1[x + 1], n2 = r2[x + 1];
                out[x] = l0 * w0 + m0 * w1 + n0 * w2 + l1 * w3 + m1 * w4 + n1 * w5
                       + l2 * w6 + m2 * w7 + n2 * w8 - zpw;
                l0 = m0; m0 = n0; l1 = m1; m1 = n1; l2 = m2; m2 = n2;
            }
            out[w_dim - 1] = l0 * w0 + m0 * w1 + zp_in * w2 + l1 * w3 + m1 * w4 + zp_in * w5
                           + l2 * w6 + m2 * w7 + zp_in * w8 - zpw;
        }
    }
}

/* Bias add and requantize in one pass over acc. For 31 - shift > 0 (every real multiplier below 2^31)
 * the shift and rounding constant are computed once per channel; other shifts take the generic path. */
void bias_requantize_per_channel(const int32_t *acc, int c, int hw, const int32_t *bias,
                                  const int32_t *q_fixed, const int32_t *shift,
                                  int zp_out, int relu, int8_t *out) {
    for (int oc = 0; oc < c; oc++) {
        const int lower = relu ? zp_out : -128;
        const int32_t b = bias[oc];
        const int32_t q = q_fixed[oc];
        const int trs = 31 - shift[oc];
        const int32_t *a = &acc[oc * hw];
        int8_t *o = &out[oc * hw];
        if (trs > 0) {
            const int64_t rounding = (int64_t)1 << (trs - 1);
            for (int p = 0; p < hw; p++) {
                int64_t v = (((int64_t)(a[p] + b) * q + rounding) >> trs) + zp_out;
                if (v < lower) v = lower;
                if (v > 127) v = 127;
                o[p] = (int8_t)v;
            }
        } else {
            for (int p = 0; p < hw; p++) {
                int64_t v = multiply_by_quantized_multiplier(a[p] + b, q, shift[oc]) + zp_out;
                if (v < lower) v = lower;
                if (v > 127) v = 127;
                o[p] = (int8_t)v;
            }
        }
    }
}

void bias_requantize_per_channel_xq(const int32_t *acc, int c, int hw, const int32_t *bias,
                                     const int32_t *q_fixed, const int32_t *shift,
                                     int zp_out, int relu, int8_t *out) {
    for (int oc = 0; oc < c; oc++) {
        const int lower = relu ? zp_out : -128;
        const int32_t b = bias[oc];
        const int32_t q = q_fixed[oc];
        const int32_t s = shift[oc];
        const int32_t *a = &acc[oc * hw];
        int8_t *o = &out[oc * hw];
        int p = 0;
        /* two loads issued before the first xqrequant: the compiler cannot schedule across the asm,
         * so a single load would stall the instruction that consumes it every iteration */
        for (; p + 1 < hw; p += 2) {
            const int32_t x0 = a[p], x1 = a[p + 1];
            o[p]     = xqrequant(x0 + b, q, s, zp_out, lower, 127);
            o[p + 1] = xqrequant(x1 + b, q, s, zp_out, lower, 127);
        }
        for (; p < hw; p++)
            o[p] = xqrequant(a[p] + b, q, s, zp_out, lower, 127);
    }
}

/* ---- whole 1x1 layer in one kernel: conv + bias + requantize, no int32 accumulator buffer ----
 * Both versions fold the input zero point and the bias into one per-channel constant,
 * off[oc] = bias[oc] - zp_in * sum(w[oc]), so the inner loops see raw INT8 operands. */
static int32_t  xq_off[XQMAC_MAX_CH];
static uint64_t xq_par[XQMAC_MAX_CH]; /* packed xqrequant parameters, built once per channel */
#ifdef XQ_MACONLY
/* Incremental-evaluation variant (X1m): Xqmac8 only, requantization stays scalar (no Xqrequant instruction). */
static int32_t xq_qv[XQMAC_MAX_CH], xq_sv[XQMAC_MAX_CH];
static int xq_zpo, xq_lo;
#define XQ_RQ(v, oc) rq_scalar((v), xq_qv[oc], xq_sv[oc], xq_zpo, xq_lo)
#else
#define XQ_RQ(v, oc) xqrequant_p((v), xq_par[oc])
#endif

static void conv1x1_prep(const int8_t *w, int zp_in, int c_in, int c_out, const int32_t *bias) {
    for (int oc = 0; oc < c_out; oc++) {
        const int8_t *wr = &w[oc * c_in];
        int32_t cs = 0;
        for (int ic = 0; ic < c_in; ic++) cs += wr[ic];
        xq_off[oc] = bias[oc] - zp_in * cs;
    }
}

static inline int8_t rq_scalar(int32_t v, int32_t q, int32_t sft, int zp_out, int lower) {
    const int trs = 31 - sft;
    int64_t r;
    if (__builtin_expect(trs > 0, 1))
        r = ((int64_t)v * q + ((int64_t)1 << (trs - 1))) >> trs;
    else
        r = multiply_by_quantized_multiplier(v, q, sft);
    r += zp_out;
    if (r < lower) r = lower;
    if (r > 127) r = 127;
    return (int8_t)r;
}

/* B2 scalar version: 4 output channels x 2 pixels per pass, so each loaded activation feeds four
 * multiplies and each weight two. c_in is a compile-time constant in the specialised copies (24, 72), which
 * turns the weight-row offsets into immediates. */
static inline __attribute__((always_inline))
void conv1x1_int_core(const int8_t *in, const int8_t *w, int c_in, int c_out, int hw,
                      const int32_t *q_fixed, const int32_t *shift, int zp_out, int lower, int8_t *out) {
    int p = 0;
    for (; p + 2 <= hw; p += 2) {
        int oc = 0;
        for (; oc + 4 <= c_out; oc += 4) {
            const int8_t *w0 = &w[oc * c_in], *a = &in[p];
            int32_t s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0;
            for (int ic = 0; ic < c_in; ic++, a += hw) {
                const int a0 = a[0], a1 = a[1];
                const int x0 = w0[ic], x1 = w0[ic + c_in], x2 = w0[ic + 2 * c_in], x3 = w0[ic + 3 * c_in];
                s00 += a0 * x0; s01 += a1 * x0; s10 += a0 * x1; s11 += a1 * x1;
                s20 += a0 * x2; s21 += a1 * x2; s30 += a0 * x3; s31 += a1 * x3;
            }
            int8_t *o = &out[oc * hw + p];
            o[0]          = rq_scalar(s00 + xq_off[oc],     q_fixed[oc],     shift[oc],     zp_out, lower);
            o[1]          = rq_scalar(s01 + xq_off[oc],     q_fixed[oc],     shift[oc],     zp_out, lower);
            o[hw]         = rq_scalar(s10 + xq_off[oc + 1], q_fixed[oc + 1], shift[oc + 1], zp_out, lower);
            o[hw + 1]     = rq_scalar(s11 + xq_off[oc + 1], q_fixed[oc + 1], shift[oc + 1], zp_out, lower);
            o[2 * hw]     = rq_scalar(s20 + xq_off[oc + 2], q_fixed[oc + 2], shift[oc + 2], zp_out, lower);
            o[2 * hw + 1] = rq_scalar(s21 + xq_off[oc + 2], q_fixed[oc + 2], shift[oc + 2], zp_out, lower);
            o[3 * hw]     = rq_scalar(s30 + xq_off[oc + 3], q_fixed[oc + 3], shift[oc + 3], zp_out, lower);
            o[3 * hw + 1] = rq_scalar(s31 + xq_off[oc + 3], q_fixed[oc + 3], shift[oc + 3], zp_out, lower);
        }
        for (; oc + 2 <= c_out; oc += 2) {
            const int8_t *w0 = &w[oc * c_in], *w1 = w0 + c_in, *a = &in[p];
            int32_t s00 = 0, s01 = 0, s10 = 0, s11 = 0;
            for (int ic = 0; ic < c_in; ic++, a += hw) {
                const int a0 = a[0], a1 = a[1], x0 = w0[ic], x1 = w1[ic];
                s00 += a0 * x0; s01 += a1 * x0; s10 += a0 * x1; s11 += a1 * x1;
            }
            int8_t *o = &out[oc * hw + p];
            o[0]      = rq_scalar(s00 + xq_off[oc],     q_fixed[oc],     shift[oc],     zp_out, lower);
            o[1]      = rq_scalar(s01 + xq_off[oc],     q_fixed[oc],     shift[oc],     zp_out, lower);
            o[hw]     = rq_scalar(s10 + xq_off[oc + 1], q_fixed[oc + 1], shift[oc + 1], zp_out, lower);
            o[hw + 1] = rq_scalar(s11 + xq_off[oc + 1], q_fixed[oc + 1], shift[oc + 1], zp_out, lower);
        }
        for (; oc < c_out; oc++) {
            const int8_t *w0 = &w[oc * c_in], *a = &in[p];
            int32_t s0 = 0, s1 = 0;
            for (int ic = 0; ic < c_in; ic++, a += hw) {
                s0 += a[0] * w0[ic];
                s1 += a[1] * w0[ic];
            }
            out[oc * hw + p]     = rq_scalar(s0 + xq_off[oc], q_fixed[oc], shift[oc], zp_out, lower);
            out[oc * hw + p + 1] = rq_scalar(s1 + xq_off[oc], q_fixed[oc], shift[oc], zp_out, lower);
        }
    }
    for (; p < hw; p++) {
        for (int oc = 0; oc < c_out; oc++) {
            const int8_t *w0 = &w[oc * c_in], *a = &in[p];
            int32_t s = 0;
            for (int ic = 0; ic < c_in; ic++, a += hw) s += a[0] * w0[ic];
            out[oc * hw + p] = rq_scalar(s + xq_off[oc], q_fixed[oc], shift[oc], zp_out, lower);
        }
    }
}

void conv1x1_int_requant(const int8_t *in, int zp_in, const int8_t *w, int c_in, int c_out, int hw,
                         const int32_t *bias, const int32_t *q_fixed, const int32_t *shift,
                         int zp_out, int relu, int8_t *out) {
    const int lower = relu ? zp_out : -128;
    conv1x1_prep(w, zp_in, c_in, c_out, bias);
    switch (c_in) {
    case 24: conv1x1_int_core(in, w, 24, c_out, hw, q_fixed, shift, zp_out, lower, out); break;
    case 72: conv1x1_int_core(in, w, 72, c_out, hw, q_fixed, shift, zp_out, lower, out); break;
    default: conv1x1_int_core(in, w, c_in, c_out, hw, q_fixed, shift, zp_out, lower, out); break;
    }
}

/* Xqmac8 version. Per pixel: gather the c_in activations into xq_avec once, then compute 4 output
 * channels per pass: one activation load and four weight loads feed four xqmac8, the accumulators stay
 * 64-bit (xqmac8_64) so no sext.w is needed, and the result goes through xqrequant straight to int8.
 * c_in is a compile-time constant in the specialised copies, which lets the compiler unroll the chunk loop. */
static int8_t xq_avec_o[XQMAC_MAX_CH] __attribute__((aligned(8)));

static inline __attribute__((always_inline))
void conv1x1_xq_core(const int8_t *in, const int8_t *w, int c_in, int c_out, int hw, int8_t *out) {
    const int hw2 = 2 * hw, hw3 = 3 * hw, hw4 = 4 * hw;
    for (int p = 0; p < hw; p++) {
        const int8_t *src = &in[p];
        int ic = 0;
        for (; ic + 4 <= c_in; ic += 4, src += hw4) {
            const int8_t t0 = src[0], t1 = src[hw], t2 = src[hw2], t3 = src[hw3];
            xq_avec_o[ic] = t0; xq_avec_o[ic + 1] = t1; xq_avec_o[ic + 2] = t2; xq_avec_o[ic + 3] = t3;
        }
        for (; ic < c_in; ic++, src += hw) xq_avec_o[ic] = *src;

        int oc = 0;
        for (; oc + 4 <= c_out; oc += 4) {
            const int8_t *w0 = &w[oc * c_in], *w1 = w0 + c_in, *w2 = w1 + c_in, *w3 = w2 + c_in;
            int64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            int k = 0;
#ifdef XQ_X2_LD8PI
            /* X2 experiment (Phase 6c, measured negative, see DESIGN.md): post-increment loads. Not shipped:
             * only built with -DXQ_X2_LD8PI (scripts/measure_phase4.sh row conv1x1_fused_x2). */
            const int8_t *pa = &xq_avec_o[0], *q0 = w0, *q1 = w1, *q2 = w2, *q3 = w3;
            for (; k + 8 <= c_in; k += 8) {
                uint64_t a, x0, x1, x2, x3;
                xq_ld8pi(a, pa); xq_ld8pi(x0, q0); xq_ld8pi(x1, q1); xq_ld8pi(x2, q2); xq_ld8pi(x3, q3);
                r0 = xqmac8_64(r0, a, x0); r1 = xqmac8_64(r1, a, x1);
                r2 = xqmac8_64(r2, a, x2); r3 = xqmac8_64(r3, a, x3);
            }
#else
            for (; k + 8 <= c_in; k += 8) {
                const uint64_t a = xq_ld8_early(&xq_avec_o[k]);
                const uint64_t x0 = xq_ld8_early(&w0[k]), x1 = xq_ld8_early(&w1[k]);
                const uint64_t x2 = xq_ld8_early(&w2[k]), x3 = xq_ld8_early(&w3[k]);
                r0 = xqmac8_64(r0, a, x0); r1 = xqmac8_64(r1, a, x1);
                r2 = xqmac8_64(r2, a, x2); r3 = xqmac8_64(r3, a, x3);
            }
#endif
            for (; k < c_in; k++) {
                const int a = xq_avec_o[k];
                r0 += a * w0[k]; r1 += a * w1[k]; r2 += a * w2[k]; r3 += a * w3[k];
            }
            int8_t *o = &out[oc * hw + p];
            o[0]   = XQ_RQ((int32_t)r0 + xq_off[oc], oc);
            o[hw]  = XQ_RQ((int32_t)r1 + xq_off[oc + 1], oc + 1);
            o[hw2] = XQ_RQ((int32_t)r2 + xq_off[oc + 2], oc + 2);
            o[hw3] = XQ_RQ((int32_t)r3 + xq_off[oc + 3], oc + 3);
        }
        for (; oc < c_out; oc++) {
            const int8_t *w0 = &w[oc * c_in];
            int64_t r0 = 0;
            int k = 0;
            for (; k + 8 <= c_in; k += 8)
                r0 = xqmac8_64(r0, xq_ld8(&xq_avec_o[k]), xq_ld8(&w0[k]));
            for (; k < c_in; k++) r0 += xq_avec_o[k] * w0[k];
            out[oc * hw + p] = XQ_RQ((int32_t)r0 + xq_off[oc], oc);
        }
    }
}

void conv1x1_xqmac_requant(const int8_t *in, int zp_in, const int8_t *w, int c_in, int c_out, int hw,
                           const int32_t *bias, const int32_t *q_fixed, const int32_t *shift,
                           int zp_out, int relu, int8_t *out) {
    conv1x1_prep(w, zp_in, c_in, c_out, bias);
#ifdef XQ_MACONLY
    xq_zpo = zp_out; xq_lo = relu ? zp_out : -128;
    for (int oc = 0; oc < c_out; oc++) { xq_qv[oc] = q_fixed[oc]; xq_sv[oc] = shift[oc]; }
#else
    for (int oc = 0; oc < c_out; oc++)
        xq_par[oc] = xq_pack_requant(q_fixed[oc], shift[oc], zp_out, relu);
#endif
    switch (c_in) {
    case 24: conv1x1_xq_core(in, w, 24, c_out, hw, out); break;
    case 72: conv1x1_xq_core(in, w, 72, c_out, hw, out); break;
    default: conv1x1_xq_core(in, w, c_in, c_out, hw, out); break;
    }
}

/* ---- X2 experiment B (Phase 6c): repacked weights + post-increment loads -------------------------------------
 * Offline weight repacking (allowed: parameters are static data): for each group g of 4 output channels and each
 * 8-byte chunk j of the input channels, the 4 weight chunks of the 4 rows are stored back to back,
 *   wp[(g * (c_in / 8) + j) * 32 + r * 8 + b] = w[(4g + r) * c_in + 8j + b].
 * One pointer then walks the whole weight stream of a group, so Xqld8pi needs no per-row pointer copies.
 * Requires c_in % 8 == 0 and c_out % 4 == 0. XQ_PK_MODE selects how the reduction loop loads:
 *   1 plain loads with immediate offsets (no Xqld8pi), 2 Xqld8pi for activations and weights,
 *   3 Xqld8pi for the weight stream only. Experiment only, not used by the shipped kernels. */
void conv1x1_pack_w4(const int8_t *w, int c_in, int c_out, int8_t *wp) {
    const int nch = c_in / 8;
    for (int g = 0; g < c_out / 4; g++)
        for (int j = 0; j < nch; j++)
            for (int r = 0; r < 4; r++)
                for (int b = 0; b < 8; b++)
                    wp[(g * nch + j) * 32 + r * 8 + b] = w[(4 * g + r) * c_in + 8 * j + b];
}

#ifndef XQ_PK_MODE
#define XQ_PK_MODE 1
#endif
static inline __attribute__((always_inline))
void conv1x1_xq_core_pk(const int8_t *in, const int8_t *wp, int c_in, int c_out, int hw, int8_t *out) {
    const int hw2 = 2 * hw, hw3 = 3 * hw, hw4 = 4 * hw;
    for (int p = 0; p < hw; p++) {
        const int8_t *src = &in[p];
        int ic = 0;
        for (; ic + 4 <= c_in; ic += 4, src += hw4) {
            const int8_t t0 = src[0], t1 = src[hw], t2 = src[hw2], t3 = src[hw3];
            xq_avec_o[ic] = t0; xq_avec_o[ic + 1] = t1; xq_avec_o[ic + 2] = t2; xq_avec_o[ic + 3] = t3;
        }
        for (; ic < c_in; ic++, src += hw) xq_avec_o[ic] = *src;

        const int8_t *wq = wp;
        for (int oc = 0; oc < c_out; oc += 4) {
            int64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#if XQ_PK_MODE == 1
            for (int k = 0; k < c_in; k += 8, wq += 32) {
                const uint64_t a = xq_ld8_early(&xq_avec_o[k]);
                const uint64_t x0 = xq_ld8_early(&wq[0]), x1 = xq_ld8_early(&wq[8]);
                const uint64_t x2 = xq_ld8_early(&wq[16]), x3 = xq_ld8_early(&wq[24]);
                r0 = xqmac8_64(r0, a, x0); r1 = xqmac8_64(r1, a, x1);
                r2 = xqmac8_64(r2, a, x2); r3 = xqmac8_64(r3, a, x3);
            }
#elif XQ_PK_MODE == 2
            const int8_t *pa = &xq_avec_o[0];
            for (int k = 0; k < c_in; k += 8) {
                uint64_t a, x0, x1, x2, x3;
                xq_ld8pi(a, pa); xq_ld8pi(x0, wq); xq_ld8pi(x1, wq); xq_ld8pi(x2, wq); xq_ld8pi(x3, wq);
                r0 = xqmac8_64(r0, a, x0); r1 = xqmac8_64(r1, a, x1);
                r2 = xqmac8_64(r2, a, x2); r3 = xqmac8_64(r3, a, x3);
            }
#else
            for (int k = 0; k < c_in; k += 8) {
                const uint64_t a = xq_ld8_early(&xq_avec_o[k]);
                uint64_t x0, x1, x2, x3;
                xq_ld8pi(x0, wq); xq_ld8pi(x1, wq); xq_ld8pi(x2, wq); xq_ld8pi(x3, wq);
                r0 = xqmac8_64(r0, a, x0); r1 = xqmac8_64(r1, a, x1);
                r2 = xqmac8_64(r2, a, x2); r3 = xqmac8_64(r3, a, x3);
            }
#endif
            int8_t *o = &out[oc * hw + p];
            o[0]   = xqrequant_p((int32_t)r0 + xq_off[oc],     xq_par[oc]);
            o[hw]  = xqrequant_p((int32_t)r1 + xq_off[oc + 1], xq_par[oc + 1]);
            o[hw2] = xqrequant_p((int32_t)r2 + xq_off[oc + 2], xq_par[oc + 2]);
            o[hw3] = xqrequant_p((int32_t)r3 + xq_off[oc + 3], xq_par[oc + 3]);
        }
    }
}

/* Same contract as conv1x1_xqmac_requant, but reads the repacked weights `wp` (conv1x1_pack_w4 of `w`); `w` is
 * still needed for the per-channel column sums. */
void conv1x1_xqmac_requant_pk(const int8_t *in, int zp_in, const int8_t *w, const int8_t *wp, int c_in, int c_out,
                              int hw, const int32_t *bias, const int32_t *q_fixed, const int32_t *shift,
                              int zp_out, int relu, int8_t *out) {
    conv1x1_prep(w, zp_in, c_in, c_out, bias);
    for (int oc = 0; oc < c_out; oc++)
        xq_par[oc] = xq_pack_requant(q_fixed[oc], shift[oc], zp_out, relu);
    switch (c_in) {
    case 24: conv1x1_xq_core_pk(in, wp, 24, c_out, hw, out); break;
    case 72: conv1x1_xq_core_pk(in, wp, 72, c_out, hw, out); break;
    default: conv1x1_xq_core_pk(in, wp, c_in, c_out, hw, out); break;
    }
}

/* Xqmac8 depthwise 3x3. Xqmac8 is a dot product, so one instruction computes one kernel row of one output:
 * the activation operand holds the three pixels of that row window in lanes 0..2 (further lanes are
 * ignored because the weight operand has zeros there) and the weight operand holds the row's three weights.
 * Rows are read as aligned 64-bit words (8 pixels); the window of pixel j of a word comes from a byte shift of
 * the word and its two neighbours, so there is no misaligned access. The zero point is handled as in the B2
 * kernel (padding words are all-zp, acc starts at -zp*sum(w)). Needs w_dim a multiple of 8 and 8-byte aligned
 * rows; other widths fall back to depthwise_conv3x3_int_b2. */
static inline uint64_t dw_pack3(const int8_t *p) {
    return (uint64_t)(uint8_t)p[0] | ((uint64_t)(uint8_t)p[1] << 8) | ((uint64_t)(uint8_t)p[2] << 16);
}

static inline __attribute__((always_inline))
void dw_xq_block(uint64_t p0, uint64_t c0, uint64_t n0, uint64_t p1, uint64_t c1, uint64_t n1,
                 uint64_t p2, uint64_t c2, uint64_t n2, uint64_t v0, uint64_t v1, uint64_t v2,
                 int64_t init, int32_t *out) {
    /* x = pixels -1..6 of the word, y = pixels 1..8 */
    const uint64_t x0 = (c0 << 8) | (p0 >> 56), y0 = (c0 >> 8) | (n0 << 56);
    const uint64_t x1 = (c1 << 8) | (p1 >> 56), y1 = (c1 >> 8) | (n1 << 56);
    const uint64_t x2 = (c2 << 8) | (p2 >> 56), y2 = (c2 >> 8) | (n2 << 56);
    int64_t a;
#define DW_PIX(j, w0, w1, w2)                                    \
    a = xqmac8_64(init, (w0), v0);                               \
    a = xqmac8_64(a, (w1), v1);                                  \
    a = xqmac8_64(a, (w2), v2);                                  \
    out[j] = (int32_t)a;
    DW_PIX(0, x0, x1, x2)
    DW_PIX(1, x0 >> 8, x1 >> 8, x2 >> 8)
    DW_PIX(2, x0 >> 16, x1 >> 16, x2 >> 16)
    DW_PIX(3, x0 >> 24, x1 >> 24, x2 >> 24)
    DW_PIX(4, x0 >> 32, x1 >> 32, x2 >> 32)
    DW_PIX(5, x0 >> 40, x1 >> 40, x2 >> 40)
    DW_PIX(6, c0 >> 40, c1 >> 40, c2 >> 40)
    DW_PIX(7, y0 >> 40, y1 >> 40, y2 >> 40)
#undef DW_PIX
}

void depthwise_conv3x3_xq(const int8_t *in, int zp_in, const int8_t *w,
                          int channels, int h, int w_dim, int32_t *acc) {
    if ((w_dim & 7) || w_dim < 8 || w_dim > DW_MAX_W) {
        depthwise_conv3x3_int_b2(in, zp_in, w, channels, h, w_dim, acc);
        return;
    }
    for (int x = 0; x < w_dim; x++) dw_zrow[x] = (int8_t)zp_in;
    const uint64_t zpword = 0x0101010101010101ull * (uint8_t)zp_in;
    const int nb = w_dim / 8;
    for (int c = 0; c < channels; c++) {
        const int8_t *wc = &w[c * 9];
        const uint64_t v0 = dw_pack3(&wc[0]), v1 = dw_pack3(&wc[3]), v2 = dw_pack3(&wc[6]);
        int wsum = 0;
        for (int i = 0; i < 9; i++) wsum += wc[i];
        const int64_t init = -(int64_t)(zp_in * wsum);
        const int8_t *inc = &in[c * h * w_dim];
        int32_t *out = &acc[c * h * w_dim];
        for (int y = 0; y < h; y++, out += w_dim) {
            const uint64_t *r0 = (const uint64_t *)(const void *)((y > 0) ? inc + (y - 1) * w_dim : dw_zrow);
            const uint64_t *r1 = (const uint64_t *)(const void *)(inc + y * w_dim);
            const uint64_t *r2 = (const uint64_t *)(const void *)((y < h - 1) ? inc + (y + 1) * w_dim : dw_zrow);
            uint64_t p0 = zpword, p1 = zpword, p2 = zpword;
            uint64_t c0 = r0[0], c1 = r1[0], c2 = r2[0];
            for (int b = 0; b < nb - 1; b++) {
                const uint64_t n0 = r0[b + 1], n1 = r1[b + 1], n2 = r2[b + 1];
                dw_xq_block(p0, c0, n0, p1, c1, n1, p2, c2, n2, v0, v1, v2, init, out + 8 * b);
                p0 = c0; c0 = n0; p1 = c1; c1 = n1; p2 = c2; c2 = n2;
            }
            dw_xq_block(p0, c0, zpword, p1, c1, zpword, p2, c2, zpword, v0, v1, v2, init, out + 8 * (nb - 1));
        }
    }
}

/* Residual add of two quantized branches: out = clamp(requant(a - zp_a) + requant(b - zp_b) + zp_out).
 * Same arithmetic as two multiply_by_quantized_multiplier calls per element, with the shift and the
 * rounding constant hoisted out of the loop and no function call (valid for 31 - shift > 0, else generic). */
void residual_add_requant(const int8_t *a, int zp_a, int32_t mult_a, int32_t shift_a,
                          const int8_t *b, int zp_b, int32_t mult_b, int32_t shift_b,
                          int zp_out, int n, int8_t *out) {
    const int ta = 31 - shift_a, tb = 31 - shift_b;
    if (ta > 0 && tb > 0) {
        const int64_t ra = (int64_t)1 << (ta - 1), rb = (int64_t)1 << (tb - 1);
        for (int i = 0; i < n; i++) {
            const int64_t l = ((int64_t)(a[i] - zp_a) * mult_a + ra) >> ta;
            const int64_t r = ((int64_t)(b[i] - zp_b) * mult_b + rb) >> tb;
            int64_t v = l + r + zp_out;
            if (v < -128) v = -128;
            if (v > 127) v = 127;
            out[i] = (int8_t)v;
        }
    } else {
        for (int i = 0; i < n; i++) {
            int64_t v = multiply_by_quantized_multiplier((int64_t)(a[i] - zp_a), mult_a, shift_a)
                      + multiply_by_quantized_multiplier((int64_t)(b[i] - zp_b), mult_b, shift_b) + zp_out;
            if (v < -128) v = -128;
            if (v > 127) v = 127;
            out[i] = (int8_t)v;
        }
    }
}

