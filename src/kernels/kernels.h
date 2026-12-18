/* Quantized INT8 conv/requantization kernels, mirroring scripts/model_prep/export_block3.py exactly. */
#ifndef KERNELS_H
#define KERNELS_H

#include <stdint.h>

/* Max channel count supported by conv1x1_xqmac's gather/column-sum scratch buffers. */
#define XQMAC_MAX_CH 512

/* acc[oc][h][w] += sum_ic (in[ic][h][w] - zp_in) * w[oc][ic]; in/out flattened row-major. */
void conv1x1_int(const int8_t *in, int zp_in, const int8_t *w,
                  int c_in, int c_out, int hw, int32_t *acc);

/* Same result as conv1x1_int, computed with the Xqmac8 packed-INT8 MAC model (src/kernels/xqmac.h). */
void conv1x1_xqmac(const int8_t *in, int zp_in, const int8_t *w,
                   int c_in, int c_out, int hw, int32_t *acc);

/* Depthwise 3x3, stride 1, pad 1 (zero-point padding), one weight set per channel. */
void depthwise_conv3x3_int(const int8_t *in, int zp_in, const int8_t *w,
                            int channels, int h, int w_dim, int32_t *acc);

/* B1 software-optimized depthwise (interior/border split), same result as depthwise_conv3x3_int. */
void depthwise_conv3x3_int_b1(const int8_t *in, int zp_in, const int8_t *w,
                               int channels, int h, int w_dim, int32_t *acc);

/* result = round(acc * real_multiplier), real_multiplier = q_fixed * 2^(shift-31). */
int64_t multiply_by_quantized_multiplier(int64_t acc, int32_t q_fixed, int32_t shift);

/* Per-channel: requantize acc[oc][...] using q_fixed[oc]/shift[oc], add zp_out, clamp [-128,127]
 * (or [zp_out,127] if relu). */
void requantize_per_channel(const int32_t *acc, int c, int hw,
                             const int32_t *q_fixed, const int32_t *shift,
                             int zp_out, int relu, int8_t *out);

/* Same result as requantize_per_channel, computed with the Xqrequant instruction model. */
void requantize_per_channel_xq(const int32_t *acc, int c, int hw,
                                const int32_t *q_fixed, const int32_t *shift,
                                int zp_out, int relu, int8_t *out);

/* Widest feature map depthwise_conv3x3_int_b2 supports (it keeps one zero-point row of this width). */
#define DW_MAX_W 256

/* B2 software-optimized depthwise (no new instruction), bit-identical to depthwise_conv3x3_int:
 * weights and a sliding 3x3 window stay in registers, the zero-point is subtracted once per output
 * (sum(a*w) - zp*sum(w), padding rows/columns read as zp), and the border needs no per-tap check.
 * Requires 2 <= w_dim <= DW_MAX_W. */
void depthwise_conv3x3_int_b2(const int8_t *in, int zp_in, const int8_t *w,
                               int channels, int h, int w_dim, int32_t *acc);

/* Xqmac8 depthwise 3x3 (bit-identical to depthwise_conv3x3_int): one xqmac8 per kernel row of each output,
 * windows built by byte shifts of aligned 64-bit words. Needs w_dim a multiple of 8 and 8-byte aligned rows
 * (in and the row stride); other widths fall back to depthwise_conv3x3_int_b2. */
void depthwise_conv3x3_xq(const int8_t *in, int zp_in, const int8_t *w,
                          int channels, int h, int w_dim, int32_t *acc);

/* One pass instead of a bias loop followed by requantize_per_channel:
 * out = clamp(requant(acc + bias[oc])), bit-identical to that two-pass sequence. */
void bias_requantize_per_channel(const int32_t *acc, int c, int hw, const int32_t *bias,
                                  const int32_t *q_fixed, const int32_t *shift,
                                  int zp_out, int relu, int8_t *out);

/* Same, with the Xqrequant instruction model (31 - shift must stay in the supported [1, 62] range). */
void bias_requantize_per_channel_xq(const int32_t *acc, int c, int hw, const int32_t *bias,
                                     const int32_t *q_fixed, const int32_t *shift,
                                     int zp_out, int relu, int8_t *out);

/* Whole 1x1 layer in one kernel, no int32 accumulator buffer:
 *   out[oc][p] = clamp(requant(sum_ic (in[ic][p] - zp_in) * w[oc][ic] + bias[oc]))
 * bit-identical to conv1x1_int + bias add + requantize_per_channel. c_out <= XQMAC_MAX_CH. */
void conv1x1_int_requant(const int8_t *in, int zp_in, const int8_t *w, int c_in, int c_out, int hw,
                         const int32_t *bias, const int32_t *q_fixed, const int32_t *shift,
                         int zp_out, int relu, int8_t *out);

/* Same result with Xqmac8 (4 output channels per pass share one activation load) and Xqrequant.
 * c_in <= XQMAC_MAX_CH; weight rows must be 8-byte aligned (w aligned, c_in a multiple of 8) on cores
 * without misaligned load support; 31 - shift must stay in the supported [1, 62] range. */
void conv1x1_xqmac_requant(const int8_t *in, int zp_in, const int8_t *w, int c_in, int c_out, int hw,
                           const int32_t *bias, const int32_t *q_fixed, const int32_t *shift,
                           int zp_out, int relu, int8_t *out);

/* X2 experiment (Phase 6c, not used by the shipped kernels): weights repacked per group of 4 output channels
 * (c_in % 8 == 0, c_out % 4 == 0), then the same fused layer reading the packed stream. Build-time
 * XQ_PK_MODE = 1 (plain loads) / 2 (Xqld8pi for activations+weights) / 3 (Xqld8pi for weights only). */
void conv1x1_pack_w4(const int8_t *w, int c_in, int c_out, int8_t *wp);
void conv1x1_xqmac_requant_pk(const int8_t *in, int zp_in, const int8_t *w, const int8_t *wp, int c_in, int c_out,
                              int hw, const int32_t *bias, const int32_t *q_fixed, const int32_t *shift,
                              int zp_out, int relu, int8_t *out);

/* Residual add of two quantized tensors: clamp(requant(a - zp_a, mult_a, shift_a) +
 * requant(b - zp_b, mult_b, shift_b) + zp_out), bit-identical to the per-element
 * multiply_by_quantized_multiplier sequence of the reference. */
void residual_add_requant(const int8_t *a, int zp_a, int32_t mult_a, int32_t shift_a,
                          const int8_t *b, int zp_b, int32_t mult_b, int32_t shift_b,
                          int zp_out, int n, int8_t *out);

#endif /* KERNELS_H */
