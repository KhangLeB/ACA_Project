/* Bare-metal integer-only forward pass for MobileNetV3-Large features[3] (InvertedResidual,
 * no SE): expand 1x1 conv -> depthwise 3x3 conv -> project 1x1 conv -> residual add.
 * Must reproduce scripts/model_prep/export_block3.py bit-for-bit; verified against
 * block3_golden_output. Returns 0 on exact match (see src/common/crt0.S for exit encoding).
 *
 * Optional build flags (default build is the B0 scalar baseline used under Spike):
 *   -DBLOCK3_B1      B0 with the software-optimized depthwise kernel
 *   -DBLOCK3_X1      Xqmac8 conv1x1 + Xqrequant (build with -DXQMAC_USE_INSN) + B1 depthwise
 *   -DBLOCK3_B2      B0 with the B2 depthwise and the fused bias+requantize pass (software only)
 *   -DBLOCK3_X1O     X1 with the same B2 depthwise and fused bias+Xqrequant pass
 *   -DBLOCK3_X1M     X1O without the Xqrequant instruction (Xqmac8 only, scalar requantize; build with -DXQ_MACONLY
 *                    -DXQMAC_USE_INSN): isolates the Xqmac8 contribution for the incremental evaluation
 *   -DWALLY_PERF     print per-stage cycles/instret/stall counters on the HTIF console (CV-Wally RTL runs) */
#include "kernels/kernels.h"
#include "model_data/block3_params.h"
#include "model_data/block3_golden.h"

#if defined(BLOCK3_X1) || defined(BLOCK3_X1O) || defined(BLOCK3_X1M)
#define CONV1X1 conv1x1_xqmac
#define REQUANT requantize_per_channel_xq
#else
#define CONV1X1 conv1x1_int
#define REQUANT requantize_per_channel
#endif
#if defined(BLOCK3_X1O) || defined(BLOCK3_X1M)
#define DWCONV depthwise_conv3x3_xq
#define FUSED_BIAS_REQUANT
#elif defined(BLOCK3_B2)
#define DWCONV depthwise_conv3x3_int_b2
#define FUSED_BIAS_REQUANT
#elif defined(BLOCK3_X1) || defined(BLOCK3_B1)
#define DWCONV depthwise_conv3x3_int_b1
#else
#define DWCONV depthwise_conv3x3_int
#endif

#ifdef WALLY_PERF
#include "common/wally_perf.h"
static wp_snap_t perf_start;
#define PERF_INIT() wp_init()
#define PERF_BEGIN() (perf_start = wp_read())
#define PERF_END(name) do { wp_report("STAGE", name, perf_start, wp_read()); wp_putc('\n'); } while (0)
#else
#define PERF_INIT() ((void)0)
#define PERF_BEGIN() ((void)0)
#define PERF_END(name) ((void)0)
#endif

#define HW (BLOCK3_H * BLOCK3_W)

static int32_t acc0[BLOCK3_MID * HW];
static int8_t mid0[BLOCK3_MID * HW] __attribute__((aligned(8)));
static int32_t acc1[BLOCK3_MID * HW];
static int8_t mid1[BLOCK3_MID * HW] __attribute__((aligned(8)));
static int32_t acc2[BLOCK3_CIN * HW];
static int8_t pre_residual[BLOCK3_CIN * HW];
static int8_t final_out[BLOCK3_CIN * HW];

/* bias add + requantize of one conv output: two passes by default, one fused pass for B2/X1O */
static void bias_requant(int32_t *acc, int c, const int32_t *bias, const int32_t *q, const int32_t *sh,
                         int zp, int relu, int8_t *out) {
#ifdef FUSED_BIAS_REQUANT
#if defined(BLOCK3_X1O)
    bias_requantize_per_channel_xq(acc, c, HW, bias, q, sh, zp, relu, out);
#else
    bias_requantize_per_channel(acc, c, HW, bias, q, sh, zp, relu, out);
#endif
#else
    for (int oc = 0; oc < c; oc++) {
        const int32_t b = bias[oc];
        for (int p = 0; p < HW; p++)
            acc[oc * HW + p] += b;
    }
    REQUANT(acc, c, HW, q, sh, zp, relu, out);
#endif
}

/* one 1x1 layer: conv + bias + requantize. B2/X1O run it as a single fused kernel. */
static void conv_layer(const int8_t *in, int zp_in, const int8_t *w, int c_in, int c_out,
                       const int32_t *bias, const int32_t *q, const int32_t *sh, int zp_out, int relu,
                       int32_t *acc, int8_t *out) {
#if defined(BLOCK3_X1O) || defined(BLOCK3_X1M)
    (void)acc;
    conv1x1_xqmac_requant(in, zp_in, w, c_in, c_out, HW, bias, q, sh, zp_out, relu, out);
#elif defined(BLOCK3_B2)
    (void)acc;
    conv1x1_int_requant(in, zp_in, w, c_in, c_out, HW, bias, q, sh, zp_out, relu, out);
#else
    CONV1X1(in, zp_in, w, c_in, c_out, HW, acc);
    bias_requant(acc, c_out, bias, q, sh, zp_out, relu, out);
#endif
}

int main(void) {
    PERF_INIT();
    /* expand: 24 -> 72, 1x1 conv, +bias, requantize with ReLU */
    PERF_BEGIN();
    conv_layer(block3_test_input, BLOCK3_ZP_IN, block3_w0_q, BLOCK3_CIN, BLOCK3_MID,
               block3_b0_q, block3_m0_fixed, block3_m0_shift, BLOCK3_ZP_MID0, 1, acc0, mid0);
    PERF_END("expand");

    /* depthwise: 72 channels, 3x3 conv, +bias, requantize with ReLU */
    PERF_BEGIN();
    DWCONV(mid0, BLOCK3_ZP_MID0, block3_w1_q, BLOCK3_MID, BLOCK3_H, BLOCK3_W, acc1);
    bias_requant(acc1, BLOCK3_MID, block3_b1_q, block3_m1_fixed, block3_m1_shift, BLOCK3_ZP_MID1, 1, mid1);
    PERF_END("depthwise");

    /* project: 72 -> 24, 1x1 conv, +bias, requantize (linear, no ReLU) */
    PERF_BEGIN();
    conv_layer(mid1, BLOCK3_ZP_MID1, block3_w2_q, BLOCK3_MID, BLOCK3_CIN,
               block3_b2_q, block3_m2_fixed, block3_m2_shift, BLOCK3_ZP_MID2, 0, acc2, pre_residual);
    PERF_END("project");

    /* residual add: dequantize both branches to a shared scale, add, requantize to output */
    PERF_BEGIN();
#if defined(BLOCK3_B2) || defined(BLOCK3_X1O) || defined(BLOCK3_X1M)
    residual_add_requant(pre_residual, BLOCK3_ZP_MID2, BLOCK3_ADD_MULT_A, BLOCK3_ADD_SHIFT_A,
                         block3_test_input, BLOCK3_ZP_IN, BLOCK3_ADD_MULT_B, BLOCK3_ADD_SHIFT_B,
                         BLOCK3_ZP_OUT, BLOCK3_CIN * HW, final_out);
#else
    for (int i = 0; i < BLOCK3_CIN * HW; i++) {
        int64_t left = multiply_by_quantized_multiplier(
            (int64_t)(pre_residual[i] - BLOCK3_ZP_MID2), BLOCK3_ADD_MULT_A, BLOCK3_ADD_SHIFT_A);
        int64_t right = multiply_by_quantized_multiplier(
            (int64_t)(block3_test_input[i] - BLOCK3_ZP_IN), BLOCK3_ADD_MULT_B, BLOCK3_ADD_SHIFT_B);
        int64_t v = left + right + BLOCK3_ZP_OUT;
        if (v < -128) v = -128;
        if (v > 127) v = 127;
        final_out[i] = (int8_t)v;
    }
#endif
    PERF_END("residual");

    for (int i = 0; i < BLOCK3_CIN * HW; i++) {
        if (final_out[i] != block3_golden_output[i]) return 1;
    }
    return 0;
}
