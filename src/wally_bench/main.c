/* CV-Wally cycle benchmark: runs the real block3 kernels (B0/B1 or X1) at 8x8 spatial size with
 * synthetic data and reports cycles, instret and stall counters per kernel on the HTIF console,
 * plus an output checksum. Build with -DXQMAC_USE_INSN for the X1 kernels (needs the rv64imc_xq
 * core); without it the scalar kernels run (B0, and the B1 depthwise). Equal checksums between the
 * two builds show the RTL results match the scalar reference. */
#include "kernels/kernels.h"
#include "common/wally_perf.h"
#include <stdint.h>

#define P_CIN 24
#define P_MID 72
#define P_DIM 8
#define P_HW (P_DIM * P_DIM)

static int8_t in_buf[P_MID * P_HW] __attribute__((aligned(8)));
static int8_t w_buf[P_MID * P_MID] __attribute__((aligned(8)));
static int32_t acc_buf[P_MID * P_HW];
static int8_t out_buf[P_MID * P_HW];
static int32_t qfixed_buf[P_MID];
static int32_t shift_buf[P_MID];
static int32_t bias_buf[P_MID]; /* all zero: the fused rows must equal the plain requantize checksum */

static void fill(void) {
    for (int i = 0; i < P_MID * P_HW; i++) in_buf[i] = (int8_t)(i * 3 + 7);
    for (int i = 0; i < P_MID * P_MID; i++) w_buf[i] = (int8_t)(i * 5 + 1);
    for (int i = 0; i < P_MID; i++) { qfixed_buf[i] = 1073741824; shift_buf[i] = 0; }
    for (int i = 0; i < P_MID * P_HW; i++) acc_buf[i] = (int32_t)(i * 2654435761u) >> 8;
}

static uint64_t checksum32(const int32_t *p, int n) {
    uint64_t s = 0;
    for (int i = 0; i < n; i++) s = s * 31 + (uint32_t)p[i];
    return s;
}
static uint64_t checksum8(const int8_t *p, int n) {
    uint64_t s = 0;
    for (int i = 0; i < n; i++) s = s * 31 + (uint8_t)p[i];
    return s;
}

#define RUN(name, call, sumexpr)                                  \
    do {                                                          \
        wp_snap_t s0_ = wp_read();                                \
        call;                                                     \
        wp_snap_t s1_ = wp_read();                                \
        wp_report("BENCH", name, s0_, s1_);                       \
        wp_puts(" checksum="); wp_putu(sumexpr); wp_putc('\n');   \
    } while (0)

int main(void) {
    wp_init();
    fill();
#ifdef XQMAC_USE_INSN
    RUN("conv1x1_x1", conv1x1_xqmac(in_buf, 0, w_buf, P_CIN, P_MID, P_HW, acc_buf),
        checksum32(acc_buf, P_MID * P_HW));
    fill();
    RUN("requant_x1", requantize_per_channel_xq(acc_buf, P_MID, P_HW, qfixed_buf, shift_buf, 0, 1, out_buf),
        checksum8(out_buf, P_MID * P_HW));
    fill();
    RUN("biasrequant_x1o", bias_requantize_per_channel_xq(acc_buf, P_MID, P_HW, bias_buf, qfixed_buf, shift_buf, 0, 1, out_buf),
        checksum8(out_buf, P_MID * P_HW));
    RUN("conv1x1_fused_x1o", conv1x1_xqmac_requant(in_buf, 0, w_buf, P_CIN, P_MID, P_HW, bias_buf, qfixed_buf, shift_buf, 0, 1, out_buf),
        checksum8(out_buf, P_MID * P_HW));
#else
    RUN("conv1x1_b0", conv1x1_int(in_buf, 0, w_buf, P_CIN, P_MID, P_HW, acc_buf),
        checksum32(acc_buf, P_MID * P_HW));
    fill();
    RUN("requant_b0", requantize_per_channel(acc_buf, P_MID, P_HW, qfixed_buf, shift_buf, 0, 1, out_buf),
        checksum8(out_buf, P_MID * P_HW));
    fill();
    RUN("biasrequant_b2", bias_requantize_per_channel(acc_buf, P_MID, P_HW, bias_buf, qfixed_buf, shift_buf, 0, 1, out_buf),
        checksum8(out_buf, P_MID * P_HW));
    RUN("conv1x1_fused_b2", conv1x1_int_requant(in_buf, 0, w_buf, P_CIN, P_MID, P_HW, bias_buf, qfixed_buf, shift_buf, 0, 1, out_buf),
        checksum8(out_buf, P_MID * P_HW));
#endif
    RUN("depthwise_b0", depthwise_conv3x3_int(in_buf, 0, w_buf, P_MID, P_DIM, P_DIM, acc_buf),
        checksum32(acc_buf, P_MID * P_HW));
    RUN("depthwise_b1", depthwise_conv3x3_int_b1(in_buf, 0, w_buf, P_MID, P_DIM, P_DIM, acc_buf),
        checksum32(acc_buf, P_MID * P_HW));
    RUN("depthwise_b2", depthwise_conv3x3_int_b2(in_buf, 0, w_buf, P_MID, P_DIM, P_DIM, acc_buf),
        checksum32(acc_buf, P_MID * P_HW));
#ifdef XQMAC_USE_INSN
    RUN("depthwise_xq", depthwise_conv3x3_xq(in_buf, 0, w_buf, P_MID, P_DIM, P_DIM, acc_buf),
        checksum32(acc_buf, P_MID * P_HW));
#endif
    return 0;
}
