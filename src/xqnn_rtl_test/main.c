/* RTL verification of Xqmac8/Xqrequant on the CV-Wally core (config rv64imc_xq).
 * Every case is computed twice on the same core: with the real custom instruction and with an
 * independent scalar reference (the C model in kernels/xqmac.h, or the int64 reference below).
 * Covers: directed edge cases, 4000 random cases per instruction (dirty upper register bits),
 * and pipeline hazards (back-to-back accumulator chains, M/W forwarding, load-use, mul-use,
 * rd==rs1/rs2 aliasing, x0 destination, flushed wrong-path instruction).
 * Result: exit code 0 and "XQNN-RTL PASS" on the console, otherwise the first mismatches are printed. */
#include "kernels/xqmac.h" /* C model: XQMAC_USE_INSN must NOT be defined here */
#include <stdint.h>

#ifdef XQMAC_USE_INSN
#error "this test needs the C model of xqmac8/xqrequant as its reference"
#endif

extern volatile uint64_t tohost;

static void put_char(char c) { tohost = 0x0101000000000000ull | (uint8_t)c; }
static void put_str(const char *s) { while (*s) put_char(*s++); }
static void put_hex(uint64_t v) {
    for (int i = 60; i >= 0; i -= 4) put_char("0123456789abcdef"[(v >> i) & 15]);
}

static int failures, checks;
static void fail(const char *what, uint64_t got, uint64_t exp, uint64_t info) {
    if (failures < 10) {
        put_str("FAIL "); put_str(what);
        put_str(" got="); put_hex(got); put_str(" exp="); put_hex(exp);
        put_str(" info="); put_hex(info); put_char('\n');
    }
    failures++;
}
#define CHECK(what, got, exp, info)                                                   \
    do {                                                                              \
        uint64_t got_ = (uint64_t)(got), exp_ = (uint64_t)(exp);                      \
        checks++;                                                                     \
        if (got_ != exp_) fail(what, got_, exp_, (uint64_t)(info));                   \
    } while (0)

/* ---- reference models ---- */
static int32_t ref_mac8(int32_t acc, uint64_t a, uint64_t b) {
    int64_t s = acc;
    for (int i = 0; i < 8; i++) s += (int64_t)(int8_t)(a >> (8 * i)) * (int64_t)(int8_t)(b >> (8 * i));
    return (int32_t)s; /* wraps modulo 2^32 like the hardware accumulator */
}
static int64_t ref_requant(int32_t acc, int32_t q, int32_t shift, int32_t zp, int relu) {
    return (int64_t)xqrequant(acc, q, shift, zp, relu ? zp : -128, 127);
}
static uint64_t pack_params(int32_t q, int32_t shift, int32_t zp, int relu) {
    return (uint64_t)(uint32_t)q | ((uint64_t)(uint8_t)(int8_t)shift << 32) |
           ((uint64_t)(uint8_t)(int8_t)zp << 40) | ((uint64_t)(relu ? 1u : 0u) << 48);
}

/* ---- the real instructions (opcode 0x0b, funct3 = 7) ---- */
static inline int64_t hw_mac8(int64_t acc_reg, uint64_t a, uint64_t b) {
    __asm__ volatile(".insn r 0x0b, 7, 0, %0, %1, %2" : "+r"(acc_reg) : "r"(a), "r"(b));
    return acc_reg;
}
static inline int64_t hw_requant(uint64_t acc_reg, uint64_t params) {
    int64_t rd;
    __asm__ volatile(".insn r 0x0b, 7, 1, %0, %1, %2" : "=r"(rd) : "r"(acc_reg), "r"(params));
    return rd;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint64_t rng(void) {
    rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
    return rng_state * 0x2545f4914f6cdd1dull;
}

static const uint64_t vec[] = {
    0x0000000000000000ull, 0x8080808080808080ull, 0x7f7f7f7f7f7f7f7full, 0xffffffffffffffffull,
    0x0102030405060708ull, 0x80ff7f0180ff7f01ull, 0x7f80807f7f80807full, 0x0000000000000080ull,
};
static const int32_t accs[] = {0, 1, -1, 2147483647, (int32_t)0x80000000, 131072, -131072, 123456789};

static void test_mac_directed(void) {
    for (unsigned i = 0; i < sizeof vec / sizeof vec[0]; i++)
        for (unsigned j = 0; j < sizeof vec / sizeof vec[0]; j++)
            for (unsigned k = 0; k < sizeof accs / sizeof accs[0]; k++) {
                int32_t e = ref_mac8(accs[k], vec[i], vec[j]);
                CHECK("mac8-directed", hw_mac8((int64_t)accs[k], vec[i], vec[j]), (int64_t)e, i * 64 + j * 8 + k);
            }
}

static void test_mac_random(void) {
    for (int n = 0; n < 4000; n++) {
        uint64_t a = rng(), b = rng(), r = rng();
        int32_t acc = (int32_t)r;
        int64_t dirty = (int64_t)(((uint64_t)rng() << 32) | (uint32_t)acc); /* garbage in rd[63:32] must be ignored */
        CHECK("mac8-random", hw_mac8(dirty, a, b), (int64_t)ref_mac8(acc, a, b), n);
    }
}

static void test_requant_directed(void) {
    static const int32_t qs[] = {1073741824, 1264440371, 2147483647, (int32_t)0x80000000, -1073741824, 1, 0};
    static const int32_t acs[] = {0, 1, -1, 10000, -10000, 2000000, -2000000, 2147483647, (int32_t)0x80000000};
    static const int32_t shs[] = {-31, -11, -8, -5, 0, 1, 15, 30};
    static const int32_t zps[] = {0, -5, 15, 127, -128, -92};
    int n = 0;
    for (unsigned a = 0; a < sizeof acs / sizeof acs[0]; a++)
        for (unsigned q = 0; q < sizeof qs / sizeof qs[0]; q++)
            for (unsigned s = 0; s < sizeof shs / sizeof shs[0]; s++)
                for (unsigned z = 0; z < sizeof zps / sizeof zps[0]; z++)
                    for (int relu = 0; relu < 2; relu++, n++) {
                        uint64_t p = pack_params(qs[q], shs[s], zps[z], relu);
                        CHECK("requant-directed", hw_requant((uint64_t)(int64_t)acs[a], p),
                              ref_requant(acs[a], qs[q], shs[s], zps[z], relu), n);
                    }
}

static void test_requant_random(void) {
    for (int n = 0; n < 4000; n++) {
        int32_t acc = (int32_t)rng(), q = (int32_t)rng();
        int32_t shift = (int32_t)(rng() % 62) - 31; /* total right shift 31-shift in [1, 62] */
        int32_t zp = (int32_t)(int8_t)rng();
        int relu = (int)(rng() & 1);
        uint64_t dirty = ((uint64_t)rng() << 32) | (uint32_t)acc; /* rs1[63:32] must be ignored */
        uint64_t p = pack_params(q, shift, zp, relu) | ((rng() & 0xffffull) << 49); /* rs2[63:49] must be ignored */
        CHECK("requant-random", hw_requant(dirty, p), ref_requant(acc, q, shift, zp, relu), n);
    }
}

/* ---- pipeline hazards ---- */
#define MAC(rd, rs1, rs2) ".insn r 0x0b, 7, 0, " #rd ", " #rs1 ", " #rs2 "\n"

static void test_hazards(void) {
    uint64_t a1 = 0x0102030405060708ull, b1 = 0x80ff7f0180ff7f01ull;
    uint64_t a2 = 0x7f7f7f7f7f7f7f7full, b2 = 0x8080808080808080ull;
    uint64_t a3 = 0xf1e2d3c4b5a69788ull, b3 = 0x1122334455667788ull;
    int32_t acc0 = 1000;
    int32_t e1 = ref_mac8(acc0, a1, b1), e2 = ref_mac8(e1, a2, b2), e3 = ref_mac8(e2, a3, b3);

    int64_t r;
    /* accumulator chain, producer in M stage (distance 1) */
    r = acc0;
    __asm__ volatile(MAC(%0, %1, %2) MAC(%0, %3, %4) MAC(%0, %5, %6)
                     : "+r"(r) : "r"(a1), "r"(b1), "r"(a2), "r"(b2), "r"(a3), "r"(b3));
    CHECK("chain-d1", r, (int64_t)e3, 1);
    /* distance 2 (producer in W stage) */
    r = acc0;
    __asm__ volatile(MAC(%0, %1, %2) "nop\n" MAC(%0, %3, %4) "nop\n" MAC(%0, %5, %6)
                     : "+r"(r) : "r"(a1), "r"(b1), "r"(a2), "r"(b2), "r"(a3), "r"(b3));
    CHECK("chain-d2", r, (int64_t)e3, 2);
    /* distance 3 (through the register file) */
    r = acc0;
    __asm__ volatile(MAC(%0, %1, %2) "nop\nnop\n" MAC(%0, %3, %4) "nop\nnop\n" MAC(%0, %5, %6)
                     : "+r"(r) : "r"(a1), "r"(b1), "r"(a2), "r"(b2), "r"(a3), "r"(b3));
    CHECK("chain-d3", r, (int64_t)e3, 3);

    /* load -> xqmac8 accumulator (load-use stall), plain and with one filler instruction */
    static volatile int64_t mem[2] = {-123456, 77};
    int64_t acc;
    __asm__ volatile("ld %0, 0(%3)\n" MAC(%0, %1, %2) : "=&r"(acc) : "r"(a1), "r"(b1), "r"(&mem[0]));
    CHECK("load-use", acc, (int64_t)ref_mac8(-123456, a1, b1), 4);
    __asm__ volatile("ld %0, 8(%3)\nnop\n" MAC(%0, %1, %2) : "=&r"(acc) : "r"(a1), "r"(b1), "r"(&mem[0]));
    CHECK("load-use-d2", acc, (int64_t)ref_mac8(77, a1, b1), 5);

    /* mul -> xqmac8 accumulator (multi-cycle MDU result) */
    int64_t x = 1234567, y = -89;
    __asm__ volatile("mul %0, %3, %4\n" MAC(%0, %1, %2) : "=&r"(acc) : "r"(a2), "r"(b3), "r"(x), "r"(y));
    CHECK("mul-use", acc, (int64_t)ref_mac8((int32_t)(x * y), a2, b3), 6);

    /* ALU producer -> xqmac8 accumulator */
    __asm__ volatile("addi %0, zero, -77\n" MAC(%0, %1, %2) : "=&r"(acc) : "r"(a3), "r"(b2));
    CHECK("alu-use", acc, (int64_t)ref_mac8(-77, a3, b2), 7);

    /* xqmac8 result consumed at once as ALU operand A and B */
    int64_t sum, dif;
    r = acc0;
    __asm__ volatile(MAC(%0, %2, %3) "add %1, %0, %0\n" : "+r"(r), "=&r"(sum) : "r"(a1), "r"(b1));
    CHECK("use-add", sum, 2 * (int64_t)e1, 8);
    r = acc0;
    __asm__ volatile(MAC(%0, %2, %3) "sub %1, %4, %0\n" : "+r"(r), "=&r"(dif) : "r"(a1), "r"(b1), "r"((int64_t)5));
    CHECK("use-sub", dif, 5 - (int64_t)e1, 9);

    /* xqmac8 -> xqrequant straight away (accumulator is rs1 of the requant) */
    {
        int32_t q = 1264440371, sh = -8, zp = -5;
        uint64_t p = pack_params(q, sh, zp, 1);
        int64_t out;
        r = acc0;
        __asm__ volatile(MAC(%0, %2, %3) ".insn r 0x0b, 7, 1, %1, %0, %4\n"
                         : "+r"(r), "=&r"(out) : "r"(a1), "r"(b1), "r"(p));
        CHECK("mac-then-requant", out, ref_requant(e1, q, sh, zp, 1), 10);
    }

    /* rd aliases rs1 / rs2: both the accumulator and the lane data read the old register value */
    int64_t x1 = (int64_t)0x1122334455667788ll;
    int32_t ea = ref_mac8((int32_t)x1, (uint64_t)x1, b1);
    r = x1;
    __asm__ volatile(MAC(%0, %0, %1) : "+r"(r) : "r"(b1));
    CHECK("alias-rs1", r, (int64_t)ea, 11);
    int32_t eb = ref_mac8((int32_t)x1, a1, (uint64_t)x1);
    r = x1;
    __asm__ volatile(MAC(%0, %1, %0) : "+r"(r) : "r"(a1));
    CHECK("alias-rs2", r, (int64_t)eb, 12);

    /* x0 destination: nothing is written, and x0 is not forwarded as an accumulator */
    int64_t z;
    __asm__ volatile(MAC(zero, %1, %2) "add %0, zero, zero\n" : "=&r"(z) : "r"(a1), "r"(b1));
    CHECK("rd-x0", z, 0, 13);
    int64_t v = 55;
    __asm__ volatile(MAC(zero, %1, %2) MAC(%0, %3, %4) : "+r"(v) : "r"(a1), "r"(b1), "r"(a2), "r"(b2));
    CHECK("rd-x0-next", v, (int64_t)ref_mac8(55, a2, b2), 14);

    /* wrong-path xqmac8 behind a taken branch must be flushed with no side effect */
    int64_t w = 4242;
    __asm__ volatile("beq zero, zero, 1f\n" MAC(%0, %1, %2) "1:\n" : "+r"(w) : "r"(a1), "r"(b1));
    CHECK("flush", w, 4242, 15);
}

int main(void) {
    test_mac_directed();
    test_mac_random();
    test_requant_directed();
    test_requant_random();
    test_hazards();
    put_str(failures ? "XQNN-RTL FAIL checks=" : "XQNN-RTL PASS checks=");
    put_hex((uint64_t)checks);
    put_char('\n');
    return failures ? 1 : 0;
}
