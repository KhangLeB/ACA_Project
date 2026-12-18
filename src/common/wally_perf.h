/* Header-only helpers for CV-Wally RTL runs: HTIF console output and the Zicntr/Zihpm counters.
 * Needs the rv64imc / rv64imc_xq config (COUNTERS = 13: mhpmcounter3..12) and -march=rv64imc_zicsr.
 * In Wally, mhpmcounterN counts event N once mhpmeventN is non-zero: 3 branches, 4 jumps (not returns),
 * 5 returns, 11 load-use stall cycles, 12 store stall cycles. */
#ifndef WALLY_PERF_H
#define WALLY_PERF_H

#include <stdint.h>

extern volatile uint64_t tohost; /* defined in common/crt0.S */

/* HTIF console putchar: a store to tohost with device 1, command 1 prints the low byte. */
static inline void wp_putc(char c) { tohost = 0x0101000000000000ull | (uint8_t)c; }
static inline void wp_puts(const char *s) { while (*s) wp_putc(*s++); }
static inline void wp_putu(uint64_t v) {
    char b[21];
    int n = 0;
    do { b[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) wp_putc(b[--n]);
}

#define WP_CSR(name) ({ uint64_t x_; __asm__ volatile("csrr %0, " #name : "=r"(x_)); x_; })

typedef struct { uint64_t cycle, instret, branch, jump, ret, ldstall, ststall; } wp_snap_t;

static inline void wp_init(void) {
    __asm__ volatile("csrw mhpmevent3, 1\n csrw mhpmevent4, 1\n csrw mhpmevent5, 1\n"
                     "csrw mhpmevent11, 1\n csrw mhpmevent12, 1");
}

static inline wp_snap_t wp_read(void) {
    wp_snap_t s;
    s.cycle   = WP_CSR(mcycle);
    s.instret = WP_CSR(minstret);
    s.branch  = WP_CSR(mhpmcounter3);
    s.jump    = WP_CSR(mhpmcounter4);
    s.ret     = WP_CSR(mhpmcounter5);
    s.ldstall = WP_CSR(mhpmcounter11);
    s.ststall = WP_CSR(mhpmcounter12);
    return s;
}

static inline void wp_report(const char *tag, const char *name, wp_snap_t a, wp_snap_t b) {
    wp_puts(tag); wp_putc(' '); wp_puts(name);
    wp_puts(" cycles=");  wp_putu(b.cycle - a.cycle);
    wp_puts(" instret="); wp_putu(b.instret - a.instret);
    wp_puts(" branch=");  wp_putu(b.branch - a.branch);
    wp_puts(" jump=");    wp_putu(b.jump - a.jump);
    wp_puts(" ret=");     wp_putu(b.ret - a.ret);
    wp_puts(" ldstall="); wp_putu(b.ldstall - a.ldstall);
    wp_puts(" ststall="); wp_putu(b.ststall - a.ststall);
}

#endif /* WALLY_PERF_H */
