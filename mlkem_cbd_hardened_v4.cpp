// ============================================================================
// HARDENED FIPS 203 ML-KEM CONSTANT-TIME CBD SAMPLER & MESI HYBRID ROOT SEEDER
// Author: Andres Sebastian Pirolo (ORCID: 0009-0004-3899-1222)
// Concept DOI: 10.5281/zenodo.19635732 (v2.2 — MESI contention seeder integrated)
// Companion Physical Seeder: 10.5281/zenodo.19622897
// License: PolyForm Noncommercial License 1.0.0
//
// Changes vs. the previous audited build (each addresses a review finding):
//  [R1] Keccak: scalar temporaries (C, D, t, tmp) are NOT volatile-zeroized by
//       default (KECCAK_ZERO_TEMPS=0). Taking their address pins them to memory
//       and likely explains the ~2.5x PRF slowdown seen in the previous log.
//       Residue is checked EMPIRICALLY instead ([Z1] stack scan with a leaky
//       positive control) and can be erased per operation with scrub_stack().
//       Build with -DKECCAK_ZERO_TEMPS=1 to A/B on device ([P0] logs ns/perm).
//  [R2] dudect: (a) dose-response calibration [DR] injects known delays in
//       Class 1 only and reports the EMPIRICAL MDE80 next to the analytic one;
//       (b) every line reports the estimated effect and a 95% bound in ns/op;
//       (c) the staging buffer is truly 64B-aligned; (d) the summary reports the
//       number of statistics evaluated and the implied family-wise error rate.
//  [R3] Seeder: Real cross-core MESI cache-coherence contention harvester
//       (two threads pinned to distinct cores contending on a shared 64B cache
//       line via atomic fetch_add(acq_rel) bursts, recording both coherence
//       latency deltas and arbitration race counts), mixed via SHAKE-256 with
//       OS getrandom() per domain-separated seed (d/z/m). OS RNG is credited;
//       MESI source is monitored by dynamically computed SP 800-90B RCT/APT
//       cutoffs plus MCV and lag-predictor diagnostics. Fails closed if OS RNG
//       is unavailable (or if REQUIRE_PHYS_GATES=1 and MESI checks fail).
//  [R4] Bench: reports INDEPENDENT-call throughput (poly/s) and, separately,
//       a cover-fold dependent chain whose critical path touches every
//       16-coefficient block (CBD2) / 4-coefficient group (CBD3).
//  [R5] poly_to_zq(): constant-time map of signed [-eta,eta] to Z_3329 so the
//       Algorithm 8 output representation matches FIPS 203 when required.
//  [R6] Timer frequency is calibrated when cntfrq_el0 is unavailable (x86).
//
// Compile (clean under -Wall -Wextra -Wpedantic in C++17 and C++20):
//   clang++ -O3 -std=c++17 -pthread mlkem_cbd_hardened.cpp -o mlkem_cbd && ./mlkem_cbd
// ============================================================================
#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <string>
#include <ctime>
#include <cstdio>
#ifdef __linux__
#include <sched.h>
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

using namespace std;
using namespace chrono;

static constexpr int NUM_THREADS = 8;
#ifndef BENCH_REPS
#define BENCH_REPS 31
#endif
#ifndef BENCH_8T_WINDOW_MS
#define BENCH_8T_WINDOW_MS 12
#endif
#ifndef DUDECT_SAMPLES_PER_CLASS
#define DUDECT_SAMPLES_PER_CLASS 20000
#endif
#ifndef DUDECT_REPEATS
#define DUDECT_REPEATS 3
#endif
#ifndef DUDECT_BATCH_CBD
#define DUDECT_BATCH_CBD 64
#endif
#ifndef DUDECT_BATCH_PRF
#define DUDECT_BATCH_PRF 16
#endif
#ifndef DUDECT_PIN_CORE
#define DUDECT_PIN_CORE 7
#endif
#ifndef DOSE_REPEATS
#define DOSE_REPEATS 10
#endif
#ifndef KECCAK_ZERO_TEMPS
#define KECCAK_ZERO_TEMPS 0
#endif
#ifndef REQUIRE_PHYS_GATES
#define REQUIRE_PHYS_GATES 0   // 1: also fail closed when the jitter source fails its gates/diagnostics
#endif

struct DualLog {
    ostringstream buf;
    template <typename T>
    DualLog& operator<<(const T& x) { cout << x; buf << x; return *this; }
    DualLog& operator<<(ostream& (*pf)(ostream&)) { cout << pf; buf << pf; return *this; }
    void flush_to_file(const string& path) const {
        ofstream f(path, ios::out | ios::trunc);
        f << buf.str();
    }
};

static inline void secure_zero(void* p, size_t n) noexcept {
    volatile uint8_t* vp = static_cast<volatile uint8_t*>(p);
    while (n--) *vp++ = 0;
}

template <typename T>
static inline void ct_clobber_ptr(T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p) :: "memory");
#else
    (void)p;
#endif
}

static bool g_has_feat_dit = false;
static uint64_t g_tick_hz = 0;

static bool detect_arm64_dit() noexcept {
#if defined(__aarch64__) && defined(__linux__)
    unsigned long hwcap = getauxval(AT_HWCAP);
    return (hwcap & (1UL << 24)) != 0;
#else
    return false;
#endif
}

struct DitGuard {
#if defined(__aarch64__)
    uint64_t prev = 0;
    bool active = false;
    bool confirmed = false;
    explicit DitGuard(bool enable = true) noexcept {
        if (enable && g_has_feat_dit) {
            asm volatile("mrs %0, s3_3_c4_c2_5" : "=r"(prev));
            uint64_t next = prev | (1ULL << 24);
            asm volatile("msr s3_3_c4_c2_5, %0\n\tisb" :: "r"(next) : "memory");
            uint64_t rb = 0;
            asm volatile("mrs %0, s3_3_c4_c2_5" : "=r"(rb));
            confirmed = ((rb & (1ULL << 24)) != 0);
            active = true;
        }
    }
    ~DitGuard() noexcept {
        if (active) {
            asm volatile("msr s3_3_c4_c2_5, %0\n\tisb" :: "r"(prev) : "memory");
        }
    }
#else
    bool confirmed = false;
    explicit DitGuard(bool = true) noexcept {}
    ~DitGuard() noexcept {}
#endif
};

static string now_timestamp() {
    time_t t = time(nullptr);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S", localtime(&t));
    return string(tmp);
}

static string read_cmd_line(const char* cmd) {
#if defined(__linux__)
    FILE* fp = popen(cmd, "r");
    if (!fp) return "";
    char buf[128] = {};
    string out;
    if (fgets(buf, sizeof(buf), fp)) out = buf;
    pclose(fp);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out;
#else
    (void)cmd; return "";
#endif
}

static inline uint64_t hw_ticks() noexcept {
#if defined(__aarch64__)
    uint64_t v; asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory"); return v;
#elif defined(__x86_64__)
    unsigned lo, hi; __asm__ __volatile__("lfence\n\trdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | lo;
#else
    return (uint64_t)high_resolution_clock::now().time_since_epoch().count();
#endif
}

static inline uint64_t hw_freq_hz() noexcept {
#if defined(__aarch64__)
    uint64_t f; asm volatile("mrs %0, cntfrq_el0" : "=r"(f)); return f;
#else
    return 0;
#endif
}

// [R6] cntfrq_el0 on ARM64; otherwise calibrate the tick counter against steady_clock.
static uint64_t tick_hz_calibrated(bool* calibrated) {
    uint64_t f = hw_freq_hz();
    if (f) { *calibrated = false; return f; }
    *calibrated = true;
    auto w0 = steady_clock::now();
    uint64_t t0 = hw_ticks();
    while (duration<double>(steady_clock::now() - w0).count() < 0.03) {}
    uint64_t t1 = hw_ticks();
    double s = duration<double>(steady_clock::now() - w0).count();
    return (uint64_t)((double)(t1 - t0) / s);
}

static bool pin_current_thread(int core_id) {
#ifdef __linux__
    if (core_id < 0) return false;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(core_id, &cs);
    return sched_setaffinity(0, sizeof(cs), &cs) == 0;
#else
    (void)core_id; return false;
#endif
}

static inline uint64_t rotl64(uint64_t x, int n) noexcept { return (x << n) | (x >> (64 - n)); }

static inline uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= ((uint64_t)p[i] << (8 * i));
    return v;
}
static inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)(v >> (8 * i));
}
static string to_hex(const uint8_t* d, size_t n) {
    static const char* hx = "0123456789abcdef";
    string s; s.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) { s.push_back(hx[d[i] >> 4]); s.push_back(hx[d[i] & 0xF]); }
    return s;
}

// ============================================================================
// 0. STACK HYGIENE HELPERS ([R1])
// ============================================================================
// Overwrites up to 8 KiB of stack below the caller. Call once per high-level
// operation (e.g. after KeyGen/Encaps), not per polynomial.
__attribute__((noinline)) static void scrub_stack(size_t n = 8192) noexcept {
    volatile uint8_t pad[8192];
    if (n > sizeof(pad)) n = sizeof(pad);
    for (size_t i = 0; i < n; ++i) pad[i] = 0;
    asm volatile("" ::: "memory");
}

// Counts 8-byte needles found in the 8 KiB of stack below the caller (intentional
// read of uninitialized stack: this is a diagnostic, not production code).
__attribute__((noinline)) static size_t stack_scan_words(const uint64_t* needles, size_t nn) noexcept {
    volatile uint8_t probe[8192];
    volatile uint8_t* p = probe;
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : "+r"(p) :: "memory");
#endif
    size_t hits = 0;
    for (size_t i = 0; i + 8 <= sizeof(probe); ++i) {
        uint64_t w = 0;
        for (int k = 0; k < 8; ++k) w |= (uint64_t)p[i + k] << (8 * k);
        for (size_t j = 0; j < nn; ++j) hits += (w == needles[j]);
    }
    return hits;
}

// ============================================================================
// 1. FIPS 202 KECCAK-f[1600] & SHAKE-256
// ============================================================================
static void keccak_f1600(uint64_t st[25]) noexcept {
    static constexpr uint64_t RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
    };
    static constexpr int RHO[24] = {
        1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
        27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
    };
    static constexpr int PI[24] = {
        10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
        15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
    };

    uint64_t C[5], D[5];
    uint64_t t = 0, tmp = 0;
    for (int r = 0; r < 24; ++r) {
        for (int x = 0; x < 5; ++x)
            C[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        for (int x = 0; x < 5; ++x) {
            D[x] = C[(x + 4) % 5] ^ rotl64(C[(x + 1) % 5], 1);
            for (int y = 0; y < 25; y += 5) st[x + y] ^= D[x];
        }
        t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = PI[i];
            tmp = st[j];
            st[j] = rotl64(t, RHO[i]);
            t = tmp;
        }
        for (int y = 0; y < 25; y += 5) {
            uint64_t b0 = st[y+0], b1 = st[y+1], b2 = st[y+2], b3 = st[y+3], b4 = st[y+4];
            st[y+0] = b0 ^ ((~b1) & b2);
            st[y+1] = b1 ^ ((~b2) & b3);
            st[y+2] = b2 ^ ((~b3) & b4);
            st[y+3] = b3 ^ ((~b4) & b0);
            st[y+4] = b4 ^ ((~b0) & b1);
        }
        st[0] ^= RC[r];
    }
#if KECCAK_ZERO_TEMPS
    secure_zero(C, sizeof(C));
    secure_zero(D, sizeof(D));
    secure_zero(&t, sizeof(t));
    secure_zero(&tmp, sizeof(tmp));
#endif
}

static void shake256_xof(const uint8_t* in, size_t inlen, uint8_t* out, size_t outlen) noexcept {
    static constexpr size_t RATE = 136;
    uint64_t st[25] = {};
    while (inlen >= RATE) {
        for (size_t i = 0; i < RATE / 8; ++i) st[i] ^= load_le64(in + 8 * i);
        keccak_f1600(st);
        in += RATE; inlen -= RATE;
    }
    uint8_t blk[RATE] = {};
    if (inlen > 0) memcpy(blk, in, inlen);
    blk[inlen] ^= 0x1F;
    blk[RATE - 1] ^= 0x80;
    for (size_t i = 0; i < RATE / 8; ++i) st[i] ^= load_le64(blk + 8 * i);
    keccak_f1600(st);

    while (outlen > 0) {
        size_t take = (outlen < RATE) ? outlen : RATE;
        uint8_t outblk[RATE];
        for (size_t i = 0; i < RATE / 8; ++i) store_le64(outblk + 8 * i, st[i]);
        memcpy(out, outblk, take);
        out += take; outlen -= take;
        if (outlen > 0) keccak_f1600(st);
        secure_zero(outblk, sizeof(outblk));
    }
    secure_zero(blk, sizeof(blk));
    secure_zero(st, sizeof(st));
}

// ============================================================================
// 2. FIPS 203 ALGORITHM 8 CBD KERNELS (SIGNED [-eta, +eta] REPRESENTATIVES)
// ============================================================================
__attribute__((noinline)) static void cbd2_vartime(const uint8_t buf[128], int16_t out[256]) noexcept {
    for (int i = 0; i < 128; ++i) {
        uint8_t v = buf[i];
        if (v == 0) {
            out[2*i] = 0; out[2*i + 1] = 0;
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" ::: "memory");
#endif
            continue;
        }
        int16_t a0 = (v & 1) + ((v >> 1) & 1);
        int16_t b0 = ((v >> 2) & 1) + ((v >> 3) & 1);
        int16_t a1 = ((v >> 4) & 1) + ((v >> 5) & 1);
        int16_t b1 = ((v >> 6) & 1) + ((v >> 7) & 1);
        out[2*i] = a0 - b0;
        out[2*i + 1] = a1 - b1;
    }
}

__attribute__((noinline)) static void cbd2_swar(const uint8_t buf[128], int16_t out[256]) noexcept {
    for (int i = 0; i < 16; ++i) {
        uint64_t t = load_le64(buf + 8 * i);
        uint64_t d = (t & 0x5555555555555555ULL) + ((t >> 1) & 0x5555555555555555ULL);
        for (int j = 0; j < 16; ++j) {
            int16_t a = (int16_t)((d >> (4 * j)) & 0x3ULL);
            int16_t b = (int16_t)((d >> (4 * j + 2)) & 0x3ULL);
            out[16 * i + j] = a - b;
        }
    }
}

// Micro-leak positive control [T0b]: exact cbd2_swar + ONE secret balanced branch.
__attribute__((noinline)) static void cbd2_microleak(const uint8_t buf[128], int16_t out[256]) noexcept {
    cbd2_swar(buf, out);
    if (buf[0] & 1) {
        volatile int16_t tmp = out[0];
        out[0] = tmp;
    }
}

#if defined(__aarch64__)
__attribute__((noinline)) static void cbd2_neon(const uint8_t buf[128], int16_t out[256]) noexcept {
    const uint8x16_t mask55 = vdupq_n_u8(0x55);
    const uint8x16_t mask33 = vdupq_n_u8(0x33);
    const uint8x16_t mask0F = vdupq_n_u8(0x0F);
    for (int k = 0; k < 8; ++k) {
        uint8x16_t e  = vld1q_u8(buf + 16 * k);
        uint8x16_t hw = vaddq_u8(vandq_u8(e, mask55), vandq_u8(vshrq_n_u8(e, 1), mask55));
        uint8x16_t X  = vandq_u8(hw, mask33);
        uint8x16_t Y  = vandq_u8(vshrq_n_u8(hw, 2), mask33);
        int8x16_t even_c = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(X, mask0F)),
                                    vreinterpretq_s8_u8(vandq_u8(Y, mask0F)));
        int8x16_t odd_c  = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(X, 4)),
                                    vreinterpretq_s8_u8(vshrq_n_u8(Y, 4)));
        int8x16_t lo16 = vzip1q_s8(even_c, odd_c);
        int8x16_t hi16 = vzip2q_s8(even_c, odd_c);
        int16_t* dst = out + 32 * k;
        vst1q_s16(dst + 0,  vmovl_s8(vget_low_s8(lo16)));
        vst1q_s16(dst + 8,  vmovl_s8(vget_high_s8(lo16)));
        vst1q_s16(dst + 16, vmovl_s8(vget_low_s8(hi16)));
        vst1q_s16(dst + 24, vmovl_s8(vget_high_s8(hi16)));
    }
}
#endif

__attribute__((noinline)) static void cbd3_swar(const uint8_t buf[192], int16_t out[256]) noexcept {
    for (int i = 0; i < 64; ++i) {
        uint32_t t = (uint32_t)buf[3*i] | ((uint32_t)buf[3*i + 1] << 8) | ((uint32_t)buf[3*i + 2] << 16);
        uint32_t d = (t & 0x00249249U) + ((t >> 1) & 0x00249249U) + ((t >> 2) & 0x00249249U);
        for (int j = 0; j < 4; ++j) {
            int16_t a = (int16_t)((d >> (6 * j)) & 0x7U);
            int16_t b = (int16_t)((d >> (6 * j + 3)) & 0x7U);
            out[4 * i + j] = a - b;
        }
    }
}

// [R5] Constant-time map of signed representatives to Z_q (q = 3329): FIPS 203 Alg. 8 output form.
static inline void poly_to_zq(int16_t p[256]) noexcept {
    for (int i = 0; i < 256; ++i) {
        int16_t m = (int16_t)(-(int16_t)(((uint16_t)p[i]) >> 15));   // 0xFFFF if negative
        p[i] = (int16_t)(p[i] + (m & 3329));
    }
}

__attribute__((noinline)) static void fips203_prf_cbd2_swar(const uint8_t sigma[32], uint8_t nonce, int16_t out[256]) noexcept {
    uint8_t in[33], buf[128];
    memcpy(in, sigma, 32); in[32] = nonce;
    shake256_xof(in, 33, buf, 128);
    cbd2_swar(buf, out);
    secure_zero(in, sizeof(in)); secure_zero(buf, sizeof(buf));
}

// Deliberately NON-zeroizing control for the stack-residue test [Z1] (never use in production).
__attribute__((noinline)) static void leaky_prf_cbd2_swar(const uint8_t sigma[32], uint8_t nonce, int16_t out[256]) noexcept {
    uint8_t in[33], buf[128];
    memcpy(in, sigma, 32); in[32] = nonce;
    shake256_xof(in, 33, buf, 128);
    cbd2_swar(buf, out);
    asm volatile("" :: "r"(in), "r"(buf) : "memory");
}

#if defined(__aarch64__)
__attribute__((noinline)) static void fips203_prf_cbd2_neon(const uint8_t sigma[32], uint8_t nonce, int16_t out[256]) noexcept {
    uint8_t in[33], buf[128];
    memcpy(in, sigma, 32); in[32] = nonce;
    shake256_xof(in, 33, buf, 128);
    cbd2_neon(buf, out);
    secure_zero(in, sizeof(in)); secure_zero(buf, sizeof(buf));
}
#endif

__attribute__((noinline)) static void fips203_prf_cbd3_swar(const uint8_t sigma[32], uint8_t nonce, int16_t out[256]) noexcept {
    uint8_t in[33], buf[192];
    memcpy(in, sigma, 32); in[32] = nonce;
    shake256_xof(in, 33, buf, 192);
    cbd3_swar(buf, out);
    secure_zero(in, sizeof(in)); secure_zero(buf, sizeof(buf));
}

// ============================================================================
// 3. MESI CACHE-COHERENCE CONTENTION HYBRID ROOT SEEDER ([R3])
//    Two threads pinned to distinct physical cores contend continuously on a
//    single 64-byte-aligned shared cache line via atomic fetch_add(acq_rel),
//    forcing cross-core Modified <-> Invalid/Shared coherence traffic.
//    CREDIT POLICY: OS RNG (getrandom) is credited; MESI physical entropy is
//    mixed in via SHAKE-256 as a defense-in-depth supplement and monitored by
//    computed SP 800-90B RCT/APT gates + MCV/lag diagnostics (no standalone
//    SP 800-90B ea_non_iid certification claimed on uncharacterized SoCs).
// ============================================================================
static constexpr size_t MESI_SAMPLES   = 36528;
static constexpr int    MESI_BURST     = 8;       // contending atomic RMWs per sample
static constexpr double PHYS_H_ASSUMED = 0.065;   // bits/sample operational cutoff parameter
struct alignas(64) MesiContentionLine {
    atomic<uint64_t> line{0};
    uint8_t pad[56];
};
static MesiContentionLine g_mesi_line;

// SP 800-90B §4.4.1: C = 1 + ceil(-log2(alpha)/H), alpha = 2^-20
static size_t rct_cutoff(double H) { return 1 + (size_t)ceil(20.0 / H); }
// SP 800-90B §4.4.2: C = 1 + CRITBINOM(W, 2^-H, 1 - alpha), alpha = 2^-20
static size_t apt_cutoff(size_t W, double H) {
    const double p = pow(2.0, -H), target = 1.0 - pow(2.0, -20.0);
    const double lp = log(p), lq = log1p(-p), lg = lgamma((double)W + 1.0);
    double cdf = 0.0;
    for (size_t k = 0; k <= W; ++k) {
        double lpmf = lg - lgamma((double)k + 1.0) - lgamma((double)(W - k) + 1.0)
                    + (double)k * lp + (double)(W - k) * lq;
        cdf += exp(lpmf);
        if (cdf >= target) return k + 1;
    }
    return W + 1;
}

struct PhysDiag { double h_mcv = 0.0, h_lag = 0.0, h_min = 0.0; size_t lag = 0; };
// Diagnostics only: MCV min-entropy upper-bound estimate (SP 800-90B §6.3.1 style) and a
// periodicity detector (best lag-d match rate, lags 1..64). Not a substitute for ea_non_iid.
static PhysDiag phys_diagnostics(const vector<uint8_t>& raw) {
    PhysDiag d;
    const size_t n = raw.size();
    size_t cnt[256] = {};
    for (uint8_t b : raw) cnt[b]++;
    size_t mx = *max_element(cnt, cnt + 256);
    double ph = (double)mx / (double)n;
    double pu = min(1.0, ph + 2.576 * sqrt(ph * (1.0 - ph) / (double)(n - 1)));
    d.h_mcv = -log2(pu);
    double best = 0.0;
    for (size_t lag = 1; lag <= 64; ++lag) {
        size_t m = 0;
        for (size_t i = lag; i < n; ++i) m += (raw[i] == raw[i - lag]);
        double pr = (double)m / (double)(n - lag);
        if (pr > best) { best = pr; d.lag = lag; }
    }
    double pl = min(1.0, best + 2.576 * sqrt(best * (1.0 - best) / (double)(n - 1)));
    d.h_lag = -log2(pl);
    d.h_min = min(d.h_mcv, d.h_lag);
    return d;
}

struct SeedResult {
    bool ok = false, os_ok = false, gates_ok = false, diag_ok = false;
    int retries = 0;
    size_t max_run = 0, max_apt = 0;
    PhysDiag diag_dt;
    PhysDiag diag_race;
};

static bool get_os_random_32(uint8_t out[32]) noexcept {
#ifdef __linux__
#ifdef SYS_getrandom
    size_t got = 0;
    while (got < 32) {
        long n = syscall(SYS_getrandom, out + got, 32 - got, 0);
        if (n <= 0) break;
        got += (size_t)n;
    }
    if (got == 32) return true;
#endif
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    size_t got_u = 0;
    while (got_u < 32) {
        ssize_t n = read(fd, out + got_u, 32 - got_u);
        if (n <= 0) { close(fd); return false; }
        got_u += (size_t)n;
    }
    close(fd);
    return true;
#else
    (void)out; return false;
#endif
}

// seed = SHAKE256( "MLKEM-MESI-HYB-v2" || label || os32 || phys32 )
// where phys32 = SHAKE256( raw_mesi_dt || raw_mesi_race ).
// FAILS CLOSED (zeroed output, ok=false) if the OS RNG is unavailable
// (or, with REQUIRE_PHYS_GATES=1, if MESI health gates/diagnostics fail).
static SeedResult harvest_mesi_hybrid_root_seed(int core_a, int core_b, uint8_t label,
                                                uint8_t out_seed[32],
                                                size_t samples = MESI_SAMPLES) {
    static constexpr size_t APT_WINDOW = 512;
    static constexpr int MAX_RETRIES = 4;
    const size_t RCT_C = rct_cutoff(PHYS_H_ASSUMED), APT_C = apt_cutoff(APT_WINDOW, PHYS_H_ASSUMED);

    vector<uint8_t> raw_dt(samples), raw_race(samples);
    SeedResult res;
    for (int attempt = 0; attempt <= MAX_RETRIES; ++attempt) {
        atomic<bool> contender_ready{false}, stop_contender{false};
        thread contender([&]() {
            if (core_b >= 0) pin_current_thread(core_b);
            contender_ready.store(true, memory_order_release);
            while (!stop_contender.load(memory_order_relaxed)) {
                g_mesi_line.line.fetch_add(1, memory_order_acq_rel);
            }
        });
        thread harvester([&]() {
            if (core_a >= 0) pin_current_thread(core_a);
            while (!contender_ready.load(memory_order_acquire)) {}
            uint64_t pt = hw_ticks();
            uint64_t pv = g_mesi_line.line.load(memory_order_relaxed);
            for (size_t i = 0; i < samples; ++i) {
                uint64_t cv = pv;
                for (int b = 0; b < MESI_BURST; ++b) {
                    cv = g_mesi_line.line.fetch_add(1, memory_order_acq_rel);
                }
                uint64_t now = hw_ticks();
                raw_dt[i]   = (uint8_t)((now - pt) & 0xFF);
                raw_race[i] = (uint8_t)((cv  - pv) & 0xFF);
                pt = now;
                pv = cv;
            }
        });
        harvester.join();
        stop_contender.store(true, memory_order_release);
        contender.join();

        size_t run = 1, max_run = 1;
        for (size_t i = 1; i < samples; ++i) {
            if (raw_dt[i] == raw_dt[i - 1]) { if (++run > max_run) max_run = run; }
            else run = 1;
        }
        size_t max_apt = 0;
        for (size_t base = 0; base + APT_WINDOW <= samples; base += APT_WINDOW) {
            uint8_t ref = raw_dt[base];
            size_t cnt = 1;
            for (size_t j = 1; j < APT_WINDOW; ++j) if (raw_dt[base + j] == ref) cnt++;
            if (cnt > max_apt) max_apt = cnt;
        }
        res.max_run = max_run; res.max_apt = max_apt; res.retries = attempt;
        res.gates_ok = (max_run < RCT_C && max_apt < APT_C);
        res.diag_dt   = phys_diagnostics(raw_dt);
        res.diag_race = phys_diagnostics(raw_race);
        res.diag_ok = (res.diag_dt.h_min >= PHYS_H_ASSUMED);
        if (res.gates_ok && res.diag_ok) break;
    }

    vector<uint8_t> combined(2 * samples);
    memcpy(combined.data(), raw_dt.data(), samples);
    memcpy(combined.data() + samples, raw_race.data(), samples);
    uint8_t phys32[32], os32[32], in[17 + 1 + 32 + 32];
    shake256_xof(combined.data(), combined.size(), phys32, 32);
    secure_zero(raw_dt.data(), raw_dt.size());
    secure_zero(raw_race.data(), raw_race.size());
    secure_zero(combined.data(), combined.size());

    res.os_ok = get_os_random_32(os32);
    if (res.os_ok) {
        memcpy(in, "MLKEM-MESI-HYB-v2", 17);
        in[17] = label;
        memcpy(in + 18, os32, 32);
        memcpy(in + 50, phys32, 32);
        shake256_xof(in, sizeof(in), out_seed, 32);
    }
    res.ok = res.os_ok && (!REQUIRE_PHYS_GATES || (res.gates_ok && res.diag_ok));
    if (!res.ok) secure_zero(out_seed, 32);
    secure_zero(phys32, sizeof(phys32));
    secure_zero(os32, sizeof(os32));
    secure_zero(in, sizeof(in));
    return res;
}

// ============================================================================
// 4. INDEPENDENT BIT-SERIAL FIPS 203 ALGORITHM 8 REFERENCE + SELF-TESTS
// ============================================================================
static void ref_fips203_cbd(const uint8_t* B, int eta, int16_t out[256]) noexcept {
    auto bit = [&](int idx) -> int16_t { return (int16_t)((B[idx >> 3] >> (idx & 7)) & 1); };
    for (int i = 0; i < 256; ++i) {
        int16_t x = 0, y = 0;
        for (int j = 0; j < eta; ++j) {
            x += bit(2 * i * eta + j);
            y += bit(2 * i * eta + eta + j);
        }
        out[i] = x - y;
    }
}

static string digest_poly256(const int16_t p[256]) {
    uint8_t le[512], h[16];
    for (int i = 0; i < 256; ++i) {
        uint16_t u = (uint16_t)p[i];
        le[2*i] = (uint8_t)(u & 0xFF);
        le[2*i + 1] = (uint8_t)(u >> 8);
    }
    shake256_xof(le, 512, h, 16);
    return to_hex(h, 16);
}

// [Z1] Empirical stack-residue test with a leaky positive control. Informational (never aborts).
static void run_stack_residue_test(DualLog& log) {
    uint8_t sigma[32], in[33], expect[128];
    for (int i = 0; i < 32; ++i) sigma[i] = (uint8_t)(i * 37 + 0x91);
    memcpy(in, sigma, 32); in[32] = 9;
    shake256_xof(in, 33, expect, 128);
    uint64_t needles[12];
    for (int i = 0; i < 4; ++i) needles[i] = load_le64(sigma + 8 * i);
    for (int i = 0; i < 8; ++i) needles[4 + i] = load_le64(expect + 8 * i);
    int16_t out[256];

    scrub_stack();
    fips203_prf_cbd2_swar(sigma, 9, out);
    size_t clean_hits = stack_scan_words(needles, 12);
    scrub_stack();
    size_t after_scrub = stack_scan_words(needles, 12);
    scrub_stack();
    leaky_prf_cbd2_swar(sigma, 9, out);
    size_t ctrl_hits = stack_scan_words(needles, 12);
    scrub_stack();

    const char* verdict = (ctrl_hits == 0) ? "INCONCLUSIVE (control found no residue)"
                        : (clean_hits == 0) ? "CLEAN (no sigma/PRF-output words in 8 KiB below frame)"
                                            : "RESIDUE (spilled words; call scrub_stack() per operation)";
    log << " [Z1] Stack residue after PRF+CBD2 (SWAR): hits=" << clean_hits << ", after scrub_stack=" << after_scrub
        << ", leaky control=" << ctrl_hits << " : " << verdict << "\n";
    secure_zero(sigma, sizeof(sigma)); secure_zero(in, sizeof(in)); secure_zero(expect, sizeof(expect));
}

static bool run_selftests(DualLog& log) {
    bool ok = true;

    uint8_t o32[32], o128[128], o192[192], r136[136], p33[33];
    for (int i = 0; i < 136; ++i) r136[i] = (uint8_t)i;
    for (int i = 0; i < 33; ++i)  p33[i]  = (uint8_t)i;

    shake256_xof(nullptr, 0, o32, 32);
    bool s1 = (to_hex(o32, 16) == "46b9dd2b0ba88d13233b3feb743eeb24") && (to_hex(o32 + 24, 8) == "b50c27646ed5762f");
    shake256_xof(reinterpret_cast<const uint8_t*>("abc"), 3, o32, 32);
    bool s2 = (to_hex(o32, 16) == "483366601360a8771c6863080cc4114d") && (to_hex(o32 + 24, 8) == "4f94ea37e78b5739");
    shake256_xof(r136, 136, o32, 32);
    bool s3 = (to_hex(o32, 16) == "b7ff4073b3f5a8eabd6e17705ca7f676") && (to_hex(o32 + 24, 8) == "a47e3a3063b9d67a");
    shake256_xof(p33, 33, o128, 128);
    bool s4 = (to_hex(o128, 16) == "4dafeb9dc9ce2ad3afe9395090f66fd3") && (to_hex(o128 + 120, 8) == "bb0c5d25947f7259");
    shake256_xof(p33, 33, o192, 192);
    bool s5 = (to_hex(o192, 16) == "4dafeb9dc9ce2ad3afe9395090f66fd3") && (to_hex(o192 + 184, 8) == "fa461b97f91feecf");
    bool shake_ok = s1 && s2 && s3 && s4 && s5;
    log << " [K1] FIPS 202 SHAKE-256 NIST vectors (0B, abc, 136B, 128/192B)   : " << (shake_ok ? "PASS" : "FAIL") << "\n";
    ok &= shake_ok;

    mt19937_64 rng(20261209ULL);
    bool cbd2_ok = true;
    uint8_t b128[128]; int16_t ref2[256], got_swar[256], got_vt[256], got_ml[256];
#if defined(__aarch64__)
    int16_t got_neon[256];
#endif
    const uint8_t pat[4] = {0x00, 0xFF, 0x55, 0xAA};
    for (int t = 0; t < 20000 && cbd2_ok; ++t) {
        if (t < 4) memset(b128, pat[t], 128);
        else for (int i = 0; i < 16; ++i) store_le64(b128 + 8 * i, rng());
        ref_fips203_cbd(b128, 2, ref2);
        cbd2_swar(b128, got_swar);
        cbd2_vartime(b128, got_vt);
        cbd2_microleak(b128, got_ml);
        if (memcmp(ref2, got_swar, sizeof(ref2)) != 0 ||
            memcmp(ref2, got_vt, sizeof(ref2)) != 0 ||
            memcmp(ref2, got_ml, sizeof(ref2)) != 0) cbd2_ok = false;
#if defined(__aarch64__)
        cbd2_neon(b128, got_neon);
        if (memcmp(ref2, got_neon, sizeof(ref2)) != 0) cbd2_ok = false;
#endif
    }
    fips203_prf_cbd2_swar(p33, p33[32], got_swar);
    if (digest_poly256(got_swar) != "efb72b10cc767ec5de7cef609f1c0ce8") cbd2_ok = false;
#if defined(__aarch64__)
    fips203_prf_cbd2_neon(p33, p33[32], got_neon);
    if (digest_poly256(got_neon) != "efb72b10cc767ec5de7cef609f1c0ce8") cbd2_ok = false;
#endif
    log << " [K2] FIPS 203 Alg.8 SamplePolyCBD_2 (SWAR"
#if defined(__aarch64__)
        << "+NEON vzip"
#endif
        << ", 20K + 256c hash) : " << (cbd2_ok ? "PASS" : "FAIL") << "\n";
    ok &= cbd2_ok;

    bool cbd3_ok = true;
    uint8_t b192[192]; int16_t ref3[256], got3[256];
    for (int t = 0; t < 20000 && cbd3_ok; ++t) {
        if (t < 4) memset(b192, pat[t], 192);
        else for (int i = 0; i < 24; ++i) store_le64(b192 + 8 * i, rng());
        ref_fips203_cbd(b192, 3, ref3);
        cbd3_swar(b192, got3);
        if (memcmp(ref3, got3, sizeof(ref3)) != 0) cbd3_ok = false;
    }
    fips203_prf_cbd3_swar(p33, p33[32], got3);
    if (digest_poly256(got3) != "81e8e64b4cd273ecfc98523db44ff5d7") cbd3_ok = false;
    log << " [K3] FIPS 203 Alg.8 SamplePolyCBD_3 (SWAR, 20K + 256c hash)      : " << (cbd3_ok ? "PASS" : "FAIL") << "\n";
    ok &= cbd3_ok;

    uint8_t sig[32]; for (int i = 0; i < 32; ++i) sig[i] = (uint8_t)(i * 7 + 3);
    size_t cnt2[5] = {}, cnt3[7] = {}, oor2 = 0, oor3 = 0;
    const size_t N_POLYS_CHI = 3907;
    for (size_t p = 0; p < N_POLYS_CHI; ++p) {
        uint8_t s_cur[32]; memcpy(s_cur, sig, 32);
        s_cur[0] ^= (uint8_t)(p & 0xFF); s_cur[1] ^= (uint8_t)((p >> 8) & 0xFF);
        int16_t poly2[256], poly3[256];
        fips203_prf_cbd2_swar(s_cur, (uint8_t)(p & 0xFF), poly2);
        fips203_prf_cbd3_swar(s_cur, (uint8_t)(p & 0xFF), poly3);
        for (int j = 0; j < 256; ++j) {
            if (poly2[j] < -2 || poly2[j] > 2) oor2++; else cnt2[poly2[j] + 2]++;
            if (poly3[j] < -3 || poly3[j] > 3) oor3++; else cnt3[poly3[j] + 3]++;
        }
    }
    double Ntot = (double)(N_POLYS_CHI * 256);
    const double p2[5] = {1.0/16, 4.0/16, 6.0/16, 4.0/16, 1.0/16};
    const double p3[7] = {1.0/64, 6.0/64, 15.0/64, 20.0/64, 15.0/64, 6.0/64, 1.0/64};
    double chi2_val = 0.0, chi3_val = 0.0;
    for (int k = 0; k < 5; ++k) { double e = p2[k]*Ntot; chi2_val += (cnt2[k]-e)*(cnt2[k]-e)/e; }
    for (int k = 0; k < 7; ++k) { double e = p3[k]*Ntot; chi3_val += (cnt3[k]-e)*(cnt3[k]-e)/e; }
    bool chi_ok = (oor2 == 0 && oor3 == 0 && chi2_val < 13.28 && chi3_val < 16.81);
    log << " [K4] 1M-coeff FIPS 203 CBD chi2 (eta=2: " << fixed << setprecision(3) << chi2_val
        << " df=4 | eta=3: " << chi3_val << " df=6, OOR=0) : " << (chi_ok ? "PASS" : "FAIL") << "\n";
    ok &= chi_ok;

    // [K5] poly_to_zq: every output in [0, q-1] and congruent to the signed representative mod q
    bool zq_ok = true;
    for (int t = 0; t < 4000 && zq_ok; ++t) {
        int eta = (t & 1) ? 3 : 2;
        uint8_t b[192]; for (int i = 0; i < 24; ++i) store_le64(b + 8 * i, rng());
        int16_t rf[256], z[256];
        ref_fips203_cbd(b, eta, rf);
        memcpy(z, rf, sizeof(z));
        poly_to_zq(z);
        for (int i = 0; i < 256; ++i)
            if (z[i] < 0 || z[i] > 3328 || ((z[i] - rf[i]) % 3329) != 0) { zq_ok = false; break; }
    }
    log << " [K5] poly_to_zq (signed -> Z_3329, 4000 polys, eta 2/3)           : " << (zq_ok ? "PASS" : "FAIL") << "\n";
    ok &= zq_ok;

    // [S0] seeder logic: computed SP 800-90B cutoffs + diagnostics sanity on synthetic streams
    size_t rc = rct_cutoff(PHYS_H_ASSUMED), ac = apt_cutoff(512, PHYS_H_ASSUMED);
    vector<uint8_t> z0(MESI_SAMPLES, 0), per(MESI_SAMPLES), rnd(MESI_SAMPLES);
    for (size_t i = 0; i < per.size(); ++i) per[i] = (uint8_t)((i % 3 == 2) ? 2 : 1);   // 1,1,2,1,1,2...
    for (auto& b : rnd) b = (uint8_t)rng();
    PhysDiag dz = phys_diagnostics(z0), dp = phys_diagnostics(per), dr = phys_diagnostics(rnd);
    bool s0_ok = (rc == 309 && ac == 509) && dz.h_min < 0.01 && dp.h_lag < 0.05 && dr.h_min > 6.5;
    log << " [S0] Seeder logic: RCT=" << rc << " APT=" << ac << " (computed @H=" << setprecision(3) << PHYS_H_ASSUMED
        << "); diag H_min zero=" << setprecision(3) << dz.h_min << " periodic(lag " << dp.lag << ")=" << dp.h_lag
        << " random=" << dr.h_min << " : " << (s0_ok ? "PASS" : "FAIL") << "\n";
    ok &= s0_ok;

    run_stack_residue_test(log);
    return ok;
}

// ============================================================================
// 5. BENCHMARKS ([R4]): INDEPENDENT-CALL THROUGHPUT and COVER-FOLD DEPENDENT CHAIN
// ============================================================================
// Cover folds: one coefficient per 16-coeff block (CBD2: every SWAR block and every NEON half-block)
// or per 4-coeff group (CBD3), so the next input depends on EVERY loop iteration of the kernel.
static inline uint8_t fold16(const int16_t* p) noexcept { uint8_t f = 0; for (int i = 0; i < 16; ++i) f ^= (uint8_t)p[16 * i]; return f; }
static inline uint8_t fold64(const int16_t* p) noexcept { uint8_t f = 0; for (int i = 0; i < 64; ++i) f ^= (uint8_t)p[4 * i]; return f; }

template <int KIND, bool CHAIN>
static uint64_t bench_loop(size_t nops, uint8_t* b192, uint8_t* sigma, int16_t* poly) noexcept {
    uint64_t acc = 0;
    constexpr bool PRF = (KIND >= 3);
    constexpr bool E3 = (KIND == 2 || KIND == 5);
    for (size_t i = 0; i < nops; ++i) {
        if constexpr (KIND == 0) cbd2_swar(b192, poly);
        else if constexpr (KIND == 1) {
#if defined(__aarch64__)
            cbd2_neon(b192, poly);
#endif
        }
        else if constexpr (KIND == 2) cbd3_swar(b192, poly);
        else if constexpr (KIND == 3) fips203_prf_cbd2_swar(sigma, (uint8_t)i, poly);
        else if constexpr (KIND == 4) {
#if defined(__aarch64__)
            fips203_prf_cbd2_neon(sigma, (uint8_t)i, poly);
#endif
        }
        else fips203_prf_cbd3_swar(sigma, (uint8_t)i, poly);

        if constexpr (CHAIN) {
            uint8_t f = E3 ? fold64(poly) : fold16(poly);
            if constexpr (PRF) sigma[0] ^= f; else b192[0] ^= f;
            acc += f;
        } else {
            if constexpr (!PRF) b192[0] = (uint8_t)i;   // input varies, but never depends on the output
            acc += (uint16_t)poly[0];
        }
    }
    return acc;
}

static uint64_t run_kind(int kind, bool chain, size_t n, uint8_t* b, uint8_t* s, int16_t* p) noexcept {
    switch (kind) {
        case 0: return chain ? bench_loop<0, true>(n, b, s, p) : bench_loop<0, false>(n, b, s, p);
#if defined(__aarch64__)
        case 1: return chain ? bench_loop<1, true>(n, b, s, p) : bench_loop<1, false>(n, b, s, p);
#endif
        case 2: return chain ? bench_loop<2, true>(n, b, s, p) : bench_loop<2, false>(n, b, s, p);
        case 3: return chain ? bench_loop<3, true>(n, b, s, p) : bench_loop<3, false>(n, b, s, p);
#if defined(__aarch64__)
        case 4: return chain ? bench_loop<4, true>(n, b, s, p) : bench_loop<4, false>(n, b, s, p);
#endif
        case 5: return chain ? bench_loop<5, true>(n, b, s, p) : bench_loop<5, false>(n, b, s, p);
        default: return 0;
    }
}

struct BenchItem { string name; size_t ops; int kind; bool chain; };

static vector<BenchItem> bench_items() {
    vector<BenchItem> base = {
        {"cbd2_swar (128B->256)",    250000, 0, false},
#if defined(__aarch64__)
        {"cbd2_neon (exact vzip)",   250000, 1, false},
#endif
        {"cbd3_swar (192B->256)",    200000, 2, false},
        {"FIPS203 PRF+CBD2 (SWAR)",   30000, 3, false},
#if defined(__aarch64__)
        {"FIPS203 PRF+CBD2 (NEON)",   30000, 4, false},
#endif
        {"FIPS203 PRF+CBD3 (SWAR)",   25000, 5, false}
    };
    vector<BenchItem> all = base;
    for (auto b : base) { b.chain = true; all.push_back(b); }
    return all;
}

static void print_bench_table(DualLog& log, const vector<BenchItem>& items, vector<vector<double>>& rates,
                              bool chain, const string& title, bool with_ns) {
    int lo_idx = (BENCH_REPS >= 31) ? 9 : 0;
    int hi_idx = (BENCH_REPS >= 31) ? 21 : (BENCH_REPS - 1);
    int q1_idx = (BENCH_REPS >= 31) ? 7 : 0;
    int q3_idx = (BENCH_REPS >= 31) ? 23 : (BENCH_REPS - 1);
    log << "  " << title << "\n";
    log << "Kernel                   | Median (M poly/s) |   97.1% CI (M poly/s)   | IQR (M/s)" << (with_ns ? " | ns/poly" : "") << "\n";
    log << "-------------------------|-------------------|-------------------------|----------" << (with_ns ? "-|--------" : "") << "\n";
    for (size_t e = 0; e < items.size(); ++e) {
        if (items[e].chain != chain) continue;
        sort(rates[e].begin(), rates[e].end());
        double med = rates[e][BENCH_REPS / 2] / 1e6;
        double lo  = rates[e][lo_idx] / 1e6;
        double hi  = rates[e][hi_idx] / 1e6;
        double iqr = (rates[e][q3_idx] - rates[e][q1_idx]) / 1e6;
        log << left << setw(25) << items[e].name
            << "| " << right << setw(17) << fixed << setprecision(3) << med
            << " | [" << setw(10) << lo << ", " << setw(10) << hi << "]"
            << " | " << setw(9) << iqr;
        if (with_ns) log << " | " << setw(7) << setprecision(1) << (1e9 / rates[e][BENCH_REPS / 2]);
        log << "\n";
    }
}

static void run_bench_1t(DualLog& log, int pin_core, const string& label, const uint8_t root_seed[32]) {
    vector<BenchItem> items = bench_items();
    const int E = (int)items.size();
    vector<vector<double>> rates(E);
    mt19937 order_rng(20261209U + (unsigned)(pin_core + 10) * 71U);
    vector<int> order(E); for (int i = 0; i < E; ++i) order[i] = i;
    atomic<uint64_t> sink{0};
    atomic<bool> dit_confirmed_all{true};

    for (int rep = 0; rep < BENCH_REPS; ++rep) {
        shuffle(order.begin(), order.end(), order_rng);
        for (int e : order) {
            size_t nops = items[e].ops;
            int kind = items[e].kind; bool chain = items[e].chain;
            double secs = 0.0;
            thread th([&]() {
                pin_current_thread(pin_core);
                DitGuard dit(true);
                if (g_has_feat_dit && !dit.confirmed) dit_confirmed_all.store(false);
                uint8_t sigma[32]; memcpy(sigma, root_seed, 32);
                sigma[0] ^= (uint8_t)rep;
                uint8_t b192[192]; shake256_xof(sigma, 32, b192, 192);
                int16_t poly[256];
                auto t0 = high_resolution_clock::now();
                uint64_t acc = run_kind(kind, chain, nops, b192, sigma, poly);
                secs = duration<double>(high_resolution_clock::now() - t0).count();
                secure_zero(sigma, sizeof(sigma)); secure_zero(b192, sizeof(b192));
                sink.fetch_xor(acc, memory_order_relaxed);
            });
            th.join();
            rates[e].push_back((double)nops / secs);
        }
    }
    log << "\n--- " << label << " (" << BENCH_REPS << " interleaved reps, exact 97.1% CI, DIT="
        << (g_has_feat_dit ? (dit_confirmed_all.load() ? "CONFIRMED" : "FAILED!") : "N/A") << ") ---\n";
    print_bench_table(log, items, rates, false, "THROUGHPUT: independent calls (input never depends on previous output)", true);
    print_bench_table(log, items, rates, true,  "LATENCY: dependent chain through a cover-fold of EVERY block (includes fold cost)", true);
    if (sink.load() == 0xDEAD) cout << "";
}

static void run_bench_8t_window(DualLog& log, const uint8_t root_seed[32]) {
    vector<BenchItem> items = bench_items();
    items.erase(remove_if(items.begin(), items.end(), [](const BenchItem& b) { return b.chain; }), items.end());
    for (auto& it : items) it.ops = (it.kind <= 2) ? 256 : 64;
    const int E = (int)items.size();
    vector<vector<double>> rates(E);
    mt19937 order_rng(20261209U + 888U);
    vector<int> order(E); for (int i = 0; i < E; ++i) order[i] = i;
    atomic<uint64_t> sink{0};
    atomic<bool> dit_confirmed_all{true};

    for (int rep = 0; rep < BENCH_REPS; ++rep) {
        shuffle(order.begin(), order.end(), order_rng);
        for (int e : order) {
            atomic<int> ready{0};
            atomic<bool> go{false}, stop{false};
            atomic<uint64_t> total_ops{0};
            vector<thread> tv;
            size_t chunk = items[e].ops;
            int kind = items[e].kind;
            for (int t = 0; t < NUM_THREADS; ++t) {
                tv.emplace_back([&, t, chunk, kind, rep]() {
                    pin_current_thread(t);
                    DitGuard dit(true);
                    if (g_has_feat_dit && !dit.confirmed) dit_confirmed_all.store(false);
                    uint8_t sigma[32]; memcpy(sigma, root_seed, 32);
                    sigma[0] ^= (uint8_t)t; sigma[1] ^= (uint8_t)rep;
                    uint8_t b192[192]; shake256_xof(sigma, 32, b192, 192);
                    int16_t poly[256]; uint64_t acc = 0, local_ops = 0;
                    ready.fetch_add(1, memory_order_release);
                    while (!go.load(memory_order_acquire)) {}
                    while (!stop.load(memory_order_relaxed)) {
                        acc += run_kind(kind, false, chunk, b192, sigma, poly);
                        local_ops += chunk;
                    }
                    total_ops.fetch_add(local_ops, memory_order_relaxed);
                    secure_zero(sigma, sizeof(sigma)); secure_zero(b192, sizeof(b192));
                    sink.fetch_xor(acc, memory_order_relaxed);
                });
            }
            while (ready.load(memory_order_acquire) < NUM_THREADS) {}
            auto t0 = high_resolution_clock::now();
            go.store(true, memory_order_release);
            this_thread::sleep_for(milliseconds(BENCH_8T_WINDOW_MS));
            stop.store(true, memory_order_release);
            for (auto& th : tv) th.join();
            double secs = duration<double>(high_resolution_clock::now() - t0).count();
            rates[e].push_back((double)total_ops.load() / secs);
        }
    }
    log << "\n--- 8-THREAD CORE-PINNED FIXED-WINDOW AGGREGATE (" << BENCH_REPS << " reps x " << BENCH_8T_WINDOW_MS
        << "ms, independent calls, exact 97.1% CI, DIT="
        << (g_has_feat_dit ? (dit_confirmed_all.load() ? "CONFIRMED" : "FAILED!") : "N/A") << ") ---\n";
    print_bench_table(log, items, rates, false, "THROUGHPUT (sum over 8 pinned threads)", false);
    if (sink.load() == 0xDEAD) cout << "";
}

// [P0] Keccak permutation cost, so KECCAK_ZERO_TEMPS can be A/B-tested on device.
static void run_keccak_perf(DualLog& log) {
    uint64_t st[25]; for (int i = 0; i < 25; ++i) st[i] = (uint64_t)i * 0x9E3779B97F4A7C15ULL;
    vector<double> v;
    for (int r = 0; r < 15; ++r) {
        auto t0 = high_resolution_clock::now();
        for (int i = 0; i < 20000; ++i) keccak_f1600(st);
        v.push_back(duration<double, nano>(high_resolution_clock::now() - t0).count() / 20000.0);
    }
    sort(v.begin(), v.end());
    log << " [P0] keccak_f1600: median " << fixed << setprecision(1) << v[v.size() / 2] << " ns/perm (KECCAK_ZERO_TEMPS="
        << KECCAK_ZERO_TEMPS << ", st0=" << (unsigned long long)(st[0] & 0xF) << ")\n";
}

// ============================================================================
// 6. NON-CHAINING DISTINCT-INPUT-PER-CALL 1ST & 2ND ORDER DUDECT
// ============================================================================
struct Welford {
    double n = 0.0, mean = 0.0, m2 = 0.0;
    inline void push(double x) noexcept { n += 1.0; double d = x - mean; mean += d / n; m2 += d * (x - mean); }
    inline double var() const noexcept { return (n > 1.0) ? (m2 / (n - 1.0)) : 0.0; }
};
static double welch_t(const Welford& a, const Welford& b) noexcept {
    if (a.n < 2.0 || b.n < 2.0) return 0.0;
    double denom = sqrt(a.var() / a.n + b.var() / b.n);
    return (denom == 0.0) ? 0.0 : (a.mean - b.mean) / denom;
}

struct AuditStats {
    double max_t = 0.0;
    int worst_order = 1;
    int worst_pct = 100;
    double mde80_ns_op = 0.0;     // analytic: 5.34 * SE
    double delta_ns_op = 0.0;     // signed estimated effect (class1 - class0), p95 crop
    double bound95_ns_op = 0.0;   // (|delta| + 1.96 SE), p95 crop
};

static AuditStats analyze_traces(const vector<uint8_t>& cls, const vector<uint64_t>& ticks,
                                 int batch, uint64_t freq_hz) {
    const size_t total = ticks.size();
    vector<uint64_t> sorted_all = ticks;
    sort(sorted_all.begin(), sorted_all.end());
    const double pcts[] = { 0.50, 0.75, 0.90, 0.95, 0.99, 1.00 };
    AuditStats st;
    double ns_per_tick = (freq_hz > 0) ? (1e9 / (double)freq_hz) : 1.0;

    for (double p : pcts) {
        uint64_t cutoff = sorted_all[min(total - 1, (size_t)(p * (double)(total - 1)))];
        Welford w0, w1;
        for (size_t i = 0; i < total; ++i) {
            if (ticks[i] <= cutoff) {
                if (cls[i] == 0) w0.push((double)ticks[i]);
                else             w1.push((double)ticks[i]);
            }
        }
        double t1 = fabs(welch_t(w0, w1));
        if (t1 > st.max_t) { st.max_t = t1; st.worst_order = 1; st.worst_pct = (int)(p * 100); }

        Welford s0, s1;
        for (size_t i = 0; i < total; ++i) {
            if (ticks[i] <= cutoff) {
                if (cls[i] == 0) { double d = (double)ticks[i] - w0.mean; s0.push(d * d); }
                else             { double d = (double)ticks[i] - w1.mean; s1.push(d * d); }
            }
        }
        double t2 = fabs(welch_t(s0, s1));
        if (t2 > st.max_t) { st.max_t = t2; st.worst_order = 2; st.worst_pct = (int)(p * 100); }

        if (p == 0.95 && w0.n > 2 && w1.n > 2) {
            double se_ticks = sqrt(w0.var() / w0.n + w1.var() / w1.n);
            double d_ticks = w1.mean - w0.mean;
            st.mde80_ns_op = (5.34 * se_ticks * ns_per_tick) / (double)batch;
            st.delta_ns_op = (d_ticks * ns_per_tick) / (double)batch;
            st.bound95_ns_op = ((fabs(d_ticks) + 1.96 * se_ticks) * ns_per_tick) / (double)batch;
        }
    }
    return st;
}

template <typename Runner>
static bool run_dudect_3x(DualLog& log, const string& label, int batch, uint64_t freq_hz,
                          mt19937_64& rng, Runner&& run_once, bool expect_leak = false, bool is_aa = false) {
    double runs[DUDECT_REPEATS] = {};
    double worst_t = 0.0, worst_mde = 0.0, worst_bound = 0.0;
    int w_ord = 1, w_pct = 100;
    for (int r = 0; r < DUDECT_REPEATS; ++r) {
        auto [cls, ticks] = run_once(rng);
        AuditStats st = analyze_traces(cls, ticks, batch, freq_hz);
        runs[r] = st.max_t;
        if (st.max_t >= worst_t) { worst_t = st.max_t; w_ord = st.worst_order; w_pct = st.worst_pct; }
        if (st.mde80_ns_op > worst_mde) worst_mde = st.mde80_ns_op;
        if (st.bound95_ns_op > worst_bound) worst_bound = st.bound95_ns_op;
    }
    bool leaked = (worst_t > 4.5);
    bool pass = expect_leak ? leaked : (!leaked);
    string verdict = expect_leak ? (leaked ? "LEAK DETECTED (control OK)" : "NO LEAK (control FAIL!)")
                   : is_aa       ? (leaked ? "BIAS DETECTED (A/A FAIL!)"  : "NO BIAS (A/A OK)")
                                 : (leaked ? "LEAK DETECTED (FAIL)"       : "NO LEAK DETECTED (PASS)");
    log << left << setw(40) << label << " | runs:";
    for (int r = 0; r < DUDECT_REPEATS; ++r)
        log << right << setw(8) << fixed << setprecision(2) << runs[r];
    log << " | worst o" << w_ord << "/p" << setw(3) << w_pct
        << " | MDE80 " << setw(6) << setprecision(3) << worst_mde
        << " | |d|<=" << setw(6) << worst_bound << " ns/op"
        << " | " << verdict << "\n";
    return pass;
}

// Distinct input per call. Each batch is first staged into ONE 64B-aligned buffer BEFORE t0, so both
// classes execute from identical addresses. DOSE>0 injects DOSE dependent adds into Class 1 only
// (trip count DOSE*class, inside the timed region) for dose-response calibration of the harness.
template <size_t STRIDE, size_t DOSE = 0, typename Fn>
static pair<vector<uint8_t>, vector<uint64_t>>
bench_distinct_cbd(mt19937_64& g, size_t N, int batch, bool is_aa, uint8_t fixed_byte,
                   Fn&& fn, volatile uint64_t& sink) {
    static constexpr size_t POOL = 4096;
    static constexpr size_t MASK = POOL - 1;
    static constexpr int MAXB = 64;
    const size_t TOT = 2 * N;
    vector<uint8_t> cls(TOT);
    for (size_t i = 0; i < N; ++i) { cls[2*i] = 0; cls[2*i+1] = 1; }
    shuffle(cls.begin(), cls.end(), g);

    vector<uint8_t> pool0(POOL * STRIDE, fixed_byte);
    vector<uint8_t> pool1(POOL * STRIDE);
    if (is_aa) {
        for (size_t i = 0; i < POOL * STRIDE; i += 8) store_le64(&pool0[i], g());
    }
    for (size_t i = 0; i < POOL * STRIDE; i += 8) store_le64(&pool1[i], g());

    alignas(64) uint8_t staged[(size_t)MAXB * STRIDE];
    if (batch > MAXB) batch = MAXB;
    vector<uint64_t> ticks(TOT);
    int16_t out[256];
    for (size_t i = 0; i < 200; ++i) {
        fn(&pool1[(i & MASK) * STRIDE], out);
        sink = sink ^ (uint64_t)out[0];
    }
    for (size_t i = 0; i < TOT; ++i) {
        const uint8_t* src_pool = (cls[i] == 0) ? pool0.data() : pool1.data();
        size_t base_idx = (size_t)(g() & MASK);
        for (int k = 0; k < batch; ++k) {
            memcpy(&staged[(size_t)k * STRIDE], &src_pool[((base_idx + (size_t)k) & MASK) * STRIDE], STRIDE);
        }
        uint64_t acc = 0;
        uint64_t t0 = hw_ticks();
        for (int k = 0; k < batch; ++k) {
            const uint8_t* p = &staged[(size_t)k * STRIDE];
            ct_clobber_ptr(p);
            fn(p, out);
            acc ^= (uint64_t)out[0];
        }
        if constexpr (DOSE > 0) {
            uint64_t x = acc;
            size_t trip = DOSE * (size_t)cls[i];
            for (size_t j = 0; j < trip; ++j) { x += 1; asm volatile("" : "+r"(x)); }
            acc ^= x;
        }
        uint64_t t1 = hw_ticks();
        ticks[i] = t1 - t0;
        sink = sink ^ acc;
    }
    return make_pair(cls, ticks);
}

template <typename Fn>
static pair<vector<uint8_t>, vector<uint64_t>>
bench_distinct_prf(mt19937_64& g, size_t N, int batch, bool is_aa,
                   Fn&& fn, volatile uint64_t& sink) {
    static constexpr size_t POOL = 4096;
    static constexpr size_t MASK = POOL - 1;
    static constexpr int MAXB = 64;
    const size_t TOT = 2 * N;
    vector<uint8_t> cls(TOT);
    for (size_t i = 0; i < N; ++i) { cls[2*i] = 0; cls[2*i+1] = 1; }
    shuffle(cls.begin(), cls.end(), g);

    vector<uint8_t> pool0(POOL * 32, 0x00);
    vector<uint8_t> pool1(POOL * 32);
    if (is_aa) {
        for (size_t i = 0; i < POOL * 32; i += 8) store_le64(&pool0[i], g());
    }
    for (size_t i = 0; i < POOL * 32; i += 8) store_le64(&pool1[i], g());

    alignas(64) uint8_t staged[(size_t)MAXB * 32];
    if (batch > MAXB) batch = MAXB;
    vector<uint64_t> ticks(TOT);
    int16_t out[256];
    for (size_t i = 0; i < 200; ++i) {
        fn(&pool1[(i & MASK) * 32], (uint8_t)i, out);
        sink = sink ^ (uint64_t)out[0];
    }
    for (size_t i = 0; i < TOT; ++i) {
        const uint8_t* src_pool = (cls[i] == 0) ? pool0.data() : pool1.data();
        size_t base_idx = (size_t)(g() & MASK);
        for (int k = 0; k < batch; ++k) {
            memcpy(&staged[(size_t)k * 32], &src_pool[((base_idx + (size_t)k) & MASK) * 32], 32);
        }
        uint64_t acc = 0;
        uint64_t t0 = hw_ticks();
        for (int k = 0; k < batch; ++k) {
            const uint8_t* s = &staged[(size_t)k * 32];
            ct_clobber_ptr(s);
            fn(s, (uint8_t)k, out);
            acc ^= (uint64_t)out[0];
        }
        uint64_t t1 = hw_ticks();
        ticks[i] = t1 - t0;
        sink = sink ^ acc;
    }
    return make_pair(cls, ticks);
}

// [DR] Dose-response: A/A data (both classes random) + DOSE dependent adds injected in Class 1 only.
// Reports the measured effect and the detection rate over DOSE_REPEATS independent runs; the smallest
// dose detected in >= 80% of runs gives an EMPIRICAL MDE80 to compare with the analytic one.
template <size_t D>
static void dose_row(DualLog& log, uint64_t freq, mt19937_64& rng, volatile uint64_t& sink,
                     bool& found, double& emp_mde) {
    vector<double> deltas, ts;
    int det = 0;
    for (int r = 0; r < DOSE_REPEATS; ++r) {
        auto res = bench_distinct_cbd<128, D>(rng, DUDECT_SAMPLES_PER_CLASS, DUDECT_BATCH_CBD, true, 0x00,
            [](const uint8_t* p, int16_t* o) { cbd2_swar(p, o); }, sink);
        AuditStats st = analyze_traces(res.first, res.second, DUDECT_BATCH_CBD, freq);
        det += (st.max_t > 4.5);
        deltas.push_back(st.delta_ns_op); ts.push_back(st.max_t);
    }
    sort(deltas.begin(), deltas.end()); sort(ts.begin(), ts.end());
    double md = deltas[deltas.size() / 2], mt = ts[ts.size() / 2];
    double rate = (double)det / (double)DOSE_REPEATS;
    log << "     dose=" << setw(4) << D << " dep-adds | est. effect " << setw(8) << fixed << setprecision(4) << md
        << " ns/op | median max|t| " << setw(8) << setprecision(2) << mt
        << " | detected " << det << "/" << DOSE_REPEATS << "\n";
    if (!found && rate >= 0.8 && D > 0) { found = true; emp_mde = md; }
}

static void run_dose_response(DualLog& log, uint64_t freq, mt19937_64& rng, volatile uint64_t& sink,
                              double analytic_mde) {
    log << "[DR] Dose-response calibration (cbd2_swar, B=" << DUDECT_BATCH_CBD << ", A/A data + injected delay in Class 1):\n";
    bool found = false; double emp = 0.0;
    dose_row<0>(log, freq, rng, sink, found, emp);
    dose_row<4>(log, freq, rng, sink, found, emp);
    dose_row<8>(log, freq, rng, sink, found, emp);
    dose_row<16>(log, freq, rng, sink, found, emp);
    dose_row<32>(log, freq, rng, sink, found, emp);
    dose_row<64>(log, freq, rng, sink, found, emp);
    dose_row<128>(log, freq, rng, sink, found, emp);
    dose_row<256>(log, freq, rng, sink, found, emp);
    if (found)
        log << "     => empirical MDE80 ~ " << fixed << setprecision(4) << emp << " ns/op vs analytic "
            << analytic_mde << " ns/op (analytic is " << ((analytic_mde <= emp * 1.5) ? "SUPPORTED" : "OPTIMISTIC")
            << " by the injected-delay data)\n";
    else
        log << "     => no tested dose reached 80% detection: analytic MDE80 NOT validated up to the largest dose\n";
}

static void run_dudect_pass(DualLog& log, bool enable_dit, int& kernel_pass, int& kernel_total) {
    thread worker([&]() {
        bool pinned = pin_current_thread(DUDECT_PIN_CORE);
        (void)pinned;
        const uint64_t freq = g_tick_hz;
        const size_t N = DUDECT_SAMPLES_PER_CLASS;
        mt19937_64 rng(20261209ULL + (enable_dit ? 99991ULL : 0ULL));

        DitGuard dit(enable_dit);
        if (enable_dit) {
            log << "\n [DIT readback: " << (dit.confirmed ? "PSTATE.DIT=1 CONFIRMED" : "N/A on this arch") << "]\n";
            log << "--- AUDIT, FEAT_DIT = ON (Core " << DUDECT_PIN_CORE << ") ---\n";
        } else {
            log << "\n--- AUDIT, FEAT_DIT = OFF (Core " << DUDECT_PIN_CORE << ", kernel must not depend on DIT) ---\n";
        }

        volatile uint64_t sink = 0;

        run_dudect_3x(log, "[T0] Control: cbd2_vartime 0 vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<128>(g, N, DUDECT_BATCH_CBD, false, 0x00,
                [](const uint8_t* p, int16_t* o){ cbd2_vartime(p, o); }, sink); }, true, false);
        run_dudect_3x(log, "[T0b] Micro-leak: 1 secret branch", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<128>(g, N, DUDECT_BATCH_CBD, false, 0x00,
                [](const uint8_t* p, int16_t* o){ cbd2_microleak(p, o); }, sink); }, true, false);

        run_dudect_3x(log, "[A1] A/A: cbd2_swar rand vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<128>(g, N, DUDECT_BATCH_CBD, true, 0x00,
                [](const uint8_t* p, int16_t* o){ cbd2_swar(p, o); }, sink); }, false, true);
        run_dudect_3x(log, "[A2] A/A: PRF+CBD2 rand vs rand", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_prf(g, N, DUDECT_BATCH_PRF, true,
                [](const uint8_t* s, uint8_t n, int16_t* o){ fips203_prf_cbd2_swar(s, n, o); }, sink); }, false, true);

        auto add_res = [&](bool ok) { kernel_total++; if (ok) kernel_pass++; };

        double t1_mde = 0.0;
        add_res(run_dudect_3x(log, "[T1] cbd2_swar: 0x00 vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<128>(g, N, DUDECT_BATCH_CBD, false, 0x00,
                [](const uint8_t* p, int16_t* o){ cbd2_swar(p, o); }, sink); }));
        add_res(run_dudect_3x(log, "[T1b] cbd2_swar: 0xFF vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<128>(g, N, DUDECT_BATCH_CBD, false, 0xFF,
                [](const uint8_t* p, int16_t* o){ cbd2_swar(p, o); }, sink); }));

#if defined(__aarch64__)
        add_res(run_dudect_3x(log, "[T2] cbd2_neon (vzip): 0x00 vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<128>(g, N, DUDECT_BATCH_CBD, false, 0x00,
                [](const uint8_t* p, int16_t* o){ cbd2_neon(p, o); }, sink); }));
        add_res(run_dudect_3x(log, "[T2b] cbd2_neon (vzip): 0xFF vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<128>(g, N, DUDECT_BATCH_CBD, false, 0xFF,
                [](const uint8_t* p, int16_t* o){ cbd2_neon(p, o); }, sink); }));
#endif

        add_res(run_dudect_3x(log, "[T3] cbd3_swar: 0x00 vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<192>(g, N, DUDECT_BATCH_CBD, false, 0x00,
                [](const uint8_t* p, int16_t* o){ cbd3_swar(p, o); }, sink); }));
        add_res(run_dudect_3x(log, "[T3b] cbd3_swar: 0xFF vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_cbd<192>(g, N, DUDECT_BATCH_CBD, false, 0xFF,
                [](const uint8_t* p, int16_t* o){ cbd3_swar(p, o); }, sink); }));

        add_res(run_dudect_3x(log, "[T4] FIPS203 PRF+CBD2 (SWAR): 0 vs rnd", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_prf(g, N, DUDECT_BATCH_PRF, false,
                [](const uint8_t* s, uint8_t n, int16_t* o){ fips203_prf_cbd2_swar(s, n, o); }, sink); }));
#if defined(__aarch64__)
        add_res(run_dudect_3x(log, "[T4b] FIPS203 PRF+CBD2 (NEON): 0 vs rnd", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_prf(g, N, DUDECT_BATCH_PRF, false,
                [](const uint8_t* s, uint8_t n, int16_t* o){ fips203_prf_cbd2_neon(s, n, o); }, sink); }));
#endif
        add_res(run_dudect_3x(log, "[T5] FIPS203 PRF+CBD3 (SWAR): 0 vs rnd", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) { return bench_distinct_prf(g, N, DUDECT_BATCH_PRF, false,
                [](const uint8_t* s, uint8_t n, int16_t* o){ fips203_prf_cbd3_swar(s, n, o); }, sink); }));

        // [DR] analytic MDE80 for comparison = the one measured on a clean A/A batch of the same shape
        {
            auto res = bench_distinct_cbd<128>(rng, N, DUDECT_BATCH_CBD, true, 0x00,
                [](const uint8_t* p, int16_t* o){ cbd2_swar(p, o); }, sink);
            t1_mde = analyze_traces(res.first, res.second, DUDECT_BATCH_CBD, freq).mde80_ns_op;
        }
        run_dose_response(log, freq, rng, sink, t1_mde);
    });
    worker.join();
}

int main() {
    DualLog log;
    g_has_feat_dit = detect_arm64_dit();
    int hw_cores = (int)thread::hardware_concurrency();
    if (hw_cores <= 0) hw_cores = 8;

    string model = read_cmd_line("getprop ro.product.model");
    string soc   = read_cmd_line("getprop ro.soc.model");
    bool calibrated = false;
    g_tick_hz = tick_hz_calibrated(&calibrated);

    log << "========================================================================================================================\n";
    log << " HARDENED FIPS 203 ML-KEM CONSTANT-TIME CBD SAMPLER & MESI HYBRID ROOT SEEDER (UNIFIED BENCH + DISTINCT-INPUT DUDECT, v2.2)\n";
    log << " Concept DOI: 10.5281/zenodo.19635732 | Compiler: "
#if defined(__clang__)
        << "Clang " << __clang_version__
#elif defined(__GNUC__)
        << "GCC " << __VERSION__
#else
        << "Unknown"
#endif
        << " | C++ std: " << __cplusplus << " | KECCAK_ZERO_TEMPS=" << KECCAK_ZERO_TEMPS << " | REQUIRE_PHYS_GATES=" << REQUIRE_PHYS_GATES << "\n";
    log << " Timestamp: " << now_timestamp() << " | HW threads: " << hw_cores << " | Timer: " << g_tick_hz << " Hz"
        << (calibrated ? " (calibrated vs steady_clock)" : " (cntfrq_el0)")
#if defined(__aarch64__)
        << " | Arch: ARM64 | FEAT_DIT: " << (g_has_feat_dit ? "AVAILABLE" : "UNAVAILABLE") << "\n";
#else
        << " | Arch: x86-64 / Generic | FEAT_DIT: N/A\n";
#endif
    if (!model.empty() || !soc.empty())
        log << " Device: " << model << " | SoC: " << soc << "\n";
    log << "========================================================================================================================\n";

    if (!run_selftests(log)) {
        log << " [FATAL] Correctness self-test FAILED. Aborting.\n";
        return 1;
    }
    run_keccak_perf(log);

    uint8_t root_d[32], root_z[32], root_m[32];
    int mesi_core_a = 0;
    int mesi_core_b = (hw_cores > 1) ? (hw_cores - 1) : 0;
    auto ts0 = high_resolution_clock::now();
    SeedResult sd = harvest_mesi_hybrid_root_seed(mesi_core_a, mesi_core_b, 'd', root_d);
    SeedResult sz = harvest_mesi_hybrid_root_seed(mesi_core_a, mesi_core_b, 'z', root_z);
    SeedResult sm = harvest_mesi_hybrid_root_seed(mesi_core_a, mesi_core_b, 'm', root_m);
    double seed_ms = duration<double, milli>(high_resolution_clock::now() - ts0).count();
    if (!sd.ok || !sz.ok || !sm.ok) {
        log << " [FATAL] Root seeding failed closed (OS RNG unavailable"
            << (REQUIRE_PHYS_GATES ? " or MESI gates failed" : "") << "). Aborting.\n";
        return 1;
    }
    bool g_all = sd.gates_ok && sz.gates_ok && sm.gates_ok;
    bool d_all = sd.diag_ok && sz.diag_ok && sm.diag_ok;
    double hm_dt   = min({sd.diag_dt.h_mcv,   sz.diag_dt.h_mcv,   sm.diag_dt.h_mcv});
    double hl_dt   = min({sd.diag_dt.h_lag,   sz.diag_dt.h_lag,   sm.diag_dt.h_lag});
    double hm_race = min({sd.diag_race.h_mcv, sz.diag_race.h_mcv, sm.diag_race.h_mcv});
    double hl_race = min({sd.diag_race.h_lag, sz.diag_race.h_lag, sm.diag_race.h_lag});
    log << " [S1] MESI Hybrid Root Seeds (d,z,m; C" << mesi_core_a << "<->C" << mesi_core_b
        << ", burst=" << MESI_BURST << ", 3x" << MESI_SAMPLES << " samp): CREDIT=OS getrandom; MESI contention supplementary. "
        << "RCT<" << rct_cutoff(PHYS_H_ASSUMED) << "/APT<" << apt_cutoff(512, PHYS_H_ASSUMED) << " (computed @H=" << setprecision(3) << PHYS_H_ASSUMED
        << ", ASSUMED) " << (g_all ? "gates=PASS" : "gates=FAIL") << ", max_run=" << max({sd.max_run, sz.max_run, sm.max_run})
        << ", max_apt=" << max({sd.max_apt, sz.max_apt, sm.max_apt}) << "/512; "
        << "MESI_dt H_mcv=" << hm_dt << " H_lag=" << hl_dt << " (lag " << sd.diag_dt.lag << "); "
        << "MESI_race H_mcv=" << hm_race << " H_lag=" << hl_race << " (lag " << sd.diag_race.lag << ") -> "
        << (d_all ? "diag>=H_assumed" : "diag<H_assumed")
        << "; OS_mixed=YES: " << fixed << setprecision(2) << seed_ms << " ms total, redacted\n";

    log << "\n[A] ISOLATED & FULL FIPS 203 BENCHMARKS ON AUDITED NOINLINE KERNELS (DIRECT CALLS)\n";
    if (hw_cores >= 5) run_bench_1t(log, 4, "1-THREAD PINNED CORE 4", root_d);
    if (hw_cores >= 8) run_bench_1t(log, 7, "1-THREAD PINNED CORE 7", root_d);
    run_bench_8t_window(log, root_d);

    log << "\n[B] NON-CHAINING DISTINCT-INPUT-PER-CALL 1ST & 2ND ORDER DUDECT AUDIT\n";
    log << "    Design: N=" << DUDECT_SAMPLES_PER_CLASS << "/class, B_CBD=" << DUDECT_BATCH_CBD
        << ", B_PRF=" << DUDECT_BATCH_PRF << ", " << DUDECT_REPEATS
        << " repeats, 6 crops, |t|<=4.5, Pinned Core " << DUDECT_PIN_CORE << "\n";
    int kpass = 0, ktot = 0;
    int passes = 1;
    run_dudect_pass(log, false, kpass, ktot);
#if defined(__aarch64__)
    if (g_has_feat_dit) { run_dudect_pass(log, true, kpass, ktot); passes = 2; }
#endif

    // Family-wise error accounting for the null (kernel) tests: each = repeats x 6 crops x 2 orders
    double nstat = (double)ktot * DUDECT_REPEATS * 12.0;
    double p1 = erfc(4.5 / sqrt(2.0));
    double fwer = min(1.0, 1.0 - pow(1.0 - p1, nstat));
    log << "\n========================================================================================================================\n";
    log << " SUMMARY: kernel dudect tests " << kpass << "/" << ktot << " PASS (" << (ktot / passes) << " tests x " << passes
        << " DIT state(s); NOT independent) | " << (long long)nstat << " null statistics at |t|>4.5 (p=" << scientific << setprecision(2) << p1
        << " each): family-wise false-alarm bound ~" << fwer << "\n";
    log << " Limits: statistical evidence on this SoC/compiler/flags, not a proof; no power/EM (TVLA/DPA) audit; register spills only probed by [Z1] (8 KiB window).\n";
    log << " Entropy: OS RNG is credited; MESI cache-coherence contention is mixed via SHAKE-256 (full SP 800-90B ea_non_iid/ea_restart characterization on this SoC remains future work).\n";
    log << " Saved logs to: results_mlkem_cbd_hardened.txt\n";
    log << "========================================================================================================================\n";

    secure_zero(root_d, sizeof(root_d));
    secure_zero(root_z, sizeof(root_z));
    secure_zero(root_m, sizeof(root_m));
    scrub_stack();
    log.flush_to_file("results_mlkem_cbd_hardened.txt");
    return 0;
}
