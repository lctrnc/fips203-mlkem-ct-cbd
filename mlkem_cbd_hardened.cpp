// ============================================================================
// HARDENED FIPS 203 ML-KEM CONSTANT-TIME CBD SAMPLER & PHYSICAL ROOT SEEDER
// Author: Andres Sebastian Pirolo (ORCID: 0009-0004-3899-1222)
// Concept DOI: 10.5281/zenodo.19635732
// Companion Physical Seeder (NIST SP 800-90B v2.8): 10.5281/zenodo.19622897
// License: PolyForm Noncommercial License 1.0.0
//
// Strictly FIPS 203 compliant architecture:
//  1. FIPS 202 Keccak-f[1600] / SHAKE-256 (verified vs official NIST vectors).
//  2. Exact FIPS 203 Algorithm 8 SamplePolyCBD_2 (ML-KEM-768/1024 & e1,e2 of
//     ML-KEM-512): portable 64-bit SWAR + exact ARM64 NEON (vzip interleaved).
//  3. Exact FIPS 203 Algorithm 8 SamplePolyCBD_3 (ML-KEM-512): portable SWAR.
//  4. Mode 1 Priv-B Fast physical root seeder with online NIST SP 800-90B §4.4
//     RCT/APT health gates (H_assumed = 0.0175 b/samp) for FIPS 203 root seeds
//     (d, z, m) — zero OS /dev/urandom dependency, preserving Fujisaki-Okamoto
//     deterministic re-encryption in ML-KEM.Decaps.
//  5. Unified audited binary: exact same __attribute__((noinline)) kernels
//     benchmarked (31 interleaved reps, exact 97.1% CI, Core 4, Core 7, 8T)
//     and audited via non-chaining 1st- & 2nd-order dudect (N=20,000/class,
//     3 repeats, 6 crops, A/A negative controls, positive control, MDE80)
//     under both FEAT_DIT=OFF and confirmed FEAT_DIT=ON.
//
// Compile (clean under both C++20 and C++17):
//   g++ -O3 -std=c++20 -pthread mlkem_cbd_hardened.cpp -o mlkem_cbd && ./mlkem_cbd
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
#ifndef DUDECT_SAMPLES_PER_CLASS
#define DUDECT_SAMPLES_PER_CLASS 20000
#endif
#ifndef DUDECT_REPEATS
#define DUDECT_REPEATS 3
#endif
#ifndef DUDECT_BATCH_CBD
#define DUDECT_BATCH_CBD 256
#endif
#ifndef DUDECT_BATCH_PRF
#define DUDECT_BATCH_PRF 16
#endif
#ifndef DUDECT_PIN_CORE
#define DUDECT_PIN_CORE 4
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
// 1. FIPS 202 KECCAK-f[1600] & SHAKE-256 (ZERO DEPENDENCIES, CONSTANT-TIME)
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

    for (int r = 0; r < 24; ++r) {
        uint64_t C[5], D[5];
        for (int x = 0; x < 5; ++x)
            C[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        for (int x = 0; x < 5; ++x) {
            D[x] = C[(x + 4) % 5] ^ rotl64(C[(x + 1) % 5], 1);
            for (int y = 0; y < 25; y += 5) st[x + y] ^= D[x];
        }
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = PI[i];
            uint64_t tmp = st[j];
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
}

static void shake256_xof(const uint8_t* in, size_t inlen, uint8_t* out, size_t outlen) noexcept {
    static constexpr size_t RATE = 136; // SHAKE-256 rate = 1088 bits = 136 bytes
    uint64_t st[25] = {};
    while (inlen >= RATE) {
        for (size_t i = 0; i < RATE / 8; ++i) st[i] ^= load_le64(in + 8 * i);
        keccak_f1600(st);
        in += RATE; inlen -= RATE;
    }
    uint8_t blk[RATE] = {};
    if (inlen > 0) memcpy(blk, in, inlen);
    blk[inlen] ^= 0x1F;        // FIPS 202 SHAKE domain separator (0x1F)
    blk[RATE - 1] ^= 0x80;     // pad10*1 final bit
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
// 2. AUDITED FIPS 203 ALGORITHM 8 CBD KERNELS (IDENTICAL FOR BENCH & DUDECT)
// ============================================================================

// Positive Control (variable-time): genuine data-dependent branch skipping zero bytes
// (volatile barrier prevents compiler if-conversion so the control reliably tests dudect)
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

// Portable Constant-Time 64-bit SWAR SamplePolyCBD_2 (FIPS 203 Algorithm 8, eta=2)
// Input: 128 bytes -> Output: 256 int16_t coefficients in {-2,-1,0,+1,+2}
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

#if defined(__aarch64__)
// Exact ARM64 NEON SamplePolyCBD_2 (FIPS 203 Algorithm 8, eta=2)
// Fixes the even/odd permutation bug via vzip1q_s8 / vzip2q_s8 interleaving.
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

// Portable Constant-Time 24-bit SWAR SamplePolyCBD_3 (FIPS 203 Algorithm 8, eta=3, ML-KEM-512)
// Input: 192 bytes -> Output: 256 int16_t coefficients in {-3,-2,-1,0,+1,+2,+3}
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

// Complete FIPS 203 PRF_2 + SamplePolyCBD_2 (SWAR): SHAKE-256(sigma || N, 128) -> 256 coeffs
__attribute__((noinline)) static void fips203_prf_cbd2_swar(const uint8_t sigma[32], uint8_t nonce, int16_t out[256]) noexcept {
    uint8_t in[33], buf[128];
    memcpy(in, sigma, 32); in[32] = nonce;
    shake256_xof(in, 33, buf, 128);
    cbd2_swar(buf, out);
    secure_zero(in, sizeof(in)); secure_zero(buf, sizeof(buf));
}

#if defined(__aarch64__)
// Complete FIPS 203 PRF_2 + SamplePolyCBD_2 (NEON): SHAKE-256(sigma || N, 128) -> 256 coeffs
__attribute__((noinline)) static void fips203_prf_cbd2_neon(const uint8_t sigma[32], uint8_t nonce, int16_t out[256]) noexcept {
    uint8_t in[33], buf[128];
    memcpy(in, sigma, 32); in[32] = nonce;
    shake256_xof(in, 33, buf, 128);
    cbd2_neon(buf, out);
    secure_zero(in, sizeof(in)); secure_zero(buf, sizeof(buf));
}
#endif

// Complete FIPS 203 PRF_3 + SamplePolyCBD_3 (SWAR): SHAKE-256(sigma || N, 192) -> 256 coeffs
__attribute__((noinline)) static void fips203_prf_cbd3_swar(const uint8_t sigma[32], uint8_t nonce, int16_t out[256]) noexcept {
    uint8_t in[33], buf[192];
    memcpy(in, sigma, 32); in[32] = nonce;
    shake256_xof(in, 33, buf, 192);
    cbd3_swar(buf, out);
    secure_zero(in, sizeof(in)); secure_zero(buf, sizeof(buf));
}

// ============================================================================
// 3. MODE 1 PRIV-B FAST PHYSICAL ROOT SEEDER FOR FIPS 203 (d, z, m)
//    Assumed conservative H = 0.0175 bits/sample -> RCT cutoff = 1143,
//    APT(W=512) cutoff = 509 (SP 800-90B §4.4), conditioned with SHAKE-256.
// ============================================================================
static constexpr size_t PRIV_B_FAST_SAMPLES_2X = 36528;
struct alignas(64) PrivateSlot { atomic<uint64_t> val; uint8_t pad[56]; };
static PrivateSlot priv_slots[NUM_THREADS];

struct HealthGateResult { bool passed; int retries; size_t rct_max_run; size_t apt_max_count; };

static HealthGateResult harvest_fips203_root_seed(int tid, uint8_t out_seed[32],
                                                  size_t samples = PRIV_B_FAST_SAMPLES_2X) {
    static constexpr size_t RCT_CUTOFF = 1143;
    static constexpr size_t APT_WINDOW = 512;
    static constexpr size_t APT_CUTOFF = 509;
    static constexpr int MAX_RETRIES = 4;

    vector<uint8_t> raw(samples);
    HealthGateResult res = {false, 0, 0, 0};

    for (int attempt = 0; attempt <= MAX_RETRIES; ++attempt) {
        uint64_t c0 = 0, pt = hw_ticks();
        for (size_t i = 0; i < samples; ++i) {
            c0++;
            priv_slots[tid & 7].val.store(c0, memory_order_relaxed);
            uint64_t now = hw_ticks();
            raw[i] = (uint8_t)((now - pt) & 0xFF);
            pt = now;
        }
        size_t run = 1, max_run = 1;
        for (size_t i = 1; i < samples; ++i) {
            if (raw[i] == raw[i - 1]) { if (++run > max_run) max_run = run; }
            else run = 1;
        }
        size_t max_apt = 0;
        for (size_t base = 0; base + APT_WINDOW <= samples; base += APT_WINDOW) {
            uint8_t ref = raw[base];
            size_t cnt = 1;
            for (size_t j = 1; j < APT_WINDOW; ++j) if (raw[base + j] == ref) cnt++;
            if (cnt > max_apt) max_apt = cnt;
        }
        res.rct_max_run = max_run; res.apt_max_count = max_apt; res.retries = attempt;
        if (max_run < RCT_CUTOFF && max_apt < APT_CUTOFF) {
            shake256_xof(raw.data(), raw.size(), out_seed, 32);
            secure_zero(raw.data(), raw.size());
            res.passed = true;
            return res;
        }
    }
    shake256_xof(raw.data(), raw.size(), out_seed, 32);
    secure_zero(raw.data(), raw.size());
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

static bool run_selftests(DualLog& log) {
    bool ok = true;

    // [K1] FIPS 202 SHAKE-256 NIST vectors (empty, "abc", 136-byte rate boundary, 33B -> 128/192B)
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
    log << " [K1] FIPS 202 SHAKE-256 NIST vectors (0B, abc, 136B, 128/192B) : " << (shake_ok ? "PASS" : "FAIL") << "\n";
    ok &= shake_ok;

    // [K2] SamplePolyCBD_2 (SWAR + NEON + vartime) vs independent bit-serial ref (20,000 cases + extremes)
    mt19937_64 rng(20261209ULL);
    bool cbd2_ok = true;
    uint8_t b128[128]; int16_t ref2[256], got_swar[256], got_vt[256];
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
        if (memcmp(ref2, got_swar, sizeof(ref2)) != 0 || memcmp(ref2, got_vt, sizeof(ref2)) != 0) cbd2_ok = false;
#if defined(__aarch64__)
        cbd2_neon(b128, got_neon);
        if (memcmp(ref2, got_neon, sizeof(ref2)) != 0) cbd2_ok = false;
#endif
    }
    // Check exact vector against Python FIPS 203 output
    int16_t py_c2[16] = {-1,-1,0,0,1,-1,-1,0,0,-2,-1,-2,0,1,2,-1};
    fips203_prf_cbd2_swar(p33, p33[32], got_swar);
    if (memcmp(got_swar, py_c2, sizeof(py_c2)) != 0) cbd2_ok = false;
#if defined(__aarch64__)
    fips203_prf_cbd2_neon(p33, p33[32], got_neon);
    if (memcmp(got_neon, py_c2, sizeof(py_c2)) != 0) cbd2_ok = false;
#endif
    log << " [K2] FIPS 203 Alg.8 SamplePolyCBD_2 (SWAR"
#if defined(__aarch64__)
        << "+NEON vzip"
#endif
        << ", 20,000 cases)   : " << (cbd2_ok ? "PASS" : "FAIL") << "\n";
    ok &= cbd2_ok;

    // [K3] SamplePolyCBD_3 (SWAR) vs independent bit-serial ref (20,000 cases + extremes)
    bool cbd3_ok = true;
    uint8_t b192[192]; int16_t ref3[256], got3[256];
    for (int t = 0; t < 20000 && cbd3_ok; ++t) {
        if (t < 4) memset(b192, pat[t], 192);
        else for (int i = 0; i < 24; ++i) store_le64(b192 + 8 * i, rng());
        ref_fips203_cbd(b192, 3, ref3);
        cbd3_swar(b192, got3);
        if (memcmp(ref3, got3, sizeof(ref3)) != 0) cbd3_ok = false;
    }
    int16_t py_c3[16] = {1,-1,-2,-2,0,1,-1,0,-1,0,-1,0,-1,2,2,0};
    fips203_prf_cbd3_swar(p33, p33[32], got3);
    if (memcmp(got3, py_c3, sizeof(py_c3)) != 0) cbd3_ok = false;
    log << " [K3] FIPS 203 Alg.8 SamplePolyCBD_3 (SWAR, 20,000 cases + ref) : " << (cbd3_ok ? "PASS" : "FAIL") << "\n";
    ok &= cbd3_ok;

    // [K4] Empirical chi-squared check on 1,000,000 coefficients from full FIPS 203 PRF+CBD
    uint8_t sig[32]; for (int i = 0; i < 32; ++i) sig[i] = (uint8_t)(i * 7 + 3);
    size_t cnt2[5] = {}, cnt3[7] = {}, oor2 = 0, oor3 = 0;
    const size_t N_POLYS_CHI = 3907; // 3907 * 256 = 1,000,192 coeffs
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
    bool chi_ok = (oor2 == 0 && oor3 == 0 && chi2_val < 13.28 && chi3_val < 16.81); // p > 0.01
    log << " [K4] 1M-coeff FIPS 203 CBD chi2 (eta=2: " << fixed << setprecision(3) << chi2_val
        << " df=4 | eta=3: " << chi3_val << " df=6, OOR=0) : " << (chi_ok ? "PASS" : "FAIL") << "\n";
    ok &= chi_ok;

    return ok;
}

// ============================================================================
// 5. BENCHMARK SUITE (31 INTERLEAVED REPS, EXACT 97.1% CI, AUDITED NOINLINE)
// ============================================================================
struct BenchItem { string name; size_t ops_per_thread; int kind; };

static void run_bench_suite(DualLog& log, int nt, int pin_core, const string& label,
                            const uint8_t root_seed[32]) {
    vector<BenchItem> items = {
        {"cbd2_swar (128B->256)",    250000, 0},
#if defined(__aarch64__)
        {"cbd2_neon (exact vzip)",   250000, 1},
#endif
        {"cbd3_swar (192B->256)",    200000, 2},
        {"FIPS203 PRF+CBD2 (SWAR)",   30000, 3},
#if defined(__aarch64__)
        {"FIPS203 PRF+CBD2 (NEON)",   30000, 4},
#endif
        {"FIPS203 PRF+CBD3 (SWAR)",   25000, 5}
    };
    const int E = (int)items.size();
    vector<vector<double>> rates(E);
    mt19937 order_rng(20261209U + (unsigned)(pin_core + 10) * 71U + (unsigned)nt);
    vector<int> order(E); for (int i = 0; i < E; ++i) order[i] = i;
    atomic<uint64_t> sink{0};

    for (int rep = 0; rep < BENCH_REPS; ++rep) {
        shuffle(order.begin(), order.end(), order_rng);
        for (int e : order) {
            atomic<int> ready{0}; atomic<bool> go{false};
            vector<thread> tv;
            size_t nops = items[e].ops_per_thread;
            int kind = items[e].kind;
            for (int t = 0; t < nt; ++t) {
                tv.emplace_back([&, t, nops, kind, rep]() {
                    if (nt == 1 && pin_core >= 0) pin_current_thread(pin_core);
                    DitGuard dit(true);
                    uint8_t sigma[32]; memcpy(sigma, root_seed, 32);
                    sigma[0] ^= (uint8_t)t; sigma[1] ^= (uint8_t)rep;
                    uint8_t b192[192]; shake256_xof(sigma, 32, b192, 192);
                    int16_t poly[256];
                    uint64_t acc = 0;

                    ready.fetch_add(1, memory_order_release);
                    while (!go.load(memory_order_acquire)) {}

                    switch (kind) {
                        case 0:
                            for (size_t i = 0; i < nops; ++i) {
                                cbd2_swar(b192, poly);
                                b192[0] ^= (uint8_t)poly[0]; acc += (uint64_t)poly[15];
                            }
                            break;
#if defined(__aarch64__)
                        case 1:
                            for (size_t i = 0; i < nops; ++i) {
                                cbd2_neon(b192, poly);
                                b192[0] ^= (uint8_t)poly[0]; acc += (uint64_t)poly[15];
                            }
                            break;
#endif
                        case 2:
                            for (size_t i = 0; i < nops; ++i) {
                                cbd3_swar(b192, poly);
                                b192[0] ^= (uint8_t)poly[0]; acc += (uint64_t)poly[15];
                            }
                            break;
                        case 3:
                            for (size_t i = 0; i < nops; ++i) {
                                fips203_prf_cbd2_swar(sigma, (uint8_t)i, poly);
                                sigma[0] ^= (uint8_t)poly[0]; acc += (uint64_t)poly[15];
                            }
                            break;
#if defined(__aarch64__)
                        case 4:
                            for (size_t i = 0; i < nops; ++i) {
                                fips203_prf_cbd2_neon(sigma, (uint8_t)i, poly);
                                sigma[0] ^= (uint8_t)poly[0]; acc += (uint64_t)poly[15];
                            }
                            break;
#endif
                        case 5:
                            for (size_t i = 0; i < nops; ++i) {
                                fips203_prf_cbd3_swar(sigma, (uint8_t)i, poly);
                                sigma[0] ^= (uint8_t)poly[0]; acc += (uint64_t)poly[15];
                            }
                            break;
                    }
                    secure_zero(sigma, sizeof(sigma)); secure_zero(b192, sizeof(b192));
                    sink.fetch_xor(acc, memory_order_relaxed);
                });
            }
            while (ready.load(memory_order_acquire) < nt) {}
            auto t0 = high_resolution_clock::now();
            go.store(true, memory_order_release);
            for (auto& th : tv) th.join();
            double secs = duration<double>(high_resolution_clock::now() - t0).count();
            rates[e].push_back((double)(nt * nops) / secs);
        }
    }

    int lo_idx = (BENCH_REPS >= 31) ? 9 : 0;
    int hi_idx = (BENCH_REPS >= 31) ? 21 : (BENCH_REPS - 1);
    int q1_idx = (BENCH_REPS >= 31) ? 7 : 0;
    int q3_idx = (BENCH_REPS >= 31) ? 23 : (BENCH_REPS - 1);

    log << "\n--- " << label << " (" << BENCH_REPS << " interleaved reps, exact 97.1% CI, DIT="
        << (g_has_feat_dit ? "ON" : "N/A") << ", dependent-chain) ---\n";
    log << "Kernel                   | Median (M poly/s) |   97.1% CI (M poly/s)   | IQR (M/s) | ns/poly\n";
    log << "-------------------------|-------------------|-------------------------|-----------|--------\n";
    for (int e = 0; e < E; ++e) {
        sort(rates[e].begin(), rates[e].end());
        double med = rates[e][BENCH_REPS / 2] / 1e6;
        double lo  = rates[e][lo_idx] / 1e6;
        double hi  = rates[e][hi_idx] / 1e6;
        double iqr = (rates[e][q3_idx] - rates[e][q1_idx]) / 1e6;
        double ns_op = (1e9 * (double)nt) / rates[e][BENCH_REPS / 2];
        log << left << setw(25) << items[e].name
            << "| " << right << setw(17) << fixed << setprecision(3) << med
            << " | [" << setw(10) << lo << ", " << setw(10) << hi << "]"
            << " | " << setw(9) << iqr
            << " | " << setw(7) << setprecision(1) << ns_op << "\n";
    }
    if (sink.load() == 0xDEAD) cout << "";
}

// ============================================================================
// 6. NON-CHAINING 1ST & 2ND ORDER DUDECT AUDIT (3 REPEATS, A/A, MDE80, DIT OFF/ON)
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
    double mde80_ns_op = 0.0;
};

static AuditStats analyze_traces(const vector<uint8_t>& cls, const vector<uint64_t>& ticks,
                                 int batch, uint64_t freq_hz) {
    const size_t total = ticks.size();
    vector<uint64_t> sorted_all = ticks;
    sort(sorted_all.begin(), sorted_all.end());
    const double pcts[] = { 0.50, 0.75, 0.90, 0.95, 0.99, 1.00 };
    AuditStats st;

    // Empirical MDE80 at p95 (z_alpha/2 ~ 4.5 for |t|>4.5 threshold, z_beta = 0.842 -> factor 5.34)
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

        // 2nd order: centered squared deviations (x - mean_class)^2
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
            st.mde80_ns_op = (5.34 * se_ticks * ns_per_tick) / (double)batch;
        }
    }
    return st;
}

template <typename Runner>
static bool run_dudect_3x(DualLog& log, const string& label, int batch, uint64_t freq_hz,
                          mt19937_64& rng, Runner&& run_once, bool expect_leak = false, bool is_aa = false) {
    double runs[DUDECT_REPEATS] = {};
    double worst_t = 0.0, worst_mde = 0.0;
    int w_ord = 1, w_pct = 100;
    for (int r = 0; r < DUDECT_REPEATS; ++r) {
        auto [cls, ticks] = run_once(rng);
        AuditStats st = analyze_traces(cls, ticks, batch, freq_hz);
        runs[r] = st.max_t;
        if (st.max_t >= worst_t) { worst_t = st.max_t; w_ord = st.worst_order; w_pct = st.worst_pct; }
        if (st.mde80_ns_op > worst_mde) worst_mde = st.mde80_ns_op;
    }
    bool leaked = (worst_t > 4.5);
    bool pass = expect_leak ? leaked : (!leaked);
    string verdict = expect_leak ? (leaked ? "LEAK DETECTED (control OK)" : "NO LEAK (control FAIL!)")
                   : is_aa       ? (leaked ? "BIAS DETECTED (A/A FAIL!)"  : "NO BIAS (A/A OK)")
                                 : (leaked ? "LEAK DETECTED (FAIL)"       : "NO LEAK DETECTED (PASS)");
    log << left << setw(38) << label << " | runs:";
    for (int r = 0; r < DUDECT_REPEATS; ++r)
        log << right << setw(8) << fixed << setprecision(2) << runs[r];
    log << " | worst o" << w_ord << "/p" << setw(3) << w_pct
        << " | MDE80 " << setw(6) << setprecision(3) << worst_mde << " ns/op"
        << " | " << verdict << "\n";
    return pass;
}

static void run_dudect_pass(DualLog& log, bool enable_dit, int& kernel_pass, int& kernel_total) {
    thread worker([&]() {
        bool pinned = pin_current_thread(DUDECT_PIN_CORE);
        (void)pinned;
        uint64_t freq = hw_freq_hz();
        const size_t N = DUDECT_SAMPLES_PER_CLASS;
        const size_t TOT = 2 * N;
        mt19937_64 rng(20261209ULL + (enable_dit ? 99991ULL : 0ULL));

        auto make_cls = [&]() {
            vector<uint8_t> c(TOT);
            for (size_t i = 0; i < N; ++i) { c[2*i] = 0; c[2*i+1] = 1; }
            shuffle(c.begin(), c.end(), rng);
            return c;
        };

        DitGuard dit(enable_dit);
        if (enable_dit) {
            log << "\n [DIT readback: " << (dit.confirmed ? "PSTATE.DIT=1 CONFIRMED" : "N/A on this arch") << "]\n";
            log << "--- AUDIT, FEAT_DIT = ON ---\n";
        } else {
            log << "\n--- AUDIT, FEAT_DIT = OFF (kernel must not depend on DIT) ---\n";
        }

        volatile uint64_t sink = 0;

        // [T0] Positive Control: cbd2_vartime (0x00 vs rand)
        run_dudect_3x(log, "[T0] Control: cbd2_vartime 0 vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) {
                auto cls = make_cls();
                vector<uint8_t> buf(TOT * 128, 0);
                for (size_t i = 0; i < TOT; ++i)
                    if (cls[i] == 1) for (int k = 0; k < 16; ++k) store_le64(&buf[i*128 + k*8], g());
                vector<uint64_t> ticks(TOT); int16_t out[256];
                for (size_t i = 0; i < 200; ++i) { cbd2_vartime(&buf[i*128], out); sink = sink ^ (uint64_t)out[0]; }
                for (size_t i = 0; i < TOT; ++i) {
                    const uint8_t* p = &buf[i*128]; uint64_t acc = 0;
                    uint64_t t0 = hw_ticks();
                    for (int k = 0; k < DUDECT_BATCH_CBD; ++k) { ct_clobber_ptr(p); cbd2_vartime(p, out); acc ^= (uint64_t)out[0]; }
                    uint64_t t1 = hw_ticks();
                    ticks[i] = t1 - t0; sink = sink ^ acc;
                }
                return make_pair(cls, ticks);
            }, true, false);

        // [A1] Negative Control A/A: FIPS 203 PRF+CBD2 (rand vs rand)
        run_dudect_3x(log, "[A1] A/A: PRF+CBD2 rand vs rand", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) {
                auto cls = make_cls();
                vector<uint8_t> sigs(TOT * 32);
                for (size_t i = 0; i < TOT; ++i) for (int k = 0; k < 4; ++k) store_le64(&sigs[i*32 + k*8], g());
                vector<uint64_t> ticks(TOT); int16_t out[256];
                for (size_t i = 0; i < 200; ++i) { fips203_prf_cbd2_swar(&sigs[i*32], (uint8_t)i, out); sink = sink ^ (uint64_t)out[0]; }
                for (size_t i = 0; i < TOT; ++i) {
                    const uint8_t* s = &sigs[i*32]; uint64_t acc = 0;
                    uint64_t t0 = hw_ticks();
                    for (int k = 0; k < DUDECT_BATCH_PRF; ++k) { ct_clobber_ptr(s); fips203_prf_cbd2_swar(s, (uint8_t)k, out); acc ^= (uint64_t)out[0]; }
                    uint64_t t1 = hw_ticks();
                    ticks[i] = t1 - t0; sink = sink ^ acc;
                }
                return make_pair(cls, ticks);
            }, false, true);

        // Helper for 128-byte CBD2 kernels (fixed byte pattern vs rand)
        auto test_cbd2 = [&](const string& lbl, uint8_t fixed_byte, void (*fn)(const uint8_t[128], int16_t[256])) {
            kernel_total++;
            bool ok = run_dudect_3x(log, lbl, DUDECT_BATCH_CBD, freq, rng,
                [&](mt19937_64& g) {
                    auto cls = make_cls();
                    vector<uint8_t> buf(TOT * 128, fixed_byte);
                    for (size_t i = 0; i < TOT; ++i)
                        if (cls[i] == 1) for (int k = 0; k < 16; ++k) store_le64(&buf[i*128 + k*8], g());
                    vector<uint64_t> ticks(TOT); int16_t out[256];
                    for (size_t i = 0; i < 200; ++i) { fn(&buf[i*128], out); sink = sink ^ (uint64_t)out[0]; }
                    for (size_t i = 0; i < TOT; ++i) {
                        const uint8_t* p = &buf[i*128]; uint64_t acc = 0;
                        uint64_t t0 = hw_ticks();
                        for (int k = 0; k < DUDECT_BATCH_CBD; ++k) { ct_clobber_ptr(p); fn(p, out); acc ^= (uint64_t)out[0]; }
                        uint64_t t1 = hw_ticks();
                        ticks[i] = t1 - t0; sink = sink ^ acc;
                    }
                    return make_pair(cls, ticks);
                }, false, false);
            if (ok) kernel_pass++;
        };

        test_cbd2("[T1] cbd2_swar: 0x00 vs rand", 0x00, cbd2_swar);
        test_cbd2("[T1b] cbd2_swar: 0xFF vs rand", 0xFF, cbd2_swar);
#if defined(__aarch64__)
        test_cbd2("[T2] cbd2_neon (vzip): 0x00 vs rand", 0x00, cbd2_neon);
        test_cbd2("[T2b] cbd2_neon (vzip): 0xFF vs rand", 0xFF, cbd2_neon);
#endif

        // [T3] cbd3_swar: 0x00 vs rand
        kernel_total++;
        if (run_dudect_3x(log, "[T3] cbd3_swar: 0x00 vs rand", DUDECT_BATCH_CBD, freq, rng,
            [&](mt19937_64& g) {
                auto cls = make_cls();
                vector<uint8_t> buf(TOT * 192, 0x00);
                for (size_t i = 0; i < TOT; ++i)
                    if (cls[i] == 1) for (int k = 0; k < 24; ++k) store_le64(&buf[i*192 + k*8], g());
                vector<uint64_t> ticks(TOT); int16_t out[256];
                for (size_t i = 0; i < 200; ++i) { cbd3_swar(&buf[i*192], out); sink = sink ^ (uint64_t)out[0]; }
                for (size_t i = 0; i < TOT; ++i) {
                    const uint8_t* p = &buf[i*192]; uint64_t acc = 0;
                    uint64_t t0 = hw_ticks();
                    for (int k = 0; k < DUDECT_BATCH_CBD; ++k) { ct_clobber_ptr(p); cbd3_swar(p, out); acc ^= (uint64_t)out[0]; }
                    uint64_t t1 = hw_ticks();
                    ticks[i] = t1 - t0; sink = sink ^ acc;
                }
                return make_pair(cls, ticks);
            }, false, false)) kernel_pass++;

        // [T4] Full FIPS 203 PRF+CBD2 (SWAR): 0-seed vs rand
        kernel_total++;
        if (run_dudect_3x(log, "[T4] FIPS203 PRF+CBD2 (SWAR): 0 vs rnd", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) {
                auto cls = make_cls();
                vector<uint8_t> sigs(TOT * 32, 0x00);
                for (size_t i = 0; i < TOT; ++i)
                    if (cls[i] == 1) for (int k = 0; k < 4; ++k) store_le64(&sigs[i*32 + k*8], g());
                vector<uint64_t> ticks(TOT); int16_t out[256];
                for (size_t i = 0; i < 200; ++i) { fips203_prf_cbd2_swar(&sigs[i*32], (uint8_t)i, out); sink = sink ^ (uint64_t)out[0]; }
                for (size_t i = 0; i < TOT; ++i) {
                    const uint8_t* s = &sigs[i*32]; uint64_t acc = 0;
                    uint64_t t0 = hw_ticks();
                    for (int k = 0; k < DUDECT_BATCH_PRF; ++k) { ct_clobber_ptr(s); fips203_prf_cbd2_swar(s, (uint8_t)k, out); acc ^= (uint64_t)out[0]; }
                    uint64_t t1 = hw_ticks();
                    ticks[i] = t1 - t0; sink = sink ^ acc;
                }
                return make_pair(cls, ticks);
            }, false, false)) kernel_pass++;

#if defined(__aarch64__)
        // [T4b] Full FIPS 203 PRF+CBD2 (NEON): 0-seed vs rand
        kernel_total++;
        if (run_dudect_3x(log, "[T4b] FIPS203 PRF+CBD2 (NEON):0 vs rnd", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) {
                auto cls = make_cls();
                vector<uint8_t> sigs(TOT * 32, 0x00);
                for (size_t i = 0; i < TOT; ++i)
                    if (cls[i] == 1) for (int k = 0; k < 4; ++k) store_le64(&sigs[i*32 + k*8], g());
                vector<uint64_t> ticks(TOT); int16_t out[256];
                for (size_t i = 0; i < 200; ++i) { fips203_prf_cbd2_neon(&sigs[i*32], (uint8_t)i, out); sink = sink ^ (uint64_t)out[0]; }
                for (size_t i = 0; i < TOT; ++i) {
                    const uint8_t* s = &sigs[i*32]; uint64_t acc = 0;
                    uint64_t t0 = hw_ticks();
                    for (int k = 0; k < DUDECT_BATCH_PRF; ++k) { ct_clobber_ptr(s); fips203_prf_cbd2_neon(s, (uint8_t)k, out); acc ^= (uint64_t)out[0]; }
                    uint64_t t1 = hw_ticks();
                    ticks[i] = t1 - t0; sink = sink ^ acc;
                }
                return make_pair(cls, ticks);
            }, false, false)) kernel_pass++;
#endif

        // [T5] Full FIPS 203 PRF+CBD3 (SWAR): 0-seed vs rand
        kernel_total++;
        if (run_dudect_3x(log, "[T5] FIPS203 PRF+CBD3 (SWAR): 0 vs rnd", DUDECT_BATCH_PRF, freq, rng,
            [&](mt19937_64& g) {
                auto cls = make_cls();
                vector<uint8_t> sigs(TOT * 32, 0x00);
                for (size_t i = 0; i < TOT; ++i)
                    if (cls[i] == 1) for (int k = 0; k < 4; ++k) store_le64(&sigs[i*32 + k*8], g());
                vector<uint64_t> ticks(TOT); int16_t out[256];
                for (size_t i = 0; i < 200; ++i) { fips203_prf_cbd3_swar(&sigs[i*32], (uint8_t)i, out); sink = sink ^ (uint64_t)out[0]; }
                for (size_t i = 0; i < TOT; ++i) {
                    const uint8_t* s = &sigs[i*32]; uint64_t acc = 0;
                    uint64_t t0 = hw_ticks();
                    for (int k = 0; k < DUDECT_BATCH_PRF; ++k) { ct_clobber_ptr(s); fips203_prf_cbd3_swar(s, (uint8_t)k, out); acc ^= (uint64_t)out[0]; }
                    uint64_t t1 = hw_ticks();
                    ticks[i] = t1 - t0; sink = sink ^ acc;
                }
                return make_pair(cls, ticks);
            }, false, false)) kernel_pass++;
    });
    worker.join();
}

int main() {
    DualLog log;
    g_has_feat_dit = detect_arm64_dit();
    int hw_cores = (int)thread::hardware_concurrency();
    if (hw_cores <= 0) hw_cores = 8;

#ifdef __linux__
    cpu_set_t orig_mask; CPU_ZERO(&orig_mask);
    sched_getaffinity(0, sizeof(orig_mask), &orig_mask);
#endif

    string model = read_cmd_line("getprop ro.product.model");
    string soc   = read_cmd_line("getprop ro.soc.model");

    log << "======================================================================================================================\n";
    log << " HARDENED FIPS 203 ML-KEM CONSTANT-TIME CBD SAMPLER & PHYSICAL ROOT SEEDER (UNIFIED BENCH + DUDECT SUITE)\n";
    log << " Concept DOI: 10.5281/zenodo.19635732 | Compiler: "
#if defined(__clang__)
        << "Clang " << __clang_version__
#elif defined(__GNUC__)
        << "GCC " << __VERSION__
#else
        << "Unknown"
#endif
        << " | C++ std: " << __cplusplus << "\n";
    log << " Timestamp: " << now_timestamp() << " | HW threads: " << hw_cores
#if defined(__aarch64__)
        << " | Arch: ARM64 | FEAT_DIT: " << (g_has_feat_dit ? "AVAILABLE" : "UNAVAILABLE") << "\n";
#else
        << " | Arch: x86-64 / Generic | FEAT_DIT: N/A\n";
#endif
    if (!model.empty() || !soc.empty())
        log << " Device: " << model << " | SoC: " << soc << "\n";
    log << "======================================================================================================================\n";

    if (!run_selftests(log)) {
        log << " [FATAL] Self-test FAILED. Aborting.\n";
        return 1;
    }

    // Harvest FIPS 203 root seeds (d, z, m) via Mode 1 Priv B Fast physical seeder
    uint8_t root_d[32], root_z[32], root_m[32];
    auto ts0 = high_resolution_clock::now();
    HealthGateResult hgd = harvest_fips203_root_seed(0, root_d);
    HealthGateResult hgz = harvest_fips203_root_seed(0, root_z);
    HealthGateResult hgm = harvest_fips203_root_seed(0, root_m);
    double seed_ms = duration<double, milli>(high_resolution_clock::now() - ts0).count();
    bool all_hg = hgd.passed && hgz.passed && hgm.passed;
    log << " [K5] Mode 1 Physical Root Seeds (d, z, m: 3x36528 samp, H_assumed=0.0175, RCT/APT="
        << (all_hg ? "PASS" : "WARN") << ", max_run=" << max({hgd.rct_max_run, hgz.rct_max_run, hgm.rct_max_run})
        << ", max_apt=" << max({hgd.apt_max_count, hgz.apt_max_count, hgm.apt_max_count}) << "/512): "
        << fixed << setprecision(2) << seed_ms << " ms total (" << (seed_ms / 3.0) << " ms/seed, redacted)\n";

    log << "\n[A] ISOLATED & FULL FIPS 203 BENCHMARKS ON AUDITED NOINLINE KERNELS\n";
    if (hw_cores >= 5) run_bench_suite(log, 1, 4, "1-THREAD PINNED CORE 4", root_d);
    if (hw_cores >= 8) run_bench_suite(log, 1, 7, "1-THREAD PINNED CORE 7", root_d);

#ifdef __linux__
    sched_setaffinity(0, sizeof(orig_mask), &orig_mask);
    cpu_set_t cur_mask; CPU_ZERO(&cur_mask);
    sched_getaffinity(0, sizeof(cur_mask), &cur_mask);
    log << "\n Available CPUs for 8-thread aggregate: " << CPU_COUNT(&cur_mask) << "\n";
#endif
    run_bench_suite(log, NUM_THREADS, -1, "8-THREAD AGGREGATE (All Cores)", root_d);

    log << "\n[B] NON-CHAINING 1ST & 2ND ORDER DUDECT AUDIT (N=" << DUDECT_SAMPLES_PER_CLASS
        << "/class, " << DUDECT_REPEATS << " repeats, 6 crops, |t|<=4.5, Pinned Core " << DUDECT_PIN_CORE << ")\n";
    int kpass = 0, ktot = 0;
    run_dudect_pass(log, false, kpass, ktot);
#if defined(__aarch64__)
    if (g_has_feat_dit) run_dudect_pass(log, true, kpass, ktot);
#endif

    log << "\n======================================================================================================================\n";
    log << " SUMMARY: kernel dudect tests " << kpass << "/" << ktot << " PASS | positive & A/A controls logged above\n";
    log << " Limits: statistical evidence on this SoC/compiler/flags, not a proof; no power/EM (TVLA/DPA) analysis.\n";
    log << " Saved logs to: results_mlkem_cbd_hardened.txt\n";
    log << "======================================================================================================================\n";

    secure_zero(root_d, sizeof(root_d));
    secure_zero(root_z, sizeof(root_z));
    secure_zero(root_m, sizeof(root_m));
    log.flush_to_file("results_mlkem_cbd_hardened.txt");
    return 0;
}
