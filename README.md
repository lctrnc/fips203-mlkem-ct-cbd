# Hardened FIPS 203 ML-KEM Constant-Time CBD Sampling & Fail-Closed MESI Hybrid Root Seeding (v5.0)

**Author:** Andrés Sebastián Pirolo (ORCID: [0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222))  
**Concept DOI (Zenodo — Release v5.0, supersedes v1.0–v4.0):** [10.5281/zenodo.19635732](https://doi.org/10.5281/zenodo.19635732)  
**Companion Hardened Bignum & Montgomery CIOS (v5.0):** [10.5281/zenodo.19638184](https://doi.org/10.5281/zenodo.19638184)  
**Companion Hardened ECDSA:** [10.5281/zenodo.24964109](https://doi.org/10.5281/zenodo.24964109)  
**Companion Physical Seeder (v2.8):** [10.5281/zenodo.19622897](https://doi.org/10.5281/zenodo.19622897)  
**Date:** December 10, 2026

## Dual Licensing & TDM Opt-Out
* **Manuscripts (`.pdf`, `.tex`, archived on Zenodo):** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (**CC BY-NC-ND 4.0**).
* **Source Code, Notebook & Verbatim Logs (this repository):** **PolyForm Noncommercial License 1.0.0** (software- and hardware-agnostic scope in `LICENSE_v5.txt`; commercial inquiries: `lctrnc1@gmail.com` / `andrespirolo@gmail.com`).
* **AI Training Opt-Out:** Express reservation of rights under Art. 4(3) Directive (EU) 2019/790 & Art. 53(1)(c) EU AI Act (`TDM-Reservation: 1`). Standard search/scholarly indexing permitted.

---

## Release v5.0 Highlights (Multi-Architecture Verified — 27/27 Kernel `dudect` PASS)

This release extends the audited FIPS 203 ML-KEM constant-time subsystem across **two distinct hardware architectures, two compilers, and two native SIMD paths**, while incorporating every blocking remediation identified during iterative multi-model adversarial review (Google Gemini + Anthropic Claude):

1. **Bit-Exact Multi-Architecture FIPS 203 Samplers (`0` warnings under `-Wall -Wextra -Wpedantic` in C++17 & C++20):**
   * Portable 64-bit/24-bit SWAR (`cbd2_swar`, `cbd3_swar`), exact-order ARM64 NEON (`cbd2_neon` via `vzip1q_s8`/`vzip2q_s8`), exact-order x86-64 AVX2 (`cbd2_avx2` via `_mm256_unpacklo/hi_epi8` + `_mm256_cvtepi8_epi16`), and constant-time `poly_to_zq` (`[-eta, +eta]` → `Z_3329`), all qualified with `__restrict__` to eliminate compiler pointer-alias branches.
   * `[K1]`–`[K5]` & `[S0]` PASS identically on both platforms (NIST FIPS 202 `SHAKE-256` vectors; 20,000-case bit-serial Algorithm 8 checks + 256-coeff digests including `*_scrubbed` public wrappers; 1,000,192-coeff $\chi^2$ check: $\eta=2$: `8.754`, $\eta=3$: `9.243`, `OOR=0`; 4,000-poly `poly_to_zq`).
2. **Dual-Gated MESI Hybrid Root Seeder & Bare-Metal vs. KVM Contrast:**
   * Pins two threads contending on a shared 64B cache line (`atomic::fetch_add(acq_rel)`, `burst=8`, `3×36,528` samples for ML-KEM external root seeds `d, z, m`), verifying runtime core assignment via `sched_getcpu()`.
   * Dynamically computed SP 800-90B §4.4 RCT/APT cutoffs (`RCT<309`, `APT<509` at `H=0.065`) and MCV/lag diagnostics independently gate **both** `raw_dt` and `raw_race`; any stream failing its health gate is zeroed before SHAKE-256 mixing.
   * **Credit policy:** ONLY the OS CSPRNG (`getrandom` / `/dev/urandom`) is credited with certified entropy (fail-closed on OS RNG failure; `-DREQUIRE_PHYS_GATES=1` also fails closed on MESI gate failure). SHAKE-256 hybrid mixing is an operational combiner, not a formal SP 800-90C RBG construction; FIPS 203 external seeds require an approved RBG.
3. **Operation-Boundary Stack Scrubbing (`*_scrubbed` wrappers + `[Z1]`):**
   * Public wrappers (`fips203_prf_cbd2_*_scrubbed`, `fips203_prf_cbd3_swar_scrubbed`) call `scrub_stack()` (and `_mm256_zeroupper()` on AVX2) on exit.
   * `[Z1]` confirms raw kernel register spills are cleared to `0` hits by the scrubbed wrapper on both Clang 23 (`raw=5 -> wrapper=0`, leaky control `17`) and GCC 13 (`raw=7 -> wrapper=0`, leaky control `19`).
4. **Direct-Fill Branchless `dudect` Harness (`[PERM]` + Monotonic `[DR]`):**
   * Eliminates two-pool/`memcpy` L1 staging artifacts by filling a single 64B-aligned staging buffer directly in-place via a branchless per-call `xorshift64*` stream followed by a full hardware fence (`dsb sy; isb` on ARM64 / `mfence; lfence` on x86-64) prior to `t0`.
   * Reports signed Welch's `t`, 95% effect bounds, 1,000-trial non-parametric label-permutation null checks (`[PERM]`), and 20-repeat monotonic dose-response calibration (`[DR]`).

---

## Verified Empirical Summary (Verbatim Logs Included)

| Metric | Platform 1: ARM64 Bare-Metal (`SM-F971B` / `SM8850`, `Clang 23.1.0`) | Platform 2: x86-64 Cloud VM (Colab Intel Xeon 2.20 GHz KVM, `GCC 13.3.0`) |
| :--- | :--- | :--- |
| **Verbatim Log** | `results_mlkem_cbd_hardened_v5_arm64_fold8.txt` | `results_mlkem_cbd_hardened_v5_x86_64_colab.txt` |
| **SIMD / Correctness** | `SWAR + NEON vzip` \| `[K1]–[K5], [S0]` **PASS** | `SWAR + AVX2 unpack` \| `[K1]–[K5], [S0]` **PASS** |
| **Stack Probe `[Z1]`** | `raw=5 -> scrubbed_wrapper=0` (`ctrl=17`, CLEAN) | `raw=7 -> scrubbed_wrapper=0` (`ctrl=19`, CLEAN) |
| **`keccak_f1600` `[P0]`** | `147.2 ns/perm` | `2432.9 ns/perm` |
| **MESI `[S1]` Topology** | `C0<->C7` distinct physical cores (`sched_getcpu=0<->7`, `pin=OK`) | `C0<->C1` same-core SMT siblings (`sched_getcpu=0<->1`, `pin=OK`) |
| **MESI `[S1]` Health Gates** | `dt_gate=PASS` (`H_mcv=0.470`) \| `race_gate=PASS` (`H_mcv=1.064`), `73.85 ms` | `dt_gate=PASS` (`H_mcv=3.839`, TSC/VM jitter) \| **`race_gate=FAIL`** (`run=11796`, zeroed before mix), `199.09 ms` |
| **Isolated `cbd2` SIMD** | `123.625 M/s` (`8.1 ns` Core 7) \| **`488.989 M/s`** (8T) | `44.221 M/s` (`22.6 ns` 1T, **8.2×** SWAR) \| `57.470 M/s` (2T SMT) |
| **Full `PRF+CBD2` SIMD** | `3.764 M/s` (`265.7 ns` Core 7) \| **`18.616 M/s`** (8T) | `0.561 M/s` (`1783.8 ns` 1T) \| `0.589 M/s` (2T SMT) |
| **A/A Controls + `[PERM]`** | `|t| <= 2.03` \| `0/1000` > 4.5 (both DIT states) | `|t| <= 2.50` \| `0/1000` > 4.5 |
| **Kernel `dudect` Audit** | **18/18 PASS** (`DIT=OFF` ≤ 2.48; `ON` ≤ 3.76) | **9/9 PASS** (`max|t| <= 2.43` across 27 runs) |
| **Monotonic `[DR]` (20 reps)** | `DIT=OFF`: 16/20 @ 16 adds (`0.0274 ns/op`, 1.27×) \| `DIT=ON`: 20/20 @ 32 adds (`0.1342 ns/op`) | `0/20` @ 0 → `16/20` @ 4 adds (`0.0916 vs 0.1092 ns/op`, **0.84× VALIDATED**) |

---

## Build & Reproduce
```bash
# ARM64 bare-metal (Clang 23.1.0, C++17 or C++20, 0 warnings)
clang++ -O3 -std=c++17 -Wall -Wextra -Wpedantic -pthread mlkem_cbd_hardened_v5.cpp -o mlkem_cbd_v5 && ./mlkem_cbd_v5

# x86-64 with AVX2 (GCC 13.3.0, C++17 or C++20, 0 warnings)
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Wpedantic -pthread mlkem_cbd_hardened_v5.cpp -o mlkem_cbd_v5 && ./mlkem_cbd_v5
```
Alternatively, upload `mlkem_cbd_v5_colab.ipynb` to Google Colab and select **Runtime → Run all**.

## Package Contents
* `pirolo2026_fips203_mlkem_ct_cbd_v5.pdf` — Camera-ready technical manuscript (v5.0)
* `pirolo2026_fips203_mlkem_ct_cbd_v5.tex` — Complete LaTeX source
* `mlkem_cbd_hardened_v5.cpp` — Audited zero-dependency C++17/C++20 implementation + self-audit suite
* `mlkem_cbd_v5_colab.ipynb` — Ready-to-run Google Colab reproduction notebook
* `results_mlkem_cbd_hardened_v5_arm64_fold8.txt` — Verbatim ARM64 bare-metal log (`SM-F971B` / `SM8850`)
* `results_mlkem_cbd_hardened_v5_x86_64_colab.txt` — Verbatim x86-64 KVM cloud log (Colab Intel Xeon)
* `README_v5.md` — Build guide and multi-platform empirical summary
* `LICENSE_v5.txt` — PolyForm Noncommercial License 1.0.0 + hardware-agnostic scope & TDM reservation
