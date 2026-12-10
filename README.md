# Hardened FIPS 203 ML-KEM Constant-Time CBD Sampling & Fail-Closed MESI Hybrid Root Seeding (v4.0)

**Author:** Andrés Pirolo (Andrés Sebastián Pirolo, ORCID: [0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222))  
**Concept DOI (Zenodo — Release v4.0, supersedes v1.0–v3.0):** [10.5281/zenodo.19635732](https://doi.org/10.5281/zenodo.19635732)  
**Companion Hardened Bignum & Montgomery CIOS (v5.0):** [10.5281/zenodo.19638184](https://doi.org/10.5281/zenodo.19638184)  
**Companion Hardened ECDSA:** [10.5281/zenodo.24964109](https://doi.org/10.5281/zenodo.24964109)  
**Companion Physical Seeder (v2.8):** [10.5281/zenodo.19622897](https://doi.org/10.5281/zenodo.19622897)  
**Date:** December 9, 2026

## Dual Licensing & TDM Opt-Out
* **Manuscripts (`.pdf`, `.tex`, archived on Zenodo):** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (**CC BY-NC-ND 4.0**).
* **Source Code & Verbatim Logs (this repository):** **PolyForm Noncommercial License 1.0.0** (software- and hardware-agnostic scope in `LICENSE` / `LICENSE_v4.txt`; commercial inquiries: `lctrnc1@gmail.com` / `andrespirolo@gmail.com`).
* **AI Training Opt-Out:** Express reservation of rights under Art. 4(3) Directive (EU) 2019/790 & Art. 53(1)(c) EU AI Act (`TDM-Reservation: 1`). Standard search/scholarly indexing permitted.

---

## Verified Empirical Results (`SM-F971B` / `SM8850`, `Clang 23.1.0 -O3`, `19.2 MHz` Timer, Release v4.0 / verbatim log `results_mlkem_cbd_hardened_v4.txt`)

1. **Correctness Gates, Stack Probe & Cross-Core MESI Hybrid Seeder PASS:**
   * `[K1]` Official NIST FIPS 202 `SHAKE-256` vectors (`0B`, `"abc"`, `136B` rate boundary, `128B`/`192B` ML-KEM PRF).
   * `[K2]`–`[K3]` 20,000-case bit-serial FIPS 203 Algorithm 8 checks + full 256-coeff Python reference digests for `cbd2_swar`, exact `vzip`-interleaved `cbd2_neon`, and `cbd3_swar`.
   * `[K4]` 1,000,192-coefficient goodness-of-fit (`eta=2`: `chi2 = 8.754`, `df=4`; `eta=3`: `chi2 = 9.243`, `df=6`; `0` out-of-range).
   * `[K5]` Constant-time `poly_to_zq` (signed `[-eta, +eta]` -> `Z_3329`, 4,000 polynomials).
   * `[Z1]` Empirical 8 KiB stack-residue probe: `5` spilled words after `PRF+CBD2` (`17` for leaky control), cleared to `0` by `scrub_stack()`.
   * `[P0]` Isolated `keccak_f1600`: median `147.2 ns/perm` (`KECCAK_ZERO_TEMPS=0`).
   * `[S0]`–`[S1]` Fail-closed OS-credited cross-core **MESI cache-coherence contention** hybrid root seeding (`d, z, m`; `C0<->C7`, `burst=8`, `3x36528` samples; `OS_mixed=YES`, `RCT<309/APT<509` computed at `H=0.065`, `max_run=32`, `max_apt=417/512`; `MESI_dt H_mcv=0.442`, `H_lag=0.599` at lag 7; `MESI_race H_mcv=0.523`, `H_lag=0.224` at lag 8): `58.80 ms` total.
2. **Distinct-Input-Per-Call & Dose-Response Calibrated `dudect` Audit on Core 7 (9 kernels × DIT OFF/ON = 18/18 Runs PASS):**
   * `N = 20,000` traces/class, `B_CBD=64`, `B_PRF=16`, `3` repeats, 6 crops (`|t| <= 4.5`), 648 null statistics (FWER `~4.39e-03`).
   * **Single-Branch Micro-Leak Control (`[T0b]`):** `|t| = 292.72–434.43` (`|d| <= 2.212 ns/op`, LEAK DETECTED).
   * **Injected-Delay Dose-Response (`[DR]`, 10 runs/dose):** 0/10 at 0–8 dep-adds; 0–1/10 at 16 adds (`~0.016–0.019 ns/op`); **10/10 at 32 adds (`0.0551 ns/op` OFF / `0.0511 ns/op` ON)** — confirming empirical `MDE80 ~ 0.051–0.055 ns/op` supporting analytic `0.041–0.042 ns/op`.
   * **Dual A/A Negative Controls (`[A1]`, `[A2]`):** `max|t| <= 2.83` (NO BIAS).
   * **`FEAT_DIT = OFF`:** 9/9 PASS (`max|t| <= 2.93`). **`FEAT_DIT = ON` (`PSTATE.DIT=1 CONFIRMED`):** 9/9 PASS (`max|t| <= 2.71`).
3. **Same-Silicon Audited `noinline` Throughput & Cover-Fold Latency (`DIT=CONFIRMED`, 31 interleaved reps, exact 97.1% CI):**
   * **`cbd2_neon` (exact `vzip`):** `124.317 M poly/s` (Core 7, `8.0 ns` tput / `8.8 ns` lat.) | **`497.555 M poly/s`** (8 pinned cores, 12 ms window)
   * **`cbd2_swar` (portable 64-bit):** `31.794 M poly/s` (Core 7, `31.5 ns` tput / `32.9 ns` lat.) | **`126.221 M poly/s`** (8 pinned cores)
   * **`cbd3_swar` (ML-KEM-512):** `30.190 M poly/s` (Core 7, `33.1 ns` tput / `37.8 ns` lat.) | **`123.106 M poly/s`** (8 pinned cores)
   * **`FIPS203 PRF+CBD2 (NEON)`:** `3.757 M poly/s` (Core 7, `266.1 ns` tput / `266.4 ns` lat.) | **`19.269 M poly/s`** (8 pinned cores)
   * **`FIPS203 PRF+CBD2 (SWAR)`:** `3.470 M poly/s` (Core 7, `288.1 ns` tput / `289.3 ns` lat.) | **`17.091 M poly/s`** (8 pinned cores)
   * **`FIPS203 PRF+CBD3 (SWAR)`:** `2.087 M poly/s` (Core 7, `479.2 ns` tput / `488.6 ns` lat.) | **`10.179 M poly/s`** (8 pinned cores)

## Build & Reproduce
```bash
# On-device log built with Clang 23.1.0 (-std=c++17); also clean under -std=c++20 -Wall -Wextra -Wpedantic
clang++ -O3 -std=c++17 -pthread mlkem_cbd_hardened_v4.cpp -o mlkem_cbd_v4 && ./mlkem_cbd_v4
```
