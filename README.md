# Hardened FIPS 203 ML-KEM Constant-Time CBD Sampler & Physical Root Seeder (v2.0)

**Author:** Andrés Sebastián Pirolo (ORCID: [0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222))  
**Concept DOI (Zenodo — Supersedes v1.0):** [10.5281/zenodo.19635732](https://doi.org/10.5281/zenodo.19635732)  
**Companion Hardened Bignum & Montgomery CIOS (v5.0):** [10.5281/zenodo.19638184](https://doi.org/10.5281/zenodo.19638184)  
**Companion Hardened ECDSA:** [10.5281/zenodo.24964109](https://doi.org/10.5281/zenodo.24964109)  
**Companion Physical Seeder (NIST SP 800-90B v2.8):** [10.5281/zenodo.19622897](https://doi.org/10.5281/zenodo.19622897)  
**Date:** December 9, 2026

## Dual Licensing & TDM Opt-Out
* **Manuscripts (`.pdf`, `.tex`, archived on Zenodo):** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (**CC BY-NC-ND 4.0**).
* **Source Code & Verbatim Logs (this repository):** **PolyForm Noncommercial License 1.0.0** *(commercial inquiries: `lctrnc1@gmail.com`)*.
* **AI Training Opt-Out:** Express reservation of rights under Art. 4(3) Directive (EU) 2019/790 & Art. 53(1)(c) EU AI Act (`TDM-Reservation: 1`). Standard search/scholarly indexing permitted.

---

## Verified Empirical Results (`SM-F971B` / `SM8850`, `Clang 23.1.0 -O3`)

1. **5/5 Independent Self-Tests PASS:**
   * Official NIST FIPS 202 `SHAKE-256` vectors (`0B`, `"abc"`, `136B` rate boundary, `128B`/`192B` ML-KEM PRF).
   * 20,000-case bit-serial FIPS 203 Algorithm 8 checks for `cbd2_swar`, exact `vzip`-interleaved `cbd2_neon`, and `cbd3_swar`.
   * 1,000,192-coefficient goodness-of-fit (`eta=2`: `chi2 = 8.754`, `df=4`; `eta=3`: `chi2 = 9.243`, `df=6`; `0` out-of-range).
   * Mode 1 physical root seeding of `(d, z, m)` with online RCT/APT health gates (`max_run=2`, `max_apt=309/512`): `2.59 ms` total (`0.86 ms/seed`).
2. **Non-Chaining First- & Second-Order `dudect` Audit (16/16 Kernel Tests PASS):**
   * `N = 20,000` traces/class, `3` repeats, 1st & 2nd order Welch's $t$-test across 6 crops (`|t| <= 4.5`), positive control (`4,752–9,777`), A/A negative control (`0.54–2.80`), `MDE80` down to `0.003 ns/op` (CBD) and `0.065 ns/op` (`PRF+CBD`).
   * **`FEAT_DIT = OFF`:** 8/8 PASS (`max|t| <= 2.48`).
   * **`FEAT_DIT = ON` (`PSTATE.DIT=1 CONFIRMED`):** 8/8 PASS (`max|t| <= 3.70`).
3. **Same-Silicon Audited `noinline` Throughput (`FEAT_DIT=ON`, 31 interleaved reps, exact 97.1% CI):**
   * **`cbd2_neon` (exact `vzip`):** `121.476 M poly/s` (Core 7, `8.2 ns`) | **`234.606 M poly/s`** (8 threads)
   * **`cbd2_swar` (portable 64-bit):** `32.064 M poly/s` (Core 7, `31.2 ns`) | **`99.337 M poly/s`** (8 threads)
   * **`cbd3_swar` (ML-KEM-512):** `29.817 M poly/s` (Core 7, `33.5 ns`) | **`93.842 M poly/s`** (8 threads)
   * **`FIPS203 PRF+CBD2 (NEON)`:** `3.818 M poly/s` (Core 7, `261.9 ns`) | **`14.265 M poly/s`** (8 threads)
   * **`FIPS203 PRF+CBD2 (SWAR)`:** `3.512 M poly/s` (Core 7, `284.7 ns`) | **`13.574 M poly/s`** (8 threads)
   * **`FIPS203 PRF+CBD3 (SWAR)`:** `2.099 M poly/s` (Core 7, `476.5 ns`) | **`8.729 M poly/s`** (8 threads)

## Build & Reproduce
```bash
clang++ -O3 -std=c++20 -pthread mlkem_cbd_hardened.cpp -o mlkem_cbd && ./mlkem_cbd
```
