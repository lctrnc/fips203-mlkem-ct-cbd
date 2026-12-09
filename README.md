# Hardened FIPS 203 ML-KEM Constant-Time CBD Sampler & Fail-Closed Hybrid Root Seeder (v2.0)

Author: Andrés Pirolo (Andrés Sebastián Pirolo, ORCID: "0009-0004-3899-1222" (https://orcid.org/0009-0004-3899-1222))
Concept DOI (Zenodo — Supersedes v1.0): "10.5281/zenodo.19635732" (https://doi.org/10.5281/zenodo.19635732)
Companion Hardened Bignum & Montgomery CIOS (v5.0): "10.5281/zenodo.19638184" (https://doi.org/10.5281/zenodo.19638184)
Companion Hardened ECDSA: "10.5281/zenodo.24964109" (https://doi.org/10.5281/zenodo.24964109)
Companion Physical Seeder (v2.8): "10.5281/zenodo.19622897" (https://doi.org/10.5281/zenodo.19622897)
Date: December 9, 2026

### Architecture & Implementation Portability

This project provides a general-purpose, standalone C++17/C++20 cryptographic implementation of FIPS 203 centered binomial sampling (SamplePolyCBD) and fail-closed OS-credited hybrid root seeding. Its design is not restricted to ARM processors, a particular operating system, device, or application.

The implementation combines portable 64-bit SWAR routines with optional architecture-specific optimizations, including ARM64 NEON. These optimized paths are implementation choices intended to exploit available processor capabilities, not architectural requirements of the underlying cryptographic procedures.

The implementation is designed for integration into different software systems and hardware environments, subject to the availability of the required platform interfaces, compiler support, and operating-system entropy facilities.

The empirical results below identify the actual platform used for the reported ARM64 measurements. They characterize the tested environment and do not define the hardware requirements or deployment scope of the project.

Dual Licensing & TDM Opt-Out

* Manuscripts (".pdf", ".tex", archived on Zenodo): Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0).
* Source Code & Verbatim Logs (this repository): PolyForm Noncommercial License 1.0.0 (commercial inquiries: "lctrnc1@gmail.com").
* AI Training Opt-Out: Express reservation of rights under Art. 4(3) Directive (EU) 2019/790 & Art. 53(1)(c) EU AI Act ("TDM-Reservation: 1"). Standard search/scholarly indexing permitted.

---

### Verified Empirical Results — ARM64 Experimental Validation

The following empirical results were obtained through native execution on the ARM64 platform identified below. ARM64 NEON is used as an architecture-specific optimization and validation path, while the underlying C++ implementation retains portable SWAR alternatives.

The reported measurements characterize the tested ARM64 platform and must not be interpreted as architectural requirements or limitations of the implementation.

Test Platform: "SM-F971B" / "SM8850", "Clang 23.1.0 -O3", "19.2 MHz" timer.

1. Correctness Gates, Stack Probe & OS-Credited Hybrid Seeder PASS:
   
   * "[K1]" Official NIST FIPS 202 "SHAKE-256" vectors ("0B", ""abc"", "136B" rate boundary, "128B"/"192B" ML-KEM PRF).
   * "[K2]"–"[K3]" 20,000-case bit-serial FIPS 203 Algorithm 8 checks + full 256-coeff Python reference digests for "cbd2_swar", exact "vzip"-interleaved "cbd2_neon", and "cbd3_swar".
   * "[K4]" 1,000,192-coefficient goodness-of-fit ("eta=2": "chi2 = 8.754", "df=4"; "eta=3": "chi2 = 9.243", "df=6"; "0" out-of-range).
   * "[K5]" Constant-time "poly_to_zq" (signed "[-eta, +eta]" -> "Z_3329", 4,000 polynomials).
   * "[Z1]" Empirical 8 KiB stack-residue probe: "5" spilled words after "PRF+CBD2" ("17" for leaky control), cleared to "0" by "scrub_stack()".
   * "[P0]" Isolated "keccak_f1600": median "147.0 ns/perm" ("KECCAK_ZERO_TEMPS=0").
   * "[S0]"–"[S1]" Fail-closed OS-credited hybrid root seeding ("d, z, m"; "OS_mixed=YES", "RCT<309/APT<509" computed at "H=0.065", "H_mcv=0.734", "H_lag=0.120" at lag 17): "5.79 ms" total.

2. Distinct-Input-Per-Call & Dose-Response Calibrated "dudect" Audit on Core 7 (9 kernels × DIT OFF/ON = 18/18 Runs PASS):
   
   * "N = 20,000" traces/class, "B_CBD=64", "B_PRF=16", "3" repeats, 6 crops ("|t| <= 4.5"), 648 null statistics (FWER "~4.39e-03").
   * Single-Branch Micro-Leak Control ("[T0b]"): "|t| = 289.65–529.33" ("|d| <= 2.298 ns/op", LEAK DETECTED).
   * Injected-Delay Dose-Response ("[DR]", 10 runs/dose): 0/10 at 0–8 dep-adds; 1–3/10 at 16 adds ("~0.020 ns/op"); 10/10 at 32 adds ("0.0565 ns/op" OFF / "0.0558 ns/op" ON) — confirming empirical "MDE80 ~ 0.056 ns/op" supporting analytic "0.035–0.037 ns/op".
   * Dual A/A Negative Controls ("[A1]", "[A2]"): "max|t| <= 1.99" (NO BIAS).
   * "FEAT_DIT = OFF": 9/9 PASS ("max|t| <= 2.75"). "FEAT_DIT = ON" ("PSTATE.DIT=1 CONFIRMED"): 9/9 PASS ("max|t| <= 2.77").

3. Same-Silicon Audited "noinline" Throughput & Cover-Fold Latency ("DIT=CONFIRMED", 31 interleaved reps, exact 97.1% CI):
   
   * "cbd2_neon" (exact "vzip"): "123.957 M poly/s" (Core 7, "8.1 ns" tput / "8.8 ns" lat.) | "490.485 M poly/s" (8 pinned cores, 12 ms window)
   * "cbd2_swar" (portable 64-bit): "31.712 M poly/s" (Core 7, "31.5 ns" tput / "33.4 ns" lat.) | "125.729 M poly/s" (8 pinned cores)
   * "cbd3_swar" (ML-KEM-512): "30.136 M poly/s" (Core 7, "33.2 ns" tput / "38.0 ns" lat.) | "122.998 M poly/s" (8 pinned cores)
   * "FIPS203 PRF+CBD2 (NEON)": "3.737 M poly/s" (Core 7, "267.6 ns" tput / "265.8 ns" lat.) | "18.499 M poly/s" (8 pinned cores)
   * "FIPS203 PRF+CBD2 (SWAR)": "3.439 M poly/s" (Core 7, "290.8 ns" tput / "289.8 ns" lat.) | "16.599 M poly/s" (8 pinned cores)
   * "FIPS203 PRF+CBD3 (SWAR)": "2.077 M poly/s" (Core 7, "481.4 ns" tput / "488.7 ns" lat.) | "9.925 M poly/s" (8 pinned cores)

---

# Build & Reproduce

The implementation uses portable C++17/C++20 code paths alongside optional architecture-specific optimizations. The compiler selects or enables the appropriate implementation according to the target architecture and available compilation options.

On-device ARM64 validation build with Clang 23.1.0 (-std=c++17).
Also clean under -std=c++20 -Wall -Wextra -Wpedantic.

clang++ -O3 -std=c++17 -pthread mlkem_cbd_hardened.cpp -o mlkem_cbd && ./mlkem_cbd

The reported benchmark and dudect measurements correspond to the ARM64 test environment specified above. Building or deploying the portable implementation on another supported platform does not imply identical performance, timing distributions, or hardware-specific security features.
