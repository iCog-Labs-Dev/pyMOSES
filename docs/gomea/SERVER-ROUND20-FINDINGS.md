# Server round 20: findings (2026-12-15)

**Pre-registration:** `SERVER-ROUND20-PREREGISTRATION.md` (approved 2026-12-11, amendment A0; on
branch `build/round21-on-20`).
**Results:** three bundles in the MOSES folder, next to the repo. Unpacked in
`pyMoses-suite-tmp/round20/server/b20`, `b20b` and `b20c`. SHA-256:

* round20 (probe, D1 check, S0, A1): `bundle-final-20261211T133906Z.tar.gz`,
  `5b16612a71bca50fe4f7b224c66058133aaa179e2100825c7cfcb7b62a9f75bc`
* round20b (the 270 GP-GOMEA runs, interim report): `bundle-final-20261211T150314Z.tar.gz`,
  `6897467fed0ef38903bffaf6a7e817ac464a680dc6cb38c1b8ae9a951d5b19f2`
* round20c (the 130 SB runs and the final report of all 400 runs):
  `bundle-final-20261212T044219Z.tar.gz`,
  `1ea03a345622dae6ace51b729594c59a9d99bd25fe3670f0cb0aeb7ebfd0283e`

**Code:** `e58e8ee` (all three plans, clean tree). **Partners:** the round 16 BASE-TLS runs (same
server, splits 81–90): BASE-TLS (20,000) and BASE-TLS-100K (`phase1bk`). **Decisions:**
`APPROVALS.md`. **Final report:** `b20c/gomea-results/phase1bp/report-stage1/`.

NMSE values are × 100. "Pairs" is the number of (data set, split) pairs where A is lower / where B
is lower / ties. "Ratio" is exp(median log ratio): below 1 means that A has the lower value. A is
the C++ arm, B the BASE-TLS partner. A verdict of "better" or "worse" needs Holm p < 0.025 and a
ratio at least 10 % from 1 (≤ 0.9 or ≥ 1.111). **Dow is out of every verdict** (descriptive only).
Each family pools Air, Con, EnC, EnH, Tow and Yac (60 pairs). Every contrast has 60 of 60 pairs.

## Why this round was run

* **The user's question (2026-12-10):** "So how do we know our current implementation is
  competitive with GP GOMEA or semantic backpropagation?"
* **The user's request (2026-12-10):** "I would like us to test the GP-GOMEA for sure". So the
  round compares BASE-TLS with the authors' C++ GP-GOMEA on paired data, on the server.
* **SB:** the user rejected SB as a MOSES operator. The user kept SB as a competitor only: "keep
  the SB competitor in round 20". So SB-LS (RDO with linear scaling, GECCO 2019, the authors' C++
  code) is a reference point, not a candidate for pyMoses.
* Phase 1bn (local) found BASE-TLS better than GP-GOMEA at 20,000 evaluations. It did not test
  100,000, a size match, the server, Yacht or SB.

## How to read the comparison (the user's framing, 2026-12-15)

The user: "Comparing python with C++ isn't fair." So:

* **The algorithm comparison is the equal-evaluations comparison:** GPG-20K, GPG-100K, GPG-SIZE,
  SB-LS and SB-LS-100K against BASE-TLS or BASE-TLS-100K.
* **The GPG-CPU arm (equal CPU time) is a system comparison only: C++ against Python.** It is not
  evidence about the algorithms. The C++ binary does about 1,000 times more evaluations in each
  CPU second than pyMoses.
* **The CPU contrasts of the other arms** (GP-GOMEA 0.001 and 0.0004, SB 0.33 and 0.21) also
  compare the implementations, not the algorithms.

## Summary

1. **At equal evaluations, BASE-TLS is more accurate than GP-GOMEA.** The test NMSE ratio of
   GP-GOMEA against BASE-TLS is 1.39 at 20,000 and 1.51 at 100,000 (both "worse", Holm p ≤
   1.6e-6). BASE-TLS is lower in 49 and 47 of 60 pairs.
2. **GP-GOMEA programs are about half the size or less.** The size ratio is 0.51 at 20,000 (34
   against 66) and 0.30 at 100,000 (36 against 117).
3. **At equal evaluations, SB-LS is more accurate than BASE-TLS, with much larger programs.** The
   test ratio is 0.59 at 20,000 and 0.65 at 100,000 (both "better", Holm p ≤ 1.8e-7). The
   programs are 4–5 times larger (4.84 and 4.26; median 306 and 503 nodes, against 66 and 117).
   SB uses `+_*_aq` and `--maxsize 500`.
4. **A larger GP-GOMEA template does not help.** GPG-SIZE (height 5 or 6) has a size near
   BASE-TLS (0.85), but its test NMSE is the same as GPG-20K (ratio 1.000, tie). Against BASE-TLS
   it is "worse" (1.39).
5. **BASE-TLS gains more from the budget than GP-GOMEA.** The interaction ratio is 1.119 (Holm p
   0.011; the server label is "A2 gains more"). The GP-GOMEA ratio against BASE-TLS grows from
   1.386 at 20,000 to 1.514 at 100,000. For SB the budget interaction is a tie (1.041).
6. **System comparison only (C++ against Python):** at equal CPU time, GPG-CPU ties BASE-TLS on
   test NMSE (0.82, Holm p 0.038, lower in 37 of 60 pairs), with smaller programs (0.58). This is
   not evidence about the algorithms.
7. **Run health:** 15 of 15 probe runs, 270 of 270 GP-GOMEA runs and 130 of 130 SB runs ok; 0
   failed. No gate item failed. A1 needed no fallback. The D1 check passed.
8. **S0 pytest failed because the server `/tmp` was full.** The run summaries are complete (400
   of 400), and the repro check passed (4 of 4). The results are valid.

## Primary contrasts P (test NMSE, equal evaluations, Holm across 4)

| arm | partner | budget | pairs | ratio | p | Holm p | verdict |
|---|---|---|---|---|---|---|---|
| GPG-20K | BASE-TLS | 20,000 | 11/49/0 | 1.386 | 1.6e-6 | 1.6e-6 | worse |
| GPG-100K | BASE-TLS-100K | 100,000 | 13/47/0 | 1.514 | 6.6e-7 | 1.3e-6 | worse |
| SB-LS | BASE-TLS | 20,000 | 53/7/0 | 0.588 | 6.4e-10 | 2.6e-9 | better |
| SB-LS-100K | BASE-TLS-100K | 100,000 | 47/13/0 | 0.654 | 6.1e-8 | 1.8e-7 | better |

Pooled medians of test NMSE: GPG-20K 13.74, BASE-TLS 7.44; GPG-100K 13.06, BASE-TLS-100K 5.54;
SB-LS 5.81; SB-LS-100K 5.34.

## Matched contrasts M (test NMSE, Holm across 2)

| arm | what it matches | pairs | ratio | p | Holm p | verdict |
|---|---|---|---|---|---|---|
| GPG-SIZE | size (equal evaluations, 20,000) | 13/47/0 | 1.391 | 2.7e-6 | 5.4e-6 | worse |
| GPG-CPU | CPU time (**system comparison only**) | 37/23/0 | 0.821 | 0.038 | 0.038 | tie |

The server report labels these rows "secondary (M)". The Holm p values are those of a family of
2, as pre-registered. M cannot change a primary verdict.

**GPG-CPU, C++ against Python.** GPG-CPU had the median BASE-TLS CPU time of each data set. In
that time it did a median 12.7 to 21.5 million evaluations per data set. BASE-TLS did 20,000. So
the C++ binary did about 750 to 1,060 times more evaluations in each CPU second. At equal
evaluations the CPU ratio of GPG-20K is 0.001. The tie at equal CPU time comes from this
throughput. It does not show that the GP-GOMEA search is as good as the BASE-TLS search.

## Secondary contrasts S (Holm across 22)

| contrast | training NMSE | size | CPU (implementations) |
|---|---|---|---|
| GPG-20K vs BASE-TLS | 1.470 worse | 0.514 better | 0.0010 |
| GPG-100K vs BASE-TLS-100K | 1.958 worse | 0.296 better | 0.0004 |
| GPG-SIZE vs BASE-TLS | 1.428 worse | 0.851 better | 0.0020 |
| GPG-CPU vs BASE-TLS | 0.853 tie | 0.577 better | 1.025 tie |
| SB-LS vs BASE-TLS | 0.551 better | 4.841 worse | 0.331 |
| SB-LS-100K vs BASE-TLS-100K | 0.558 better | 4.261 worse | 0.209 |

The report gives "A better" for each CPU ratio below 0.9. Here a CPU ratio compares C++ with
Python. It is not a verdict about the algorithms.

| contrast | ratio | pairs | Holm p | verdict |
|---|---|---|---|---|
| GP-GOMEA budget interaction (test; 100,000 ratio over 20,000 ratio) | 1.119 | 21/39/0 | 0.011 | A2 gains more |
| SB budget interaction (test) | 1.041 | 29/31/0 | 1.0 | tie |
| GPG-SIZE vs GPG-20K, test NMSE | 1.000 | 28/22/10 | 1.0 | tie |
| GPG-SIZE vs GPG-20K, size | 1.775 | 8/42/10 | 4.9e-7 | larger |

**How to read the interaction.** `phase_report.py` computes d = log(A1 / B1) − log(A2 / B2) per
pair. Here A1 / B1 is GPG-100K / BASE-TLS-100K and A2 / B2 is GPG-20K / BASE-TLS. A ratio above 1
means that GP-GOMEA is further behind at 100,000. The server label "A2 gains more" names the
20,000 pair as the one with the lower log ratio. So BASE-TLS gains more from the larger budget,
not GP-GOMEA. The pooled medians agree: GP-GOMEA goes from 13.74 to 13.06 (−5 %), BASE-TLS from
7.44 to 5.54 (−26 %).

## Per data set (test NMSE ratio against the partner; descriptive)

| arm | Air | Con | EnC | EnH | Tow | Yac |
|---|---|---|---|---|---|---|
| GPG-20K | 1.150 | 1.287 | 1.803 | 3.938 | 1.987 | 0.727 |
| GPG-100K | 1.272 | 1.028 | 2.722 | 6.068 | 2.060 | 0.717 |
| GPG-SIZE | 1.100 | 1.225 | 1.854 | 3.945 | 2.137 | 0.727 |
| SB-LS | 0.531 | 0.622 | 0.653 | 0.411 | 1.204 | 0.430 |
| SB-LS-100K | 0.557 | 0.756 | 0.834 | 0.326 | 1.091 | 0.312 |
| GPG-CPU (system only) | 0.706 | 0.697 | 1.143 | 1.356 | 1.442 | 0.418 |

Each cell has 10 pairs. GP-GOMEA is better than BASE-TLS only on Yac (10 of 10 pairs at 20,000).
SB-LS is better on every data set but Tow.

## Per data set medians (descriptive)

Test NMSE / train–test gap (test − training) / size / CPU s. GPG-CPU is a system comparison only.

| arm | Air | Con | EnC | EnH | Tow | Yac |
|---|---|---|---|---|---|---|
| BASE-TLS | 35.06 / 1.24 / 71.5 / 560 | 25.63 / 3.01 / 65 / 425 | 5.80 / 0.52 / 64 / 320 | 2.10 / 0.06 / 66 / 345 | 8.96 / 1.08 / 153 / 1,896 | 1.10 / 0.02 / 39.5 / 305 |
| GPG-20K | 41.98 / −0.87 / 35.5 / 0.54 | 31.51 / 3.17 / 36 / 0.45 | 10.82 / 0.59 / 33.5 / 0.39 | 6.88 / −0.27 / 31.5 / 0.39 | 17.40 / 0.16 / 38 / 1.45 | 0.67 / 0.16 / 33 / 0.32 |
| GPG-SIZE | 40.36 / 0.48 / 66.5 / 1.01 | 29.40 / 2.88 / 52.5 / 0.84 | 11.16 / 0.74 / 58.5 / 0.74 | 7.09 / −0.31 / 68.5 / 0.73 | 18.00 / −0.30 / 115 / 4.6 | 0.67 / 0.16 / 33 / 0.32 |
| GPG-CPU | 26.36 / −0.58 / 39.5 / 562 | 16.56 / 1.25 / 42 / 437 | 6.27 / 0.58 / 38.5 / 330 | 2.35 / 0.03 / 40 / 354 | 12.16 / 0.43 / 35.5 / 1,911 | 0.47 / 0.15 / 37.5 / 309 |
| SB-LS | 20.07 / 0.68 / 400.5 / 190 | 15.67 / 1.27 / 319.5 / 155 | 3.71 / 0.57 / 288.5 / 115 | 0.90 / 0.08 / 311 / 117 | 10.48 / 0.41 / 299 / 500 | 0.42 / 0.19 / 276.5 / 63 |
| BASE-TLS-100K | 29.68 / 2.73 / 157.5 / 7,045 | 21.35 / 3.81 / 128.5 / 5,089 | 3.86 / 0.42 / 102 / 4,228 | 1.11 / 0.10 / 87 / 4,101 | 7.26 / 1.13 / 165 / 23,080 | 0.92 / 0.06 / 46.5 / 2,290 |
| GPG-100K | 39.98 / −0.14 / 34.5 / 2.8 | 22.04 / 0.40 / 35 / 2.2 | 11.02 / 0.58 / 35.5 / 1.9 | 7.13 / 0.03 / 38 / 1.9 | 15.05 / 0.22 / 39 / 7.5 | 0.72 / 0.18 / 33 / 1.5 |
| SB-LS-100K | 16.42 / 1.54 / 493.5 / 1,438 | 14.68 / 5.44 / 536 / 1,172 | 3.18 / 0.81 / 496.5 / 935 | 0.30 / 0.08 / 513.5 / 928 | 8.10 / 0.48 / 520.5 / 3,213 | 0.25 / 0.18 / 454.5 / 551 |

On Yac, GPG-SIZE is the same run as GPG-20K (height 4 on Yac, decision 7).

**Pooled medians (no Dow):**

| arm | test NMSE | gap | size | CPU s |
|---|---|---|---|---|
| BASE-TLS | 7.44 | 0.36 | 66.0 | 391 |
| GPG-20K | 13.74 | 0.24 | 34.0 | 0.42 |
| GPG-SIZE | 14.49 | 0.09 | 62.0 | 0.79 |
| GPG-CPU (system only) | 9.31 | 0.17 | 38.0 | 405 |
| SB-LS | 5.81 | 0.28 | 305.5 | 136 |
| BASE-TLS-100K | 5.54 | 0.48 | 117.0 | 4,783 |
| GPG-100K | 13.06 | 0.17 | 36.0 | 2.0 |
| SB-LS-100K | 5.34 | 0.62 | 503.0 | 1,099 |

GP-GOMEA has the smallest gap and the smallest programs. SB-LS-100K has the largest gap (0.62) and
programs near its `--maxsize 500` limit.

## Dow (20,000, descriptive)

| arm | ratio against BASE-TLS | pairs | median test NMSE (BASE-TLS 16.72) |
|---|---|---|---|
| GPG-20K | 2.328 | 0/10/0 | 39.09 |
| GPG-SIZE | 2.836 | 0/10/0 | 46.20 |
| GPG-CPU (system only) | 1.336 | 0/10/0 | 21.76 |
| SB-LS | 1.024 | 4/6/0 | 16.77 |

## Limits of the equal-evaluations unit

* **An evaluation is not the same unit in the two systems.** MOSES scores a reduced program from a
  knob template. GP-GOMEA scores a fixed template tree. BASE-TLS also does not charge a repeated
  genotype (`--gomea-genotype-memo 1`). For SB, the library build, the backpropagation and the
  library search do not count as evaluations.
* **GP-GOMEA used its standard settings:** population 64 with IMS 4_1, ERC, `+_*_p/`, height 4
  (GPG-SIZE: 5 or 6). No tuning.
* **SB used `+_*_aq`** (O1: `p/` has no inverse in the SB code) and `--maxsize 500`, population
  500. So the SB and GP-GOMEA arms differ in the division too.
* **The output fit differs.** Both C++ tools fit a + b·f. BASE-TLS fits one weight to each term.
  A GP-GOMEA "worse" does not separate the search from the fit.
* **Validation rows.** BASE-TLS picks its program on `val.csv`. The C++ tools hold out their own
  random rows of trainval. SB has one elitist, so its validation rows pick nothing.
* **Partners ran in round 16**, at another time. This affects the CPU ratios most.
* The MOSES-style size of the C++ programs is an approximation.

## A Python GP-GOMEA-style engine exists (agent note; the user decides)

* The repo has a Python GP-GOMEA-style template engine: `pymoses/gomea/standalone/` (round 15,
  phase 1bj). It is not a port of GP-GOMEA. It uses `+ - * aq`, no constants, linear scaling and
  no IMS.
* It reproduced the C++ result "LT-B beats RT on training error" on the template (round 15: 0.956,
  87 of 100 pairs, 10 of 10 data sets).
* So a Python-against-Python CPU comparison with this engine is possible. It was not done.

## Run health

* **Runs:** 15 of 15 probe runs ok; 270 of 270 GP-GOMEA runs ok; 130 of 130 SB runs ok; 0 failed.
  No run has a test NMSE above 100. All 400 partner pairs are ok.
* **Times (UTC):** round20 2026-12-11 11:34–13:39 (probe 0.72 h, S0 1.36 h); round20b 13:39–15:03
  (phase 1bp GP-GOMEA part 1.40 h); round20c 15:03 to 2026-12-12 04:42 (13.65 h active). W 11 for
  the GP-GOMEA manifests. Pod: cgroup limit 65,536 MB, CPU quota 12.
* **New CPU** (from `runs.csv`, Dow included): about 39 CPU-h. GPG-CPU 10.9 and SB-LS-100K 23.2
  CPU-h without Dow.
* **Gate (A1 step, `a1.json`):** items 1–4, 6–9 pass. No gate item failed (`gate_failed: []`).
  GPG-CPU wall time 1.00 to 1.05 T (probe). GP-GOMEA peak RSS 22 to 1,549 MB, at most 26 % of the
  limit. GPG-SIZE on Con: size 62 (range 43.6–97.5). The A1 step read no NMSE value.
* **A1 values, set by code (amendment A0), no fallback:**

| manifest | rule | MB | W | wall cap |
|---|---|---|---|---|
| `gp-sb1-small.json` | Air peak 3,143 MB ≤ 3,500 MB | 8,192 | 7 | 36,000 s (provisional) |
| `gp-sb2-small-100K.json` | sb1 value; growth k: Air −0.20, Tow 0.60 (not faster) | 8,192 | 7 | 36,000 s (provisional) |
| `gp-sb3-Air.json` | pick(3 × 3,143 MB) | 12,288 | 4 | 36,000 s (provisional) |
| `gp-sb4-Tow.json` | pick(3 × 10,573 MB) | 32,768 | 1 | 172,800 s (provisional) |

  The probe peaks: Air 3,143 MB, Tow 10,573 MB (SB-LS, 20,000, split 81). Each wall cap stayed at
  its provisional value; the ceiling did not apply.
* **D1 check (`rdodiag-check.json`): ok.** For Con and Yac (old split 1), the stock build and D1
  give the same final program, the same evaluation counts and the same node count. The D1 binary
  hash matches its build record.
* **The NaN gap (O2), from `rdo_diag` of the 2 D1 runs:**

| data set | `rdo_calls` | `lib_query_nonfinite` share | `const_inserts_after_inf` share | `rdo_impossible` |
|---|---|---|---|---|
| Con | 19,500 | 0.0 % (0) | 8.7 % (1,688) | 2,168 |
| Yac | 19,500 | 0.0 % (0) | 13.7 % (2,662) | 661 |

  The NaN gap did not act in these 2 runs: no query mean was NaN or inf. Every constant insert came
  after a library search with distance infinity, so from another cause (for example a depth near
  the height limit). These counts describe 2 probe runs only, not the main runs.
* **S0 pytest failed because the server `/tmp` was full.** round20: 148 failed, 11,229 passed, 17
  skipped, 16 errors. 163 of the 164 failures and errors say "No space left on device". The other
  one is the toolchain-drift test (it also failed in round 19). round20b (limited S0): 10 failed,
  122 passed; all 10 say "No space left on device". The runs are not affected: the run summaries
  are complete and readable (400 of 400), and the repro check passed (4 of 4). The results are
  valid. Later rounds added a disk check before the start (round 22: 5 GB free in `/tmp`, 20 GB on
  the results volume).

## Deviations from the plan

* Amendment A0 (before any result): an automatic A1 step and one chain round20 → round20b →
  round20c → round21. No person acted between the plans.
* The fourth plan of the A1 table (Tow alone) was not used.

## What the agent proposes (the user decides)

1. **Record the answer to the user's question:** at equal evaluations, BASE-TLS is more accurate
   than C++ GP-GOMEA at both budgets, with programs about twice as large. SB-LS is more accurate
   than BASE-TLS, with programs 4–5 times as large.
2. **Do not read GPG-CPU as an algorithm result.** Keep it as a note on throughput: C++ against
   Python.
3. **If an equal-CPU algorithm comparison matters,** run it Python against Python with the
   standalone template engine (`pymoses/gomea/standalone/`). This needs its own pre-registration.
4. **SB stays a reference point.** Its accuracy comes with programs of 300–500 nodes and the
   largest gap at 100,000. That conflicts with the user's accuracy-size rule.

## Origin of the items

| item | origin |
|---|---|
| The question "competitive with GP GOMEA or semantic backpropagation?" and the GP-GOMEA test | The user (2026-12-10) |
| SB as a competitor only, not a MOSES operator | The user (2026-12-10) |
| Decisions 1–11, O1 and O2 of the pre-registration | The user (2026-12-10) |
| GPG-SIZE and GPG-CPU as arms | Agent proposals; heights and the 20,000 level: the user (decisions 7, 8) |
| The SB-LS settings (`--maxsize 500`, population 500) | The paper (GECCO 2019, Table 1), with user decisions 4 and 6 |
| `+_*_aq` for SB (O1) | Agent finding from the source; the user approved |
| The D1 build and the NaN-gap count (O2) | Agent finding from the source; the user approved |
| Amendment A0 (automatic A1, one chain) | The user (2026-12-11); the exact rules: agent |
| Equal evaluations as the algorithm comparison; GPG-CPU as a system comparison only | The user (2026-12-15: "Comparing python with C++ isn't fair.") |
| The note on a Python-against-Python CPU comparison with the standalone engine | Agent (post hoc; not tested) |
| Proposals 1–4 above | Agent (post hoc) |

## User decisions

* 2026-12-15: equal evaluations is the algorithm comparison; GPG-CPU is a system comparison only.
