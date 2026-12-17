# Server round 22b (level B for maj5): findings (2026-12-17)

**Pre-registration:** `SERVER-ROUND22B-PREREGISTRATION.md` (approved 2026-12-15; on branch
`build/round22-rt`). Phase `phase1bs`, plan `round22b`, chained after round 22.
**Results:** `bundle-final-20261216T083313Z.tar.gz` in the MOSES folder, next to the repo. SHA-256
`bf07690cc00ab13ecc2f9ce67e406b2ef53fcc5852aea41afed7bb069cadc798`. Unpacked in
`pyMoses-suite-tmp/round22b/server/b22b/`.
**Code:** plan and report at `bcedaf3` (server HEAD, clean tree); manifest code commit `523eaf8`
(`pymoses` as for the 14 other Boolean manifests). **Decisions:** `APPROVALS.md`, `ROADMAP.md`.
**Report:** `b22b/gomea-results/server-run22b/round22b-report/` (`verdict.json`, `primary.csv`,
`secondary.csv`, `descriptive.csv`, `aggregate.csv`, `runs.csv`).

The error e is the number of wrong rows (of 32) of the best program of a run; ẽ = e + 1. "Pairs"
is lower / ties / higher of 40 seeds. "Lower" means that the first arm has the lower ẽ. G =
exp(mean d); below 1 means that LT-B (or the first arm) has the lower error. A verdict needs Holm
p < 0.025, G ≤ 0.9 or ≥ 1.111, and the same sign of the signed-rank statistic.

## Why this round was run

* **The origin is round 21 (level A, one frozen deme, 100,000 evaluations).** On maj5 the
  interaction "grows": G 0.737, Holm p 0.005. At N = 1,024, LT-B solved 26 of 40 and RT 16 of 40
  (G 0.832, p 0.018, "tie"). The round 21 rule then proposed level B for maj5 only.
* **Level B = the full MOSES loop** (round 21 pre-registration, the coordinator's proposal,
  approved 2026-12-10). In the full loop the exemplar changes from deme to deme, and the demes
  share the budget. So a large N gives fewer demes.
* **The user's request (2026-12-15):** "Add the Level B for the maj5 in the next rounds of
  execution."
* **The design** (arms, budget, metric, D1–D9) was an agent proposal. The user decided D1–D9
  on 2026-12-15 ("Go with your recommendations"), with D3 = 300,000 evaluations and D7 = the two
  reference arms.
* **When:** chained right after round 22 (BASE-TLS-RT on regression), with no human step (D9).

**Questions:** (1) Does the level A interaction survive in the full loop? (2) At N = 1,024, is
LT-B better than RT? (3) How do N and the FOS change solved runs, evaluations, demes and CPU?

## What ran

* **Problem:** maj5 (32 rows). **Budget:** `-m 300000`, no time limit, wall cap 43,200 s.
* **Seeds:** 22001–22040 (40 pairs). All 8 arms of a seed use the same MOSES seed.
* **Arms (8 × 40 = 320 runs):**

| arm | FOS | population | role |
|---|---|---|---|
| LTB-N16, RT-N16 | LT-B, RT | fixed 16 | P1, S1 |
| LTB-N256, RT-N256 | LT-B, RT | fixed 256 | S1 |
| LTB-N1024, RT-N1024 | LT-B, RT | fixed 1,024 | P1, P2 |
| LTB-DYN, RT-DYN | LT-B, RT | dynamic (`--hc-fraction-of-nn 0.05`; median 100) | reference, descriptive only |

* **Argv:** the round 12 Boolean base (`phase1bg/bool.json`) with `--gomea-pop-size N` and
  `--gomea-trace 1`. LT-B and RT of the same N differ only in `--gomea-fos`.
* **Run health:** 320 of 320 runs ok, 0 failed (`state.json`: `runs_ok` 320, `runs_failed` 0).
  Every pair is finished in every contrast. No "undecided" rule applied.
* **Time:** 2026-12-16 04:05:32Z to 08:33:12Z UTC, 4.46 h active, W 11. The new CPU was 46.3
  CPU-h (sum of `runs.csv`). The estimate was 150–380 CPU-h and 14–35 h. Most runs solve maj5
  and stop early, so the real cost was much lower.
* **Environment:** `jupyter-yderese`, cgroup limit 65,536 MB, CPU quota 12. No S0 in this plan
  (round 22 ran it on the same commit).

## Summary

1. **Both primary contrasts are "tie"** (P1 and P2: G 0.871, p 0.1338, Holm p 0.2676).
2. **P1 is the same contrast as P2 here.** At N = 16 both FOS solve all 40 seeds, so the N = 16
   term of the interaction is 0 for each seed.
3. **At N = 1,024, LT-B solves more runs than RT (30 against 22 of 40).** The direction agrees
   with round 21, but the test does not reach significance.
4. **A large N is worse in the full loop.** N = 1,024 solves fewer runs than N = 16 for both FOS
   (descriptive). It has only a median of 3 to 3.5 demes per run.
5. **At N = 16, N = 256 and with the dynamic population, LT-B and RT tie.** All runs but one
   (RT-N256, seed 22040) solve.

## Primary contrasts P (Holm across 2, pre-registered)

| contrast | pairs | lower / ties / higher | G | p | Holm p | verdict |
|---|---|---|---|---|---|---|
| P1 interaction (N = 1,024 against N = 16) | 40 | 15 / 18 / 7 | 0.871 | 0.1338 | 0.2676 | tie |
| P2 LT-B against RT at N = 1,024 | 40 | 15 / 18 / 7 | 0.871 | 0.1338 | 0.2676 | tie |

**Why P1 equals P2.** P1 is d = log(ẽ(LTB-N1024) / ẽ(RT-N1024)) − log(ẽ(LTB-N16) / ẽ(RT-N16)).
At N = 16 all 40 runs of each FOS solve (e = 0, ẽ = 1). So the second term is log(1 / 1) = 0 for
each seed, and the P1 d is the P2 d. The two tests then give the same p. This is not an error in
the report. It means that this round has no separate test of the interaction.

**The pairs of P2.** In 15 seeds both arms solve and in 3 seeds (22001, 22024, 22036) both fail;
these are the 18 ties. In 15 seeds only LT-B solves (lower). In 7 seeds only RT solves (higher).
Each unsolved run has exactly 1 wrong row of 32. So each d is 0 or ±log 2.

G 0.871 is below 0.9, so the effect-size part of the rule is met. Only the p value fails.

## Secondary contrasts S1 (Holm across 2, pre-registered)

| contrast | pairs | lower / ties / higher | G | p | Holm p | verdict |
|---|---|---|---|---|---|---|
| LT-B against RT at N = 16 | 40 | 0 / 40 / 0 | 1.000 | 1.0 | 1.0 | tie |
| LT-B against RT at N = 256 | 40 | 1 / 39 / 0 | 0.983 | 1.0 | 1.0 | tie |

The one non-tie pair at N = 256 is seed 22040: RT-N256 did not solve it.

## Descriptive contrasts (raw p, no verdict)

| contrast | lower / ties / higher | G | raw p |
|---|---|---|---|
| S3 LTB-N1024 against LTB-N16 | 0 / 30 / 10 | 1.189 | 0.00195 |
| S3 RT-N1024 against RT-N16 | 0 / 22 / 18 | 1.366 | 7.63e-6 |
| R LTB-DYN against RT-DYN | 0 / 40 / 0 | 1.000 | 1.0 |
| R LTB-N1024 against LTB-DYN | 0 / 30 / 10 | 1.189 | 0.00195 |
| R RT-N1024 against RT-DYN | 0 / 22 / 18 | 1.366 | 7.63e-6 |

The R rows against the dynamic arms equal the S3 rows. The reason: the N = 16 arms and the DYN
arms all solve, so both partners have ẽ = 1 in every seed.

## Per arm (descriptive; `aggregate.csv` and `phase1bs/report-stage1/aggregate.csv`)

| arm | solved of 40 | median demes | median evals used | median evals to target | median CPU s | median CPU s / eval | median size | CPU-h (sum) |
|---|---|---|---|---|---|---|---|---|
| LTB-N16 | 40 | 28 | 22,551 | 22,429.5 | 133 | 0.00619 | 13 | 2.67 |
| RT-N16 | 40 | 22 | 18,445 | 18,423.5 | 99.7 | 0.00534 | 12 | 1.91 |
| LTB-N256 | 40 | 6.5 | 61,276.5 | 61,260.5 | 249 | 0.00400 | 14 | 4.37 |
| RT-N256 | 39 | 8 | 108,219 | 108,191 | 434 | 0.00430 | 12 | 6.47 |
| LTB-N1024 | 30 | 3.5 | 227,906.5 | 225,023.5 | 1,009 | 0.00456 | 15 | 11.97 |
| RT-N1024 | 22 | 3 | 296,167 | 293,009 | 1,237 | 0.00442 | 12 | 12.98 |
| LTB-DYN | 40 | 8 | 33,551 | 32,677 | 138 | 0.00409 | 14 | 2.49 |
| RT-DYN | 40 | 13 | 54,619 | 54,583 | 242 | 0.00437 | 12 | 3.48 |

* "Evals to target" counts an unsolved run as infinite in the median. Over the solved runs only,
  the medians are 205,226 (LTB-N1024), 228,207 (RT-N1024) and 107,572 (RT-N256).
* **Why N = 1,024 fails:** a run has only about 3 demes. The share of demes that end at the
  global budget is 7.1 % (LTB-N1024) and 14.6 % (RT-N1024). At N = 16 no deme ends there.
* **Deme ends at N = 16:** about half "converged" (49.7 % LT-B, 46.8 % RT). At N = 256, 1,024
  and dynamic, most demes end by stagnation (70.8 % to 87.5 %).
* **Improvement rate** (median of runs): LT-B 0.044–0.050, RT 0.036–0.039 at every N.
* **CPU per evaluation** is near 0.004–0.006 s for all arms. So the CPU differences come from the
  evaluations used, not from the FOS.
* **With the dynamic population, LT-B is faster than RT on maj5:** median 32,677 against 54,583
  evaluations to target and 138 against 242 CPU s. This is descriptive only; there is no test.
* **At N = 16, RT is a little faster than LT-B** (18,423.5 against 22,429.5 evaluations to
  target). Descriptive only.

## What the result means

* **Learned linkage (LT-B) helps only at a large N, and the help is not significant.** At
  N = 1,024 LT-B solves 30 of 40 and RT 22 of 40 (Holm p 0.2676).
* **A large N is the wrong setting in the full loop at this budget.** N = 1,024 solves fewer
  runs than N = 16, N = 256 or the dynamic population, for both FOS. The cause is the small
  number of demes.
* **With the current base (dynamic population), LT-B and RT tie on the error.** All 80 runs
  solve.
* **The pre-registered outcome is "Both tie".** The table of the pre-registration proposes: "The
  level A gain does not survive in the full loop at this budget. Stop the N line for maj5." The
  user decides.

## What it does not show

* **It does not show "no effect".** A tie means "no effect shown". The direction at N = 1,024
  agrees with round 21 (round 21: 26 against 16 solved, G 0.832; here: 30 against 22, G 0.871).
* **It has no separate test of the interaction (P1).** The N = 16 arms are at the ceiling.
* **It covers one problem (maj5) and one budget (300,000).** It says nothing about regression or
  about BASE-TLS. Round 22 tested RT in BASE-TLS on regression.
* **The descriptive speed results (DYN, N = 16) are not tests.** They have no p value and no
  verdict.
* **Only maj5 went to level B.** mux11 and Con were "tie" at level A and did not run here.

## Decisions that followed

* **2026-12-17, the user:** "We should think about using RT and put that as a decision somewhere
  but for the profiling we should stick with how things are still defined."
* So RT in place of LT-B is an **open decision**. It is recorded in `ROADMAP.md` ("Where we
  are", the row "RT in place of LT-B in BASE-TLS") and in `APPROVALS.md` ("Rounds 22 and 22b
  results; RT is an open decision"). RT is not adopted.
* BASE-TLS keeps `--gomea-fos lt-b`. Round 23 profiles BASE-TLS with LT-B.
* The two inputs to this decision: round 22 (RT in BASE-TLS on regression: CPU 0.85×, test NMSE
  ties) and this round (maj5: LT-B and RT tie). Round 22 has its own findings document.
* No decision on the "stop the N line for maj5" proposal is recorded yet.

## Unclear items in the files

* **Generations.** `round22b-report/aggregate.csv` gives a median of 1.0 generations for every
  arm. `phase1bs/report-stage1/aggregate.csv` gives a median of 5 to 6 generations per deme. The
  `generations` column of `runs.csv` probably counts the generations of one deme (for example the
  last), not of the run. This document does not use the 1.0 value.
* **`median_restarts`** is empty in `aggregate.csv`. This is expected: the full loop uses no
  `--gomea-restarts`.
* **`round-summary.md`** has an empty "Verdicts (contrasts.csv)" table. The phase report had a
  descriptive spec only. The verdicts are in `round22b-report/`.
* **The estimate** (150–380 CPU-h) was much larger than the real cost (46.3 CPU-h). This has no
  effect on the results.

## Data provenance

| item | value |
|---|---|
| bundle | `MOSES/bundle-final-20261216T083313Z.tar.gz` |
| SHA-256 | `bf07690cc00ab13ecc2f9ce67e406b2ef53fcc5852aea41afed7bb069cadc798` |
| bundled | 2026-12-16T08:33:13Z (`gomea-results/git-head.txt`) |
| server HEAD (plan, report) | `bcedaf32a3a402a838d2e66b9f849cbf32878565`, dirty: False |
| manifest code commit | `523eaf8e38a05be9e67084f6fd7aaa31ccc41b4f` |
| unpacked | `pyMoses-suite-tmp/round22b/server/b22b/gomea-results/` |
| state | `server-run22b/state.json`, `server-run22b/round-summary.md` |
| report | `server-run22b/round22b-report/` (from `tools/gomea/round22b_report.py`) |
| phase report | `phase1bs/report-stage1/` (`aggregate.csv`, `contrasts.csv`, `verdict.json`) |
| run folders | `1/phase1bs-maj5-85f7531cebfb/runs/` (320 runs) |
| manifest | `configs/gomea/phase1bs/bool.json` |

## Origin of the items

| item | origin |
|---|---|
| Level B for maj5 | The user (2026-12-15), after the round 21 rule |
| Level B as the full MOSES loop | Round 21 pre-registration (the coordinator's proposal, approved 2026-12-10) |
| Arms, budget, metric, verdict rule (D1–D9) | Agent proposal; the user decided (2026-12-15) |
| 300,000 evaluations (D3) and the DYN reference arms (D7) | The user (2026-12-15), against the agent's first recommendation |
| The chain round 22 → round 22b (D9) | The coordinator (2026-12-15); the user approved |
| The explanation of P1 = P2 and the "unclear items" | Agent (post hoc, from the result files) |
| RT as an open decision | The user (2026-12-17) |
