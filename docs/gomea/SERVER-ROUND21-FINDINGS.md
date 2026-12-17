# Server round 21 (level A): findings (2026-12-17)

**Pre-registration:** `SERVER-ROUND21-PREREGISTRATION.md` (approved 2026-12-10, amendment A1
approved 2026-12-11, before any result; on branch `build/round21-on-20`, also on
`build/round22-rt`).
**Results:** one bundle in the MOSES folder, next to the repo:
`bundle-final-20261213T032334Z.tar.gz`, SHA-256
`0b2194c5956766179561de95d9e60442ae658df2f9857682563159cdf588e2ea`. Unpacked in
`pyMoses-suite-tmp/round21/server/b21/`.
**Code:** `e58e8ee` (git HEAD of the server checkout, `dirty: False`). **Plan:** `round21`
(`tools/server/plan21.json`), phase `phase1bq`, state `server-run21/`. **Decisions:**
`APPROVALS.md`. **Final report:** `b21/gomea-results/server-run21/round21-report-stage2/`.

"Error" is the pre-registered metric e. Boolean: the wrong rows of the deme's best program (maj5 of
32 rows, mux11 of 2,048). Con: the training NMSE (`first_train_nmse`, × 100 as the runner reports
it). The Boolean ratios use e + 1. "Pairs" is lower / ties / higher: "lower" means that d < 0. G is
exp(mean d) over the finished pairs (amendment A1). A verdict needs Holm p < 0.025, G ≤ 0.9 or
G ≥ 1.111, and the sign of mean d equal to the direction of the signed-rank statistic.

## Why this round was run

* **The user's question (2026-12-10):** "Can we see if larger population increases the accuracy of
  linkage learning? How can we test that theory fairly now?"
* **Level A (the coordinator's proposal, approved by the user on 2026-12-10):** one frozen deme,
  LT-B against the random tree (RT), N = 16, 256 and 1,024, the same evaluation budget for each N.
* **The reason for a fixed budget (agent analysis of phase 1h):** in phase 1h, LT-B beat RT only at
  N = 1,024. But a run at N = 1,024 used about 100 times more evaluations than a run at N = 16. So
  phase 1h could not separate the effect of N from the effect of the budget.
* **The decision rule (pre-registered):** level B (the full MOSES loop with larger demes) runs only
  for a problem where the LT-B gain over RT "grows" with N. The user decides.

## What ran

| item | value |
|---|---|
| Arms (6 per problem) | LTB-N16, RT-N16, LTB-N256, RT-N256, LTB-N1024, RT-N1024 |
| Deme | one frozen deme (`-e <exemplar> -g 1`), `--gomea-restarts 100000`, genotype memo on |
| Budget | B = 100,000 evaluations for every arm (memo hits are free) |
| maj5 | phase 1h fixtures `maj5-x0` to `x3`, seeds 21001–21010: 40 pairs, 240 runs |
| mux11 | 4 new fixtures (capture seeds 911 and 912), seeds 21001–21003: 12 pairs, 72 runs |
| Con | 1 new fixture per split 81–90 (capture seeds 981–990): 10 pairs, 60 runs |
| Runs | 372 of 372 `ok`; 0 failed; 0 failed pairs in every contrast |
| Extension | none: no problem had a Holm p in [0.025, 0.25) |

* **Fixtures (`round21/fixtures.json`).** The capture step made 4 mux11 fixtures from seeds 911 and
  912 (wrong rows of the exemplar: x0 448, x1 128, x2 432, x3 224). `mux11-x3` is index 3 of seed
  912, because that capture has no index 6 (the "else the last" rule). Every Con split got one
  fixture and one extension fixture.
* **Pairing check:** 186 (problem, fixture, seed, N) groups compared. The initial population is the
  same for LT-B and RT in all 186 groups. Restart digests: 0 mismatches, 0 missing.

## Summary

1. **Primary, maj5: "grows".** At a fixed budget, the LT-B/RT error ratio at N = 1,024 is lower
   than at N = 16: G 0.737, Holm p 0.00521, 19 lower / 15 ties / 6 higher of 40 pairs.
2. **Primary, mux11 and Con: "tie".** mux11 G 1.016 (Holm p 1.0). Con G 0.963 (Holm p 0.262).
3. **Secondary S1 (LT-B against RT at each N): "tie" in all 9 contrasts.** The largest effects are
   on maj5: G 1.129 at N = 16 (RT a little better) and G 0.832 at N = 1,024 (LT-B a little
   better). Neither passes Holm (0.388 and 0.163).
4. **The maj5 interaction comes from both ends.** At N = 16, RT solved 17 of 40 and LT-B 10. At
   N = 1,024, LT-B solved 26 of 40 and RT 16 (descriptive).
5. **A larger N did not make the error lower, except for LT-B on maj5** (S3, descriptive). On mux11
   and Con, N = 1,024 was worse than N = 16 for both FOS.
6. **At N = 1,024, mux11 and Con learned few linkage models.** The median run had 1 (mux11) or 2
   (Con) GOMEA generations in the full budget. So their "tie" tests little linkage learning.
7. **The report proposed level B for maj5. The user approved it (round 22b).**

## Primary contrasts (interaction, Holm across 3)

d = log(ẽ(LTB-N1024) / ẽ(RT-N1024)) − log(ẽ(LTB-N16) / ẽ(RT-N16)) per pair.

| problem | pairs (finished) | lower / ties / higher | mean d | G | p | Holm p | verdict |
|---|---|---|---|---|---|---|---|
| maj5 | 40 (40) | 19 / 15 / 6 | −0.305 | 0.737 | 0.00174 | 0.00521 | grows |
| mux11 | 12 (12) | 6 / 2 / 4 | 0.0163 | 1.016 | 1.0 | 1.0 | tie |
| Con | 10 (10) | 8 / 0 / 2 | −0.0379 | 0.963 | 0.131 | 0.262 | tie |

* The median d is 0.0 on maj5 (15 tied pairs). This is why the pre-registration uses the mean.
* Con: 8 of 10 pairs are lower, but G is 0.963 (under the 10 % effect) and Holm p is 0.262. Holm
  p is a little above the upper limit of the extension window (0.25), so Con got no extension.
* Stage 2 (`round21-report-stage2/`) has the same values as stage 1. Only the `stage` field
  changes, because no problem was extended.

## Secondary S1: LT-B against RT at each N (Holm across 9)

Effect: log(ẽ_LTB / ẽ_RT) per pair. G < 1 means that LT-B has the lower error.

| problem | N | lower / ties / higher | G | p | Holm p | verdict |
|---|---|---|---|---|---|---|
| maj5 | 16 | 4 / 25 / 11 | 1.129 | 0.0554 | 0.388 | tie |
| maj5 | 256 | 7 / 26 / 7 | 0.993 | 1.0 | 1.0 | tie |
| maj5 | 1,024 | 13 / 24 / 3 | 0.832 | 0.0181 | 0.163 | tie |
| mux11 | 16 | 3 / 5 / 4 | 1.013 | 0.813 | 1.0 | tie |
| mux11 | 256 | 2 / 7 / 3 | 0.989 | 1.0 | 1.0 | tie |
| mux11 | 1,024 | 6 / 3 / 3 | 1.030 | 1.0 | 1.0 | tie |
| Con | 16 | 1 / 0 / 9 | 1.048 | 0.0273 | 0.219 | tie |
| Con | 256 | 4 / 0 / 6 | 1.003 | 0.846 | 1.0 | tie |
| Con | 1,024 | 4 / 0 / 6 | 1.009 | 0.557 | 1.0 | tie |

## Secondary S2: the improvement rate (Holm across 9)

The share of evaluated GOM trials that improve, per run, over all generations and restarts. The
pre-registration gives a test and Holm for S2, but no verdict label. So the table gives the
direction and the Holm p only.

| problem | N | median rate LT-B | median rate RT | mean difference (LT-B − RT) | Holm p |
|---|---|---|---|---|---|
| maj5 | 16 | 0.0481 | 0.0376 | 0.0119 | 3.3e-7 |
| maj5 | 256 | 0.0512 | 0.0411 | 0.0107 | 1.1e-6 |
| maj5 | 1,024 | 0.0451 | 0.0408 | 0.00564 | 1.3e-4 |
| mux11 | 16 | 0.0492 | 0.0375 | 0.0113 | 0.00293 |
| mux11 | 256 | 0.0402 | 0.0361 | 0.00707 | 0.185 |
| mux11 | 1,024 | 0.0352 | 0.0355 | 0.000916 | 0.380 |
| Con | 16 | 0.142 | 0.0661 | 0.0767 | 0.00977 |
| Con | 256 | 0.0836 | 0.108 | −0.0274 | 0.00977 |
| Con | 1,024 | 0.143 | 0.157 | −0.0104 | 0.0586 |

* LT-B has a higher improvement rate than RT on maj5 at every N. It is also higher on mux11 and Con
  at N = 16. On Con at N = 256, RT has the higher rate.
* **A higher improvement rate did not give a lower error.** On maj5 at N = 16, LT-B improved more
  often than RT, but RT solved more runs (17 against 10).

## Secondary S3: N within each FOS (descriptive, no Holm, no verdict)

Effect: log(ẽ at N = 1,024 / ẽ at N = 16) per pair. G < 1 means that N = 1,024 has the lower error.

| problem | FOS | G (1,024 over 16) | p |
|---|---|---|---|
| maj5 | LT-B | 0.743 | 7.2e-5 |
| maj5 | RT | 1.007 | 0.951 |
| mux11 | LT-B | 3.43 | 0.0137 |
| mux11 | RT | 3.37 | 0.0186 |
| Con | LT-B | 1.101 | 0.00195 |
| Con | RT | 1.143 | 0.00195 |

The answer to the user's direct question at this budget: a larger N helped only LT-B on maj5. On
mux11 and Con, N = 1,024 was worse than N = 16 for both FOS.

## Per arm (S4, descriptive)

**Boolean.** Error = wrong rows. Generations = all GOMEA generations of the run, over all restarts.

| problem | arm | mean error | median error | solved | median size | median CPU s | median evaluations | median restarts | median generations |
|---|---|---|---|---|---|---|---|---|---|
| maj5 | LTB-N16 | 0.8 | 1 | 10 / 40 | 12 | 805 | 100,000 | 164.5 | 779.5 |
| maj5 | RT-N16 | 0.625 | 1 | 17 / 40 | 12 | 733 | 100,000 | 138 | 631.5 |
| maj5 | LTB-N256 | 0.55 | 1 | 19 / 40 | 12 | 719 | 100,000 | 10 | 60.5 |
| maj5 | RT-N256 | 0.55 | 1 | 18 / 40 | 12 | 701 | 100,000 | 8 | 49 |
| maj5 | LTB-N1024 | 0.35 | 0 | 26 / 40 | 12 | 447 | 52,956.5 | 0 | 3.5 |
| maj5 | RT-N1024 | 0.625 | 1 | 16 / 40 | 12 | 707 | 100,000 | 1 | 7 |
| mux11 | LTB-N16 | 91.3 | 64 | 3 / 12 | 26 | 1,709 | 100,000 | 34 | 244.5 |
| mux11 | RT-N16 | 88.3 | 64 | 3 / 12 | 27.5 | 1,469 | 100,000 | 27.5 | 201 |
| mux11 | LTB-N256 | 58.3 | 24 | 4 / 12 | 28 | 1,341 | 100,000 | 1 | 14 |
| mux11 | RT-N256 | 49.3 | 32 | 4 / 12 | 26.5 | 1,339 | 100,000 | 1 | 10.5 |
| mux11 | LTB-N1024 | 135.7 | 96 | 0 / 12 | 26 | 1,731 | 100,000 | 0 | 1 |
| mux11 | RT-N1024 | 136.7 | 88 | 0 / 12 | 25 | 1,863 | 100,000 | 0 | 1 |

* maj5 LTB-N1024: the median evaluations to the target is 52,556.5. Every other arm has a median of
  "not solved" (infinite).
* `aggregate.csv` writes the maj5 LTB-N1024 median error as `-0.0`. It is 0.

**Con.** Error = training NMSE (× 100). Size = node count plus `n_terms`. Gap = test − training.

| arm | mean error | median error | median test NMSE | median gap | median size | median CPU s | median restarts | median generations |
|---|---|---|---|---|---|---|---|---|
| LTB-N16 | 18.38 | 18.36 | 21.29 | 2.63 | 125.5 | 4,848 | 39.5 | 383.5 |
| RT-N16 | 17.55 | 17.32 | 21.54 | 3.28 | 126 | 4,833 | 18 | 224.5 |
| LTB-N256 | 18.01 | 18.03 | 20.57 | 2.35 | 121.5 | 4,350 | 0 | 6 |
| RT-N256 | 17.98 | 17.79 | 21.40 | 3.60 | 106 | 4,412 | 0 | 6 |
| LTB-N1024 | 20.20 | 20.26 | 22.72 | 2.02 | 89.5 | 4,526 | 0 | 2 |
| RT-N1024 | 20.06 | 20.23 | 23.34 | 2.96 | 90 | 4,558 | 0 | 2 |

Every Con run used the full 100,000 evaluations.

**Generations at N = 1,024 (from `runs.csv`, all runs):**

| problem | FOS | runs with 1 generation | runs with ≤ 2 generations | maximum |
|---|---|---|---|---|
| maj5 | LT-B | 11 of 40 | 14 of 40 | 19 |
| maj5 | RT | 5 of 40 | 8 of 40 | 13 |
| mux11 | LT-B | 8 of 12 | 9 of 12 | 11 |
| mux11 | RT | 10 of 12 | 11 of 12 | 7 |
| Con | LT-B | 2 of 10 | 10 of 10 | 2 |
| Con | RT | 2 of 10 | 10 of 10 | 2 |

**Per fixture (descriptive, from `per_fixture.csv`).** maj5 LTB-N1024 has the lowest mean error of
the 6 arms on 3 of 4 fixtures (x0, x2, x3); on x1, LTB-N256 solved 10 of 10. On mux11, `mux11-x3`
was solved in 3 of 3 runs by all 4 arms with N = 16 or 256, and in 0 of 3 by both N = 1,024 arms.

## What the result means

* **On maj5, at a fixed budget, learned linkage gains more over RT at N = 1,024 than at N = 16.**
  This is the pre-registered result. It agrees with phase 1h, now with the budget held fixed.
* **The gain is relative, not a gain at each N.** S1 has no significant LT-B advantage at any N.
  The interaction comes from RT a little better at N = 16 and LT-B a little better at N = 1,024.
* **mux11 and Con show no growth.** But at N = 1,024 they had 1 or 2 generations in the median
  run. This is the risk that the pre-registration named ("fewer than about 3 generations at
  N = 1,024"). So for mux11 and Con the round tested N = 1,024 with almost no linkage learning.
* **A larger population alone did not lower the error at this budget**, except for LT-B on maj5.

## What the result does not show

* It does not show that a larger N helps in the full MOSES loop. Level A used one frozen deme.
  Round 22b (level B) tests the full loop on maj5.
* It does not show "no growth" on mux11 and Con. A "tie" with 12 and 10 pairs means "no growth
  shown". The few generations at N = 1,024 also limit the test.
* It does not show that LT-B is better than RT at any single N (S1: all ties).
* The numbers are not comparable with phase 1h one by one. Phase 1h had no memo, no restarts and
  no fixed budget.
* The ant (action) problem is not in pyMoses, so the round says nothing about it.

## Decisions that followed

* **Level B for maj5 = round 22b (phase `phase1bs`).** The user (2026-12-15): "Add the Level B for
  the maj5 in the next rounds of execution." Pre-registration:
  `SERVER-ROUND22B-PREREGISTRATION.md`. Its findings are in a separate document.
* **RT in the continuous domain = round 22 (phase `phase1br`).** The user (2026-12-15): "I meant RT
  in place of LT-B in the full BASE-TLS loop and see it's effect." Pre-registration:
  `SERVER-ROUND22-PREREGISTRATION.md`. Its findings are in a separate document.
* After rounds 22 and 22b, RT in BASE-TLS is an open decision (`APPROVALS.md`, 2026-12-17;
  `ROADMAP.md`, "Where we are"). BASE-TLS keeps `--gomea-fos lt-b`.
* No default and no base setting changed because of round 21.

## Run health

* **Runs:** 372 of 372 `ok`, 0 failed, 0 runs not ok. Pairing: 186 of 186 groups match.
* **Times (UTC):** the chain from round20c started the round on 2026-12-12 04:42. S0 04:42–06:03
  (1.36 h), capture 06:03–06:27 (0.39 h), phase 1bq 06:27 to 2026-12-13 03:23 (20.93 h, W 11; W 7
  for `sr.json`). The bundle was made on 2026-12-13 03:23:34.
* **CPU (sum of `cpu` in `runs.csv`):** 159.8 CPU-h (maj5 40.7, mux11 31.2, Con 87.9). The
  pre-registration estimate was 430–990 CPU-h.
* **Server:** host `jupyter-yderese`, cgroup limit 65,536 MB, CPU quota 12, Python 3.14.8.
* **Repro check (S0):** 4 of 4 match.
* **S0 pytest failed because the server `/tmp` was full.** pytest stopped after 7.71 s with an
  `INTERNALERROR` ("OSError: [Errno 28] No space left on device"). Only 3,345 tests ran: 3,323
  passed, 18 failed, 1 error, 3 skipped (the summary line says "19 failed"). All 19 failures and
  errors in `pytest.xml` say "No space left on device". This is the same fault as in rounds 15 and
  20. The runs are not affected: all 372 summaries are complete, and the repro check passed. The
  results are valid. Round 22 added a disk check before the start.
* **The extension step:** `round-summary.md` lists `phase1bq-ext` as "skipped" with the note "did
  the choice step fail?". The choice step did not fail. Stage 1 gave `extend: []`, so no extension
  configuration was written. The note is misleading, not a fault.
* **The phase verdict table in `round-summary.md` is empty.** This is correct: the phase spec has
  no contrasts, and the verdicts come from `round21_report.py` only.

## Deviations from the plan

* None in the design. No problem was extended, as the rule required.
* The S0 pytest did not run the full suite (the `/tmp` fault above).

## Notes on the files

* The Boolean run directories are in `gomea-results/1/` (`phase1bq-maj5-c5df423dc9c3`, 240 runs;
  `phase1bq-mux11-2356db3736c1`, 72 runs), not under `gomea-results/phase1bq/`. The Con runs are
  in `gomea-results/phase1bq/phase1bq-sr/`. The report read all 372 runs. The folder name `1` is
  not explained in the plan; it looks like an output path quirk of the Boolean runner.
* The pre-registration says "median generations per run". The report column `median_generations`
  counts all generations of a run over all its restarts (maj5 LTB-N16: 164.5 restarts, 779.5
  generations). This is the agent's reading of the numbers.

## Data provenance

| item | value |
|---|---|
| Bundle | `bundle-final-20261213T032334Z.tar.gz` |
| SHA-256 | `0b2194c5956766179561de95d9e60442ae658df2f9857682563159cdf588e2ea` |
| Unpacked | `pyMoses-suite-tmp/round21/server/b21/gomea-results/` |
| Code | `e58e8ee22fd2c77580895ca381f0e6ad0273a924` (`git-head.txt`; not dirty) |
| State | `server-run21/state.json`, `server-run21/round-summary.md` |
| Fixtures | `server-run21/round21/fixtures.json`, captures in `server-run21/round21/captures/` |
| Configurations | `server-run21/phase1bq/` (`bool.json`, `bool-mux11.json`, `sr.json`, `spec.json`) |
| Reports | `server-run21/round21-report-stage1/` and `-stage2/` (`verdict.json`, `primary.csv`, `secondary.csv`, `descriptive.csv`, `aggregate.csv`, `per_fixture.csv`, `pairing.csv`, `runs.csv`) |
| `verdict.json` (stage 1) SHA-256 | `ffba6460247eee4f53f9687a30df92102d0719a95333b881e0229bbfb98841b4` (same in the bundle and unpacked) |

## Origin of the items

| item | origin |
|---|---|
| The question: does a larger population make linkage learning better? | The user (2026-12-10) |
| Level A design, the interaction contrast, the level B rule | The coordinator's proposal, approved by the user (2026-12-10) |
| Restarts with a new population (`--gomea-restarts`) | Agent design (from GP-GOMEA), chosen by the user (C1) |
| Choices C2–C9 (error transform, budget, memo, fixtures, Con metric, N = 256, restart content) | Agent recommendations, decided by the user (2026-12-10) |
| The sizes (maj5 40, mux11 12, Con 10 pairs) | The user (C5) |
| Amendment A1 (G over finished pairs, sign rule, "undecided") | Review findings F1, R1, R2; the user's rule (2026-12-11) |
| Level B for maj5 (round 22b) | The user (2026-12-15) |
| RT in place of LT-B in BASE-TLS (round 22) | The user (2026-12-15) |
| The reading "few generations at N = 1,024 limit the mux11 and Con test" | Agent (post hoc) |
| The reading "the maj5 interaction comes from both ends" | Agent (post hoc, from S1 and the solved counts) |
