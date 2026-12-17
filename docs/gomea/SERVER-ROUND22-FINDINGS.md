# Server round 22: findings (2026-12-17)

**Pre-registration:** `SERVER-ROUND22-PREREGISTRATION.md` (approved 2026-12-15; on branch
`build/round22-rt`). Phase `phase1br`, plan `round22` (`tools/server/plan22.json`).
**Results:** one bundle in the MOSES folder, next to the repo. Unpacked in
`pyMoses-suite-tmp/round22/server/b22/`. SHA-256:

* round22: `bundle-final-20261216T040531Z.tar.gz`,
  `28d3bf2c6f1f67aff4131e7213619529903b804f9396790652b82ea96952f60a`

**Code:** `bcedaf3` (branch `build/round22-rt`, clean tree, `git-head.txt` and `state.json`).
**Partners:** the round 16 BASE-TLS runs (same server, splits 81–90): BASE-TLS (20,000) and
BASE-TLS-100K (`phase1bk`). They did not run again. **Decisions:** `APPROVALS.md`.
**Report:** `b22/gomea-results/phase1br/report-stage1/` (`contrasts.csv`, `verdict.json`).

NMSE values are × 100. "Pairs" is the number of (data set, split) pairs where A is lower / where B
is lower / ties. "Ratio" is exp(median log ratio): below 1 means that A has the lower value. A is
the RT arm, B the BASE-TLS partner (LT-B). A verdict of "better" or "worse" needs Holm p < 0.025
and a ratio at least 10 % from 1 (≤ 0.9 or ≥ 1.111). **Dow is out of every verdict** (descriptive
only). Each family pools Air, Con, EnC, EnH, Tow and Yac (60 pairs). Every contrast has 60 of 60
pairs.

## Why this round was run

* **The user's question (2026-12-15):** "I meant RT in place of LT-B in the full BASE-TLS loop and
  see it's effect." So the round changes one value: `--gomea-fos rt` in place of `--gomea-fos
  lt-b`.
* **RT against LT-B measures what the learned linkage adds.** LT-B learns a linkage tree from the
  population of each generation. RT is a random tree of the same shape, with no statistics.
* **Earlier full-loop tests found ties** (1f, 1m, 1af, 1al, 1ay), but on mux11, Con and EnH only,
  and never with the BASE-TLS flags.
* **Round 21 (phase 1bq, server; `SERVER-ROUND21-FINDINGS.md`)** motivated the question. On
  one frozen deme, LT-B beat RT only on maj5 and only at a large N (the gain grew with N). mux11 and
  Con tied. BASE-TLS demes use the dynamic population, which is much smaller than N = 1,024.
* **Origin:** the question is the user's. The design (one change, two budgets, round 16 partners,
  the verdict rule) is the coordinator's proposal. The user approved it ("Go with your
  recommendations").
* The plan chained to round 22b (phase 1bs: level B for maj5, `SERVER-ROUND22B-FINDINGS.md`).

## What ran

| arm | budget | manifest | data sets | runs | partner (round 16) |
|---|---|---|---|---|---|
| BASE-TLS-RT | 20,000 | `sr.json` | Air, Con, EnC, EnH, Tow, Yac | 60 | BASE-TLS (`phase1bk-sr`) |
| BASE-TLS-RT | 20,000 | `sr-Dow.json` | Dow | 10 | BASE-TLS (`phase1bk-sr-Dow`) |
| BASE-TLS-RT-100K | 100,000 | `sr-100K.json` | Tow, Air, Con, EnC, EnH, Yac | 60 | BASE-TLS-100K (`phase1bk-sr-100K`) |

* The argv is the round 16 BASE-TLS argv with `--gomea-fos rt`. Nothing else changes.
* Splits 81–90; the seed is the split. One run per (data set, split, budget).
* **130 of 130 runs ok, 0 failed** (`state.json`: `runs_ok` 130, `runs_failed` 0). All 130
  partner summaries were found (`partners.json`: 130 found, 0 missing, 0 not ok).
* No run has a test NMSE above 100 (`nmse_above_100.csv` is empty). The highest is 43.02 (Air).
* Every run used its full budget (`evals` 20,000 or 100,000).

## Summary

1. **Test NMSE: RT ties LT-B at both budgets (pre-registered P).** The ratio is 1.048 at 20,000
   (Holm p 0.0024, 21 of 60 pairs lower) and 1.007 at 100,000 (Holm p 0.59, 30 of 60).
2. **The 20,000 tie is a tie by the effect rule, not by the p value.** RT is lower in only 21 of
   60 pairs, and Holm p is below 0.025. But the ratio 1.048 is under the 10 % effect threshold.
3. **RT uses less CPU at both budgets** (0.845 and 0.851, both "A better"). RT programs are smaller
   at 20,000 (0.861, "A better") and tie at 100,000 (1.000). Training NMSE ties at both budgets.
4. **The budget interaction is a tie** (0.971, Holm p 0.19).
5. **Per data set (descriptive), the 20,000 loss of RT is on EnH (1.64), Tow (1.36) and EnC
   (1.18).** At 100,000 these three are below 1 (0.915, 0.953, 0.990). Yac goes the other way
   (1.03, then 1.28).
6. **Run health:** 130 of 130 runs ok. S0 pytest failed because the server `/tmp` was full (175 of
   176 failures and errors). The repro check passed (4 of 4). The results are valid.

## Primary contrasts P (test NMSE, Holm across 2)

| arm | partner | budget | pairs | ratio | p | Holm p | verdict |
|---|---|---|---|---|---|---|---|
| BASE-TLS-RT | BASE-TLS | 20,000 | 21/39/0 | 1.048 | 0.0012 | 0.0024 | tie |
| BASE-TLS-RT-100K | BASE-TLS-100K | 100,000 | 30/30/0 | 1.007 | 0.59 | 0.59 | tie |

Pooled medians of test NMSE: BASE-TLS-RT 8.41, BASE-TLS 7.44; BASE-TLS-RT-100K 5.17,
BASE-TLS-100K 5.54.

## Secondary contrasts S (Holm across 7)

| contrast | metric | pairs | ratio | Holm p | verdict |
|---|---|---|---|---|---|
| RT vs BASE-TLS (20,000) | training NMSE | 20/40/0 | 1.050 | 0.0036 | tie |
| RT-100K vs BASE-TLS-100K | training NMSE | 32/28/0 | 0.990 | 1.0 | tie |
| RT vs BASE-TLS (20,000) | size | 44/16/0 | 0.861 | 0.00087 | A better |
| RT-100K vs BASE-TLS-100K | size | 29/29/2 | 1.000 | 1.0 | tie |
| RT vs BASE-TLS (20,000) | CPU | 49/11/0 | 0.845 | 3.0e-7 | A better |
| RT-100K vs BASE-TLS-100K | CPU | 45/15/0 | 0.851 | 0.00025 | A better |
| budget interaction (test) | log(RT-100K / BASE-TLS-100K) − log(RT / BASE-TLS) | 34/26/0 | 0.971 | 0.19 | tie |

* Medians: size 51.5 against 66.0 (20,000) and 102.5 against 117.0 (100,000); CPU 350 s against
  391 s and 3,660 s against 4,783 s.
* **The training NMSE at 20,000 is also a tie by the effect rule** (Holm p 0.0036, ratio 1.050).
* **The CPU contrast compares runs at different times** (round 16 against round 22). CPU noise
  between rounds can reach 1.6 times (finding 1t). The direction agrees with TLS-NP (0.82–0.84),
  which also takes no linkage statistics.
* **How to read the interaction.** A ratio below 1 means that RT is closer to LT-B at 100,000 than
  at 20,000. The ratio is 0.971 (34 of 60 pairs), a tie. S cannot change a P verdict.

## Per data set (test NMSE ratio RT / BASE-TLS; descriptive D, 10 pairs each)

| contrast | Air | Con | EnC | EnH | Tow | Yac |
|---|---|---|---|---|---|---|
| 20,000 | 1.021 (3/7) | 0.987 (6/4) | 1.182 (2/8) | 1.638 (4/6) | 1.361 (1/9) | 1.029 (5/5) |
| 100,000 | 1.073 (1/9) | 0.982 (6/4) | 0.990 (6/4) | 0.915 (7/3) | 0.953 (7/3) | 1.285 (3/7) |
| interaction | 1.039 | 1.026 | 0.779 | 0.598 | 0.692 | 1.257 |

The numbers in brackets are the pairs where RT is lower / where BASE-TLS is lower. No per-data-set
Holm p is below 0.1 (lowest: Tow interaction 0.105; Tow and Air 0.166).

## Per data set medians (descriptive)

Test NMSE / train–test gap (`median_train_test_gap`) / size / CPU s / demes (`aggregate.csv`).

| arm | Air | Con | EnC | EnH | Tow | Yac |
|---|---|---|---|---|---|---|
| BASE-TLS | 35.06 / 1.24 / 71.5 / 560 / 3 | 25.63 / 3.01 / 65 / 425 / 2 | 5.79 / 0.52 / 64 / 320 / 3 | 2.10 / 0.06 / 66 / 345 / 2 | 8.96 / 1.08 / 153 / 1,896 / 2 | 1.10 / 0.02 / 39.5 / 305 / 6 |
| BASE-TLS-RT | 35.46 / 0.97 / 60 / 488 / 3 | 24.73 / 3.10 / 69 / 384 / 2 | 6.73 / 0.05 / 50.5 / 266 / 2 | 2.95 / 0.17 / 59.5 / 289 / 2 | 12.12 / 1.13 / 47 / 1,026 / 1 | 0.99 / 0.003 / 35.5 / 232 / 4 |
| BASE-TLS-100K | 29.68 / 2.73 / 157.5 / 7,045 / 6 | 21.35 / 3.81 / 128.5 / 5,089 / 4 | 3.86 / 0.42 / 102 / 4,228 / 7 | 1.11 / 0.10 / 87 / 4,101 / 7 | 7.26 / 1.13 / 165 / 23,077 / 2 | 0.92 / 0.06 / 46.5 / 2,290 / 22 |
| BASE-TLS-RT-100K | 31.81 / 3.50 / 126.5 / 5,599 / 4 | 20.97 / 3.70 / 117 / 4,238 / 3 | 3.73 / 0.50 / 82 / 3,013 / 4 | 0.98 / 0.11 / 90 / 3,183 / 4 | 7.06 / 1.41 / 198.5 / 24,279 / 2 | 1.09 / 0.26 / 60.5 / 2,390 / 12 |

**Pooled medians (no Dow; gap from `runs.csv`, test − training per run):**

| arm | test NMSE | gap | size | CPU s |
|---|---|---|---|---|
| BASE-TLS | 7.44 | 0.36 | 66.0 | 391 |
| BASE-TLS-RT | 8.41 | 0.39 | 51.5 | 350 |
| BASE-TLS-100K | 5.54 | 0.48 | 117.0 | 4,783 |
| BASE-TLS-RT-100K | 5.17 | 0.66 | 102.5 | 3,660 |

The gap is descriptive only (decision 1). At 100,000 the RT gap is larger (0.66 against 0.48).

## Dow (20,000, descriptive DD)

| arm | ratio against BASE-TLS | pairs | test NMSE | gap | size | CPU s |
|---|---|---|---|---|---|---|
| BASE-TLS-RT | 0.971 | 7/3/0 | 15.99 (BASE-TLS 16.72) | 2.32 (3.16) | 51.5 (61.5) | 351 (366) |

Every Dow run of both arms has one deme.

## Observations after the results (agent, post hoc, not tested)

* **Tow at 20,000: RT runs often have one deme.** 8 of 10 RT runs on Tow have one deme (BASE-TLS:
  1 of 10). These 8 runs have sizes 40–51 and test NMSE 11.6–18.5. The 2 RT runs with two demes
  (splits 85 and 87) have sizes 174 and 148 and test NMSE 6.96 and 8.61, near BASE-TLS. The one
  BASE-TLS run with one deme (split 89) also has a small program (48) and test NMSE 12.0. So the
  Tow loss at 20,000 seems to come from the second deme that does not start in the budget. The
  median start of the second deme is 17,684 evaluations for RT and 16,072 for BASE-TLS (`demes.csv`).
* **The 100,000 runs repeat the 20,000 runs for the first 20,000 evaluations.** In
  `anytime_ratios.csv`, the pooled values of the 100,000 arms at 1,000, 2,000, 10,000 and 20,000
  evaluations are equal to those of the 20,000 arms. The second-deme start values in `demes.csv`
  are also equal. So the two budgets are not independent samples: the 20,000 result is an early
  point of the same search paths. This applies to the round 16 partners too.
* **The anytime curve (training, best so far):** the pooled ratio RT / LT-B is 1.000 up to 4,000
  evaluations, 1.041 at 10,000, 1.053 at 20,000, 1.049 at 50,000 and 0.987 at 100,000.

## What the result means

* **At these budgets, the learned linkage of LT-B does not change test NMSE by 10 % or more** in
  the full BASE-TLS loop. This agrees with the earlier full-loop ties (1f, 1m, 1af, 1al, 1ay), now
  with the BASE-TLS flags and 6 data sets.
* **RT costs about 15 % less CPU** for the same evaluations, with the round-to-round CPU noise as
  a limit.
* **The pre-registered outcome is "both tie".** The pre-registration says for that outcome:
  "Consider RT as the base: it is simpler and skips the linkage statistics. The user decides."

## What the result does not show

* **It does not show that RT is as good as LT-B at 20,000.** RT is lower in only 21 of 60 pairs,
  and Holm p is 0.0024. The rule calls it a tie only because the effect (4.8 %) is under 10 %.
* It does not show an effect below 10 %. One seed per split and 10 splits per data set.
* It does not separate the CPU gain from the time difference between round 16 and round 22.
* The RT run and its partner share the split, the seed and the data only. RT draws its tree from
  the GOM random stream, so the random numbers differ after the first tree.
* It does not test other data sets, other budgets or the Boolean problems in the full loop (for
  maj5, see round 22b).
* The partners ran on an older commit. The later `pymoses` changes are opt-in options that the
  BASE-TLS argv does not set.

## Run health

* **Runs:** 130 of 130 ok; 0 failed; 1 attempt.
* **Times (UTC):** 2026-12-15 07:52:45 to 2026-12-16 04:05:30, one session. S0 1.34 h, phase 1br
  18.87 h; 20.2 h in all (estimate: about 20 h, range 18–26 h). W 11 for `sr.json`; W 7 for
  `sr-100K.json` and `sr-Dow.json` (memory). Pod: cgroup limit 65,536 MB, CPU quota 12.
* **New CPU (from `runs.csv`, Dow included):** 130.1 CPU-h (BASE-TLS-RT 8.99, BASE-TLS-RT-100K
  121.08). The partners used 137.8 CPU-h. Estimate: about 140 CPU-h (110–170).
* **The longest run:** Tow, split 85, BASE-TLS-RT-100K, 32,123 CPU s (8.9 h). The wall cap is
  36,000 s. All 130 runs have the status "ok", so no run reached the cap.
* **S0 pytest failed because the server `/tmp` was full.** 152 failed, 11,267 passed, 17 skipped,
  24 errors (`state.json`). 175 of the 176 failures and errors say "No space left on device" or
  `Errno 28` (`pytest.xml`). The other one is the toolchain-drift test
  (`test_toolchain_drift_is_clean_on_the_real_repo`): the fixtures record another compiler. It
  also failed in rounds 19 and 20.
* **The repro check passed** (4 of 4 match: 1ad-EnH-GOMEA-s1, 1ad-EnC-GOMEA-UNI-s1,
  1ad-Con-GOMEA-UNI-s1, 1ae-mux11-GOMEA-s3001). The runs are not affected by the S0 failure. The
  results are valid.
* **The server `/tmp` is only 1 GB** (the user, 2026-12-17). The pre-registration asked for 5 GB
  free in `/tmp` before the start (decision 2). That minimum cannot be met. The setup log of
  2026-12-15 shows a disk check of the results volume only (187 GB free). The bundle has no record
  of a `/tmp` check.

## Deviations from the plan

* The `/tmp` minimum of decision 2 was not met and is not in the record (see "Run health").
* No other deviation. The guard `plan-done:round21` passed; the plan chained to `round22b`.

## Decisions that followed

* **The user (2026-12-17):** "We should think about using RT and put that as a decision somewhere
  but for the profiling we should stick with how things are still defined."
* **RT is an open decision.** RT is not adopted. BASE-TLS keeps `--gomea-fos lt-b`. The decision is
  recorded as open in `ROADMAP.md` ("Where we are") and in `APPROVALS.md` (2026-12-17).
* **Round 23 (a CPU profile of BASE-TLS at 100,000, server) profiles BASE-TLS with LT-B**
  (`SERVER-ROUND23-PREREGISTRATION.md`, approved with amendment R1 on 2026-12-17).

## Origin of the items

| item | origin |
|---|---|
| The question: RT in place of LT-B in the full BASE-TLS loop | The user (2026-12-15) |
| One change only, the two budgets, the 7 and 6 data sets, splits 81–90, round 16 partners | The coordinator's proposal; approved by the user |
| The verdict rule, the families P, S, D and DD, Dow out of every verdict | The coordinator's proposal (the rules of rounds 17 to 20) |
| The gap as descriptive only; the disk minimums; no local smoke; no Dow pair at 100,000 | The user, decisions 1–4 (2026-12-15) |
| The motivation from round 21 (LT-B beats RT only at a large N on maj5) | Round 21 result (phase 1bq) |
| The Tow one-deme observation, the shared search paths of the two budgets, the anytime reading | Agent (post hoc; not tested) |
| RT as an open decision; LT-B for the round 23 profile | The user (2026-12-17) |

## Data provenance

| item | value |
|---|---|
| Bundle | `MOSES/bundle-final-20261216T040531Z.tar.gz` |
| SHA-256 | `28d3bf2c6f1f67aff4131e7213619529903b804f9396790652b82ea96952f60a` |
| Unpacked | `pyMoses-suite-tmp/round22/server/b22/gomea-results/` |
| Code | `bcedaf32a3a402a838d2e66b9f849cbf32878565` (`build/round22-rt`, `dirty: False`) |
| Run folders | `phase1br/phase1br-sr`, `phase1br-sr-100K`, `phase1br-sr-Dow` |
| Report | `phase1br/report-stage1/` (`contrasts.csv`, `verdict.json`, `aggregate.csv`, `runs.csv`, `demes.csv`, `anytime_ratios.csv`, `partners.json`) |
| State and S0 | `server-run22/` (`state.json`, `pytest.log`, `pytest.xml`, `repro.json`, `round-summary.md`) |
| Partners | round 16, `../gomea-results/phase1bk/` on the server |
