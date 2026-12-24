# Server round 25: RT against LT-B in BASE-TLS, both with columns (phase 1bv)

Status: approved by the user (2026-12-22: "yes, fix R25-1 and push round 25"), with the fix of review finding R25-1 (the two runs of a pair start next to each other), before any run. The user asked for this round on 2026-12-22: "run both the LT and RT on the new refactored code [...] I want to know if that has some type of CPU time reduction as well".

## 1. Why

- Round 22 compared RT (random tree FOS) with LT-B in BASE-TLS. At 100,000 evaluations the test NMSE tied (ratio 1.007), and RT used about 0.85 times the CPU.
- That CPU contrast compared runs from different rounds (round 22 against round 16). CPU noise between rounds can reach 1.6 times (finding 1t).
- Round 24 made the evaluation about 1.7 times faster (columns). The share of each part of the CPU changed.
- This round measures the CPU of RT against LT-B in one round, on one machine, at the same time, with columns.

## 2. Origin of the ideas

| Idea | Origin |
|---|---|
| RT in place of LT-B in BASE-TLS | round 22 (agent proposal, approved by the user 2026-12-15) |
| Compare the CPU in one round after the speed fix | agent (2026-12-21); the user asked for the round (2026-12-22) |
| Both arms with columns | user (2026-12-22): "on the new refactored code" |

## 3. What we know before the run (agent, 2026-12-22, from existing logs)

- **The linkage step is almost free.** In the round 24 logs, LT-B linkage learning used 2.5-11 s per run: 0.0-0.4 % of the CPU, with rows and with columns. In the round 23 profile, all GOMEA code (linkage included) used 0.4 % of the CPU (at most 1.1 %).
- **Thus a CPU difference must come from a different search.** RT gives other FOS subsets, so the runs have other demes, generations and program sizes.
- **Round 22 RT (rows) against round 24 LT-B rows, the same 12 pairs (splits 81 and 86):** the CPU ratio of each run was 0.34-2.28; the geometric mean was 0.87. These are runs from two rounds.

## 4. Arms

Both arms use the BASE-TLS-100K arm of `configs/gomea/phase1bk/sr-100K.json`: argv, 100,000 evaluations, 8,192 MB, 36,000 s, `anytime`, `clip_test_nmse`, `plain_nmse`. Both add `--contin-eval columns` explicitly, so that the manifest does not depend on the default.

| Arm | FOS | Datasets | Splits | Runs |
|---|---|---|---|---|
| LTB-COLS | `--gomea-fos lt-b` | Air, Con, EnC, EnH, Tow, Yac | 81-90 | 60 |
| RT-COLS | `--gomea-fos rt` | the same | 81-90 | 60 |

- The argv of the two arms differs in the FOS value only. A test checks this.
- Code: the branch `build/round25-rt`, on top of `03a6137` (`--contin-eval auto` is the default since 2026-12-22).
- 120 runs in one manifest, so that both arms run at the same time on the same machine. The manifest key `"order": "split-major"` sets the run order: split by split (81 to 90). In each split the datasets are in name order (Air, Con, EnC, EnH, Tow, Yac). For each dataset the LTB-COLS run comes first and the RT-COLS run is next to it. Thus the two runs of a pair start next to each other.
- Datasets: `../gomea-results/phase1f/datasets`, as rounds 16, 22 and 24. The seed of a run is its split.
- Dow is not in this round (no Dow pair at 100,000 in round 22).

## 5. Contrasts and decision rule (fixed now)

**Statistics** (as rounds 17-22): a failed run counts as infinitely bad; paired Wilcoxon signed-rank test on log(A / B), two-sided; Holm in each family; alpha = 0.025. "A better" needs Holm p < 0.025 and a ratio <= 0.9; "A worse" needs Holm p < 0.025 and a ratio >= 1.111. Else "tie". 60 pooled pairs. A = RT-COLS, B = LTB-COLS.

- **Primary P (one contrast):** CPU (`cpu_s`).
- **Secondary S (Holm across 3):** test NMSE, training NMSE, program size (the node count plus `n_terms`). S cannot change the P verdict.
- **Descriptive D (no verdict):**
  - the four metrics for each dataset;
  - the geometric mean of the CPU ratio, pooled and per dataset, with a 95 % bootstrap interval (10,000 resamples of the pairs, a fixed seed);
  - demes per run, generations per deme, the linkage time and its share of the CPU;
  - peak memory; the train-test gap.

| P (CPU) | S (test NMSE) | What the agent proposes |
|---|---|---|
| RT "A better" | tie or "A better" | RT as the FOS of BASE-TLS. The user decides. |
| RT "A better" | "A worse" | Keep LT-B. |
| tie | any | Keep LT-B: no clear CPU gain. |
| RT "A worse" | any | Keep LT-B. |

## 6. Free checks (no verdict)

1. **RT-COLS against round 22** (`../gomea-results/phase1br/phase1br-sr-100K`, RT with rows): the same evaluation count and final program on each of the 60 runs. Columns give the same programs, so a difference means that the search code changed after round 22. This also extends the identity check of columns to the RT path.
2. **LTB-COLS against round 24 COLS** (splits 81 and 86): the same evaluation count and final program. The CPU ratio of these 12 runs shows the CPU noise between rounds.
3. A free check without the old results gives "not available". It does not stop the round.

## 7. Agent estimate (before any run)

- **CPU:** LTB-COLS about 65 CPU-h (round 24 COLS, scaled to 10 splits); RT-COLS about 63 CPU-h (round 22 RT, times the round 24 column ratio of each dataset). Total about 128 CPU-h.
- **Time:** 7 workers (8,192 MB each). About 20 h for the phase with this order (split by split; it was 18.5 h with Tow first), plus S0 (1.6 h in round 24): about 22 h.
- **Longest run:** Tow RT took up to 32,123 s with rows in round 22. With columns, about 14,600 s. The cap is 36,000 s.
- **Peak memory:** at most 4,668 MB in round 22 (Tow RT). The limit is 8,192 MB.

## 8. Plan

- Plan `round25`, file `tools/server/plan25.json`, state folder `server-run25`, `"requires": ["plan-done:round24"]`.
- Steps: S0 (pytest with `tmp_in_state`, repro), then phase 1bv, then the report.
- S0 note: since `bc5bdee`, the 3 regression runs of the reproducibility check use columns (the default). They must still match the recorded values. A mismatch is flagged and the round continues.
- Needs: the 6 datasets with splits 81-90, and 10 GB free on the results volume. No minimum for `/tmp` (it is 1 GB).
- The user starts it by hand.

## 9. Use in MeTTa later

- The FOS choice is part of GOMEA. It does not depend on the domain or on Python.
- The CPU result does not transfer as a number. In MeTTa the cost of each part is different.

## 10. Result and decision

Server round 25 ran all 120 runs (60 LTB-COLS/RT-COLS pairs, no failed run). The phase took 19.67 h; the round 20.9 h. The 12 report files were made again on the local machine and are byte-identical.

| Contrast (A = RT-COLS, B = LTB-COLS) | Ratio | Verdict |
|---|---|---|
| P: CPU | 0.812 (median); geometric mean 0.827, 95 % bootstrap interval 0.770-0.889; RT lower in 48 of 60 pairs | A better |
| S: test NMSE | 1.007 | tie |
| S: training NMSE | 0.990 | tie |
| S: program size | 1.000 | tie |

- Total CPU: 67.6 h LTB-COLS, 59.4 h RT-COLS (0.879).
- CPU ratio by dataset (geometric mean of 10 pairs): Air 0.750, Con 0.819, EnC 0.712, EnH 0.778, Tow 0.980, Yac 0.961.
- Descriptive, no verdict: RT had a higher test NMSE on Air (ratio 1.08, 9 of 10 pairs) with smaller programs (0.78), and on Yac (1.26) with larger programs (1.35).
- Mechanism (descriptive): the linkage step of LT-B used about 5 s per run (0.1 % of the CPU). RT made fewer demes (median 4 against 6). An RT deme that ended by itself used about 1.41 times the evaluations of an LT-B deme (51 of 60 pairs).
- Free checks: RT-COLS gave the same program as round 22 RT on 60 of 60 runs (CPU 0.587 of round 22). LTB-COLS gave the same program as round 24 COLS on 12 of 12 runs (CPU ratio 1.003).

The outcome is row 1 of section 5: RT as the FOS of BASE-TLS.

**Decision.** Not yet. Node-proximity linkage (TLS-NP, rounds 12-13) gave about the same CPU gain (0.82-0.84) with the same quality. The user chose to compare RT and NP directly first, in server round 27 (2026-12-23, option 2 of the agent). See `SERVER-ROUND27-PREREGISTRATION.md`.
