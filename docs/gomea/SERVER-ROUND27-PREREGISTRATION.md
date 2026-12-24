# Server round 27: NP against RT in BASE-TLS, both with columns, with the deme size (phase 1bx)

Status: approved by the user (2026-12-24: "yes, fix R27-1 and push round 27"), with the fix of review finding R27-1 (a restarted run takes its evaluations per deme from the last attempt), before any run. The user chose this round on 2026-12-23 (option 2: "compare RT and NP directly") and added: "I want us to actually measure the deme size as well not only the cpu time and the other metrices we have been using so far."

## 1. Why

- Round 25: RT used 0.827 times the CPU of LT-B (A better), with the same test NMSE, training NMSE and program size. The outcome row proposes RT as the FOS of BASE-TLS.
- Rounds 12-13: NP (node-proximity linkage, TLS-NP) gave about the same gain against LT-B: CPU 0.84 and 0.82 (A better twice), the same test NMSE. Those rounds used other code (rows, no columns) and other splits.
- Both are fixed linkages: they learn nothing from the population. The two gains are too close to choose from rounds with different code. This round compares NP with RT directly, in one round, on one machine, at the same time, with columns.
- Round 25 also showed why RT is faster: RT makes fewer and larger demes. The user asked to measure the deme size. The measure is the evaluations per deme (section 5).

## 2. Origin of the ideas

| Idea | Origin |
|---|---|
| RT in place of LT-B in BASE-TLS | round 22 (agent proposal, approved by the user 2026-12-15); round 25 |
| NP linkage | paper: Koch, Alderliesten and Bosman (GECCO 2026, arXiv 2602.02311); round 12 (T2.1); "next in line after BASE-TLS" (user, 2026-11-19) |
| Compare RT and NP directly before the decision | agent (2026-12-23, option 2); chosen by the user (2026-12-23) |
| Measure the deme size | user (2026-12-23) |
| Evaluations per deme as the measure; a verdict in its own family | the user chose both from the agent's options (2026-12-23) |

## 3. What we know before the run (agent, 2026-12-24, from existing logs)

- **The linkage step is almost free.** LT-B used about 5 s per run in round 25 (0.1 % of the CPU). RT and NP need no statistics: RT is random; NP uses only the tree distance between the knobs of the exemplar.
- **RT made fewer, larger demes than LT-B (round 25).** Median demes per run: 4 against 6. Evaluations per deme (the definition of section 5): geometric mean ratio 1.41; RT larger in 51 of 60 pairs. Population per deme: median 100 in both arms. Generations per deme: median 8 in both arms.
- **NP has no data at 100,000 evaluations with columns.** The round 12-13 runs used rows and other splits.

## 4. Arms

Both arms use the argv of round 25 (the BASE-TLS-100K arm of `configs/gomea/phase1bk/sr-100K.json` plus `--contin-eval columns`): 100,000 evaluations, 8,192 MB, 36,000 s, `anytime`, `clip_test_nmse`, `plain_nmse`.

| Arm | FOS | Datasets | Splits | Runs |
|---|---|---|---|---|
| NP-COLS | `--gomea-fos np` | Air, Con, EnC, EnH, Tow, Yac | 81-90 | 60 |
| RT-COLS | `--gomea-fos rt` | the same | 81-90 | 60 |

- The argv of the two arms differs in the FOS value only (index 3). RT-COLS has the same argv as round 25 RT-COLS. A test checks both.
- TLS-NP of round 14 (`configs/gomea/server-smoke14-1bi/sr.json`) is BASE-TLS with `--gomea-fos np` only; NP-COLS adds the same `--gomea-trace 1` and `--contin-eval columns` as round 25.
- Code: the branch `build/round27`, on top of round 26 (`550c83d`).
- 120 runs in one manifest, with `"order": "split-major"`: split by split; in each split the datasets in name order; for each dataset the NP-COLS run first and the RT-COLS run next to it.
- Datasets: `../gomea-results/phase1f/datasets`, as round 25. The seed of a run is its split. The same splits as round 25 give a free identity check of RT-COLS (section 6).

## 5. Contrasts and decision rule (fixed now)

**Statistics** (as rounds 17-25): a failed run counts as infinitely bad; paired Wilcoxon signed-rank test on log(A / B), two-sided; Holm in each family; alpha = 0.025. "A better" needs Holm p < 0.025 and a ratio <= 0.9; "A worse" needs Holm p < 0.025 and a ratio >= 1.111. Else "tie". The ratio is exp(median of log(A / B)), as the standard report computes it. 60 pooled pairs. A = NP-COLS, B = RT-COLS.

- **Primary P (one contrast):** CPU (`cpu_s`).
- **Secondary S (Holm across 3):** test NMSE, training NMSE, program size (the node count plus `n_terms`). S cannot change the P verdict.
- **Deme family M (one contrast, its own Holm):** evaluations per deme. The words are "A larger" (Holm p < 0.025 and a ratio >= 1.111), "A smaller" (Holm p < 0.025 and a ratio <= 0.9), else "tie". M has no part in the decision. It explains the CPU result.
  - **Evaluations per deme of a run:** the arithmetic mean of the evaluations of the demes that end on their own. The evaluations of deme i are `requests` in the ledger of the i-th "end" event with evaluations of the last attempt of the log (review R27-1). For a run with one attempt they must equal `summary.demes.requests[i]`; a mismatch gives no value, and the report lists it. A run that the server started again has the events of each attempt in its log, and `summary.demes` counts the demes of all attempts; such a run takes its values from the last attempt (as its CPU and final program), and the report counts it as restarted. A deme ends on its own when the `termination_reason` of its "end" event is not `global_budget`.
  - The last deme, stopped by the global budget, is left out, because the budget cuts its size.
  - If no deme of a run ends on its own, the run value is the evaluations of its one deme (a lower bound). The report counts these runs. In round 25 each run had at least one deme that ended on its own.
  - A pair with a failed run is left out of M. The report counts these pairs.
- **Descriptive D (no verdict):**
  - the five metrics (CPU, test NMSE, training NMSE, size, evaluations per deme) for each dataset;
  - the geometric mean of the CPU ratio, pooled and per dataset, with a 95 % bootstrap interval (10,000 resamples of the pairs, seed 27);
  - demes per run, generations per deme, the linkage time and its share of the CPU;
  - peak memory; the train-test gap.

| P (CPU) | S (test NMSE) | What the agent proposes |
|---|---|---|
| NP "A better" | tie or "A better" | NP as the FOS of BASE-TLS |
| NP "A better" | "A worse" | RT |
| tie | "A better" | NP |
| tie | tie or "A worse" | RT |
| NP "A worse" | any | RT |

- The user decides in each row.
- A tie gives RT, because RT has the most evidence on the current code (rounds 22 and 25) and needs no tree distances.
- The proposal replaces LT-B in BASE-TLS for the next rounds (a change of the configs only). The CLI default does not change.

## 6. Free checks (no verdict)

1. **RT-COLS against round 25 RT-COLS** (`../gomea-results/phase1bv/phase1bv-sr`): the same evaluation count and final program on each of the 60 runs. The CPU ratio new / old shows the CPU noise between rounds.
2. **NP-COLS against round 25 LTB-COLS** (the same directory, 60 pairs): the CPU, test NMSE, size and evaluations-per-deme ratios. These pairs come from two rounds, so this check has no verdict. Round 25 showed a CPU ratio of 1.003 between rounds for the same runs.
3. A free check without the old results gives "not available". It does not stop the round.

## 7. Agent estimate (before any run)

- **CPU:** RT-COLS about 59 CPU-h (round 25). NP-COLS about 56 CPU-h (round 25 LTB-COLS times 0.83, the TLS-NP ratio of rounds 12-13). Total about 116 CPU-h.
- **Time:** 7 workers (8,192 MB each). About 18 h for the phase (17 h if NP is 10 % faster than this; 22 h if NP is as slow as LT-B), plus S0 (1.2 h in round 25): about 19-20 h.
- **Longest run:** RT up to 3.8 h in round 25 (Tow). The cap is 36,000 s.
- **Peak memory:** at most 4,660 MB in round 25 (Tow RT). The limit is 8,192 MB.

## 8. Plan

- Plan `round27`, file `tools/server/plan27.json`, state folder `server-run27`, `"requires": ["plan-done:round26"]`.
- Steps: S0 (pytest with `tmp_in_state`, repro), then phase 1bx, then the report (`tools/gomea/round27_np_report.py`).
- Needs: the 6 datasets with splits 81-90, and 10 GB free on the results volume. No minimum for `/tmp` (it is 1 GB).
- Keep the round 25 results (`../gomea-results/phase1bv/`) on the server for the free checks.
- The user starts it by hand after round 26.

## 9. Use in MeTTa later

- The FOS choice is part of GOMEA. It does not depend on the domain or on Python.
- RT needs nothing. NP needs only the positions of the knobs in the exemplar tree, which each domain has (Boolean, continuous and action programs are all trees).
- The CPU result does not transfer as a number. In MeTTa the cost of each part is different.
