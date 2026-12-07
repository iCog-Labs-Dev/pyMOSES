# Server round 18: findings (2026-12-07)

**Pre-registration:** `SERVER-ROUND18-PREREGISTRATION.md` (approved 2026-12-01, amendments A1 and A2).
**Results:** two bundles in the MOSES folder, next to the repo:
`bundle-final-20261203T024601Z.tar.gz` (`round18`, Part A: S0 and HC-TLS-PEN; SHA-256
`68949fb7…be28557`) and `bundle-final-20261207T105356Z.tar.gz` (`round18b`, Part B: BASE-TLS-ALL;
SHA-256 `3ecfa184…a0828c186`). The partners are the round 16 BASE-TLS runs and the round 17 HC-TLS
runs (same machine, splits 81–90). The Part B runs also pair with the Part A HC-TLS-PEN runs.
**Code:** `050959f` (both plans). **Decisions:** `APPROVALS.md`.

NMSE values are × 100. "Pairs" is the number of (data set, split) pairs where A is lower / where B
is lower / ties. "Ratio" is exp(median log ratio): below 1 means that A has the lower value. A
verdict of "better" or "worse" needs Holm p < 0.025 and a ratio at least 10 % from 1 (≤ 0.9 or
≥ 1/0.9 = 1.111).

**Dow is out of every verdict** (the pre-registered rule). Each verdict family pools the 6 data
sets Air, Con, EnC, EnH, Tow and Yac (60 pairs). Dow at 20,000 is descriptive.

**Local check (agent, 2026-12-07):** `tools/gomea/phase_report.py --stage 1` on the unpacked bundles,
with the partner paths of each `spec.json` made absolute. Part A: the same 40 contrast rows as the
server report (0 rows differ). Part B: the same 52 rows; one p value differs in the 16th digit
(0.6720821044723286 against …289), with the same verdict. All 260 partner pairs of each part are
present and ok.

## Why this round was run

* **The user's request (2026-12-01):** "I would like us to set up the HC-TLS again with the
  penality included".
* **The background (round 17):** with the same per-term fit, HC-TLS ties BASE-TLS on test error.
  But HC-TLS makes larger programs (BASE-TLS against HC-TLS: size 0.543 and 0.664) and uses more
  CPU (0.418 and 0.378). BASE-TLS has a complexity penalty in GOMEA's acceptance
  (`--gomea-accept-complexity-ratio 0.125`); HC-TLS had none.
* **Part A (HC-TLS-PEN):** HC-TLS with the same penalty (`-a hc-capped`, no cap,
  `--gomea-accept-complexity-ratio 0.125`), at 20,000 and 100,000 evaluations. Questions:
  1. With the same penalty, does HC-TLS still tie BASE-TLS on test error?
  2. With the same penalty, are the programs of HC-TLS as small as those of BASE-TLS?
  3. What does the penalty change in HC-TLS (test error, size, CPU)?
* **Part B (BASE-TLS-ALL, amendment A1):** the user: "I would like to also see the
  gomea-deme-store all config as an additional arm". BASE-TLS keeps only the trials that GOMEA
  accepted (`--gomea-deme-store accepted`). HC gives MOSES every program that it scored. So the
  size and CPU advantage of BASE-TLS can come from this store and not from GOMEA's search.
  BASE-TLS-ALL is the round 16 BASE-TLS with `--gomea-deme-store all`.

**Origin of the ideas:**

| Item | Origin |
|---|---|
| HC-TLS with the penalty (Part A), both budgets | The user (2026-12-01) |
| BASE-TLS-ALL (Part B) | The user (2026-12-01) |
| No pilot; the limits from a projection (A2) | The user (2026-12-01); values agent-written |
| The questions, contrasts and proposals | Agent-written, approved as a whole |
| The CPU check by orchestrator session (see "Deviations") | Agent, after the results (post-hoc) |

## Summary

1. **Question 1: yes, a tie at both budgets.** BASE-TLS against HC-TLS-PEN on test error: 1.057 at
   20,000 (21/39, Holm p 0.026) and 0.989 at 100,000 (33/27, Holm p 0.47).
2. **Question 2: no.** With the same penalty, BASE-TLS still makes smaller programs: 0.559 (size 66
   against 128, 49/11) at 20,000 and 0.665 (117 against 166, 53/7) at 100,000 (both
   "better").
3. **Question 3: the penalty changes almost nothing in HC-TLS.** HC-TLS-PEN against HC-TLS: test
   1.020 and 1.005, size 0.922 and 0.962 (all ties). CPU: 0.988 (tie) at 20,000, 1.122 ("worse") at
   100,000. The CPU partners ran in another round, so a 12 % difference can come from the load
   (see "Limits").
4. **Part B, size:** the store explains none of the size advantage at 20,000 and about one third
   of it at 100,000 (on the log scale: 1.503 → 1.314). At 20,000, BASE-TLS-ALL has
   the size of BASE-TLS (1.025, tie). At 100,000 it is 14 % larger (1.138, "worse"), but still
   much smaller than HC-TLS-PEN (HC-TLS-PEN against BASE-TLS-ALL: 1.784 and 1.314, both "worse").
5. **Part B, CPU:** the store explains most of the CPU advantage at 100,000 (about 73 % on the log
   scale) and about one fifth at 20,000 (21 %). The 1.145 at 20,000 is small compared with the CPU
   noise between rounds (see "Limits"). BASE-TLS-ALL against BASE-TLS: 1.145 at 20,000 and 2.198 at 100,000 (both "worse").
   HC-TLS-PEN against BASE-TLS-ALL: 2.098 and 1.336 (both "worse").
6. **Accuracy does not change with the store:** BASE-TLS-ALL against BASE-TLS, test 1.010 and
   0.973, training 0.999 and 0.976 (all ties). The train–test gap is small in every arm (pooled medians
   0.35–0.57 × 100; see "Train–test gap").
7. **The pre-registered proposals:**
   * Part A, "Q1 tie and Q2 'A better'": "GOMEA makes smaller programs at the same accuracy, also
     under the same penalty."
   * Part B: "if BASE-TLS-ALL keeps the size and CPU of BASE-TLS, the advantage over HC comes from
     GOMEA's search; if it loses them, it comes from the store." The result is mixed: BASE-TLS-ALL
     keeps all of the size advantage at 20,000 and about two thirds at 100,000, and at 100,000 it loses most of the CPU advantage. The user
     decides.

## Part A: HC-TLS-PEN (60 pairs each)

| contrast | metric | family | ratio | pairs (A/B/ties) | Holm p | verdict |
|---|---|---|---|---|---|---|
| BASE-TLS vs HC-TLS-PEN | test | primary | 1.057 | 21/39/0 | 0.026 | tie |
| BASE-TLS-100K vs HC-TLS-PEN-100K | test | primary | 0.989 | 33/27/0 | 0.47 | tie |
| BASE-TLS vs HC-TLS-PEN | size | primary | 0.559 | 49/11/0 | 3.7e-08 | A better |
| BASE-TLS-100K vs HC-TLS-PEN-100K | size | primary | 0.665 | 53/7/0 | 1.7e-09 | A better |
| HC-TLS-PEN vs HC-TLS | test | secondary | 1.020 | 26/34/0 | 0.46 | tie |
| HC-TLS-PEN vs HC-TLS | size | secondary | 0.922 | 34/25/1 | 0.12 | tie |
| HC-TLS-PEN vs HC-TLS | CPU | secondary | 0.988 | 31/29/0 | 1 | tie |
| HC-TLS-PEN-100K vs HC-TLS-100K | test | secondary | 1.005 | 29/31/0 | 1 | tie |
| HC-TLS-PEN-100K vs HC-TLS-100K | size | secondary | 0.962 | 32/28/0 | 0.82 | tie |
| HC-TLS-PEN-100K vs HC-TLS-100K | CPU | secondary | 1.122 | 18/42/0 | 0.0066 | A worse |
| BASE-TLS vs HC-TLS-PEN | training | secondary | 1.118 | 13/47/0 | 6.1e-06 | A worse |
| BASE-TLS-100K vs HC-TLS-PEN-100K | training | secondary | 0.988 | 35/25/0 | 0.82 | tie |
| BASE-TLS vs HC-TLS-PEN | CPU | secondary | 0.390 | 55/5/0 | 4.8e-10 | A better |
| BASE-TLS-100K vs HC-TLS-PEN-100K | CPU | secondary | 0.347 | 60/0/0 | 1.7e-10 | A better |

These are close to round 17 without the penalty (BASE-TLS against HC-TLS: test 1.083 and 0.988,
size 0.543 and 0.664, CPU 0.418 and 0.378).

**Medians (pooled, 60 runs):**

| arm | test | size | CPU s |
|---|---|---|---|
| BASE-TLS | 7.44 | 66 | 391 |
| HC-TLS-PEN | 6.36 | 128 | 1,097 |
| BASE-TLS-100K | 5.54 | 117 | 4,783 |
| HC-TLS-PEN-100K | 5.51 | 166 | 15,378 |

**Per data set (BASE-TLS against HC-TLS-PEN; ratio, pairs A/B; descriptive):**

| data set | test 20K | test 100K | size 20K | size 100K |
|---|---|---|---|---|
| Air | 1.057 (1/9) | 0.944 (8/2) | 0.465 (10/0) | 0.719 (9/1) |
| Con | 1.087 (3/7) | 1.017 (5/5) | 0.449 (10/0) | 0.637 (10/0) |
| EnC | 1.088 (2/8) | 0.934 (6/4) | 0.622 (9/1) | 0.665 (10/0) |
| EnH | 1.446 (2/8) | 1.023 (5/5) | 0.559 (10/0) | 0.580 (10/0) |
| Tow | 1.004 (5/5) | 1.052 (2/8) | 1.276 (2/8) | 0.938 (6/4) |
| Yac | 0.874 (8/2) | 0.860 (7/3) | 0.631 (8/2) | 0.612 (8/2) |

Tow is the only data set where HC-TLS-PEN makes the smaller programs at 20,000.

## Part B: BASE-TLS-ALL (60 pairs each)

| contrast | metric | family | ratio | pairs (A/B/ties) | Holm p | verdict |
|---|---|---|---|---|---|---|
| BASE-TLS-ALL vs BASE-TLS | test | B-primary | 1.010 | 27/33/0 | 0.49 | tie |
| BASE-TLS-ALL vs BASE-TLS | size | B-primary | 1.025 | 25/32/3 | 0.49 | tie |
| BASE-TLS-ALL vs BASE-TLS | CPU | B-primary | 1.145 | 10/50/0 | 6.4e-07 | A worse |
| BASE-TLS-ALL-100K vs BASE-TLS-100K | test | B-primary | 0.973 | 39/21/0 | 0.26 | tie |
| BASE-TLS-ALL-100K vs BASE-TLS-100K | size | B-primary | 1.138 | 20/39/1 | 0.00081 | A worse |
| BASE-TLS-ALL-100K vs BASE-TLS-100K | CPU | B-primary | 2.198 | 0/60/0 | 1.0e-10 | A worse |
| HC-TLS-PEN vs BASE-TLS-ALL | test | B-secondary | 0.910 | 42/18/0 | 0.0075 | tie |
| HC-TLS-PEN vs BASE-TLS-ALL | size | B-secondary | 1.784 | 11/49/0 | 4.6e-07 | A worse |
| HC-TLS-PEN vs BASE-TLS-ALL | CPU | B-secondary | 2.098 | 6/54/0 | 1.6e-09 | A worse |
| HC-TLS-PEN-100K vs BASE-TLS-ALL-100K | test | B-secondary | 1.014 | 26/34/0 | 0.33 | tie |
| HC-TLS-PEN-100K vs BASE-TLS-ALL-100K | size | B-secondary | 1.314 | 11/49/0 | 4.2e-07 | A worse |
| HC-TLS-PEN-100K vs BASE-TLS-ALL-100K | CPU | B-secondary | 1.336 | 6/54/0 | 3.0e-08 | A worse |
| BASE-TLS-ALL vs BASE-TLS | training | B-secondary | 0.999 | 32/28/0 | 0.67 | tie |
| BASE-TLS-ALL-100K vs BASE-TLS-100K | training | B-secondary | 0.976 | 40/20/0 | 0.23 | tie |

HC-TLS-PEN against BASE-TLS-ALL on test at 20,000 (0.910) is a tie only because the ratio is
inside the 10 % limit; Holm p is 0.0075.

**Medians (pooled, 60 runs):** BASE-TLS-ALL: test 8.34, size 67, CPU 466 s. BASE-TLS-ALL-100K:
test 6.47, size 128, CPU 12,179 s.

**How much of the gap to HC-TLS-PEN the store explains (medians; size = node count plus `n_terms`):**

| | 20,000 | 100,000 |
|---|---|---|
| Size: HC-TLS-PEN / BASE-TLS / BASE-TLS-ALL | 128 / 66 / 67 | 166 / 117 / 128 |
| Size ratio HC-TLS-PEN against BASE-TLS → against BASE-TLS-ALL | 1.79 → 1.78 | 1.50 → 1.31 |
| CPU ratio HC-TLS-PEN against BASE-TLS → against BASE-TLS-ALL | 2.57 → 2.10 | 2.88 → 1.34 |

The "against BASE-TLS" ratios are 1 / (BASE-TLS against HC-TLS-PEN) from Part A. The two columns
come from different families, so this table is descriptive.

**Per data set (BASE-TLS-ALL against BASE-TLS; ratio, pairs A/B; descriptive):**

| data set | size 20K | size 100K | CPU 20K | CPU 100K |
|---|---|---|---|---|
| Air | 0.980 (5/5) | 0.963 (7/3) | 1.144 (1/9) | 1.945 (0/10) |
| Con | 1.190 (4/6) | 1.216 (0/9) | 1.105 (0/10) | 2.608 (0/10) |
| EnC | 0.917 (6/4) | 1.040 (4/6) | 1.255 (0/10) | 2.589 (0/10) |
| EnH | 1.009 (3/5) | 1.232 (3/7) | 1.230 (1/9) | 2.581 (0/10) |
| Tow | 1.030 (4/5) | 1.097 (4/6) | 1.038 (4/6) | 1.222 (0/10) |
| Yac | 1.106 (3/7) | 1.283 (2/8) | 1.071 (4/6) | 1.638 (0/10) |

Test error per data set: 0.929–1.085 at 20,000 and 0.869–1.024 at 100,000.

## Train–test gap (test − training NMSE × 100, pooled medians, no Dow; descriptive)

| arm | 20,000 | 100,000 |
|---|---|---|
| BASE-TLS | 0.36 | 0.48 |
| HC-TLS-PEN | 0.57 | 0.50 |
| BASE-TLS-ALL | 0.48 | 0.35 |

The values per data set are in each `report-stage1/aggregate.csv` (`median_train_test_gap`).

## Demes, terms and progress (pooled, no Dow; descriptive)

| arm | demes per run, median (range) | terms in the final model, median |
|---|---|---|
| BASE-TLS | 3 (1–9) | 9 |
| HC-TLS-PEN | 23 (9–50) | 10 |
| BASE-TLS-ALL | 2 (1–8) | 10 |
| BASE-TLS-100K | 6 (2–30) | 12 |
| HC-TLS-PEN-100K | 111.5 (35–236) | 10 |
| BASE-TLS-ALL-100K | 5 (2–29) | 13 |

No final model used the fallback of the per-term fit (the `terms` record).

**Best-so-far training NMSE** (the report's `anytime_ratios.csv`: HC at deme resolution, GOMEA from
its trace; median ratio, pairs A/B/ties, at 10 %, 50 % and 100 % of the budget):

| arm against reference | 10 % | 50 % | 100 % |
|---|---|---|---|
| HC-TLS-PEN vs BASE-TLS | 0.938 (42/0/8) | 0.728 (53/7/0) | 0.898 (47/13/0) |
| HC-TLS-PEN-100K vs BASE-TLS-100K | 0.728 (53/7/0) | 0.983 (33/27/0) | 1.028 (24/36/0) |
| BASE-TLS-ALL vs BASE-TLS | 1.000 (1/0/59) | 1.000 (20/24/16) | 1.006 (28/31/1) |
| BASE-TLS-ALL-100K vs BASE-TLS-100K | 1.000 (20/24/16) | 1.010 (25/35/0) | 0.976 (37/23/0) |

At 10 % of the HC-TLS-PEN row, only 50 pairs have a value. HC-TLS-PEN leads early at both
budgets; at 100,000, BASE-TLS catches up by the end. The store does not change the progress of
GOMEA. Per data set and per budget fraction: the same files. The full GOMEA trace curves are not
drawn here; the data are in each run's `events.jsonl`.

## Dow (20,000, descriptive)

| contrast | ratio | pairs (A/B/ties) |
|---|---|---|
| BASE-TLS vs HC-TLS-PEN | 1.073 | 4/6/0 |
| HC-TLS-PEN vs HC-TLS | 1.001 | 4/5/1 |
| BASE-TLS-ALL vs BASE-TLS | 0.997 | 5/2/3 |
| HC-TLS-PEN vs BASE-TLS-ALL | 0.937 | 6/4/0 |

BASE-TLS-ALL on Dow: median CPU 1.058 times BASE-TLS; peak 556 MB.

## Run health

| | Part A (HC-TLS-PEN) | Part B (BASE-TLS-ALL) |
|---|---|---|
| Runs ok | 130 of 130 | 130 of 130 |
| Full budget | all | all |
| Peak RSS, 20,000 | 1,319 MB (limit 4,096) | 1,749 MB (limit 5,120) |
| Peak RSS, Dow | 3,891 MB (limit 8,192) | 556 MB (limit 8,192) |
| Peak RSS, 100,000 | 4,006 MB (limit 6,553) | 5,046 MB (limit 8,192) |
| Longest wall | 49,011 s (cap 86,400) | 34,298 s (cap 86,400) |
| CPU | 27.9 CPU-h (20,000 with Dow), 309.5 CPU-h (100,000) | 13.0 CPU-h (20,000 with Dow), 223.8 CPU-h (100,000) |
| Phase time | 39.31 h (one session) | 88.25 h active (three sessions) |

* **S0 (Part A only):** pytest 10,913 passed, 1 failed and 13 skipped (`test_toolchain_drift_is_clean_on_the_real_repo`:
  the fixtures come from g++ 16.2.1, the server has g++ 13.3); reproducibility 4 of 4. S0 took
  1.35 h.
* **Part A against the estimate:** amendment A2 projected 23–32, 282–395 and 5–7 CPU-h (20,000,
  100,000, Dow) and 35–49 h. Part A used 22.9, 309.5 and 5.0 CPU-h, and 40.66 h (S0 1.35 h and
  the phase 39.31 h).
* **Part B CPU over the estimate:** amendment A2 projected 126–202 CPU-h for the 100,000 list. The
  list used 223.8 CPU-h: 1.77 times the round 16 total (126.3 CPU-h), not 1.0–1.6 times. The
  median ratio per run is 2.2.

## Deviations from the plan (Part B)

* **Two restarts, outside the plan.** The server stopped on 2026-12-03 (the last event of session
  1 is at 14:16 UTC), and the technical officers started it again on 2026-12-04 at 06:05 UTC.
  The pod came back with 20 GB in place of 64 GB, so the orchestrator chose 3 workers (20,000) and
  2 workers (100,000 and Dow) in place of 11, 7 and 7. On 2026-12-07 the user stopped the server
  and started it again with 64 GB, and the workers were 11, 7 and 7 again.
* **Workers per run:** all 60 runs at 20,000 without Dow and 7 runs at 100,000
  (Tow) ran with 11 or 7 workers. 38 runs at 100,000 (Air, Con, EnC, 5 of EnH, 3 of Tow) ran with
  2 workers. The other 15 runs at 100,000 (5 of EnH, Yac) and the 10 Dow runs ran with 7 workers.
* **Effect on CPU (agent, post-hoc):** only Tow (7 runs with 7 workers, 3 with 2) and EnH (5 runs
  with 2 workers, 5 with 7) ran in two sessions. Their CPU ratios against BASE-TLS do not change with
  the workers: Tow 1.10–1.48 and 1.08–1.45, EnH 2.32–2.82 and 1.94–2.82. The other 50 runs at
  100,000 ran in one session only (Air, Con and EnC with 2 workers; Yac with 7), so the check does
  not cover them. With 2 workers the machine had less load than in round 16. A load effect then
  lowers the CPU time of BASE-TLS-ALL, so it makes the ratio of 2.2 smaller, not larger.
* **Logs:** the runs that a restart killed started again from zero; finished runs were kept. After
  the second restart the user renamed the GOMEA logs of the killed runs. The agent checked all 130
  GOMEA logs in the bundle: no deme id repeats, and each deme has one start and one end. So no log
  holds lines from a killed attempt.
* **Time:** the plan estimated 20–31 h. Part B took 88.25 h of active time, from 2026-12-03 to
  2026-12-07: session 1 11.5 h (11 and 7 workers), session 2 72.3 h (3 and 2 workers) and session 3
  4.4 h (11 and 7 workers).

## Observations (agent reading, not tested)

* The penalty has almost no effect in HC-TLS. HC accepts a neighbour only when raw −
  complexity / 0.125 improves, but MOSES's merge and its exemplar choice do not change. So HC's
  programs stay large.
* GOMEA's smaller programs come mostly from its search, not from the store. At 20,000 the store
  changes nothing in size.
* The `accepted` store saves much CPU at 100,000 (about half), where the demes are long and MOSES
  merges many trials. At 20,000 it saves about 13 %.
* So, against HC-TLS-PEN at 100,000, most of BASE-TLS's CPU advantage comes from the store
  (2.88 → 1.34: on the log scale about 73 % from the store and 27 % from the search).

## Limits

* No pilot ran for BASE-TLS-ALL, and only 2 small runs for HC-TLS-PEN (amendment A2).
* The partners ran in rounds 16 and 17, on the same machine and code base, but at other times.
* CPU noise between rounds: amendment A2 cites up to 1.6 times on the shared machine (finding
  1t). The CPU contrasts pair runs from different rounds. So the two small "worse" CPU verdicts,
  1.122 (the penalty in HC at 100,000) and 1.145 (the store at 20,000), can come from the load.
* The Part B table "How much of the gap" mixes two families. It is descriptive.
* Part B ran in three sessions with different worker counts (see "Deviations").

## User decisions

* Open: the user decides on the proposals of Part A and Part B (see "Summary", item 7).
