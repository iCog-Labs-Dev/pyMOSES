# Server round 17: findings (2026-12-01)

**Pre-registration:** `SERVER-ROUND17-PREREGISTRATION.md` (approved 2026-11-26, amendments A1–A3).
**Results:** two bundles in the MOSES folder, next to the repo: `bundle-final-20261129T132230Z.tar.gz`
(`round17`, S0 and splits 81–85; SHA-256 `36a27bb2…eb67b3d`) and
`bundle-final-20261130T142305Z.tar.gz` (`round17b`, all 260 runs and the final report; SHA-256
`219a204a…490bee0`). The GOMEA partners are the round 16 runs (`bundle-final-20261126T192347Z.tar.gz`).
**Code:** `c4ed37b` (both plans). **Decisions:** `APPROVALS.md`.

NMSE values are × 100. "Pairs" is the number of (data set, split) pairs where A is lower / where B
is lower / ties. "Ratio" is exp(median log ratio): below 1 means that A has the lower value. For an
interaction contrast, d = log(A1 / B1) − log(A2 / B2) (100,000 against 20,000): a ratio below 1
means that the ratio of A to B is lower at 100,000. A verdict of "better", "worse" or "gains more"
needs Holm p < 0.025 and a ratio at least 10 % from 1.

**Dow is out of every verdict** (the Dow rule of the pre-registration): round 16 has no GOMEA result
on Dow at 100,000, and HC did not run on Dow at 100,000. Dow at 20,000 is descriptive (see "Dow").

**Local check (agent, 2026-12-01):** `tools/gomea/phase_report.py --stage 1` on the bundles, with the
partner paths of `configs/gomea/phase1bl/spec.json` made absolute, gives the same 48 contrast rows
as the server report (0 rows differ). All 130 partner pairs are present and ok.

## Why this round was run

* **The user's question (2026-11-24):** "Do you think more evaluation can show the difference in the
  BASE-TLS and HC-LM? Because on most of the dataset where HC-LM won, it's accuracy stagnates while
  the BASE-TLS still shows some type of progress?"
* **The user's fairness question (2026-11-26):** "Why haven't we run HC? I mean normal HC and the
  one with the TLS's version of constant tuning? I think it's only fair if we do that don't you
  think?"
* **The background.** In rounds 13 and 14 (20,000 evaluations), BASE-TLS against HC-LM was a tie
  (0.949 and 0.947). From 15,000 to 20,000 evaluations, HC-LM stalled on most data sets, while
  BASE-TLS still gained. BASE-TLS uses the per-term least squares (TLS); HC-LM uses LM. So a gain of
  BASE-TLS could come from the GOMEA search or from TLS.
* **The three questions:**
  1. Does BASE-TLS gain more than HC-LM when the budget grows from 20,000 to 100,000 evaluations?
  2. At 100,000 evaluations, is BASE-TLS better than HC-LM?
  3. With the same constant tuning (TLS, no LM), is GOMEA's search better than HC's? At 20,000 and
     at 100,000.
* **Arms:** HC-LM (`-a hc --linear-scaling 1 --const-opt lm --const-opt-guard val`) and HC-TLS
  (`-a hc --linear-scaling terms --const-opt none`), each at 20,000 and 100,000 evaluations, no deme
  cap. Each HC run pairs with the round 16 run of the same data set, split and budget (BASE-TLS or
  BASE-TLS-100K). 6 data sets × 10 splits (81–90) for the verdicts.

## Summary

1. **Question 1: yes.** The ratio of BASE-TLS to HC-LM is 13 % lower at 100,000 than at 20,000
   (interaction 0.872, pairs 41/19, Holm p 0.0075, "A1 gains more"). HC-LM gains only 6 % from 5
   times the budget (0.940, 49/10/1, tie); BASE-TLS gains 18 % (0.820). The largest changes:
   Energy heating 0.604, Energy cooling 0.726 and Airfoil 0.840. Concrete, Tower and Yacht show no
   change (0.960–0.995).
2. **Question 2: yes.** At 100,000, BASE-TLS has 21 % lower test error than HC-LM (0.793, 41/19,
   Holm p 0.00065, "better"); training 0.826 ("better"). At 20,000, BASE-TLS is also better on
   these splits (0.857, 35/25, Holm p 0.0064). Rounds 13 and 14 found a tie on other splits.
3. **Question 3: no, a tie at both budgets.** At 20,000, HC-TLS has the lower test error in 46 of 60
   pairs, but by less than 10 % (BASE-TLS against HC-TLS 1.083, Holm p 0.0011, tie). On training
   error, BASE-TLS is 17 % worse (1.171, 6/54, "worse"). At 100,000, the two are level (test
   0.988, 33/27, Holm p 0.38; training 1.002).
4. **TLS is the source of the gain over HC-LM.** HC-TLS against HC-LM: 0.744 at 20,000 and 0.802
   at 100,000 (both "better").
5. **At the same accuracy, BASE-TLS is smaller and cheaper than HC-TLS.** Size 0.543 and CPU 0.418
   at 20,000; size 0.664 and CPU 0.378 at 100,000 (all "better"). BASE-TLS against HC-LM: size and
   CPU are ties at both budgets.
6. **The pre-registered proposal** ("What the agent proposes after the round"): primary 1 "A1 gains
   more": "a round at a larger budget (300,000 or more) on the faster data sets, and a decision on
   the standard budget, with the CPU cost beside it." Primary 3 and 4 "tie": "the gain of
   BASE-TLS comes from the per-term fit, not from GOMEA." HC-TLS does not become a candidate for
   the reference (that needs "A worse"). The user decides.

## Main contrasts (test NMSE, no Dow, 60 pairs each)

| contrast | family | ratio | pairs (A/B/ties) | Holm p | verdict |
|---|---|---|---|---|---|
| BASE-TLS gain over HC-LM, 100,000 vs 20,000 (interaction) | primary | 0.872 | 41/19/0 | 0.0075 | A1 gains more |
| BASE-TLS-100K vs HC-LM-100K | primary | 0.793 | 41/19/0 | 0.00065 | A better |
| BASE-TLS vs HC-TLS | primary | 1.083 | 14/46/0 | 0.0011 | tie |
| BASE-TLS-100K vs HC-TLS-100K | primary | 0.988 | 33/27/0 | 0.38 | tie |
| BASE-TLS vs HC-LM | secondary | 0.857 | 35/25/0 | 0.0064 | A better |
| HC-LM-100K vs HC-LM | secondary | 0.940 | 49/10/1 | 6.5e-06 | tie |
| HC-TLS vs HC-LM | secondary | 0.744 | 38/22/0 | 0.0018 | A better |
| HC-TLS-100K vs HC-LM-100K | secondary | 0.802 | 40/20/0 | 0.0018 | A better |
| BASE-TLS gain over HC-TLS, 100,000 vs 20,000 (interaction) | secondary | 0.913 | 42/18/0 | 0.0011 | tie |
| HC-TLS-100K vs HC-TLS | descriptive | 0.917 | 53/7/0 | – | – |

Training NMSE (secondary): the interaction 0.850 (46/14, Holm p 2.7e-05, "A1 gains more");
BASE-TLS-100K vs HC-LM-100K 0.826 (41/19, "A better"); BASE-TLS vs HC-TLS 1.171 (6/54, Holm p
4.1e-07, "A worse"); BASE-TLS-100K vs HC-TLS-100K 1.002 (30/30, tie).

Size and CPU (one family):

| contrast | size ratio (pairs, verdict) | CPU ratio (pairs, verdict) |
|---|---|---|
| BASE-TLS vs HC-LM | 0.862 (37/23, tie) | 0.883 (38/22, tie) |
| BASE-TLS-100K vs HC-LM-100K | 0.999 (30/30, tie) | 0.869 (37/23, tie) |
| BASE-TLS vs HC-TLS | 0.543 (51/9, A better) | 0.418 (57/3, A better) |
| BASE-TLS-100K vs HC-TLS-100K | 0.664 (54/6, A better) | 0.378 (60/0, A better) |

## Per data set (test NMSE ratio, pairs A/B; descriptive)

| data set | BASE-TLS-100K vs HC-LM-100K | gain interaction (HC-LM) | BASE-TLS vs HC-TLS | BASE-TLS-100K vs HC-TLS-100K | HC-TLS vs HC-LM | HC-LM-100K vs HC-LM |
|---|---|---|---|---|---|---|
| Airfoil | 0.925 (9/1) | 0.840 (10/0) | 1.070 (1/9) | 0.993 (6/4) | 1.014 (5/5) | 0.987 (7/3) |
| Concrete | 1.200 (2/8) | 0.960 (6/4) | 1.033 (3/7) | 0.988 (6/4) | 1.209 (2/8) | 0.882 (10/0) |
| Energy cooling | 0.387 (10/0) | 0.726 (8/2) | 1.255 (1/9) | 0.820 (8/2) | 0.427 (10/0) | 0.949 (9/1) |
| Energy heating | 0.200 (10/0) | 0.604 (7/3) | 1.392 (1/9) | 1.078 (3/7) | 0.176 (10/0) | 0.926 (7/2) |
| Tower | 0.500 (9/1) | 0.965 (5/5) | 1.085 (2/8) | 1.024 (5/5) | 0.499 (10/0) | 0.909 (8/2) |
| Yacht | 1.324 (1/9) | 0.995 (5/5) | 0.904 (6/4) | 0.940 (5/5) | 1.736 (1/9) | 0.907 (8/2) |

* The pattern of rounds 13 and 14 holds: GOMEA (with TLS) wins on the near-additive data sets
  (Energy cooling, Energy heating, Tower), and HC-LM wins on Yacht and Concrete. HC-TLS follows
  BASE-TLS, not HC-LM: TLS helps HC on the near-additive data sets and hurts it on Yacht (1.736)
  and Concrete (1.209).
* At 20,000, HC-TLS is ahead of BASE-TLS on 5 of 6 data sets (most on Energy heating, 1.392, and
  Energy cooling, 1.255). At 100,000, the ratios are 0.820–1.078; only Energy heating stays more
  than 5 % above 1.
* BASE-TLS against HC-LM at 20,000, per data set: Airfoil 1.094, Concrete 1.322, Energy cooling
  0.537, Energy heating 0.272, Tower 0.518, Yacht 1.546.

## Progress during the run (best-so-far training NMSE, HC / GOMEA; descriptive)

Median ratio over the pairs with a record at that point (`anytime_ratios.csv`); below 1 means that
HC is ahead.

| evaluations | HC-LM / BASE-TLS | HC-TLS / BASE-TLS |
|---|---|---|
| 1,000 | 0.968 (37 pairs) | 0.942 (50) |
| 2,000 | 0.962 (56) | 0.959 (50) |
| 5,000 | 1.161 | 0.825 |
| 10,000 | 1.342 | 0.817 |
| 20,000 | 1.187 | 0.867 |
| 50,000 | 1.146 | 0.938 |
| 100,000 | 1.218 | 1.002 |

All rows come from the 100,000 runs (60 pairs from 5,000 evaluations on). At 20,000, the 20,000
runs give HC-LM 1.180 and HC-TLS 0.867. HC-LM falls behind after about 5,000 evaluations and stays behind.
HC-TLS is ahead of GOMEA up to about 20,000 evaluations; GOMEA catches up by 100,000.

## Program size, CPU and gap (descriptive, no Dow)

| arm | CPU-h (60 runs) | median demes per run | median size (range of the data set medians) |
|---|---|---|---|
| BASE-TLS | 10.5 | 3.0 | 39.5–153 |
| HC-LM | 10.0 | 20.0 | 55–137.5 |
| HC-TLS | 22.8 | 16.5 | 88.5–169 |
| BASE-TLS-100K | 126.3 | 6.0 | 46.5–165 |
| HC-LM-100K | 111.0 | 93.5 | 70.5–185.5 |
| HC-TLS-100K | 282.1 | 87.5 | 110–228.5 |

Train–test gap (test NMSE − training NMSE, × 100, median per data set, `aggregate.csv`):

| data set | BASE-TLS | HC-LM | HC-TLS | BASE-TLS-100K | HC-LM-100K | HC-TLS-100K |
|---|---|---|---|---|---|---|
| Airfoil | 1.24 | 2.50 | 1.90 | 2.73 | 3.55 | 1.64 |
| Concrete | 3.01 | 1.74 | 4.37 | 3.81 | 2.43 | 3.89 |
| Energy cooling | 0.52 | 0.88 | 0.61 | 0.42 | 0.75 | 0.85 |
| Energy heating | 0.06 | −0.62 | 0.08 | 0.10 | −0.35 | 0.07 |
| Tower | 1.08 | 0.57 | 1.37 | 1.13 | 0.77 | 1.35 |
| Yacht | 0.02 | 0.15 | 0.35 | 0.06 | 0.21 | 0.39 |

* Median test / training ratio over the 60 runs: BASE-TLS 1.068, HC-LM 1.078, HC-TLS 1.156;
  BASE-TLS-100K 1.115, HC-LM-100K 1.102, HC-TLS-100K 1.192 (`runs.csv`).
* HC-TLS makes larger programs than HC-LM (median per-split size ratio 1.79 at 20,000, 1.54 at
  100,000) and costs more CPU (2.28 and 2.33).
* From 20,000 to 100,000, the CPU grows 11.3 times for HC-LM and 12.6 times for HC-TLS (median
  per-split ratios); round 16 found 12.0 for BASE-TLS.
* HC-LM: median 20 LM calls per run at 20,000 (93.5 at 100,000); the validation guard rejected
  17.7 % (21.1 %) of the checked LM results.
* The `terms` record (amendment A2): HC-TLS final models have a median of 12 terms (range 1–26) at
  20,000 and 11 (4–25) at 100,000; BASE-TLS 10 (1–36) and 12 (1–29). No run used the fallback.
* Two runs have a test NMSE above 100: Concrete split 83, HC-LM 754,127 and HC-LM-100K 3,872
  (training 15.3 and 14.9). The paired log ratio counts them as two losses of HC-LM; they do not
  change a verdict.

## Dow (20,000, descriptive)

| arm | median test NMSE | median size | gap |
|---|---|---|---|
| BASE-TLS | 16.7 | 61.5 | 3.16 |
| HC-LM | 34.8 | 51 | 5.91 |
| HC-TLS | 16.0 | 98.5 | 3.11 |

BASE-TLS against HC-LM 0.462 (10/0); BASE-TLS against HC-TLS 1.072 (3/7). The same picture as the
six other data sets: TLS gives the gain, and HC-TLS needs larger programs.

## Run health

* 260 of 260 runs ok; every run used its full budget (20,000 or 100,000 evaluations). The 20 Dow
  runs at 20,000 are ok.
* Active time: `round17` S0 1.33 h and 1bl 25.56 h; `round17b` 25.01 h; 11 runs at a time for the
  20,000 lists, 9 for the 100,000 list, 7 for Dow. HC CPU: 433.5 CPU-h (the A3 estimate: 433,
  range 378–538).
* Peak resident memory (`ru_maxrss`) per run list: HC-LM 596 MB and HC-TLS 1,271 MB at 20,000
  (limit 4,096 MB); HC-LM-100K 1,730 MB and HC-TLS-100K 3,840 MB at 100,000 (limit 6,553 MB, 59 %);
  Dow HC-LM 3,164 MB and HC-TLS 3,640 MB (limit 8,192 MB).
* The longest run: Tower HC-TLS-100K split 90, 44,645 s. This is above the old wall cap of
  36,000 s and below the A3 cap of 72,000 s, so the larger cap kept that run.
* S0 of `round17`: pytest 10,806 tests, 1,520 failed, 118 errors, 13 skipped. 1,636 of the 1,638
  failures and errors are "OSError: [Errno 28] No space left on device" in `/tmp` on the server,
  as in round 15. The other two: the known toolchain test (rounds 6–16) and
  `test_univariate.py::test_tournament_selection_draw_order_is_exact`, which also failed after the
  full `/tmp` in round 15. The reproducibility check passed (4 of 4). No code in the run path
  writes to `/tmp`, so the runs were not affected. S0 is not a gate.

## Observations (agent reading)

* GOMEA's lead over HC-LM comes from TLS, not from the GOMEA search. With TLS, HC reaches the same
  accuracy at both budgets.
* What GOMEA adds is the cost: the same accuracy with 34–46 % smaller programs, 58–62 % less CPU and
  a smaller train–test gap than HC-TLS.
* Part of the size difference can come from the complexity penalty of BASE-TLS
  (`--gomea-accept-complexity-ratio 0.125`), which acts only through GOMEA's acceptance. HC has no
  equivalent in this round (finding 1t). So contrast 3 compares the searches with different size
  pressure.
* HC-TLS is ahead early (up to about 20,000 evaluations) and GOMEA catches up late. This agrees with
  question 1: GOMEA uses a larger budget better than HC.

## Limits

* The GOMEA partners ran in round 16. Same machine and code; the number of runs at a time differs (7
  or 11 then, 9 or 11 now).
* Two budgets only (20,000 and 100,000). Dow is out of every verdict.
* The complexity penalty differs between the GOMEA and HC arms (see "Observations").
* The interaction contrasts compare ratios of independent runs; they say nothing about one run's own
  progress.

## User decisions

* **HC-TLS with a complexity penalty (the user, 2026-12-01):** "I would like us to set up the HC-TLS
  again with the penality included". The design is not written yet. The pre-registered proposals
  above (a larger budget; the standard budget) are not decided.
* **BASE-TLS stays the default (the user, 2026-12-01):** "the accuracy of the two is close to being a
  tie however the program size and the cpu time is much smaller for the BASE-TLS so I still think
  that should be the default. We should ofcourse first check the penlity we used for it before
  anything." So the final word waits for round 18 (HC-TLS with the same penalty,
  `SERVER-ROUND18-PREREGISTRATION.md`). The user also declined new HC progress outputs (size, CPU,
  or a record at each new best) for round 18: "I have what I needed".
