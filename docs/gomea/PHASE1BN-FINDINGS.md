# Phase 1bn findings: C++ GP-GOMEA vs C++ MOSES at 20,000 evaluations

**Status:** complete (2026-12-01). 210 runs, all ok: 70 GP-GOMEA and 70 MOSES runs on this machine,
and 70 BASE-TLS runs from round 16. Every run did exactly 20,000 evaluations.
**Amendment A2:** complete (2026-12-02). See the section "Amendment A2" below. Yacht is removed from
every comparison there (the user's decision after 8 runs failed).
**Amendment A3:** complete (2026-12-02). BASE-TLS at 1,000 s, 60 runs, all ok. See "Amendment A3".
**Protocol:** `PHASE1BN-PREREGISTRATION.md` with amendments A1, A2 and A3. **Results:** `phase1bn-results/`,
raw runs in `../gomea-results/phase1bn/` (relative to the repository root).

## Why

Phase 1f part B gave each tool 1,000 s per run. GP-GOMEA was better on all 10 datasets, but it did
3.7–24 million evaluations per run against 24–187 thousand for MOSES. That test mixed speed with
search quality. This phase gives both tools the same 20,000 evaluations and no linear scaling
(the user's choices), on Air, Con, EnC, EnH, Tow, Yac and Dow, splits 81–90.

## Answer

**At equal evaluations and without linear scaling, GP-GOMEA ties C++ MOSES.**

| Comparison (test NMSE, 6 datasets, 60 pairs) | Ratio | A lower | B lower | Holm p | Verdict |
|---|---|---|---|---|---|
| GP-GOMEA vs MOSES | 0.994 | 31 | 29 | 0.54 | tie |
| BASE-TLS vs MOSES | 0.226 | 60 | 0 | 5.0e-11 | better |
| BASE-TLS vs GP-GOMEA | 0.244 | 60 | 0 | 5.0e-11 | better |

Per dataset (GP-GOMEA vs MOSES, 10 pairs each, Holm over 7):

| Dataset | GP-GOMEA | MOSES | BASE-TLS | Ratio | GP-GOMEA lower | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| Air | 60.4 | 59.3 | 35.1 | 0.965 | 5 | 1 | tie |
| Con | 61.9 | 53.5 | 25.6 | 1.025 | 5 | 1 | tie |
| EnC | 25.6 | 23.6 | 5.80 | 1.065 | 5 | 1 | tie |
| EnH | 19.3 | 26.8 | 2.10 | 0.787 | 7 | 0.53 | tie |
| Tow | 48.4 | 86.8 | 8.96 | 0.620 | 9 | 0.023 | **better** |
| Yac | 24.9 | 6.21 | 1.10 | 4.257 | 0 | 0.014 | **worse** |
| Dow | 85.5 | 89.3 | 16.7 | 0.948 | 6 | 1 | tie |

(Median test NMSE; 100 = no better than the mean.)

These two tables include Yacht (the pre-registered result). Without Yacht, GP-GOMEA vs MOSES is 0.887
(31 of 50 lower, Holm p 0.099): still a tie. See "Amendment A2".

**Equal time against equal evaluations.** The GP-GOMEA/MOSES ratio per dataset was 0.13–0.52 at
1,000 s (part B, splits 1–10, GP-GOMEA with linear scaling, MOSES with the a + b·f fit at scoring).
It is 0.62–4.26 here. So most of GP-GOMEA's earlier lead came from its throughput and from linear
scaling, not from a better search per evaluation.

## Other measures (medians per run)

| | GP-GOMEA | MOSES | BASE-TLS |
|---|---|---|---|
| CPU s | 0.35–2.0 | 31–174 | 305–1,896 |
| Peak memory (MB) | 28–29 | 24–212 | 334–874 |
| Size (own node count) | 23–29 | 8–157 | 34–134 |

* **Speed:** at the same evaluations, C++ GP-GOMEA used about 1/280 of the CPU time of C++ MOSES
  (pooled medians 0.46 s and 127 s). Its programs are small (a 31-node template). MOSES also builds
  a representation and reduces programs for each deme; that this explains the gap is not measured.
* **BASE-TLS CPU:** it ran in Python on the server in round 16, so its CPU time compares only
  roughly with the other two.
* **Size:** each tool counts nodes in its own way; the values compare only roughly.
* **The fit at scoring (amendment A1):** the MOSES result with the old a + b·f fit has a pooled
  median test NMSE of 36.6, against 37.4 without it. The fit changes little here.
* **Training error:** at 20,000 evaluations the pooled median best training error of GP-GOMEA is
  1.04 times that of MOSES, and BASE-TLS's is 0.24 times.

## Observations (not tested)

* **Yacht:** GP-GOMEA is worse on all 10 splits (24.9 against 6.2). A possible reason: without
  linear scaling, a 31-node template with random constants fits Yacht's steep target poorly, while
  MOSES tunes its constants as knobs.
* **Tower:** MOSES's programs stay very small (median 8 nodes) and near the mean predictor (86.8),
  so GP-GOMEA wins there.
* **BASE-TLS** has about a quarter of the test error of both tools. It fits a least-squares
  coefficient to each term, so this result does not separate its search from its fit. Round 17
  found that hill climbing with the same fit ties BASE-TLS on test error, so the fit is likely the
  main cause.

## Limits

* One budget (20,000) and one set of splits (81–90).
* GP-GOMEA used start population 64, not the paper's 500 (the overshoot of its limit, amendment
  A1); at this budget the paper value would give it about one generation.
* Remaining tool differences: functions (MOSES has no analytic quotient), constants (knobs against
  random constants), the size limit (GP-GOMEA's template, none in MOSES).
* GP-GOMEA's progress curve uses its own split of train plus validation, so its level compares
  only roughly with the others; its final test NMSE compares exactly.

## Amendment A2: linear scaling and time (Yacht removed)

**Question.** At 1,000 s (part B), GP-GOMEA was better than MOSES on every dataset. At 20,000
evaluations without linear scaling, it tied. Two things changed between the tests: the number of
evaluations and linear scaling. Two new GP-GOMEA arms separate them:

* **GPG-LS-20K:** the 20,000-evaluation arm with linear scaling (splits 81–90). 70 runs, all ok.
* **GPG-NOLS-1000S:** the part B setting without linear scaling, 1,000 s per run (splits 1–10). 70
  runs: 62 ok, 8 failed on Yacht.
* **Partners:** the 20K arms above; at 1,000 s, part B GP-GOMEA with linear scaling and part B MOSES,
  rescored without the fit (amendment A1 rule).

**Yacht is removed from every comparison (a decision after the results).** 8 of the 10
GPG-NOLS-1000S runs on Yacht went above the 4,096 MB limit and stopped (`std::bad_alloc`; the failed runs
peaked at 4,066–4,068 MB). The user chose to remove Yacht so that every comparison uses the same datasets: "Just
write the findings excluding the Yacth from every run so it's a fair comparison for all." So:

* the pooled families use the 5 datasets without Dow and Yacht (Air, Con, EnC, EnH, Tow; 50 pairs);
* the per-dataset families use 6 datasets and Holm over 6;
* F1 and F2 (amendment A1) are also given without Yacht, for the same reason.

The removal changes no verdict on the other datasets and no pooled verdict. The pre-registered
results with Yacht (each failed run counts as a loss) are in `phase1bn-results/a2/`.

### Answer

**Linear scaling is the larger cause of GP-GOMEA's lead. The higher number of evaluations is also a
cause.**

| Budget | Comparison (test NMSE, 5 datasets, 50 pairs) | Family | Ratio | A lower | B lower | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| 20K | GP-GOMEA without LS vs MOSES | F2 | 0.887 | 31 | 19 | 0.099 | tie |
| 20K | **GP-GOMEA with LS vs without LS** | F3 | 0.446 | 50 | 0 | 2.3e-9 | **better** |
| 20K | **GP-GOMEA with LS vs MOSES** | F3 | 0.436 | 50 | 0 | 2.3e-9 | **better** |
| 20K | BASE-TLS vs GP-GOMEA with LS | F3 | 0.623 | 48 | 2 | 2.3e-9 | better |
| 20K | BASE-TLS vs GP-GOMEA without LS | F2 | 0.271 | 50 | 0 | 2.3e-9 | better |
| 20K | BASE-TLS vs MOSES | F2 | 0.259 | 50 | 0 | 2.3e-9 | better |
| 1,000 s | **GP-GOMEA without LS vs MOSES** | F5 | 0.507 | 48 | 2 | 1.6e-9 | **better** |
| 1,000 s | GP-GOMEA without LS vs with LS | F5 | 1.807 | 0 | 50 | 1.6e-9 | worse |

(LS = linear scaling. Ratio = A / B, the exp of the median paired log ratio; below 1 means A has
the lower error.)

Per dataset, GP-GOMEA against MOSES (ratio and verdict; 10 pairs each, Holm over 6):

| Dataset | 20K without LS (F1) | 20K with LS (F4) | 1,000 s without LS (F6) |
|---|---|---|---|
| Air | 0.965 tie | 0.706 better | 0.823 better |
| Con | 1.025 tie | 0.545 better | 0.542 better |
| EnC | 1.065 tie | 0.523 better | 0.574 better |
| EnH | 0.787 tie | 0.269 better | 0.385 better |
| Tow | 0.620 better | 0.244 better | 0.392 better |
| Dow | 0.948 tie | 0.427 better | 0.682 better |

* **Linear scaling:** at 20K, it changes a tie with MOSES into a win on all 6 datasets and on all 50
  pooled pairs. It cuts GP-GOMEA's error to 0.446 of the value without it.
* **Evaluations:** at 1,000 s, GP-GOMEA without linear scaling is better than MOSES on all 6
  datasets (0.507 pooled). It did about 430 times more evaluations (pooled medians 23.9 million and
  55 thousand).
* **Linear scaling at 1,000 s:** without it, GP-GOMEA's error is 1.81 times higher, on all 50 pairs.
  This is so although the arm without it did more evaluations (23.9 million against 13.8 million;
  see "Limits" below).
* **BASE-TLS** is still better than GP-GOMEA with linear scaling at 20K (0.623, lower on 48 of 50).

### Medians (5 datasets pooled)

| Arm | Test NMSE at 20K | Test NMSE at 1,000 s | Evaluations at 1,000 s | Peak memory at 1,000 s (MB) |
|---|---|---|---|---|
| GP-GOMEA without LS | 46.6 | 23.8 | 23.9 million | 1,590 |
| GP-GOMEA with LS | 18.6 | 12.5 | 13.8 million | 795 |
| MOSES | 42.8 | 38.9 | 55 thousand | 570 |
| BASE-TLS | 8.96 | not run | not run | not run |

### Observations (not tested)

* **Memory without linear scaling:** at 1,000 s, GP-GOMEA without linear scaling used about twice the
  memory of the part B runs with it (median 1.6 against 0.8 GB, up to 3.2 GB on Con, EnC and EnH, and
  at the 4,096 MB limit on Yacht). The cause is not measured.
* **Size:** At 1,000 s, GP-GOMEA's programs have a median of 29–31 nodes in both settings (its
  template has 31 nodes). MOSES's
  programs have a median of 198 nodes at 1,000 s.

### Limits

* **Yacht** is out of every comparison, so these results cover 6 datasets (5 in the pooled tests).
  The removal is a decision after the results, not a pre-registered rule.
* **Time budgets depend on the machine load.** Part B ran 16 runs at a time. The new 1,000 s arm ran 2
  at a time at nice 19, beside the user's work. So the arm without linear scaling got more
  evaluations than the part B arm with it. This helps the arm without linear scaling, so the
  1,000 s gain from linear scaling is, if anything, too small here.
* **Different splits:** the 20K tests use splits 81–90 and the 1,000 s tests use splits 1–10, so the
  20K and 1,000 s results are not paired with each other.

### Files

* `phase1bn-results/a2/`: the pre-registered A2 report, with Yacht (`contrasts.csv`, `medians.csv`,
  `run_health.csv`, curves).
* `phase1bn-results/a2-noyac/`: the results above, without Yacht (`contrasts.csv` with F1–F6,
  `medians.csv`), made by `tools/gomea/phase1bn_noyac_report.py`. That script reuses the phase's
  report code and first checks that, with Yacht kept, it gives the committed results exactly.

## Amendment A3: BASE-TLS at 1,000 s

**Question.** The user asked to compare BASE-TLS with GP-GOMEA at the same 1,000 s limit: "I want to
see how far the computation goes for this one."

* **BASE-TLS-1000S:** pyMoses with the round 16 BASE-TLS argv and a 1,000 s wall-time stop, on Air,
  Con, EnC, EnH, Tow and Dow, splits 1–10. 60 runs on this machine (2026-12-02, 14:03–23:57), all
  ok.
* **Partners (no new runs):** GPG-LS-1000S (part B, GP-GOMEA with linear scaling) and GPG-NOLS-1000S
  (amendment A2), the same splits.

### Answer

**At 1,000 s, BASE-TLS ties GP-GOMEA with linear scaling, with about 400 times fewer evaluations.**
The tie hides a split: GP-GOMEA is better on Air and Con, and BASE-TLS is better on EnC, EnH and Dow.

| Comparison (test NMSE, 5 datasets, 50 pairs) | Family | Ratio | A lower | B lower | Holm p | Verdict |
|---|---|---|---|---|---|---|
| BASE-TLS vs GP-GOMEA with LS | F7 | 0.941 | 28 | 22 | 0.24 | tie |
| **BASE-TLS vs GP-GOMEA without LS** | F7 | 0.472 | 48 | 2 | 4.9e-9 | **better** |

Per dataset, BASE-TLS against GP-GOMEA with LS (F8, 10 pairs each, Holm over 6):

| Dataset | BASE-TLS | GP-GOMEA with LS | Ratio | BASE-TLS lower | Holm p | Verdict | Evaluations: BASE-TLS | Evaluations: GP-GOMEA |
|---|---|---|---|---|---|---|---|---|
| Air | 34.7 | 25.3 | 1.413 | 0 | 0.012 | worse | 26.0 thousand | 9.7 million |
| Con | 23.6 | 17.4 | 1.392 | 0 | 0.012 | worse | 33.3 thousand | 13.8 million |
| EnC | 4.37 | 5.70 | 0.707 | 10 | 0.012 | **better** | 42.3 thousand | 17.6 million |
| EnH | 1.47 | 3.04 | 0.506 | 10 | 0.012 | **better** | 40.2 thousand | 17.6 million |
| Tow | 11.4 | 12.5 | 0.914 | 8 | 0.037 | tie | 17.7 thousand | 4.4 million |
| Dow | 15.7 | 21.4 | 0.720 | 10 | 0.012 | **better** | 38.3 thousand | 13.4 million |

(Median test NMSE and median evaluations per run.)

### How far the computation goes

* **Evaluations:** BASE-TLS did 15.8–45.6 thousand evaluations in 1,000 s (pooled median 33.3
  thousand). That is about 16–45 per second. GP-GOMEA with LS did a median of 13.8 million.
* **Demes:** Air, Con, EnC and EnH used 2–5 demes with evaluations per run, and Tow used 1–2. On
  Dow, each run used only 1 deme for the full 1,000 s. In 57 of the 60 runs, the last deme stopped at
  the time limit. In the other 3, it ended by convergence or stagnation, and 2 of these runs then
  started demes with no evaluations before the stop (EnH split 7: 5, Tow split 4: 2).
* **Training error over time** (pooled over 5 datasets; the median best training NMSE, divided by
  the final training NMSE of GP-GOMEA with LS on the same split):

| Wall time (s) | 3 | 10 | 29 | 100 | 287 | 619 | 1,000 |
|---|---|---|---|---|---|---|---|
| BASE-TLS | 3.18 | 2.52 | 2.16 | 1.62 | 1.13 | 0.91 | 0.85 |
| GP-GOMEA with LS | 2.10 | 1.71 | 1.38 | 1.11 | 1.03 | 1.00 | 1.00 |
| GP-GOMEA without LS | 3.98 | 2.80 | 2.56 | 2.07 | 1.96 | 1.93 | 1.90 |

* GP-GOMEA with LS is faster at the start. After about 300 s, its training error changes very
  little.
* BASE-TLS starts more slowly but continues to improve to the end. Its pooled median goes below
  GP-GOMEA's at about 420 s and ends 15 % lower. From 619 s to 1,000 s it still fell by 7 %.
* **Per evaluation**, BASE-TLS is much more efficient. At about 20,000 evaluations its value is 1.11
  against 2.21 for GP-GOMEA with LS. GP-GOMEA reached the same level (1.20) only near 1 million
  evaluations.

### Medians (5 datasets pooled, 1,000 s)

| Arm | Test NMSE | Training NMSE | Evaluations | Peak memory (MB) | Size (own node count) |
|---|---|---|---|---|---|
| BASE-TLS | 11.4 | 10.1 | 33.3 thousand | 638 | 77.5 |
| GP-GOMEA with LS | 12.5 | 12.0 | 13.8 million | 795 | 31 |
| GP-GOMEA without LS | 23.8 | 22.9 | 23.9 million | 1,594 | 31 |
| MOSES (rescored) | 38.9 | 39.0 | 55 thousand | 570 | 198.5 |

(The pooled medians fall on Tow's runs because the datasets differ in level. The tests use paired
ratios.)

### Observations (not tested)

* **Lower training error does not give a lower test error here.** BASE-TLS ends with the lower
  training error (pooled curve: 15 % lower), but the test result is a tie. On Air and Con, BASE-TLS
  also has the higher training error (medians: Air 33.5 against 25.8, Con 21.5 against 15.5), so it
  loses there in the search or the fit.
* **A longer limit** would probably help BASE-TLS more than GP-GOMEA, because only BASE-TLS still
  improves at 1,000 s. This is not measured.
* **Size:** BASE-TLS's programs are larger than GP-GOMEA's (median 77.5 against 31 nodes; each tool
  counts nodes in its own way).
* **Memory:** BASE-TLS peaked at 302–1,183 MB per run, well below the 6,144 MB limit. Each run took
  1,001–1,039 s of wall time.
* **Tow:** BASE-TLS did fewer evaluations in 1,000 s (median 17.7 thousand) than the 20,000 of the
  earlier runs.

### Limits

* **Time budgets depend on the machine and its load.** GP-GOMEA with LS (part B) ran 16 at a time.
  GP-GOMEA without LS and BASE-TLS ran 2 at a time (Dow 1 at a time) at nice 19, beside the user's
  work. The evaluation counts above show what each arm got.
* **Training levels compare only roughly.** GP-GOMEA's training error uses its own split of train
  plus validation. The test NMSE compares exactly.
* **BASE-TLS fits a coefficient to each term.** GP-GOMEA's linear scaling fits only a + b·f. So the
  result does not separate the search from the fit.
* **Yacht is out**, as in amendment A2.

### Files

* `phase1bn-results/a3/`: `contrasts.csv` (F7, F8), `medians.csv`, `run_health.csv`,
  `curves_by_dataset.json`, `curves_pooled.json`. Made by `tools/gomea/phase1bn_a3_report.py`.
* Raw runs: `../gomea-results/phase1bn/phase1bn-base-1000s/`.

## Possible next steps (agent proposals, not decided)

1. Run the 8 failed Yacht runs again, 1 at a time, with a 6,144 MB limit (about 2.5 h). Then Yacht
   can come back into the comparisons.
2. The same comparisons at 100,000 evaluations: about 30–40 CPU-h for MOSES.
3. (Done in amendment A2: GP-GOMEA with linear scaling against BASE-TLS at 20,000.)
