# Phase 1bn findings: C++ GP-GOMEA vs C++ MOSES at 20,000 evaluations

**Status:** complete (2026-12-01). 210 runs, all ok: 70 GP-GOMEA and 70 MOSES runs on this machine,
and 70 BASE-TLS runs from round 16. Every run did exactly 20,000 evaluations.
**Protocol:** `PHASE1BN-PREREGISTRATION.md` with amendment A1. **Results:** `phase1bn-results/`,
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

## Possible next steps (agent proposals, not decided)

1. GP-GOMEA with linear scaling against BASE-TLS at 20,000: both tools then have a linear fit,
   which tests GOMEA's search in the two systems on fairer terms. Cost: under 1 CPU-h.
2. The same comparison at 100,000 evaluations: about 30–40 CPU-h for MOSES.
