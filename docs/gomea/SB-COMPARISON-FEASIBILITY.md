# SB comparison: feasibility note (2026-12-10)

**Status:** draft, not approved. Agent-written. No round ran.

**Later finding (the round 20 merge, 2026-12-10, from reading only):** the protected division
`p/` has no `Invert`, so RDO stops with an uncaught exception below a `p/` node. The smoke
below used `+_-_*_aq`, which has no such operator. See `SERVER-ROUND20-PREREGISTRATION.md`, O1.

**Request (the user, through the coordinator, 2026-12-10):** compare BASE-TLS with an existing
semantic backpropagation (SB) system for symbolic regression, on paired data. Do not build SB
into MOSES.

**Origin:** the idea is B2 in `BACKLOG.md` and item 2 of `LITERATURE-2026-11-06.md` (the user
and the agent). This note checks only whether an existing implementation can run.

## Decision

**Usable.** The authors' GP-GOMEA code base has SB with the Random Desired Operator (RDO), with
linear scaling (LS) in the error and LS within library search. The binary of Phase 1bn (the
exact evaluation limit) runs it from the CLI. In the smoke, 2 of 4 runs stopped at exactly
20,000 evaluations. The other 2 (Air, Tow) ran out of memory at the 3,500 MB limit, because of
the output caching. So the setting is usable, but it needs a memory decision (pre-registration
draft, "Memory and time").

## The implementation

| Item | Fact | Where it was read |
|---|---|---|
| Repository | https://github.com/marcovirgolin/GP-GOMEA | clone in `../pyMoses-sb-ext/GP-GOMEA` |
| Commit | `750220c` (the Phase 1b/1bn base). The head `7a9c690` (2025-09-26) adds only R bindings (`src/CMakeLists.txt`, `src/gpgomea_rcpp.cpp`); `git diff 750220c 7a9c690 -- src` has no other file | `git diff --stat` |
| Licence | Apache 2.0 | `LICENSE` |
| The paper's own pointer | GECCO 2019, Section 6: "developing all algorithms in the same C++ code base, which can be found at: https://goo.gl/UbFFSU" (a short link; not resolved by the agent). The README of the repository lists the GECCO 2019 paper as a work of this code | paper p. 1088; `README.md` |
| SB | `SemanticBackpropagator::ComputeSemanticBackpropagation` inverts each ancestor of the chosen node (`Node::GetDesiredOutput`) | `src/Semantics/SemanticBackpropagator.cpp` |
| LS with SB ("+LS") | with `--linearscaling`, the root target is (y − a)/b, with (a, b) the LS terms of the current tree | same file |
| RDO | `SubtreeVariator::SubtreeRDO`: clone, node at a uniform random depth (`--unifdepthvar`), SB, library search, swap. An impossible desired output or no subtree returns the clone | `src/Variation/SubtreeVariator.cpp` |
| LS within library search ("xLS") | `--sblibtype <type>_<height>_<size>_l_n`: `n` normalizes the library outputs, `l` parses the library linearly and fits (a, b) per library tree. The inserted subtree is `a + b × T` (up to 4 extra nodes, random child order) | `SemanticLibrary.cpp`, `SubtreeVariator.cpp` (`FindSubtreeForSemanticBackpropagationReplacement`) |
| Library types | `p` population (rebuilt each generation from all unique-output subtrees, the smallest kept), `rd` random dynamic, `rs` random static | `EvolutionState.cpp`, `EvolutionRun.cpp` |
| Example settings of the authors | `params/params_semback.txt`: popsize 1000, generations 500, maxsize 1000, `sblibtype p_12_9999_l_n`, `sbrdo 1.0`, `syntuniqinit 1000`, `caching`, `linearscaling` | file |
| Function set | `--functions +_-_*_aq` (AQ = analytic quotient); terminals: features and ERC | CLI |
| ERC range | U[−5 max\|x\|, 5 max\|x\|] over the training features (code). The paper says U[min, max] of the features: a mismatch between paper and code | `EvolutionState.cpp`; paper Table 1 |
| Evaluation count | `Fitness::evaluations` counts one per full-tree evaluation on the training rows (`SymbolicRegressionFitness::ComputeFitness`). The library build, SB and library search call `GetOutput` directly and are **not counted** | `grep evaluations++` |
| Evaluation cap | upstream: checked once per generation (overshoot up to one population). The Phase 1bn patch (`docs/gomea/phase1bn-results/gpgomea-evallimit.diff`) gives +inf without evaluation after the limit in `GetPopulationFitness`, the path of tree-based GP too. Smoke: 20,000 in the log, 20,001 on stdout (the final "Train fit") | smoke below |
| Output | stdout: `Best solution found`, `Number of nodes`, `Train fit`, `Test fit` (MSE of the scaled model), `Evaluations`, `Running time`; `stats_generations.txt` per generation. `gpgomea_sr_runner.py` parses all of these | runner |
| Size | `Number of nodes` counts the tree; the outer a, b of `--linearscaling` are not in it. The xLS nodes are in it | code |
| Threads | `--parallel 1` (the runner sets it); RDO has `omp parallel for`, one thread here | code |

**Other implementations (not checked further):** the coordinator's lead, Virgolin et al. 2021
(EvCo 29(2), Section 8.1), used GP-RDO from the same code base ("https://goo.gl/15tMV7"), with
RDO rate 0.9 and subtree mutation 0.1, and no LS within the library. SRBench listed SBP-GP from
this code base; its current master has no SBP-GP files (the agent did not find the old config).
The agent did not look for an independent RDO code base for regression.

## The papers: measured results on our datasets

**GECCO 2019** (Virgolin, Alderliesten, Bosman, DOI 10.1145/3321707.3321758; author copy
https://ir.cwi.nl/pub/28890/28890.pdf, 9 pages, SHA-256 `7510e956…dc59cbd`). Setup (Table 1,
p. 1088): popsize 500, 100 generations or 1000 s, functions {+, −, ×, ÷AQ}, features and ERC,
ramped half-and-half 2–6, height ≤ 12, nodes ≤ 500, tournament 4, elitism 1, RDO rate 1.0,
caching. 30 runs, random 75 %/25 % train/test split per run, Wilcoxon signed-rank paired by
seed, Bonferroni. All 10 datasets (A, B, C, D, Ec, Eh, T, Wr, Ww, Y; Table 3).

Measured (median NMSE in %, RDOxLS+LS = the arm of this draft; copied from the PDF text):

| Data set (p. 1090) | Table 5 (100 gen.) train / test | Table 6 (1000 s) train / test | SGP+LS, Table 6, train / test |
|---|---|---|---|
| Air (A) | 15 / 19 | 16 / 20 | 19 / 22 |
| Bos (B) | 9.4 / 14 | 8.7 / 14 | 9.0 / 14 |
| Con (C) | 12 / 15 | 12 / 15 | 13 / 16 |
| Dow (D) | 13 / 15 | 13 / 15 | 14 / 16 |
| EnC (Ec) | 2.8 / 3.2 | 2.6 / 3.2 | 3.3 / 3.8 |
| EnH (Eh) | .32 / .40 | .28 / .35 | .77 / .91 |
| Tow (T) | 7.5 / 9.5 | 9.0 / 11 | 11 / 12 |
| WiR (Wr) | 57 / 65 | 57 / 63 | 58 / 62 |
| WiW (Ww) | 63 / 68 | 66 / 69 | 66 / 69 |
| Yac (Y) | .13 / .30 | .10 / .33 | .16 / .33 |

* Also measured: Table 4 (p. 1089), LS with SB (sLS) against LS independent of SB (iLS) and no LS,
  100 generations; sLS best on 10/10 (training) and 10/10 (test) data sets by the "# Best" row.
* Measured (p. 1089): for 100 generations, RDO took "around 20 times longer" than SGP on Yacht and
  "around 100 times longer" on Tower.
* Measured (p. 1091, Discussion): best trees of RDOxLS+LS about 360 nodes, SGP+LS about 325 nodes
  (1000 s budget, mean over data sets).
* Claims (not measured as such): "overall the best performance among all tested GP algorithms"
  (abstract); the size difference is "largely unimportant" (p. 1091); runs "can already employ a
  few GB of memory" with caching (p. 1088).
* The text does not give the evaluation count of a run. 100 generations at popsize 500 is about
  50,500 evaluations (the agent's arithmetic, not a paper value).

**EvCo 2021** (DOI 10.1162/evco_a_00278, arXiv 1904.02050, Section 8): GP-RDO without LS in the
library, under size limits of 15–63 nodes, 1000 s. Measured: "performs poorly on all problems,
with all settings" and significantly worse than GP-GOMEA "almost everywhere". Claim: "The strict
size limitation basically breaks GP-RDO."

## Smoke (4 runs; the NMSE was not read)

Split 81, 20,000 evaluations, the SB-LS argv of the draft, the patched binary
(SHA-256 `96d5c8cc…3d`, checked by the runner), `nice -n 19`, `ulimit -v 4000000`,
`mem_limit_mb` 3500, one run at a time.

| Run | Training rows | Status | Search evaluations | CPU s | Peak RSS (MB) | Nodes |
|---|---|---|---|---|---|---|
| Yac s81 | 154 × 6 | ok, end check pass | 20,000 (stdout 20,001) | 53 | 624 | 199 |
| Air s81 | 753 × 5 | error: `std::bad_alloc` at the 3,500 MB limit | 18,000 when it stopped | 186 | 3,468 | – |
| Tow s81 | 2,501 × 25 | error: `std::bad_alloc` at the 3,500 MB limit | 3,000 when it stopped | 81 | 3,471 | – |
| Dow s81 | 534 × 57 | ok, end check pass | 20,000 (stdout 20,001) | 170 | 2,154 | 223 |

* The log of each run shows "tree-based Standard GP", "RDO probability: 1", "Semantic
  backpropagation library: P, height=12, size=9999, linear library parse, normalization enabled",
  "linear scaling enabled", "node output caching enabled" and one library build per generation.
* **Memory is the main risk.** With `--caching`, the memory grows with the training rows and the
  tree sizes. The agent's arithmetic (not measured): one cached node output on Tow is
  2,501 × 8 B ≈ 20 kB; 500 trees of up to 500 nodes give up to 250,000 cached outputs, about
  5 GB, plus the offspring and the library clones. So Tow can need 10–20 GB per run.
* CPU on a busy machine at `nice -n 19`; only a coarse guide.

## Main mismatches (detail in the pre-registration draft)

1. **Equal evaluations favour SB.** The library build, SB and library search do not count.
   CPU per evaluation is much higher than for BASE-TLS. An equal-CPU arm answers this.
2. **Size.** RDOxLS+LS grows large trees (paper: about 360 nodes); BASE-TLS is much smaller. The
   comparison of size is descriptive, and the size rule differs (see the draft).
3. **Rows.** BASE-TLS trains on `train.csv` and picks its reported candidate on `val.csv`. SB-LS
   trains on `train.csv` only and has no validation choice (one run, one elitist).
4. **Budget.** At popsize 500, 20,000 evaluations is about 39 generations, less than the paper's
   100. 100,000 is about 199 generations.
