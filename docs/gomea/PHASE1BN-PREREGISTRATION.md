# Phase 1bn pre-registration: C++ GP-GOMEA vs C++ MOSES at 20,000 evaluations (local)

**Status:** approved by the user on 2026-12-01 ("Yes I approve"). Written before any run of this
phase. A local phase; the server runs round 18 at the same time.

## Why

Phase 1f part B compared C++ GP-GOMEA with classic C++ MOSES at equal wall time (1,000 s per
run). GP-GOMEA was better on all 10 datasets. But in the same time it did 3.7–24 million
evaluations per run, and MOSES did 24–187 thousand. So that test mixed speed with search
quality. This phase compares the two tools at an equal number of evaluations.

**Origin of each idea:**
* Equal evaluations, 20,000 first: the user ("How about based on number of evaluation instead of
  time alone?", "can we just do the 20K Comparison for now?").
* No linear scaling in GP-GOMEA: the user ("we need to disable it for it so the comparison is
  fair"). C++ MOSES has no linear scaling.
* Start population 64 for GP-GOMEA: the agent. GP-GOMEA checks its evaluation limit only at the
  end of a generation. At a 20,000 limit on split 1 of Air, Yac, Tow and Dow, the agent measured
  25,363–35,898 evaluations with population 500 (the paper value), 22,385–28,562 with 128 and
  20,390–21,687 with 64.
* The same standardized target for both tools: the agent. Without linear scaling, GP-GOMEA must
  fit the target's offset and scale with its own constants. MOSES trains on the target scaled to
  mean 0 and sd 1 (part B). The rescale does not change the NMSE.
* BASE-TLS of round 16 on the same plots: the agent, as a reference only.

## Data

* **Datasets:** Air, Con, EnC, EnH, Tow, Yac and Dow (the datasets of rounds 16–18).
* **Splits:** 81–90, written by `tools/gomea/sr_datasets.py` from `data/gomea-sr`. They must be
  identical to the splits of round 16 (checked against the server's `splits.json` values).
* **Metric:** test NMSE = 100·MSE/var(y). Lower is better.

## Arms

| Arm | Tool | Setting |
|---|---|---|
| MOSES-CPP-20K | C++ MOSES | The part B setup (`configs/gomea/phase1f/partB-moses.json`), with `-m 20000`, no time limit and log level INFO (for the per-deme "Stats:" lines). The output is chosen on validation, as in part B. |
| GPG-NOLS-20K | C++ GP-GOMEA | The part B setup (`configs/gomea/phase1f/partB-gpgomea.json`, IMS g = 4, height 4, ERC, functions + − × AQ) without `--linearscaling`, with `--popsize 64`, `--evaluations 20000`, `--generations -1` and no `--time`. The target is standardized as for MOSES. |
| BASE-TLS | pyMoses GOMEA | Round 16 runs (`phase1bk-sr`, `phase1bk-sr-Dow`), 20,000 evaluations. No new runs. A reference only: it fits its own per-term least squares. |

## Measures

* **Primary:** test NMSE.
* **Secondary:** train NMSE, actual evaluations, CPU seconds, peak memory, program size (each
  tool's own node count; the representations differ, so the size is descriptive only).
* **Progress curve:** the best training NMSE against evaluations. MOSES gives it per deme
  ("Stats:" lines), GP-GOMEA per generation (`stats_generations.txt`), BASE-TLS from its anytime
  records.

## Tests and the verdict rule

* Paired by split. Wilcoxon signed-rank test on the log ratio. The ratio is exp(median log
  ratio).
* **Verdict:** "better" or "worse" needs Holm p < 0.025 and a ratio at least 10 % from 1. Else
  "tie".
* **Family F1 (primary):** GPG-NOLS-20K vs MOSES-CPP-20K, test NMSE, per dataset (7 datasets, 10
  pairs each). Holm over 7.
* **Family F2:** pooled over the 6 datasets without Dow (60 pairs), test NMSE: GPG-NOLS-20K vs
  MOSES-CPP-20K, BASE-TLS vs MOSES-CPP-20K, BASE-TLS vs GPG-NOLS-20K. Holm over 3.
* **Descriptive:** all secondary measures, per dataset and pooled.

## Known differences that remain

* **Evaluations:** each tool counts one scored program as one evaluation. Both can go past the
  limit; the report gives the actual count of each run.
* **Functions:** MOSES has no analytic quotient; GP-GOMEA has no sin, exp or log (MOSES excludes
  them too, as in part B).
* **Size:** GP-GOMEA has a fixed template (height 4, at most 31 nodes); MOSES has no size cap.
* **Constants:** MOSES constants are knobs; GP-GOMEA constants are ERCs.

## Run

* **Where:** this machine, at nice 19, 6 runs at a time (6.1 GB of memory was free on
  2026-12-01; MOSES used at most 1.3 GB per run in part B, and GP-GOMEA used 24–34 MB at 20,000).
* **Limits:** 4,096 MB per run (part B value), wall cap 7,200 s per run.
* **Estimate:** MOSES about 7–10 CPU-h from the part B evaluation rates; GP-GOMEA under 5 min.
  Wall time about 1.2–1.7 h.
* **Gate:** the related tests pass and a smoke run (split 81 of Tow and Yac, both arms) gives
  complete outputs. The smoke NMSE values are not read.

## Outputs

* Raw runs in `../gomea-results/phase1bn/`; the report tables in `docs/gomea/phase1bn-results/`.
* A findings document after the run, and a new dashboard artifact.
* **No adoption rule:** this phase decides no default.

## Amendment A1 (2026-12-01, before any full run; approved by the user: "Yes let's approve the changes.")

The build and its smoke run (split 81 of Tow and Yac; no NMSE read) showed two fairness problems.

1. **No linear fit at scoring for MOSES.** The part B runner fits a + b·f on train to each MOSES
   candidate, selects the candidate on that fitted validation NMSE and reports that fitted test
   NMSE (`moses_sr_runner.py`, `nmse_scaled`). GPG-NOLS-20K has no such fit. Change: MOSES-CPP-20K
   selects its candidate on the validation NMSE of the program's own output, and `test_nmse` is that
   program's own test NMSE. The fitted values stay in the summary as a secondary, descriptive result.
   Origin: the build subagent found it; the agent proposed the change.
2. **An exact evaluation limit for GP-GOMEA.** GP-GOMEA checks the limit once per IMS cycle
   (`src/RunHandling/IMSHandler.cpp:47`, upstream 750220c), and one cycle can run generations of
   several populations. The smoke run did 25,287 evaluations on Yac (26 % over). Change: a small
   source patch stops all variation at the limit, built as a separate binary; the old binary does not
   change. Population 64 stays. Origin: the agent.

**Text fix:** the part B target rescale is y' = 10(y − mean)/sd (sd 10, not 1). GPG-NOLS-20K gets
the same transform. The NMSE does not change.

## Amendment A2 (2026-12-01, after the A1 results; approved by the user: "yes let's do that. Let's run both the GP-GOMEA with linearscaling at 20K and GP-GOMEA without one at the 1000s limit")

**Why.** At 20,000 evaluations without linear scaling, GP-GOMEA tied MOSES. At 1,000 s (part B) it was
better on every dataset. Between the two tests, two things changed together: the evaluations and
linear scaling. The two new arms separate them. Origin: the agent proposed the 20K arm; the user added
the 1,000 s arm.

**New arms** (7 datasets: Air, Con, EnC, EnH, Tow, Yac, Dow):

| Arm | Splits | Setting |
|---|---|---|
| GPG-LS-20K | 81–90 | GPG-NOLS-20K with `--linearscaling` (same patched binary, population 64, standardized target). |
| GPG-NOLS-1000S | 1–10 (part B) | The part B GP-GOMEA argv without `--linearscaling`: population 500, IMS 4_1, `--time 1000`, `--generations -1`; standardized target; the patched binary (identical to the old one when no evaluation limit is set). 4,096 MB per run, wall cap 1,800 s. |

**Partners, no new runs:** at 20K, the phase 1bn arms; at 1,000 s, the part B runs GPG-IMS4 (with linear
scaling) and MOSES-CPP (splits 1–10). The MOSES partner is rescored offline with the A1 rule: from its
10 stored candidates, the selection and the test NMSE use the program's own output, with no fit.

**Families** (test NMSE, paired by split; the verdict rule of this phase):
* **F3** (20K, pooled over the 6 datasets without Dow, Holm over 3): GPG-LS-20K vs GPG-NOLS-20K;
  GPG-LS-20K vs MOSES-CPP-20K; BASE-TLS vs GPG-LS-20K.
* **F4** (20K, per dataset, Holm over 7): GPG-LS-20K vs MOSES-CPP-20K.
* **F5** (1,000 s, pooled over 6, Holm over 2): GPG-NOLS-1000S vs MOSES-1000S (rescored);
  GPG-NOLS-1000S vs GPG-LS-1000S (part B).
* **F6** (1,000 s, per dataset, Holm over 7): GPG-NOLS-1000S vs MOSES-1000S (rescored).
* **Descriptive:** evaluations, CPU, memory and size per run, and training error against evaluations.

**Limits:** a time budget depends on the machine and its load. Part B ran on this machine with 16 runs
at a time; the new arm runs at nice 19 beside the user's work, so the report gives the evaluations of
each run. The 20K cells (splits 81–90) and the 1,000 s cells (splits 1–10) are not paired with each
other.

**Run:** local, nice 19. GPG-LS-20K first (under a minute), then the offline rescoring, then
GPG-NOLS-1000S with W = floor((available MB − 1,000) / 1,000), from 1 to 6, at its start (part B
GP-GOMEA used a median of 0.4–1.6 GB per run and at most 3.0 GB). About 19.4 CPU-h: about 10 h at
W = 2, about 5 h at W = 4.
