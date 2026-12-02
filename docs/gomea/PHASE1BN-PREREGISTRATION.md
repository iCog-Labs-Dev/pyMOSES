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

## Amendment A3 (2026-12-02, after the A2 results; approved by the user: "Please proceed.")

**Why.** The user asked to compare BASE-TLS with GP-GOMEA at the same 1,000 s limit: "I want to see
how far the computation goes for this one." Origin: the user. The agent proposed the design below.

**What is known before the run** (round 16 server runs, BASE-TLS at 20,000 and 100,000 evaluations):
BASE-TLS does about 35–70 evaluations per second early in a run and 12–28 per second near 100,000, so
in 1,000 s it will probably reach about 10,000–50,000 evaluations. Its memory grows with the run (Dow
at 100,000 went above 8 GB and failed). Its demes end mostly by convergence or stagnation, not by
their evaluation budget, so a time limit with a very large evaluation limit leaves the deme schedule
mostly the same.

**New arm: BASE-TLS-1000S.** pyMoses `moses -a gomea` with the round 16 BASE-TLS argv unchanged
(`configs/gomea/phase1bk/sr.json`), and the runner's time budget `{"time_s": 1000}`
(`--max-time 1000 -m 1000000000`, the same stop as the part B MOSES runs; wall time).

| Item | Value |
|---|---|
| Datasets | Air, Con, EnC, EnH, Tow, Dow. Yacht is out (the user's rule of 2026-12-02). |
| Splits | 1–10 (part B), paired by split with the 1,000 s GP-GOMEA arms. |
| Runs | 60, local, nice 19, 1 thread each (`OMP_NUM_THREADS=1` and the BLAS thread variables). |
| Limits | 6,144 MB per run (RLIMIT_AS), wall cap 2,400 s per run. |
| Order | Step 1: Air, Con, EnC, EnH, Tow (50 runs) with W = floor((MemAvailable MB − 1,000) / 1,500), from 1 to 3, at its start. Step 2: Dow (10 runs), 1 at a time. |
| Failed run | It counts as a loss for BASE-TLS in its pair (the phase's rule). The report gives the count. |

**Partners, no new runs:** GPG-LS-1000S (part B GP-GOMEA with linear scaling) and GPG-NOLS-1000S
(amendment A2), splits 1–10.

**Families** (test NMSE, paired by split; the verdict rule of this phase):
* **F7** (pooled over Air, Con, EnC, EnH, Tow; 50 pairs; Holm over 2): BASE-TLS-1000S vs GPG-LS-1000S;
  BASE-TLS-1000S vs GPG-NOLS-1000S.
* **F8** (per dataset, 6 datasets, Holm over 6): BASE-TLS-1000S vs GPG-LS-1000S.
* **Descriptive ("how far the computation goes"):** for each run, the evaluations reached by the
  stop, the demes and their end reasons, the generations, CPU, peak memory and program size; the
  median best training NMSE against wall seconds and against evaluations, per dataset, beside the
  GP-GOMEA arms; MOSES-1000S (rescored) and BASE-TLS at 20,000 (splits 81–90, not paired) as
  context.

**Limits:** a time budget depends on the machine and its load. GPG-LS-1000S ran 16 at a time,
GPG-NOLS-1000S 2 at a time, and BASE-TLS-1000S runs 1–3 at a time, so the report gives the
evaluations of each run. BASE-TLS fits a coefficient to each term; GP-GOMEA's linear scaling fits
only a + b·f.

**Gate:** the related tests pass, and a smoke run (split 1 of Tow and Dow, a short time limit) gives
complete outputs, with progress points that carry wall seconds. The smoke NMSE values are not read.

**Estimate:** about 17 run-hours: about 17 h at W = 1, 9 h at W = 2, 6 h at W = 3 (free memory was
3.9 GB on 2026-12-02).
