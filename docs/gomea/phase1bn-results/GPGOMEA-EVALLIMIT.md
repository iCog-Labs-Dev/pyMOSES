# GP-GOMEA with an exact evaluation limit (Phase 1bn, amendment A1)

**Why.** GP-GOMEA (upstream 750220c) checks `--evaluations` once per IMS cycle
(`src/RunHandling/IMSHandler.cpp`, the top of the `while` loop). One cycle can run generations of
several populations. With population 64 and `--evaluations 20000`, the old binary did 20,018–26,097
evaluations on the 8 splits below. Amendment A1 of `docs/gomea/PHASE1BN-PREREGISTRATION.md` asks
for an exact limit.

**The patch:** `gpgomea-evallimit.diff` (SHA-256
`e0f47bb92003d2572bbdf049ffd332b89efb9a5f0e593e5163526492e5d8d3bb`), 7 files, 60 lines added
and 2 lines removed.

* `Fitness` gets `evaluation_limit` (0 = no limit) and `EvaluationLimitReached()`
  (`evaluations >= evaluation_limit`). `IMSHandler::Start` sets the limit from `--evaluations`.
  `IMSHandler::Terminate` sets it to 0 again, so the final report evaluates as before.
* No evaluation of the search after the limit:
  * the IMS loop: no new run and no new generation (a check before each run's turn);
  * the evaluation of a population (`GetPopulationFitness`, also the first population of a new
    IMS run): a solution after the limit is not evaluated and gets the fitness +inf;
  * GOM (`GOMVariator::GOM`): a check before each trial, before any node changes, so no change
    is kept without an evaluation;
  * the coefficient mutation (`CoeffMutGOMStyle`), the replacement of the worst solutions and the
    batch re-evaluation: a check before each evaluation. Phase 1bn uses none of these options.
  * 750220c has no forced improvement step, so there is no check for it.
* The elitist stays the best evaluated solution. When the first population of a new IMS run uses
  the last evaluations, that run does no generation; `EvolutionRun::UpdateElitist` (the elitist
  update of `DoGeneration`, without a generation) lets its best evaluated solution become the
  elitist. A solution that was not evaluated has the fitness +inf and is never an elitist. A GOM
  offspring that stops early is a copy of its parent, with the parent's evaluated fitness.
* The validation choice of the final solution and the report lines do not change.
* The checks assume one thread (`--parallel 1`, as the runner passes).

**Evaluation count.** With `--evaluations 20000`, the search does exactly 20,000 evaluations (the
last row of `stats_generations.txt`). The stdout line "Evaluations:" shows 20,001: the "Train fit"
line evaluates the final solution once more, as before. `gpgomea_sr_runner.py` reports the search
count as `actual_evals` and checks that the stdout count is that count plus 1.

## Build

The local GP-GOMEA repository (`../OpenCog/GP-GOMEA`) and the phase 1b build
(`../gomea-results/phase1b/gpgomea-build`) do not change. From the repository root:

```bash
P=../gomea-results/phase1bn
git clone ../OpenCog/GP-GOMEA $P/gpgomea-src            # 750220c
git -C $P/gpgomea-src apply "$PWD/docs/gomea/phase1bn-results/gpgomea-evallimit.diff"
mkdir -p $P/gpgomea-build && cd $P/gpgomea-build
cp ../../phase1b/gpgomea-build/armadillo-14.0.2.tar.gz .
echo "a067616d88af8d993fce1c73e1ebcf66aa57551a8bc6ba5b7f62b7b99991d207  armadillo-14.0.2.tar.gz" | sha256sum -c -
tar xzf armadillo-14.0.2.tar.gz && cd -
nice -n 19 bash tools/gomea/build_gpgomea.sh $P/gpgomea-src $P/gpgomea-build
```

`build_gpgomea.sh` writes `gpgomea` (the patched source) and `gpgomea-instr`. A fresh clone of
750220c plus `git apply` of the diff gives the same `src/` as the built source (`diff -r`).

* Toolchain: g++ (GCC) 16.2.1 20260810 (`gcc 16.2.1+r23+gd564253eb6c8-1`), `-std=c++17 -O2
  -fopenmp`, Armadillo 14.0.2 (header-only), Boost 1.92.0, Python 3.14.8 and numpy 2.5.4
  headers, LAPACK and BLAS 3.12.1 (reference).
* The patched binary: `gpgomea`, SHA-256
  `96d5c8cc572e0d235c0444c80352c11f477117bfe03d2759c15daf9015eb323d`. The phase 1bn manifest
  names it (`"binary_sha256"`); the runner refuses another binary and writes the hash into each
  summary.
* Control: the same script on the unpatched 750220c source gave a binary with the SHA-256 of the
  old phase 1b binary (`bfbfbf47420c500a387c5f0220230eb1ba71f6cb0085c98f2da222da33ecd1d4`). So
  this toolchain reproduces the old binary, and every difference below comes from the patch.

## Evidence

**1. No change when the limit is off or does not bind.** The old and the patched binary, the
same seed, split 1, functions + − × AQ, ERC, GOMEA, height 4, IMS 4_1, population 64 and
`--validation`. The comparison: `stats_generations.txt` without the time column, and the stdout
lines "Best solution found", "Number of nodes", "Train fit", "Validation fit", "Test fit",
"Evaluations" (and "Linear scaling coefficients"). All 17 cases are byte-identical:

| Case | Datasets | Seeds | Identical |
|---|---|---|---|
| `--generations 10`, no evaluation limit | Air, Yac, Tow, Dow | 1, 2 | 8/8 |
| `--generations 10 --evaluations 100000000` (does not bind) | Air, Yac, Tow, Dow | 1, 2 | 8/8 |
| `--generations 10 --linearscaling` | Yac | 1 | 1/1 |

These runs did 23,342–31,326 evaluations each.

**2. The limit is exact.** The phase 1bn setting (`configs/gomea/phase1bn/phase1bn-gpgomea.json`:
the standardized target, `--evaluations 20000 --generations -1`), through
`gpgomea_sr_runner.py`. "Search" is the last row of `stats_generations.txt`; the stdout count has
the one extra "Train fit" evaluation. The end check of the runner passes for all 16 runs.

| Split | Old binary: search / stdout | Patched binary: search / stdout |
|---|---|---|
| Air s1 | 22,272 / 22,273 | 20,000 / 20,001 |
| Air s81 | 20,648 / 20,649 | 20,000 / 20,001 |
| Yac s1 | 21,771 / 21,772 | 20,000 / 20,001 |
| Yac s81 | 25,287 / 25,288 | 20,000 / 20,001 |
| Tow s1 | 21,791 / 21,792 | 20,000 / 20,001 |
| Tow s81 | 20,018 / 20,019 | 20,000 / 20,001 |
| Dow s1 | 22,292 / 22,293 | 20,000 / 20,001 |
| Dow s81 | 26,097 / 26,098 | 20,000 / 20,001 |

**3. The same search up to the limit.** In each of the 8 pairs, all rows of the patched
`stats_generations.txt` except the last (the generation in which the limit binds) are equal to the
rows of the old binary (without the time column).
