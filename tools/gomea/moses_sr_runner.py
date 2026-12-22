"""Run MOSES (classic C++ or pyMoses) on the Phase 1f regression datasets.

Usage (from the repository root)::

    .venv/bin/python tools/gomea/moses_sr_runner.py MANIFEST OUTPUT_ROOT [--workers N]
        [--only REGEX]

A manifest (JSON) has these keys:

* `name`, `datasets_dir` (built by `sr_datasets.py`), `datasets`, `splits`,
  `wall_cap_s`, and optionally `mem_limit_mb` (RLIMIT_AS per run);
* `arms`: `{arm: {"binary": path, "argv": [extra MOSES flags], "budget": {"evals": N} |
  {"time_s": T}}}`. An argv element may hold the placeholder `{K*n_train}` (K a positive
  integer; server round 12): the runner puts the integer K times the number of training rows
  of the run's split in its place (`resolve_argv`), so one arm can pass a value that scales
  with the dataset (BASE-DIV: `--diversity-pressure {6*n_train}`). An element without the
  placeholder goes to MOSES unchanged. An arm may also carry `"terms_guard": "val"` (server
  round 13, TLS-G; see "TLS-G" below). `expand` refuses it on an arm without
  `--linear-scaling terms` in its argv, and refuses any other value;
* optionally `"clip_test_nmse": true` (server round 13): every run of the manifest gets
  `test_nmse_clipped` in its summary (see below). Without the key (or with false) the
  summary does not change. `expand` refuses a value that is not true or false;
* optionally `"plain_nmse": true` (backlog 12.2, after server round 13): every
  `--linear-scaling terms` run of the manifest gets the plain-scaling fields (see below).
  Without the key (or with false) no run gets them. `expand` refuses a value that is not true
  or false;
* an arm `{"linear": "ols"}` or `{"linear": "ridge"}` (server round 14, LIN-OLS and LIN-RIDGE;
  see "Linear baselines" below) has no MOSES run. `expand` refuses another value, and refuses a
  linear arm with any other key (`argv`, `binary`, `budget`, ...).
* an arm `{"standalone": {...}}` (the IT linkage study, BACKLOG 13.9; see "Stand-alone GOMEA"
  below) has no MOSES run either. `expand` refuses a wrong block, and a stand-alone arm with any
  other key.
* optionally `"cpp_progress": true` (Phase 1bn): a C++ MOSES arm gets the log level INFO and the
  per-deme progress (see "Phase 1bn" below).
* optionally `"select_raw": true` (Phase 1bn, amendment A1): a C++ MOSES arm selects and scores
  without the a + b*f fit (see "Phase 1bn" below).
* optionally `"wall_progress": true` (Phase 1bn, amendment A3): a pyMoses `-a gomea` arm gets
  the progress against the wall seconds (see "Phase 1bn, amendment A3" below).
* an arm key `"profiler": "py-spy"` or `"profiler": "cprofile"` (server round 23, phase 1bt;
  see "Profiler" below): the run of a pyMoses arm runs under that profiler. Without the key
  nothing changes. `expand` refuses another value, a C++ MOSES arm and an arm with a seed block;
* optionally `"exemplars": {dataset: {split: exemplar}}` (server round 21, the frozen deme of
  each split): an argv element that is exactly `{exemplar}` gets the exemplar of the run's
  dataset and split (a combo program as `-e` takes it). `expand` refuses the placeholder
  without the key, a key that is not such a mapping, and a run whose dataset and split have
  no exemplar. Without the key and the placeholder nothing changes.
* optionally `"order": "split-major"` (server round 25, review R25-1): `main` gives the jobs to
  the pool in the order of `--split-major`: split, then dataset (by name), then arm (by name).
  So the runs of the arms of one dataset and split start next to each other. Without the key
  the order is that of `expand`: dataset, then arm, then split. `expand` refuses another value
  (also null). The key does not change the jobs or the order of `expand`.

**MOSES regression setup** (Phase 1f; see `PHASE1F-PREREGISTRATION.md`). MOSES scores a
regression candidate by raw squared error (pyMoses: of the least-squares
scaled a + b*f instead, if the arm passes `--linear-scaling 1`), while its deme
trimming and exemplar selection windows scale with the complexity temperature `-v`.
So, per run, the runner:

1. rescales the training target to y' = 10 (y - mean) / sd, an affine map that leaves
   linearly-scaled NMSE unchanged, and writes it to the run directory;
2. runs `binary -i train_scaled.csv -u y -r SEED -n sin -n exp -n log -v 60*n_train -c 10
   -V1 -l WARN -f RUN_DIR/moses.log <budget> <arm argv>`; the budget is `-m N`, or
   `--max-time T -m 1000000000`;
3. scores each printed candidate with `sr_eval.py` on the ORIGINAL train, val and test
   splits (linear scaling fitted on train), and selects the candidate with the lowest
   validation NMSE. The summary reports that candidate (`test_nmse`, ...) and also the
   first, best-training-score candidate (`first_*`). An arm with `--linear-scaling terms`
   (server round 12) is scored with the per-term weights refitted on train
   (`sr_eval.evaluate(..., terms=True)`); each candidate and the summary then get a
   `terms` record (`n_terms`, `fallback`, `reason`, `weights`) of that refit.

**Server round 13 (new fields only; the other values do not change).**

* With the manifest key `"clip_test_nmse": true`, every arm: the summary has
  `test_nmse_clipped`, the test NMSE of the reported candidate with its scaled predictions
  clipped to [min - 0.1 R, max + 0.1 R] of the training target (R = max - min;
  `sr_eval.evaluate(..., clip=True)`), in the target space of `test_nmse`. candidates.json
  does not change.
* With the manifest key `"plain_nmse": true`, an arm with `--linear-scaling terms`: each
  candidate and the summary also have `plain_val_nmse` and `plain_test_nmse`, the NMSE of the
  plain a + b*f fitted on train (descriptive). The round 13 manifests have the key. Without
  it, the output of such an arm is that of round 12.
* **TLS-G** (`"terms_guard": "val"` on an arm with `--linear-scaling terms`; the argv and so
  the search are those of BASE-TLS): for each candidate the runner compares the validation
  NMSE of the per-term model with that of the plain a + b*f, both fitted on train. It keeps
  the lower one; a tie keeps plain (the smaller model). The candidate's `train_nmse`,
  `val_nmse` and `test_nmse` (and `test_nmse_clipped`) are then those of the kept scaling, and
  the runner selects the candidate with the lowest `val_nmse`, as for every arm. Each
  candidate's `terms` record gets `guard` (`"terms"` or `"plain"`), so the summary's `terms`
  record has the guard of the reported candidate; each candidate also gets `terms_val_nmse`
  and `terms_test_nmse`, the values of the per-term model. A one-term program or a fit that
  falls back has the same value both ways, so its guard is `"plain"`. The guard compares the
  plain values also without `"plain_nmse": true`; only the fields need the key.

**Linear baselines (server round 14; `sr_linear.py`).** For a job with `"linear"` the runner
starts no process. It fits y = w_0 + sum_i w_i x_i over all input columns of the split (a boolean
input is 0 or 1) to the training target scaled as for the MOSES arms (step 1 above; it also
writes `train_scaled.csv`), by ordinary least squares (`"ols"`) or by ridge regression with the
lambda of the grid 10^-6 .. 10^3 that gives the lowest validation NMSE (`"ridge"`; a tie keeps the
larger lambda). It then scores the model's own predictions (no extra a + b*f fit) with the NMSE
functions of `sr_eval.py` on the original train, val and test splits, so `train_nmse`,
`val_nmse`, `test_nmse` and `test_nmse_clipped` (with `"clip_test_nmse": true`) mean what they
mean for the MOSES arms. The summary has `status`, the NMSE fields, `cpu_s` (the CPU time of the
fit, in the worker process), `wall_s`, `ru_maxrss_kb` (the worker process), `n_evals` null, and
`linear` (the method, the inputs, the weights in the units of the original target, and for OLS
the fallback, for ridge the chosen `lambda` and the validation NMSE of each lambda). For the size
rule of the report (`phase_report.py`, `"size_terms"`) the summary has `final_program`
`+($x1 ... $xk)` over the k inputs and a `terms` record with `n_terms` k and `fallback` false.
`candidates.json` holds the one candidate. A fit that fails gives status "error". The
manifest's `mem_limit_mb` does not apply (there is no child process; a fit uses a few MB).

**Stand-alone GOMEA (NOT A PORT: the IT linkage study, BACKLOG 13.9;
`docs/gomea/IT-LINKAGE-STUDY-PLAN.md`, section 6.4).** An arm `{"standalone": {"genome":
"template" | "it", "fos": "uni" | "rt" | "lt-mi" | "lt-b" | "np", "pop": N, "max_evals": E}}`
runs `python -m pymoses.gomea.standalone` (the runner's own Python, `PYTHONPATH` this
repository, the run directory as its working directory, the manifest's `wall_cap_s` and
`mem_limit_mb`) on the original train, val and test splits, with the split number as its seed.
Optional block keys: `template_height`, `it_terms`, `it_factors`, `it_powers` (a list of
integers), `column_cache` (true or false), `it_cache_max_columns`, `it_cache_max_pairs`, and (server
round 15) `max_generations` (`--max-generations`: end reason "max_generations") and
`stall_generations` (`--stall-generations`: end reason "stalled" after K generations in a row
with no new evaluation), both positive integers. The
runner writes `train_scaled.csv` as for MOSES (the module scales the training target with the
same expressions) and `config.json`, and keeps the module's `summary.json`, `candidates.json`
and `events.jsonl`. A run that ends without a summary (a timeout, a crash) gets a summary with
status "timeout" or "error".

**Telemetry.** A pyMoses GOMEA arm (`-a gomea` or `-a hc-gomea` in its argv) also gets
`--gomea-log RUN_DIR/events.jsonl`, as the Boolean runner (`benchmarks.gomea.manifest`)
does, so each run writes the per-deme "invocation_start", "generation" and "end" events
(`events_argv`). It is on by default; `"events": false` on an arm turns it off. The log is a
side file: MOSES's output is the same with or without it. A pyMoses `-a hc` arm with
`--const-opt` (server round 10: LM for hill climbing) gets the same log, so its "end" events
give `const_opt` (LM calls, guard rejections) and the deme columns of `phase_report.py`;
`-a hc` without `--const-opt` gets no log, as before. With `--exemplar-selection lexicase`
(server round 13) the log ends with one "lexicase" event, which the summary copies as
`lexicase` (`lexicase_summary`). When the scorer evaluates by columns (server round 24:
`--contin-eval columns`, or the default `auto` on regression since 2026-12-22) the log ends
with one "contin_eval" event, which the summary copies as `contin_eval`
(`contin_eval_summary`). `--contin-eval rows` gives no such event. With `--reduct-memo on`
(server round 26) the log ends with one "reduct_memo" event (after "contin_eval"), which the
summary copies as `reduct_memo` (`reduct_memo_summary`). The default off gives no such event.

**Server round 19 (`SERVER-ROUND19-PREREGISTRATION.md`; a new field only).** `const_opt_moves`
(`moves_summary`): when the GOMEA log has "end" events with a `const_opt_moves` record (the
contin moves `--const-opt-during step` or `mutate`), the move totals of the run: `mode`,
`tolerance`, `share`, `demes` (the demes with a record), the counters of `MOVE_COUNTERS` summed
over the demes (`calls`, `attempts`, `kept`, `evals`, `improved`, `capped`, `budget`),
`move_share` (`evals` / `n_evals`), `max_deme_share` (the largest share of the move evaluations
in the evaluations of one deme) and, for `step`, `path_lengths` (the path length of the new code
of each kept move, summed) and `path_length_mean`. Without a record the summary has no
`const_opt_moves` key.

**Server round 16 (the budget round; `SERVER-ROUND16-PREREGISTRATION.md`; new fields only, the
other values do not change).**

* `rv` (`rv_summary`): when the GOMEA log has "end" events with an "rv" record (the RV option
  `--gomea-rv-step`), the RV totals of the run: `rv_evals` and `rv_share` (of `n_evals`), the
  counters of `RV_COUNTERS` summed over the demes (`generations` is the number of RV
  generations, `kept_p` the samples kept by p_accept, `fi_*` the forced improvements, `skip_*`
  and `skipped_*` the skips), `ams1_rounds` and `ams2_rounds` (RV generations with AMS
  evaluations), `converged_by` (demes by the RV convergence rule), `nis_max_seen`, the times of
  `RV_TIMES` and `demes` (the demes with an "rv" record). Without an "rv" record (the option
  is off) the summary has no `rv` key, as for `lexicase`.
* `init_genotypes_sha256`: when the GOMEA log has the trace option (`--gomea-trace 1`; the
  RV16 review, nit 8), the `genotypes_sha256` of its first "init" event (the SHA-256 of the
  initial genotypes of the first deme, `pymoses.gomea.optimizer.init_digest`). With the seed fix
  of the RV option, an RV arm and its BASE-TLS run on the same split have the same value.
  Without it the summary has no such key.
* With the manifest key `"anytime": true`, a pyMoses `-a gomea` arm with an evaluation budget
  and no `seed` block also gets `demes`, `anytime`, `anytime_source` and `anytime_check`.
  Without the key (or with false) the summary does not change. `expand` refuses a value that is
  not true or false, and (the RV16 review, nit 2) refuses the key when an arm with a binary has
  an algorithm other than plain `-a gomea`: the GOMEA log of `-a hc-gomea` has only the GOMEA
  phase of each deme, not its hill climbing evaluations, so the deme starts and checkpoints
  would be wrong. (Linear and stand-alone arms have no algorithm and get no checkpoints.)

  * The run evaluation count of a log record is the sum of the final `ledger.requests` of the
    earlier demes plus the `ledger.requests` of the record's deme (cumulative in the deme).
    The sum over the demes is `n_evals` (checked on the 60 runs of the T3.2 spike 2).
  * `demes` (`deme_summary`): `count` (the demes with evaluations, as `phase_report.py`
    counts them), `start_evals` (the run evaluation at which each of these demes starts),
    `requests` (the evaluations of each), `second_start_evals` (null for one deme) and
    `evals_total`.
  * `anytime` (`anytime_records`): one record for each checkpoint 1, 2, 5, 10, 20, 50 and
    100 % of the budget E (`max(1, round(frac * E))` evaluations), in the format of the
    stand-alone harness (`pymoses/gomea/standalone/run.py`, read by
    `linkage_report.anytime_area`): `evals`, `frac`, `best_train_nmse`, `reached`, and
    `log_evals`. The value is the best raw score of the points at or before the checkpoint,
    and `log_evals` is the run evaluation count of the last such point. A checkpoint after the
    last evaluation of the run has `reached` false and the final best value, as in the
    harness. The points of a deme (`anytime_source`, the RV16 review, finding 1):
    * `"trace"`: when the "end" event of every deme with evaluations has a `trace` (the
      option `--gomea-trace 1`), the points are the trace pairs: one for each charged
      evaluation that gave a new best raw score of its deme, at the run evaluation count
      (the deme's start plus the deme-local count). So the value at a checkpoint X is the
      best training NMSE of all charged evaluations up to X (exact), and it is null only if
      no charged evaluation with a finite score happened before X.
    * `"generations"` (the fallback for a log without a trace): the `best_raw` of each
      "generation" event and the `best.raw` of each "end" event. A checkpoint before the
      first record has the value null (the log has the resolution of a generation).
    * `"mixed"`: some demes have a trace and some do not (for example, a run that stopped
      before the "end" event of its last deme): each deme gives the points of its own kind.
  * The conversion (`raw_to_train_nmse`). With `--linear-scaling terms` (and 1), the scorer
    (`pymoses/moses/scoring/bscores.py`, `contin_bscore._terms_bscore`) gives one
    -(fitted - y')^2 for each training row, on the scaled target y' of `train_scaled.csv`; the
    raw score is their sum (`bscore_base.sum_bscore`), without the complexity penalty. So
    the training NMSE of `sr_eval.py` (100 * MSE / var, of the same least-squares fit, which
    an affine map of the target does not change) is 100 * (-raw / n_train) / var(y'), with
    var(y') the population variance of the scaled target (100 up to rounding).
  * `anytime_check`: the conversion of the score of the first printed candidate against
    `first_train_nmse` (the `sr_eval.py` value of the same program): `search_rel_diff`, their
    relative difference (float32 scores: at most 5.2e-8 on the spike runs). Also the best raw
    score of the log, its conversion, whether it is the score of the first printed candidate
    (`log_best_is_first`; MOSES prints by the penalized score, so the log can have a better
    raw score) and its relative difference to `first_train_nmse` (`log_best_rel_diff`), and
    whether the evaluations of the log (`log_evals_total`) are `n_evals`
    (`log_evals_match_n_evals`). `anytime_source` repeats the source of the points. With a
    trace (source "trace" or "mixed") also: `trace_points`, `trace_first_evals` (the run
    evaluation of the first trace point), `trace_best_raw` (the best raw score of all trace
    points) and its conversion `trace_best_train_nmse`, its relative difference to
    `first_train_nmse` (`trace_best_rel_diff`), `trace_best_is_log_best` (it equals
    `log_best_raw`), `trace_dominates_log` (at the run evaluation of each "generation" and
    "end" record, the trace best so far of the same deme is at least the raw score of that
    record: the trace sees every evaluation that the records see) and `trace_well_formed` (in
    each deme the counts and the raw scores of the pairs rise strictly, and each count is
    between 1 and the deme's requests). No check fails on these values.

**Server round 17 (HC against BASE-TLS; `SERVER-ROUND17-PREREGISTRATION.md`; new fields only,
the other values do not change).** With the manifest key `"hc_anytime": true`, a pyMoses `-a hc`
arm with an evaluation budget and no `seed` block also gets `demes`, `anytime`,
`anytime_source` ("hc-demes") and `anytime_check`: the best-so-far training NMSE at deme
resolution. Without the key (or with false) the command line and the summary do not change.
`expand` refuses a value that is not true or false, and refuses the key when an arm with a
binary is not a pyMoses `-a hc` arm. Server round 18 (`SERVER-ROUND18-PREREGISTRATION.md`):
a pyMoses `-a hc-capped` arm gets the same fields, by the same rule (see below).

* The source (`hc_progress.py`): the runner installs a hook of `local_moses.expansion_hooks` in
  the MOSES process. After each expansion (one deme for `-a hc`) it writes one line to
  `RUN_DIR/hc_progress.jsonl`: `n_evals` (MOSES's evaluations so far) and `best_raw`
  (`mp.best_score()`, the best raw score of the candidates that the metapopulation has merged
  so far). These are the two values of the "Stats:" row of the MOSES log at the log level INFO;
  the runner keeps `-l WARN`. `-a hc` without `--const-opt` writes no GOMEA log, so this is the
  only source for HC-TLS; HC-LM uses it too, so the two HC arms have the same rule. The hook
  only reads, so the search and stdout do not change (`tests/gomea/test_hc_progress.py`).
* Server round 18 (HC-TLS-PEN): `-a hc-capped` (`pymoses/gomea/capped_hc.py`) is the hill
  climber of `-a hc` with an optional deme cap and an optional complexity penalty in its step
  choice. It also runs one deme per expansion, so the hook and the fields have the same rule.
  With no cap and no penalty it gives the output of `-a hc` (`tests/gomea/test_hc_tls_pen.py`).
  The runner gives it no GOMEA log (`events_argv` does not select it), so the hook is its only
  source, as for HC-TLS. The rule of `-a hc` does not change.
* A write error of the hook (the RV16 review, F8) does not stop the run: the hook catches the
  `OSError`, writes no more lines, and writes one line to stderr that starts with
  `hc_progress.ERROR_PREFIX`. Only then the summary gets the key `hc_progress_error` (that
  line, `hc_progress_error()`); the summary of a run without such an error does not change.
  Then `anytime_check.log_evals_match_n_evals` is false, `demes` has only the demes up to the
  last line, and the checkpoints after the last line have `reached` false and the value of that
  line (not the value of the run). `budget_report.py` (the RV16 review G1) does not use them.
* `anytime` (`hc_anytime_records`): the records of the round 16 format. The points are
  (`n_evals`, `best_raw`) at the end of each expansion. The value at a checkpoint X is the best
  raw score of the expansions that ended at or before X, so it is null before the end of the
  first deme. A checkpoint after the last evaluation has `reached` false and the final value.
* `demes`: the format of `deme_summary`, from the expansions with evaluations (the requests of
  an expansion are its `n_evals` minus that of the expansion before it).
* `anytime_check`: the conversion check of round 16 (the first printed candidate against
  `first_train_nmse`; the final `best_raw` against `first_train_nmse`), `log_evals_total` (the
  last `n_evals`) and whether it is `n_evals`, `expansions` (the lines) and `best_raw_monotone`.
  When the run has a GOMEA log with HC "end" events (`-a hc --const-opt lm`) it also compares
  the rule of the HC "end" events: `hc_end_events` (their number), `hc_end_evals_match` (one
  event for each expansion, and at each one, budget - `max_evals` + `ledger.requests` is the
  `n_evals` of the hook and `ledger.requests` is `hc_evals` + `const_opt.tuning_evals`),
  `hc_end_best_train_nmse` (the lowest training NMSE of the deme's best program after LM:
  `const_opt.lm.mse` when `written_back`, else `mse0`, as 100 * MSE / var(y')) and
  `hc_end_rel_diff` (its relative difference to the final value of the hook). No check fails on
  these values.

**Phase 1bn (C++ MOSES at an evaluation budget; `PHASE1BN-PREREGISTRATION.md`; new fields
only, the other values do not change).** With the manifest key `"cpp_progress": true`, a C++
MOSES arm (a binary that is not pyMoses) gets the log level INFO (`-l INFO` in place of
`-l WARN`) and these additions. Without the key (or with false) the command line and the summary
do not change. `expand` refuses a value that is not true or false, and refuses the key when an
arm with a binary is pyMoses. The log level does not change the search: at INFO and at WARN, the
same split and seed give the same stdout (checked on split 1 of Yac, `-m 3000`).

* The score (`moses/moses/scoring/bscores.cc`, `contin_bscore`; `table-problems.cc` uses the
  full table): one -(f(x) - y')^2 for each training row, on the scaled target y' of
  `train_scaled.csv`. The raw score is their sum, without the complexity penalty and without
  linear scaling. So `raw_to_train_nmse` (100 * (-raw / n_train) / var(y')) gives the training
  NMSE of the program's own output, which is `sr_eval.py`'s `nmse_raw` on `train_scaled.csv`.
  An affine map of the target does not change an NMSE, so this is also the NMSE on the original
  target of the program mapped back (in %, as `train_nmse`). It is NOT `train_nmse`: that value
  has the a + b*f fit on train (`nmse_scaled`), so it is lower or equal for the same program.
* `progress.csv` (`cpp_progress_records`): one row for each "Stats:" row of `moses.log` (one
  for each expansion, that is, each deme; `moses/moses/moses/local_moses.cc`): `evals` (the
  evaluations so far), `seconds` (the log time of the row minus the log time of the line
  "MOSES starts", millisecond resolution), `best_train_nmse` (the conversion of `best_raw`),
  `expansion`, `elapsed_s` (MOSES's own whole seconds), `metapop_size`, `best_raw`,
  `best_raw_stats` and `complexity`. `best_raw` is the best raw score of all candidates merged so
  far (`metapopulation::update_best_candidates`). The "Stats:" row prints it with 6 significant
  digits (`best_raw_stats`), so `best_raw` comes from the line "The following candidate(s) have
  the best score [score=...]" of the same expansion, which prints it at full precision. A row
  without that line keeps the 6-digit value.
* Each candidate in `candidates.json` gets `raw_train_nmse`, and the summary gets
  `raw_train_nmse`, `raw_val_nmse` and `raw_test_nmse` of the reported candidate: `nmse_raw` of
  `sr_eval.py` on the train, val and test rows with the target scaled as `train_scaled.csv`
  (descriptive; the selection on validation and `train_nmse`, `val_nmse` and `test_nmse` do not
  change).
* `actual_evals`: `n_evals` of the stdout (the last "Stats:" row when the stdout has none).
* **Amendment A1, the manifest key `"select_raw": true`** (C++ MOSES arms; `expand` refuses a
  value that is not true or false, and refuses the key when an arm with a binary is pyMoses).
  Each candidate's `train_nmse`, `val_nmse` and `test_nmse` (and `test_nmse_clipped` with
  `"clip_test_nmse": true`) are the values of the program's own output (`raw_scores`: `nmse_raw`
  of `sr_eval.py` on the rows with the target scaled as `train_scaled.csv`; the clip range is
  that of the scaled training target, the affine image of the range of the original target). The
  runner selects the candidate with the lowest of these `val_nmse`, so the summary's
  `train_nmse`, `val_nmse` and `test_nmse` (and `first_*`) are raw values. The values with the
  a + b*f fit stay as secondary, descriptive values: `fit_train_nmse`, `fit_val_nmse` and
  `fit_test_nmse` (and `fit_test_nmse_clipped`) of each candidate and of the reported candidate,
  and `fit_selection`, the candidate that the part B rule selects (the lowest `fit_val_nmse`) with
  its fitted values and `same_as_raw` (the two rules select the same candidate). The summary also
  gets `selection` ("raw") and `selected_index`. Without the key the selection and the values are
  those of part B (`nmse_scaled`), and the output does not change.
* `progress_points` (the rows) and `progress_check` (`cpp_progress_check`). The check passes
  (`pass`) when all of these are true:
  * `log_evals_match_n_evals`: the last row has the `n_evals` of the stdout;
  * `stats_6g_match`: each full-precision `best_raw` prints as the 6-digit "Stats:" value;
  * `best_monotone`: `best_raw` never gets worse;
  * `end_not_worse_than_candidates`: the last `best_raw` is at least `cand_best_raw`, the best
    raw score of the printed candidates. Why not "equal": the "Stats:" value is the best raw
    score of ALL candidates that MOSES merged; the printed candidates are the top `-c 10` of the
    final metapopulation by PENALIZED score, a subset. So the end of the curve is equal to or
    better than the best printed candidate. `end_is_cand_best` tells whether it is equal (the
    raw-best program is printed). Both values are the same float32 score printed at full
    precision, so the comparison is exact;
  * `conversion_ok`: `conversion_rel_diff`, the relative difference between the conversion of
    `cand_best_raw` and the `nmse_raw` of `sr_eval.py` for the same program, is at most
    `CPP_CONVERSION_TOL` (float32 scores: about 1e-7). This checks the score definition.

**Phase 1bn, amendment A3 (BASE-TLS at 1,000 s; new fields only, the other values do not
change).** With the manifest key `"wall_progress": true`, a pyMoses `-a gomea` arm gets the
hook of `wall_progress.py` and the progress against the wall seconds. Without the key (or with
false) the command line and the summary do not change. `expand` refuses a value that is not true
or false, and refuses the key for an arm with a binary that is not a pyMoses `-a gomea` arm, an
arm with `"events": false` or its own `--gomea-log`, and an arm with a seed block. (The round 16
key `"anytime"` needs an evaluation budget: with a time budget it gives no field.)

* The hook (`wall_progress.py`) writes `RUN_DIR/wall_progress.jsonl`: a time stamp
  (`time.monotonic()`) at the start of `local_moses` ("moses_start", the start of
  `--max-time`), after each GOMEA event (with the deme's `ledger.requests`), after each new
  pair of the `--gomea-trace` trace (a new best raw score of the deme, with its requests) and
  after each expansion (with `stats.n_evals`). The trace lines give the time of each step of
  the best-so-far curve: one GOMEA generation can take minutes (Tow, in the A3 smoke run: more
  than 60 s). It only reads, so the search, the stdout and the GOMEA log
  do not change (`tests/gomea/test_phase1bn_a3.py`). The runner removes the two files of an
  earlier attempt of the run before it starts MOSES.
* `progress.csv` (`wall_progress_records`): one row for each trace line, each "generation" and
  "end" event and each expansion, in time order: `evals` (the run's evaluations: the sum of the
  requests of the earlier demes plus the deme's `ledger.requests`, the rule of round 16; at an
  expansion, `stats.n_evals`), `seconds` (the time since "moses_start"), `best_train_nmse`, `point`
  ("trace", "generation", "end" or "expansion"), `deme` (from 1), `generation`, `termination_reason`
  and `best_raw`. The value is the rule of the round 16 `anytime` records: the best raw score
  of the points of the GOMEA log at or before `evals` (the `--gomea-trace` pairs of a deme when
  it has them, so every charged evaluation; else its "generation" and "end" records), as a
  training NMSE (`raw_to_train_nmse`). It is empty before the first point.
* The summary gets `actual_evals` (`n_evals`; the log's sum when the stdout has none),
  `progress_points` (the rows), `progress_source` ("trace", "mixed" or "generations"),
  `progress_zero` ("moses_start"; "boot", the install of the hook, when the run has no
  "moses_start" line), `moses_start_s` (the seconds from the install of the hook to
  "moses_start"), `progress_last_s` (the seconds of the last row), `demes` (`deme_summary`),
  `deme_end_reasons`, `generations`, `generations_per_deme` and `demes_without_evals`
  (`deme_end_facts`), and `progress_check`. Its `pass` is true when the file has a
  "moses_start" line, the demes of the lines are the demes of the GOMEA log (`demes_match`),
  their evaluations sum to `n_evals`, the `n_evals` of each expansion line is the sum of the
  closed demes and the last one is `n_evals`, the seconds, the evaluations and the best raw
  score never go back, the last row has the best raw score of the log, and (source "trace")
  the trace lines are the trace pairs of the log (`trace_lines_match`). Descriptive, not in
  `pass`: `conversion_rel_diff` (the conversion of the first printed score against
  `first_train_nmse`, as `anytime_check.search_rel_diff`).
* A write error of the hook does not stop the run (the rule of `hc_progress.py`): the summary
  then gets `wall_progress_error`, the stderr line of the hook.

The MOSES seed is the split number. Runs are resumable: an existing `summary.json` is
kept.

**Seeding (backlog item 9).** An arm may carry a `seed` block, `{"binary": gpgomea-seed,
"share": 0.2 | "budget": N, "height": 3, "k": 5, "popsize": .., "functions": ..,
"gpgomea_argv": [..], "with_empty": true}` (evaluation budgets only). The runner then runs
`gpgomea_seed.make_seeds` on `train_scaled.csv` (the file MOSES reads, so the seeds' linear
scaling fits the rescaled target) with `share * N` evaluations and the split number as
GP-GOMEA's seed, gives MOSES `-m (N - used)` and `-e SEED ... -e +`, and writes
`seeds.json`. The summary's `n_evals_total` and `cpu_s` include GP-GOMEA's evaluations and
CPU time (`n_evals`, `moses_cpu_s` are MOSES's own); `seed_*_nmse` report the best seed
(by training score) on the original splits; with pyMoses, `lineage.json`
(`seed_lineage.py`) gives the lineage of every program left in the metapopulation and
`final_lineage` that of the reported program.

Profiler (server round 23, phase 1bt; the arm key `"profiler"`; `sr_profiler.py`):

* The MOSES argv, the budget, the seed, the mem limit (RLIMIT_AS) and the wall cap do not
  change. The summary's `argv` is the normal command of the run.
* `"py-spy"`: `py-spy record --rate 50 --subprocesses --format speedscope` (the py-spy of the
  venv) starts the normal command through a small `/bin/sh` wrapper, which keeps the stdout,
  the stderr, the exit status and the CPU time of the run apart from the lines of py-spy.
  py-spy gets the RLIMIT_AS of the run, and the Python process inherits it unchanged. At the
  wall cap the runner kills the run, then py-spy after a grace time. When py-spy ends (also
  when it dies), the runner kills the run and the wrapper by their PIDs if they are still
  alive (amendment R1, I2). The run directory gets RUN_ID.speedscope.json.gz and py-spy.log.
* `"cprofile"`: the boot string gets a cProfile profile; the run directory gets
  RUN_ID.pstats.gz. At the wall cap the run gets SIGTERM (a handler in the boot string ends
  it through the `finally` that writes the stats), then SIGKILL after a grace time
  (amendment R1, N3). A run without "profiler" does not change.
* When the environment has PROFILER_FALLBACK=cprofile (orchestrate.py sets it when the py-spy
  self-check of S0 failed), a `"py-spy"` arm runs with cProfile.
* The summary gets `profiler`: `tool`, `version`, `argv` (the profiled command), `exit_code`
  (py-spy's own exit status for py-spy, which is 0 also when the run fails; the run's for
  cProfile), `file`, and for py-spy `samples`, `errors` and `run_cpu_s` (the CPU s of the run
  without py-spy; the summary's `cpu_s` includes py-spy). With the fallback it also has
  `requested` ("py-spy") and `fallback` ("cprofile").

Two opt-in seed-block keys (pyMoses only; see `docs/gomea/USAGE.md`):

* `"reserve_empty_every": K` passes `--reserve-empty-every K`: every K-th expansion picks
  its exemplar from the empty program's lineage. The summary's `reserve_empty` gives the
  expansions per lineage and the reserved turns as pyMoses counted them.
* `"reseed_after": S` (with optional `"reseed_share": f`, default 0.2, and
  `"max_reseeds": n`, default 1) installs `reseed.py`: after S expansions without a
  strict improvement of the best score, a fresh GP-GOMEA run (new seed) gets
  `f * (evaluations MOSES has left)` and its elites join the metapopulation. Its
  evaluations are added to MOSES's own count, so they come out of `-m` and `n_evals`
  includes them; the summary adds `n_reseeds`, `reseed_evals`, `reseed_cpu_s` and
  `moses_own_evals`, and `reseed.json` records each re-seed. A re-seed whose share is
  below `"reseed_min_budget"` (default: the initial seeding's budget, since GP-GOMEA
  overspends a small share by up to a generation) is skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sr_eval  # noqa: E402
import sr_linear  # noqa: E402
import sr_profiler  # noqa: E402
from hc_progress import ERROR_PREFIX as HC_PROGRESS_ERROR_PREFIX  # noqa: E402
from wall_progress import ERROR_PREFIX as WALL_PROGRESS_ERROR_PREFIX  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def _scale_train(src: Path, dst: Path) -> tuple[int, float, float]:
    with src.open() as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    k = header.index("y")
    ys = [float(r[k]) for r in body]
    mean = sum(ys) / len(ys)
    sd = math.sqrt(sum((y - mean) ** 2 for y in ys) / len(ys))
    _write_scaled(header, body, dst, mean, sd)
    return len(body), mean, sd


def _scale_like_train(src: Path, dst: Path, mean: float, sd: float) -> None:
    """`src` (e.g. val.csv) with its target mapped as the training target was,
    y' = 10 (y - mean) / sd with the TRAINING mean and sd."""
    with src.open() as fh:
        rows = list(csv.reader(fh))
    _write_scaled(rows[0], rows[1:], dst, mean, sd)


def _write_scaled(header, body, dst: Path, mean: float, sd: float) -> None:
    k = header.index("y")
    with dst.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in body:
            r = list(r)
            r[k] = repr(10.0 * (float(r[k]) - mean) / sd)
            w.writerow(r)


def _limit(mem_mb):
    def fn():
        if mem_mb:
            lim = int(mem_mb) * 2**20
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))

    return fn


# Server round 12: the placeholder `{K*n_train}` in an arm's argv (K a positive integer).
_N_TRAIN_PLACEHOLDER = re.compile(r"\{([1-9][0-9]*)\*n_train\}")


def resolve_argv(argv: list, n_train: int) -> list:
    """`argv` with every `{K*n_train}` replaced by the integer K * `n_train` (server round 12,
    opt-in). An element without the placeholder (or not a string) is returned as it is."""
    return [
        _N_TRAIN_PLACEHOLDER.sub(lambda m: str(int(m.group(1)) * n_train), x)
        if isinstance(x, str) and _N_TRAIN_PLACEHOLDER.search(x) else x
        for x in argv
    ]


def moses_argv(job: dict, run_dir: Path, n_train: int) -> list[str]:
    """The MOSES command line of one run (before seeding rewrites `-m`): the fixed
    regression setup, the budget, the arm's argv (with `{K*n_train}` replaced,
    `resolve_argv`), then `--gomea-log RUN_DIR/events.jsonl` when `events_argv` asks for
    it."""
    argv = [job["binary"], "-i", str(run_dir / "train_scaled.csv"), "-u", "y"]
    argv += ["-r", str(job["seed"]), "-n", "sin", "-n", "exp", "-n", "log"]
    # Phase 1bn: the "Stats:" rows of the log need the level INFO (opt-in, "cpp_progress")
    level = "INFO" if job.get("cpp_progress") else "WARN"
    argv += ["-v", str(60 * n_train), "-c", "10", "-V1", "-l", level]
    argv += ["-f", str(run_dir / "moses.log")]
    b = job["budget"]
    argv += ["-m", str(b["evals"])] if "evals" in b else ["--max-time", str(b["time_s"])]
    if "evals" not in b:
        argv += ["-m", "1000000000"]
    argv += resolve_argv(job["argv"], n_train)
    return argv + events_argv(job, run_dir)


def _selects_gomea(argv: list[str]) -> bool:
    """Whether `argv` selects a GOMEA optimizer (`-a`/`--opt-algo` gomea or hc-gomea),
    as `benchmarks.gomea.manifest.is_gomea_arm` decides it for the Boolean runner."""
    algos = ("gomea", "hc-gomea")
    for i, tok in enumerate(argv):
        tok = str(tok)
        if tok in ("-a", "--opt-algo") and i + 1 < len(argv) and str(argv[i + 1]) in algos:
            return True
        if tok.startswith("--opt-algo=") and tok.split("=", 1)[1] in algos:
            return True
        if tok.startswith("-a") and len(tok) > 2 and tok[2:] in algos:
            return True
    return False


def _opt_algo(argv: list) -> str | None:
    """Server round 16 (the RV16 review, nit 2): the algorithm that `argv` selects (the last
    `-a`/`--opt-algo` value, as argparse takes it), or `None` when `argv` has none (MOSES then
    uses its default, `hc`)."""
    argv = [str(x) for x in argv]
    algo = None
    for i, tok in enumerate(argv):
        if tok in ("-a", "--opt-algo") and i + 1 < len(argv):
            algo = argv[i + 1]
        elif tok.startswith("--opt-algo="):
            algo = tok.split("=", 1)[1]
        elif tok.startswith("-a") and len(tok) > 2 and not tok.startswith("--"):
            algo = tok[2:]
    return algo


def _selects_hc(argv: list[str]) -> bool:
    """Whether `argv` selects `-a hc` (server round 10)."""
    for i, tok in enumerate(argv):
        tok = str(tok)
        if tok in ("-a", "--opt-algo") and i + 1 < len(argv) and str(argv[i + 1]) == "hc":
            return True
        if tok in ("--opt-algo=hc", "-ahc"):
            return True
    return False


def events_argv(job: dict, run_dir: Path) -> list[str]:
    """`["--gomea-log", RUN_DIR/events.jsonl]` for a pyMoses GOMEA arm, as the Boolean
    runner passes it, so every regression run writes the same per-deme telemetry
    ("invocation_start", "generation", "end"). On by default; an arm turns it off with
    `"events": false`, and an arm that already passes `--gomea-log` keeps its own."""
    argv = [str(x) for x in job["argv"]]
    if not job.get("events", True) or not _is_pymoses(job["binary"]):
        return []
    hc_lm = _selects_hc(argv) and _const_opt(argv) != "none"  # server round 10
    if not (_selects_gomea(argv) or hc_lm) or any(
        x == "--gomea-log" or x.startswith("--gomea-log=") for x in argv
    ):
        return []
    return ["--gomea-log", str(run_dir / "events.jsonl")]


def _run_one(job: dict) -> dict:
    run_dir = Path(job["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    if job.get("linear"):
        return _run_linear(job)  # server round 14: a linear baseline, no MOSES process
    if job.get("standalone"):
        return _run_standalone(job)  # the IT linkage study: stand-alone GOMEA, no MOSES
    sdir = Path(job["split_dir"])
    n_train, mean, sd = _scale_train(sdir / "train.csv", run_dir / "train_scaled.csv")
    argv = moses_argv(job, run_dir, n_train)
    if _const_opt(job["argv"]) == "polish" or _const_opt_guard(job["argv"]) == "val":
        # server rounds 3 and 5: polish and the LM guard keep a tuned program only
        # if the validation NMSE is not worse; they read the validation split,
        # scaled like train
        _scale_like_train(sdir / "val.csv", run_dir / "val_scaled.csv", mean, sd)
        argv += ["--const-opt-val", str(run_dir / "val_scaled.csv")]
    seed_rec = None
    if job.get("seed_spec"):
        try:
            seed_rec, argv = _apply_seed(job, argv, run_dir)
        except Exception as exc:  # never let one failed seeding kill the pool
            summary = {
                "run_id": job["run_id"], "task": job["task"], "arm": job["arm"],
                "seed": job["seed"], "status": "error",
                "error": f"seeding: {type(exc).__name__}: {exc}"[:300],
                "test_nmse": None, "train_nmse": None, "val_nmse": None, "n_evals": None,
            }
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
            return summary
    is_pymoses = _is_pymoses(job["binary"])
    if is_pymoses:
        # pyMoses: run it with a raised recursion limit. Its recursive neighbourhood
        # counting nests once per knob, past Python's default of 1,000 on large
        # representations (Dow). The limit only decides whether a run can finish.
        lineage = ""
        if seed_rec is not None:
            labels = [f"seed{i + 1}" for i in range(len(seed_rec["seeds"]))]
            labels += ["empty"] if seed_rec["with_empty"] else []
            lineage = (
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                "import atexit, seed_lineage; "
                f"atexit.register(seed_lineage.install({labels!r}).write, "
                f"{str(run_dir / 'lineage.json')!r}); "
            )
        if _wants_hc_anytime(job):
            # server round 17 (opt-in, the manifest key "hc_anytime"): the expansion hook of
            # hc_progress.py; a line left by an earlier attempt of this run is removed first
            progress = run_dir / "hc_progress.jsonl"
            progress.unlink(missing_ok=True)
            lineage += (
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                f"import hc_progress; hc_progress.install({str(progress)!r}); "
            )
        if _wants_wall_progress(job):
            # Phase 1bn, amendment A3 (opt-in, the manifest key "wall_progress"): the wall time
            # of the progress (wall_progress.py). The lines of an earlier attempt of this run
            # are removed first, and so is its GOMEA log (the log appends; the two files must
            # have the same events)
            wall = run_dir / "wall_progress.jsonl"
            wall.unlink(missing_ok=True)
            (run_dir / "events.jsonl").unlink(missing_ok=True)
            lineage += (
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                f"import wall_progress; wall_progress.install({str(wall)!r}); "
            )
        if seed_rec is not None and job["seed_spec"].get("reseed_after"):
            # a re-seed is never given less than the initial seeding was
            spec = {"reseed_min_budget": seed_rec["seed_budget"], **job["seed_spec"]}
            binary = spec["binary"] if os.path.isabs(spec["binary"]) else str(REPO / spec["binary"])
            lineage += (
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                "import reseed; "
                f"atexit.register(reseed.install({spec!r}, {binary!r}, "
                f"{str(run_dir / 'gpgomea')!r}, {int(job['seed'])!r}, "
                f"train_csv={str(run_dir / 'train_scaled.csv')!r}).write, "
                f"{str(run_dir / 'reseed.json')!r}); "
            )
        boot_prefix = "import sys; sys.setrecursionlimit(100000); " + lineage
        boot_tail = ("from pymoses.moses.main.moses_exec import moses_exec; "
                     "sys.exit(moses_exec(['moses', *sys.argv[1:]]))")
        boot = boot_prefix + boot_tail
        python = str(Path(job["binary"]).with_name("python"))
        argv = [python, "-c", boot, *argv[1:]]
    profiler = job.get("profiler")  # server round 23 (opt-in, the arm key "profiler")
    run_argv = argv  # the command that runs; the summary's argv stays the normal one
    if profiler == "cprofile":
        run_argv = [argv[0], "-c", sr_profiler.cprofile_boot(
            boot_prefix, boot_tail, run_dir / f"{job['run_id']}.pstats"), *argv[3:]]
    (run_dir / "config.json").write_text(json.dumps(
        {**job, "resolved_argv": argv,
         **({"profiled_argv": run_argv} if profiler == "cprofile" else {})}, indent=2))
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.monotonic()
    status, exit_code, error = "ok", None, None
    stderr_text = None  # server round 17 (F8): read for the write-error line of hc_progress.py
    prof_rec = None
    run_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
        **({"PYTHONPATH": str(REPO)} if is_pymoses else {}),
    }
    if profiler == "py-spy":
        # server round 23: the normal command under py-spy (sr_profiler.run_pyspy)
        r = sr_profiler.run_pyspy(
            argv, run_dir, job["run_id"], pyspy=sr_profiler.pyspy_binary(argv[0]),
            env=run_env, timeout=job["wall_cap_s"],
            preexec_fn=_limit(job.get("mem_limit_mb")))
        out, exit_code, stderr_text, prof_rec = (r["stdout"], r["exit_code"], r["stderr"],
                                                 r["record"])
        (run_dir / "stderr.txt").write_text(stderr_text)
        if r["timed_out"]:
            status = "timeout"
        elif exit_code is None:
            status, error = "error", "py-spy: no exit status of the run (see py-spy.log)"
        elif exit_code != 0:
            status, error = "error", (stderr_text.strip().splitlines() or ["?"])[-1][:300]
    elif profiler == "cprofile":
        # amendment R1, N3: SIGTERM at the wall cap, so the stats are written (sr_profiler)
        r = sr_profiler.run_cprofile(run_argv, env=run_env, cwd=run_dir,
                                     timeout=job["wall_cap_s"],
                                     preexec_fn=_limit(job.get("mem_limit_mb")))
        out, exit_code, stderr_text = r["stdout"], r["exit_code"], r["stderr"]
        cprof_rc = exit_code  # the process's own status, also at the cap (for the record)
        (run_dir / "stderr.txt").write_text(stderr_text)
        if r["timed_out"]:
            status, exit_code = "timeout", None  # as a plain run at the cap
        elif exit_code != 0:
            status, error = "error", (stderr_text.strip().splitlines() or ["?"])[-1][:300]
    else:
        try:
            proc = subprocess.run(
                run_argv,
                capture_output=True,
                text=True,
                timeout=job["wall_cap_s"],
                # PYTHONPATH: run this repository's pymoses (the run's cwd is its run
                # directory, so the venv's editable install would win otherwise)
                env=run_env,
                cwd=run_dir,
                preexec_fn=_limit(job.get("mem_limit_mb")),
            )
            out, exit_code = proc.stdout, proc.returncode
            (run_dir / "stderr.txt").write_text(proc.stderr)
            stderr_text = proc.stderr
            if exit_code != 0:
                status, error = "error", (proc.stderr.strip().splitlines() or ["?"])[-1][:300]
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_text = (exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes)
                           else exc.stderr)
            status = "timeout"
    wall = time.monotonic() - t0
    if profiler == "py-spy":
        sr_profiler.finish_pyspy(run_dir, job["run_id"], prof_rec)  # gzip, after the wall time
    elif profiler == "cprofile":
        prof_rec = sr_profiler.finish_cprofile(run_dir, job["run_id"], run_argv)
        prof_rec["exit_code"] = cprof_rc
    if prof_rec is not None and job.get("profiler_requested"):
        prof_rec.update(requested=job["profiler_requested"], fallback=profiler)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    (run_dir / "stdout.txt").write_text(out)
    n_evals = re.search(r"^n_evals:\s*(\d+)", out, re.M)
    cands = sr_eval.parse_moses_output(out) if status == "ok" else []
    train = sr_eval.read_table(str(sdir / "train.csv"))
    val = sr_eval.read_table(str(sdir / "val.csv"))
    test = sr_eval.read_table(str(sdir / "test.csv"))
    terms = _linear_scaling(job["argv"]) == "terms"  # server round 12
    guard = job.get("terms_guard")  # server round 13 (TLS-G): "val" or None
    clip = bool(job.get("clip_test_nmse"))  # server round 13: opt-in (manifest key)
    plain = terms and bool(job.get("plain_nmse"))  # backlog 12.2: opt-in (manifest key)
    want_plain = plain or bool(terms and guard)  # TLS-G compares the plain values
    scored, clipped = [], []  # clipped: test_nmse_clipped of each candidate (round 13)
    for _score, prog in cands:
        try:
            on_val = sr_eval.evaluate(prog, train, val, terms=terms, plain=want_plain)
            on_test = sr_eval.evaluate(prog, train, test, terms=terms, plain=want_plain,
                                       clip=clip)
        except Exception as exc:  # never let one unscorable candidate kill the pool
            scored.append(
                {
                    "program": prog,
                    "train_nmse": math.inf,
                    "val_nmse": math.inf,
                    "test_nmse": math.inf,
                    "eval_error": f"{type(exc).__name__}: {exc}"[:300],
                }
            )
            if plain:
                scored[-1].update(plain_val_nmse=math.inf, plain_test_nmse=math.inf)
            clipped.append(math.inf)
            continue
        scored.append(
            {
                "program": prog,
                "train_nmse": on_val["train"]["nmse_scaled"],
                "val_nmse": on_val["test"]["nmse_scaled"],
                "test_nmse": on_test["test"]["nmse_scaled"],
            }
        )
        clipped.append(on_test["test"].get("nmse_clipped"))  # None without `clip`
        if terms:
            c = scored[-1]
            c["terms"] = on_val["terms"]
            if plain:
                # server round 13: the plain a + b*f values (descriptive; opt-in, backlog 12.2)
                c["plain_val_nmse"] = on_val["plain"]["test"]
                c["plain_test_nmse"] = on_test["plain"]["test"]
            if guard:
                clipped[-1] = _terms_guard(c, on_val, on_test, clipped[-1])
    cpp = bool(job.get("cpp_progress"))  # Phase 1bn: opt-in (manifest key)
    select_raw = bool(job.get("select_raw"))  # Phase 1bn, amendment A1: opt-in (manifest key)
    if cpp or select_raw:
        scaled = cpp_scaled_tables(run_dir / "train_scaled.csv", val, test, mean, sd)
    if select_raw:
        # amendment A1: the program's own values become the values; the fitted ones are kept
        for k, c in enumerate(scored):
            raw = raw_scores(c["program"], scaled, clip)
            for part in ("train", "val", "test"):
                c[f"fit_{part}_nmse"] = c[f"{part}_nmse"]
                c[f"{part}_nmse"] = raw[part]
            if clip:
                c["fit_test_nmse_clipped"] = clipped[k]
                clipped[k] = raw["test_clipped"]
    if cpp:
        # the program's own output, no a + b*f fit (descriptive; the selection does not change)
        for c in scored:
            c["raw_train_nmse"] = (c["train_nmse"] if select_raw
                                   else _raw_nmse(c["program"], scaled, "train"))
    (run_dir / "candidates.json").write_text(json.dumps(scored, indent=2))
    if status == "ok" and not scored:
        status, error = "error", "no candidate parsed"
    # the first candidate with the lowest validation NMSE, as min() over `scored` gives it
    i_best = min(range(len(scored)), key=lambda i: scored[i]["val_nmse"]) if scored else None
    best = scored[i_best] if scored else {}
    first = scored[0] if scored else {}
    seeding = _seed_summary(seed_rec, run_dir, best.get("program"), train, val, test)
    summary = {
        "run_id": job["run_id"],
        "task": job["task"],
        "arm": job["arm"],
        "seed": job["seed"],
        "argv": argv,
        "status": status,
        "error": error,
        "exit_code": exit_code,
        "wall_s": wall,
        "cpu_s": (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime),
        "ru_maxrss_kb": after.ru_maxrss,
        "n_evals": int(n_evals.group(1)) if n_evals else None,
        "n_train": n_train,
        "target_mean": mean,
        "target_sd": sd,
        "n_candidates": len(scored),
        "n_candidates_unscorable": sum("eval_error" in c for c in scored),
        "train_nmse": best.get("train_nmse"),
        "val_nmse": best.get("val_nmse"),
        "test_nmse": best.get("test_nmse"),
        "final_program": best.get("program"),
        "first_train_nmse": first.get("train_nmse"),
        "first_test_nmse": first.get("test_nmse"),
        **seeding,
    }
    if prof_rec is not None:
        summary["profiler"] = prof_rec  # server round 23 (only for an arm with "profiler")
    if clip:
        # server round 13: the reported candidate's test NMSE with clipped predictions
        summary["test_nmse_clipped"] = clipped[i_best] if scored else None
    if select_raw:
        # amendment A1: the selection on raw values; the fitted values are secondary
        summary["selection"] = "raw"
        summary["selected_index"] = i_best
        for part in ("train", "val", "test"):
            summary[f"fit_{part}_nmse"] = best.get(f"fit_{part}_nmse")
        if clip:
            summary["fit_test_nmse_clipped"] = best.get("fit_test_nmse_clipped")
        summary["fit_selection"] = fit_selection(scored, i_best, clip)
    if terms:
        # server round 12: the per-term refit of the reported program (round 13 TLS-G: with
        # the guard's choice `guard`)
        summary["terms"] = best.get("terms")
    if plain:
        # server round 13: the plain a + b*f values of the reported program (descriptive;
        # opt-in, backlog 12.2)
        summary["plain_val_nmse"] = best.get("plain_val_nmse")
        summary["plain_test_nmse"] = best.get("plain_test_nmse")
    co = const_opt_summary(run_dir / "events.jsonl", summary["n_evals"])
    if co is not None:
        summary["const_opt"] = co
    lex = lexicase_summary(run_dir / "events.jsonl")
    if lex is not None:
        summary["lexicase"] = lex  # server round 13 (absent without the option)
    ce = contin_eval_summary(run_dir / "events.jsonl")
    if ce is not None:
        summary["contin_eval"] = ce  # server round 24 (absent with --contin-eval rows)
    rm = reduct_memo_summary(run_dir / "events.jsonl")
    if rm is not None:
        summary["reduct_memo"] = rm  # server round 26 (absent with --reduct-memo off)
    rv = rv_summary(run_dir / "events.jsonl", summary["n_evals"])
    if rv is not None:
        summary["rv"] = rv  # server round 16 (absent without the RV option)
    moves = moves_summary(run_dir / "events.jsonl", summary["n_evals"])
    if moves is not None:
        summary["const_opt_moves"] = moves  # server round 19 (absent without the moves)
    digest = init_digest(run_dir / "events.jsonl")
    if digest is not None:
        summary["init_genotypes_sha256"] = digest  # server round 16 (absent without the trace)
    if _wants_anytime(job):
        # server round 16 (opt-in, the manifest key "anytime"): the deme facts and the
        # best-so-far training NMSE at the checkpoints, from the GOMEA log
        events = run_dir / "events.jsonl"
        summary["demes"] = deme_summary(events)
        summary["anytime"], summary["anytime_check"] = anytime_records(
            events, int(job["budget"]["evals"]), n_train,
            _scaled_target_var(run_dir / "train_scaled.csv"),
            first_score=cands[0][0] if cands else None,
            first_train_nmse=first.get("train_nmse"),
            n_evals=summary["n_evals"],
        ) if events.exists() else (None, None)
        # the RV16 review, finding 1: "trace" (exact) or "generations" (the fallback)
        summary["anytime_source"] = (summary["anytime_check"] or {}).get("anytime_source")
    if _wants_hc_anytime(job):
        # server round 17 (opt-in, the manifest key "hc_anytime"): the same fields for an HC
        # arm, from the lines of the expansion hook (deme resolution)
        progress = run_dir / "hc_progress.jsonl"
        summary["demes"], summary["anytime"], summary["anytime_check"] = hc_anytime_records(
            progress, int(job["budget"]["evals"]), n_train,
            _scaled_target_var(run_dir / "train_scaled.csv"),
            first_score=cands[0][0] if cands else None,
            first_train_nmse=first.get("train_nmse"),
            n_evals=summary["n_evals"], events=run_dir / "events.jsonl",
        ) if progress.exists() else (None, None, None)
        summary["anytime_source"] = (summary["anytime_check"] or {}).get("anytime_source")
        hook_error = hc_progress_error(stderr_text)
        if hook_error is not None:
            # the RV16 review of round 17, F8: the hook could not write its lines and stopped
            # writing; the run went on (only on such an error, so a normal summary does not
            # change)
            summary["hc_progress_error"] = hook_error
    if _wants_wall_progress(job):
        # Phase 1bn, amendment A3 (opt-in, the manifest key "wall_progress"): the progress with
        # the wall seconds, and the deme facts, from the lines of wall_progress.py and the GOMEA
        # log
        rows, fields = wall_progress_records(
            run_dir / "wall_progress.jsonl", run_dir / "events.jsonl", n_train,
            _scaled_target_var(run_dir / "train_scaled.csv"), n_evals=summary["n_evals"],
            first_score=cands[0][0] if cands else None, first_train_nmse=first.get("train_nmse"))
        write_progress_csv(run_dir / "progress.csv", rows, WALL_PROGRESS_FIELDS)
        summary.update(fields)
        wall_error = wall_progress_error(stderr_text)
        if wall_error is not None:
            summary["wall_progress_error"] = wall_error  # only on such an error
    if cpp:
        # Phase 1bn (opt-in, the manifest key "cpp_progress"): the per-deme progress from the
        # "Stats:" rows of the log, its check, and the values without the a + b*f fit
        var_scaled = _scaled_target_var(run_dir / "train_scaled.csv")
        rows = cpp_progress_records(run_dir / "moses.log", n_train, var_scaled)
        write_progress_csv(run_dir / "progress.csv", rows, CPP_PROGRESS_FIELDS)
        check = cpp_progress_check(rows, cands, scored, summary["n_evals"], n_train, var_scaled)
        summary["actual_evals"] = (summary["n_evals"] if summary["n_evals"] is not None
                                   else check["log_evals_total"])
        summary["progress_points"] = len(rows)
        summary["progress_check"] = check
        summary["raw_train_nmse"] = best.get("raw_train_nmse")
        for part in ("val", "test"):
            summary[f"raw_{part}_nmse"] = (_raw_nmse(best["program"], scaled, part) if scored
                                           else None)
    if seed_rec is not None:
        summary["moses_cpu_s"] = summary["cpu_s"]
        summary["cpu_s"] += seed_rec["gpgomea"]["cpu_s"]
        if summary["n_evals"] is not None:
            summary["n_evals_total"] = summary["n_evals"] + seed_rec["evaluations_used"]
        # re-seeding: its GP-GOMEA evaluations are already in MOSES's n_evals (the hook
        # adds them to stats.n_evals), and its CPU time in cpu_s (a grandchild process)
        rs_path = run_dir / "reseed.json"
        if rs_path.exists():
            rs = json.loads(rs_path.read_text())
            summary.update(
                n_reseeds=rs["n_reseeds"],
                reseed_evals=rs["reseed_evals"],
                reseed_cpu_s=rs["reseed_cpu_s"],
            )
            if summary["n_evals"] is not None:
                summary["moses_own_evals"] = summary["n_evals"] - rs["reseed_evals"]
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(tmp, summary_path)
    return summary


def _fit_linear(method: str, train, val, mean: float, sd: float) -> tuple[list[float], dict]:
    """Server round 14: the weights (w_0, w_1, .., w_k) of the linear baseline `method` in the
    units of the original target, fitted to the training target scaled as for the MOSES arms
    (`mean`, `sd`: the training mean and sd), and the method's part of the `linear` record."""
    y_scaled = [10.0 * (t - mean) / sd for t in train.y]
    cols = sr_linear.columns(train.X)
    if method == "ols":
        w, rec = sr_linear.fit_ols(cols, y_scaled)
        return sr_linear.to_target_units(w, mean, sd), {
            "fallback": rec["fallback"], "fit_reason": rec["fit_reason"],
            "dropped_inputs": [train.labels[j] for j in rec["dropped"]]}
    fits, constant = sr_linear.fit_ridge(cols, y_scaled)
    val_cols = sr_linear.columns(val.X)
    best, by_lambda = None, []
    for lam, w in zip(sr_linear.RIDGE_LAMBDAS, fits, strict=True):
        if w is None:
            by_lambda.append(None)
            continue
        w = sr_linear.to_target_units(w, mean, sd)
        v = sr_eval.nmse(val.y, sr_linear.predict(w, val_cols))
        by_lambda.append(v)
        if best is None or v <= best[0]:  # a tie keeps the larger lambda (the grid ascends)
            best = (v, lam, w)
    if best is None:
        raise ValueError("ridge: no lambda of the grid gives a solution")
    return best[2], {"lambda": best[1], "lambdas": list(sr_linear.RIDGE_LAMBDAS),
                     "val_nmse_by_lambda": by_lambda,
                     "constant_inputs": [train.labels[j] for j in constant]}


def _run_linear(job: dict) -> dict:
    """Server round 14 (LIN-OLS, LIN-RIDGE): fit and score the linear baseline of one split in
    this process, with no MOSES process; write candidates.json and summary.json (see "Linear
    baselines" in the module docstring)."""
    run_dir = Path(job["run_dir"])
    summary_path = run_dir / "summary.json"
    t0, c0 = time.monotonic(), time.process_time()
    sdir = Path(job["split_dir"])
    (run_dir / "config.json").write_text(json.dumps(job, indent=2))
    summary: dict = {
        "run_id": job["run_id"], "task": job["task"], "arm": job["arm"], "seed": job["seed"],
        "status": "ok", "error": None, "exit_code": None, "n_evals": None,
    }
    try:
        n_train, mean, sd = _scale_train(sdir / "train.csv", run_dir / "train_scaled.csv")
        tables = {p: sr_eval.read_table(str(sdir / f"{p}.csv")) for p in ("train", "val", "test")}
        train = tables["train"]
        if not train.labels == tables["val"].labels == tables["test"].labels:
            raise ValueError("train, val and test feature columns differ")
        w, rec = _fit_linear(job["linear"], train, tables["val"], mean, sd)
        q = {p: sr_linear.predict(w, sr_linear.columns(t.X)) for p, t in tables.items()}
        nm = {p: sr_eval.nmse(t.y, q[p]) for p, t in tables.items()}
        program = "+(" + " ".join(f"${lab}" for lab in train.labels) + ")"
        k = len(train.labels)
        summary.update(
            n_train=n_train, target_mean=mean, target_sd=sd, n_candidates=1,
            n_candidates_unscorable=0, train_nmse=nm["train"], val_nmse=nm["val"],
            test_nmse=nm["test"], final_program=program, first_train_nmse=nm["train"],
            first_test_nmse=nm["test"],
            terms={"n_terms": k, "fallback": False, "reason": None, "weights": w},
            linear={"method": job["linear"], "inputs": list(train.labels),
                    "bool_inputs": [train.labels[j] for j in sorted(train.bool_cols)],
                    "target_scaling": "y' = 10 (y - mean) / sd, training mean and sd",
                    "weights": w, **rec},
        )
        if job.get("clip_test_nmse"):
            lo, hi = sr_eval.clip_range(train.y)
            summary["test_nmse_clipped"] = sr_eval.nmse_clipped(tables["test"].y, q["test"], lo, hi)
        cands = [{"program": program, "train_nmse": nm["train"], "val_nmse": nm["val"],
                  "test_nmse": nm["test"]}]
    except Exception as exc:  # never let one failed fit kill the pool
        summary.update(status="error", error=f"{type(exc).__name__}: {exc}"[:300],
                       train_nmse=None, val_nmse=None, test_nmse=None, final_program=None)
        if job.get("clip_test_nmse"):
            summary["test_nmse_clipped"] = None
        cands = []
    (run_dir / "candidates.json").write_text(json.dumps(cands, indent=2))
    summary.update(wall_s=time.monotonic() - t0, cpu_s=time.process_time() - c0,
                   ru_maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(tmp, summary_path)
    return summary


# NOT A PORT: the IT linkage study (BACKLOG 13.9), the arm key "standalone".
STANDALONE_GENOMES = ("template", "it")
STANDALONE_FOS = ("uni", "rt", "lt-mi", "lt-b", "np")  # pymoses.gomea.fos.LinkageModel.MODES
STANDALONE_REQUIRED = ("genome", "fos", "pop", "max_evals")
# optional block key -> the module's option
STANDALONE_OPTIONAL = {
    "template_height": "--template-height",
    "it_terms": "--it-terms",
    "it_factors": "--it-factors",
    "it_powers": "--it-powers",
    "column_cache": "--no-column-cache",
    "it_cache_max_columns": "--it-cache-max-columns",
    "it_cache_max_pairs": "--it-cache-max-pairs",
    "max_generations": "--max-generations",  # server round 15
    "stall_generations": "--stall-generations",  # server round 15
}


def standalone_argv(job: dict, run_dir: Path) -> list[str]:
    """The command line of a stand-alone job (`python -m pymoses.gomea.standalone ...`)."""
    spec, sdir = job["standalone"], Path(job["split_dir"])
    argv = [sys.executable, "-m", "pymoses.gomea.standalone",
            "--genome", spec["genome"], "--fos", spec["fos"],
            "--train", str(sdir / "train.csv"), "--val", str(sdir / "val.csv"),
            "--test", str(sdir / "test.csv"), "--target", "y",
            "--pop", str(spec["pop"]), "--max-evals", str(spec["max_evals"]),
            "--seed", str(job["seed"]), "--out", str(run_dir),
            "--arm", job["arm"], "--task", job["task"], "--run-id", job["run_id"]]
    for key, opt in STANDALONE_OPTIONAL.items():
        if key not in spec:
            continue
        if key == "column_cache":
            argv += [] if spec[key] else [opt]
        elif key == "it_powers":
            argv.append(f"{opt}=" + ",".join(str(int(p)) for p in spec[key]))
        else:
            argv += [opt, str(int(spec[key]))]
    return argv


def _run_standalone(job: dict) -> dict:
    """The IT linkage study: run one stand-alone GOMEA job (see "Stand-alone GOMEA" in the
    module docstring) and return its summary."""
    run_dir = Path(job["run_dir"])
    summary_path = run_dir / "summary.json"
    sdir = Path(job["split_dir"])
    try:
        _scale_train(sdir / "train.csv", run_dir / "train_scaled.csv")
    except ZeroDivisionError:
        pass  # a constant target: the module refuses it and writes the error summary
    argv = standalone_argv(job, run_dir)
    (run_dir / "config.json").write_text(json.dumps({**job, "resolved_argv": argv}, indent=2))
    t0 = time.monotonic()
    status, exit_code, error = "error", None, None
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=job["wall_cap_s"],
            env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0",
                 "PYTHONPATH": str(REPO)},
            cwd=run_dir, preexec_fn=_limit(job.get("mem_limit_mb")),
        )
        (run_dir / "stdout.txt").write_text(proc.stdout)
        (run_dir / "stderr.txt").write_text(proc.stderr)
        exit_code = proc.returncode
        error = (proc.stderr.strip().splitlines() or ["?"])[-1][:300] if exit_code else None
    except subprocess.TimeoutExpired:
        status, error = "timeout", f"wall cap {job['wall_cap_s']} s reached"
    if status != "timeout" and summary_path.exists():
        return json.loads(summary_path.read_text())
    summary = {
        "run_id": job["run_id"], "task": job["task"], "arm": job["arm"], "seed": job["seed"],
        "status": status, "error": error or "no summary written", "exit_code": exit_code,
        "wall_s": time.monotonic() - t0, "train_nmse": None, "val_nmse": None,
        "test_nmse": None, "test_nmse_clipped": None, "final_program": None, "n_evals": None,
    }
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(tmp, summary_path)
    return summary


def _check_standalone(arm: str, a: dict) -> None:
    """The IT linkage study: `"standalone"` must be a block with the required keys and valid
    values, on an arm with no other key."""
    if "standalone" not in a:
        return
    spec = a["standalone"]
    extra = sorted(set(a) - {"standalone"})
    if extra:
        raise ValueError(f"arm {arm}: a stand-alone arm has only the key \"standalone\", "
                         f"got {extra}")
    if not isinstance(spec, dict):
        raise ValueError(f"arm {arm}: standalone must be a block (a JSON object)")
    missing = [k for k in STANDALONE_REQUIRED if k not in spec]
    unknown = sorted(set(spec) - set(STANDALONE_REQUIRED) - set(STANDALONE_OPTIONAL))
    if missing or unknown:
        raise ValueError(f"arm {arm}: standalone block: missing {missing}, unknown {unknown}")
    if spec["genome"] not in STANDALONE_GENOMES:
        raise ValueError(f"arm {arm}: standalone genome must be one of {STANDALONE_GENOMES}")
    if spec["fos"] not in STANDALONE_FOS:
        raise ValueError(f"arm {arm}: standalone fos must be one of {STANDALONE_FOS}")
    ints = [k for k in ("pop", "max_evals", "template_height", "it_terms", "it_factors",
                        "it_cache_max_columns", "it_cache_max_pairs", "max_generations",
                        "stall_generations") if k in spec]
    for k in ints:
        if not isinstance(spec[k], int) or isinstance(spec[k], bool) or spec[k] < 1:
            raise ValueError(f"arm {arm}: standalone {k} must be a positive integer")
    if spec["pop"] < 2 or spec["max_evals"] < spec["pop"]:
        raise ValueError(f"arm {arm}: standalone needs pop >= 2 and max_evals >= pop")
    if "column_cache" in spec and not isinstance(spec["column_cache"], bool):
        raise ValueError(f"arm {arm}: standalone column_cache must be true or false")
    if "it_powers" in spec:
        p = spec["it_powers"]
        if (not isinstance(p, list) or not p
                or any(not isinstance(x, int) or isinstance(x, bool) or x == 0 for x in p)
                or len(set(p)) != len(p)):
            raise ValueError(f"arm {arm}: standalone it_powers must be distinct non-zero "
                             f"integers")


def _terms_guard(c: dict, on_val: dict, on_test: dict, clipped_terms: float) -> float:
    """Server round 13 (TLS-G): keep the per-term model or the plain a + b*f of candidate `c`
    (a scored record of a `--linear-scaling terms` arm), whichever has the lower validation
    NMSE; a tie keeps plain. Rewrites `c`'s `train_nmse`, `val_nmse` and `test_nmse` to the
    kept scaling, adds `terms_val_nmse`, `terms_test_nmse` and `c["terms"]["guard"]`, and
    returns the kept scaling's test NMSE with clipped predictions (`None` when `on_test` has
    no clipped value: the manifest has no `"clip_test_nmse": true`). The plain values come
    from `on_val["plain"]` and `on_test["plain"]` (backlog 12.2: `c` has `plain_val_nmse` and
    `plain_test_nmse` only with `"plain_nmse": true`)."""
    c["terms_val_nmse"], c["terms_test_nmse"] = c["val_nmse"], c["test_nmse"]
    c["terms"] = {**c["terms"], "guard": "terms"}
    if on_val["plain"]["test"] <= c["val_nmse"]:
        c["terms"]["guard"] = "plain"
        c["train_nmse"] = on_val["plain"]["train"]
        c["val_nmse"] = on_val["plain"]["test"]
        c["test_nmse"] = on_test["plain"]["test"]
        return on_test["plain"].get("test_clipped")
    return clipped_terms


def _const_opt(argv: list) -> str:
    """The `--const-opt` mode an arm's argv selects ("none" without it)."""
    argv = [str(x) for x in argv]
    for i, tok in enumerate(argv):
        if tok == "--const-opt" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--const-opt="):
            return tok.split("=", 1)[1]
    return "none"


def _linear_scaling(argv: list) -> str:
    """The `--linear-scaling` value an arm's argv selects ("0" without it; the last one
    wins, as in MOSES's own parser)."""
    argv = [str(x) for x in argv]
    value = "0"
    for i, tok in enumerate(argv):
        if tok == "--linear-scaling" and i + 1 < len(argv):
            value = argv[i + 1]
        elif tok.startswith("--linear-scaling="):
            value = tok.split("=", 1)[1]
    return value


def _const_opt_guard(argv: list) -> str:
    """The `--const-opt-guard` value an arm's argv selects ("none" without it)."""
    argv = [str(x) for x in argv]
    for i, tok in enumerate(argv):
        if tok == "--const-opt-guard" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--const-opt-guard="):
            return tok.split("=", 1)[1]
    return "none"


def const_opt_summary(events: Path, n_evals: int | None) -> dict | None:
    """Server round 3: the run's constant-tuning telemetry from the GOMEA log
    (the `const_opt` record of every deme's "end" event and the "polish"
    event), or `None` when the run did no tuning. `lm_improved_share` is the
    share of LM calls that lowered the training error; `tuning_share` the share
    of the run's evaluations that tuning used. With the guard (server round 5) it
    also has `lm_guard_checked` (LM results that the guard compared on the
    validation rows), `lm_guard_rejected` and their ratio `lm_guard_rejected_share`. With
    the pole check (server round 13, `--const-opt-pole-check box`) it also has
    `lm_pole_checked` (LM results that the check compared on the probe points),
    `lm_pole_rejected` and their ratio `lm_pole_rejected_share`."""
    if not events.exists():
        return None
    ends, polish = [], None
    for line in events.read_text().splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "end" and ev.get("const_opt"):
            ends.append(ev["const_opt"])
        elif ev.get("type") == "polish":
            polish = ev
    if not ends and polish is None:
        return None
    keys = ("lm_calls", "lm_improved", "lm_not_improved", "lm_singular", "lm_failed",
            "lm_no_constants", "lm_budget", "mutate_attempts", "mutate_accepted",
            "tuning_evals")
    out: dict = {"mode": ends[0]["mode"] if ends else "polish"}
    out.update({k: sum(int(e.get(k, 0)) for e in ends) for k in keys})
    out["lm_improved_share"] = (out["lm_improved"] / out["lm_calls"]) if out["lm_calls"] else None
    out["mutate_accepted_share"] = (
        out["mutate_accepted"] / out["mutate_attempts"] if out["mutate_attempts"] else None
    )
    if polish is not None:
        out["polish"] = {k: v for k, v in polish.items() if k != "type"}
        out["polish_accepted"] = bool(polish.get("accepted"))
        out["tuning_evals"] += int(polish.get("evals", 0))
    out["tuning_share"] = out["tuning_evals"] / n_evals if n_evals else None
    elite = [e for e in ends if "lm_elite_calls" in e]
    if elite:
        # server round 12 (--const-opt-during elite): the LM calls during the search, which
        # lm_calls and tuning_evals above also count (absent without the option)
        for k in ("lm_elite_calls", "lm_elite_evals", "lm_elite_kept", "lm_elite_worse",
                  "lm_elite_guard_rejected", "lm_elite_not_knob"):
            out[k] = sum(int(e.get(k, 0)) for e in elite)
    guards = [e for e in ends if e.get("guard")]
    if guards:
        out["guard"] = guards[0]["guard"]
        out["lm_guard_checked"] = sum(int(e.get("lm_guard_checked", 0)) for e in guards)
        out["lm_guard_rejected"] = sum(int(e.get("lm_guard_rejected", 0)) for e in guards)
        out["lm_guard_rejected_share"] = (
            out["lm_guard_rejected"] / out["lm_guard_checked"] if out["lm_guard_checked"] else None
        )
    poles = [e for e in ends if "lm_pole_checked" in e]
    if poles:
        # server round 13 (--const-opt-pole-check box; absent without the option)
        out["lm_pole_checked"] = sum(int(e.get("lm_pole_checked", 0)) for e in poles)
        out["lm_pole_rejected"] = sum(int(e.get("lm_pole_rejected", 0)) for e in poles)
        out["lm_pole_rejected_share"] = (
            out["lm_pole_rejected"] / out["lm_pole_checked"] if out["lm_pole_checked"] else None
        )
    return out


def lexicase_summary(events: Path) -> dict | None:
    """Server round 13 (`--exemplar-selection lexicase`): the run's "lexicase" event of the
    GOMEA log (`n_cases`, `selections`, `cases_used_mean`, `cases_used_max`,
    `pool_size_mean`, `bscore_recomputes`, `bscore_recompute_cpu_s`; pyMoses writes it once,
    at the end of the run), or `None` when the log has none (the option is off)."""
    if not events.exists():
        return None
    out = None
    for line in events.read_text().splitlines():
        if '"lexicase"' not in line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "lexicase":
            out = {k: v for k, v in ev.items() if k != "type"}
    return out


def contin_eval_summary(events: Path) -> dict | None:
    """Server round 24 (`--contin-eval columns`, or the default `auto` on regression): the
    run's "contin_eval" event of the GOMEA log (`inputs_continuous`, `calls`, `columns`,
    `fallback` and `causes`: the scorer calls by the way that evaluated them,
    `contin_columns.ColumnEvaluator.report`; pyMoses writes it once, at the end of the run), or
    `None` when the log has none (the scorer used rows)."""
    out = None
    for ev in _read_events(events):
        if ev.get("type") == "contin_eval":
            out = {k: v for k, v in ev.items() if k != "type"}
    return out


def reduct_memo_summary(events: Path) -> dict | None:
    """Server round 26 (`--reduct-memo on`): the run's "reduct_memo" event of the GOMEA log
    (`capacity`, `entries`, `hits`, `misses`, `no_key`, `not_root`, `not_stored`, `evictions`
    and `key_s`: the counters of the memo of the continuous reducer,
    `meta_rules.memo_state.report`; pyMoses writes it once, at the end of the run), or `None`
    when the log has none (the memo is off)."""
    out = None
    for ev in _read_events(events):
        if ev.get("type") == "reduct_memo":
            out = {k: v for k, v in ev.items() if k != "type"}
    return out


# ---- server round 16: the RV totals, the deme facts and the best-so-far checkpoints

# The checkpoints of the best-so-far training NMSE, as pymoses/gomea/standalone/run.py has them.
ANYTIME_FRACTIONS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
# The counters of the "rv" record of a deme's "end" event (the names of the T3.2 spike 2),
# summed over the demes. A missing counter counts 0.
RV_COUNTERS = (
    "generations", "improving", "kept_p", "kept_p_worse", "rejected", "invalid",
    "ams1_evals", "ams1_improving", "ams1_kept_p", "ams2_evals", "ams2_improving", "ams2_kept_p",
    "fi_triggers", "fi_evals", "fi_improved", "fi_elite_copies",
    "skip_struct", "skip_cache", "skip_dup", "skipped_p_rv", "skipped_gom_improved",
    "models", "sd_degenerate", "near_equal", "cache_marks", "absorbed_cache",
    "pm1_moves", "pm1_dcomplexity", "pm1_complexity_up",
)
RV_TIMES = ("eval_s", "step_s", "analyse_s")


def _read_events(events: Path) -> list[dict]:
    """The records of a GOMEA log in order; a line that is not a JSON object is left out (a
    run that stopped can leave a cut line). No file gives no records."""
    if not events.exists():
        return []
    out = []
    for line in events.read_text().splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict):
            out.append(ev)
    return out


def _count(v) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def _real(v) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    return None


def rv_summary(events: Path, n_evals: int | None) -> dict | None:
    """Server round 16: the RV totals of a run from its GOMEA log (see the module docstring),
    or `None` when no "end" event has an "rv" record (the RV option is off)."""
    evs = _read_events(events)
    ends = [e["rv"] for e in evs if e.get("type") == "end" and isinstance(e.get("rv"), dict)]
    if not ends:
        return None
    gens = [e["rv"] for e in evs if e.get("type") == "generation"
            and isinstance(e.get("rv"), dict) and e["rv"].get("ran")]
    rv_evals = sum(_count(r.get("rv_evals", r.get("evals"))) for r in ends)
    out: dict = {"mode": ends[0].get("mode"), "budget": ends[0].get("budget"),
                 "demes": len(ends), "rv_evals": rv_evals,
                 "rv_share": rv_evals / n_evals if n_evals else None}
    out.update({k: sum(_count(r.get(k)) for r in ends) for k in RV_COUNTERS})
    out["ams1_rounds"] = sum(_count(r.get("ams1_evals")) > 0 for r in gens)
    out["ams2_rounds"] = sum(_count(r.get("ams2_evals")) > 0 for r in gens)
    conv: dict[str, int] = {}
    for r in ends:
        if r.get("converged_by") is not None:
            k = str(r["converged_by"])
            conv[k] = conv.get(k, 0) + 1
    out["converged_by"] = conv
    out["nis_max_seen"] = max(_count(r.get("nis_max_seen")) for r in ends)
    out.update({k: math.fsum(_real(r.get(k)) or 0.0 for r in ends) for k in RV_TIMES})
    return out


# Server round 19: the counters of the `const_opt_moves` record of a deme's "end" event
# (`pymoses.gomea.const_moves.new_move_record`), summed over the demes. A missing counter
# counts 0.
MOVE_COUNTERS = ("calls", "attempts", "kept", "evals", "improved", "capped", "budget")


def moves_summary(events: Path, n_evals: int | None) -> dict | None:
    """Server round 19: the move totals of a run from its GOMEA log (see the module
    docstring), or `None` when no "end" event has a `const_opt_moves` record (the moves are
    off)."""
    evs = _read_events(events)
    ends = [e for e in evs if e.get("type") == "end" and isinstance(e.get("const_opt_moves"), dict)]
    if not ends:
        return None
    recs = [e["const_opt_moves"] for e in ends]
    out: dict = {"mode": recs[0].get("mode"), "tolerance": recs[0].get("tolerance"),
                 "share": recs[0].get("share"), "demes": len(recs)}
    out.update({k: sum(_count(r.get(k)) for r in recs) for k in MOVE_COUNTERS})
    out["move_share"] = out["evals"] / n_evals if n_evals else None
    shares = [
        _count(e["const_opt_moves"].get("evals")) / _count(e.get("ledger", {}).get("requests"))
        for e in ends if _count(e.get("ledger", {}).get("requests")) > 0
    ]
    out["max_deme_share"] = max(shares) if shares else None
    if out["mode"] == "step":
        hist: dict[str, int] = {}
        for r in recs:
            for k, v in (r.get("path_lengths") or {}).items():
                hist[str(k)] = hist.get(str(k), 0) + _count(v)
        out["path_lengths"] = dict(sorted(hist.items(), key=lambda kv: int(kv[0])))
        n = sum(hist.values())
        out["path_length_mean"] = (
            sum(int(k) * v for k, v in hist.items()) / n if n else None
        )
    return out


def _deme_walk(evs: list[dict]) -> list[dict]:
    """The demes of a GOMEA log in order. Each one has `start` (the run evaluations before
    it), `requests` (its last `ledger.requests`), `ended` (an "end" event closed it),
    `points`, the (run evaluations, raw score) of its "generation" records (`best_raw`) and of
    its "end" record (`best.raw`), and `trace` (server round 16, `--gomea-trace`): the
    (run evaluations, raw score) of the `trace` pairs of its "end" record, or `None` when the
    deme has no such record. A pair that is not two numbers is left out."""
    demes: list[dict] = []
    cur, offset = None, 0
    for e in evs:
        t = e.get("type")
        if t == "invocation_start" or (cur is None and t in ("generation", "end")):
            if cur is not None:  # a deme without an "end" event
                demes.append(cur)
                offset += cur["requests"]
            cur = {"start": offset, "requests": 0, "ended": False, "points": [], "trace": None}
        if t not in ("generation", "end"):
            continue
        req = _count((e.get("ledger") or {}).get("requests"))
        cur["requests"] = max(cur["requests"], req)
        raw = _real(e.get("best_raw") if t == "generation" else (e.get("best") or {}).get("raw"))
        if raw is not None:
            cur["points"].append((offset + req, raw))
        if t == "end":
            if isinstance(e.get("trace"), list):
                cur["trace"] = [
                    (offset + _count(p[0]), _real(p[1])) for p in e["trace"]
                    if isinstance(p, list) and len(p) == 2 and _count(p[0]) > 0
                    and _real(p[1]) is not None
                ]
            cur["ended"] = True
            demes.append(cur)
            offset += cur["requests"]
            cur = None
    if cur is not None:
        demes.append(cur)
    return demes


def deme_summary(events: Path) -> dict | None:
    """Server round 16: the deme facts of a run (see the module docstring), or `None` when the
    log has no deme with evaluations."""
    walk = _deme_walk(_read_events(events))
    demes = [d for d in walk if d["requests"] > 0]
    if not demes:
        return None
    return {
        "count": len(demes),
        "start_evals": [d["start"] for d in demes],
        "requests": [d["requests"] for d in demes],
        "second_start_evals": demes[1]["start"] if len(demes) > 1 else None,
        "evals_total": sum(d["requests"] for d in walk),
    }


def raw_to_train_nmse(raw: float | None, n_train: int, var_scaled: float | None) -> float | None:
    """Server round 16: the training NMSE (in %, as `sr_eval.py`) of a MOSES raw score with
    linear scaling: 100 * (-raw / n_train) / var(y'), y' the scaled training target (see the
    module docstring). `None` for a score that is not finite."""
    raw = _real(raw)
    if raw is None or not n_train or not var_scaled:
        return None
    return 100.0 * (-raw / n_train) / var_scaled


def _scaled_target_var(path: Path) -> float | None:
    """The population variance of the column `y` of `train_scaled.csv` (the target MOSES
    reads), or `None` when the file is missing."""
    if not path.exists():
        return None
    with path.open() as fh:
        rows = list(csv.reader(fh))
    k = rows[0].index("y")
    ys = [float(r[k]) for r in rows[1:]]
    if not ys:
        return None
    mean = math.fsum(ys) / len(ys)
    return math.fsum((y - mean) ** 2 for y in ys) / len(ys)


def _rel_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b) or b == 0:
        return None
    return abs(a - b) / abs(b)


def anytime_records(events: Path, budget_evals: int, n_train: int, var_scaled: float | None,
                    first_score: float | None = None,
                    first_train_nmse: float | None = None,
                    n_evals: int | None = None) -> tuple[list[dict], dict]:
    """Server round 16: the `anytime` records and the `anytime_check` record of a run (see the
    module docstring). `budget_evals` is the run's evaluation budget E; `n_evals` the run's
    evaluation count of MOSES's output (null: not known)."""
    walk = _deme_walk(_read_events(events))
    log_points = sorted(p for d in walk for p in d["points"])
    total = sum(d["requests"] for d in walk)
    # the RV16 review, finding 1: the exact trace of each deme when the log has one, else the
    # generation records (the fallback)
    traced = [d for d in walk if d["trace"] is not None]
    untraced = [d for d in walk if d["trace"] is None and d["requests"] > 0]
    source = ("trace" if not untraced else "mixed") if traced else "generations"
    points = sorted(p for d in walk
                    for p in (d["trace"] if d["trace"] is not None else d["points"]))
    out = []
    for f in ANYTIME_FRACTIONS:
        c = max(1, round(f * budget_evals))
        reached = total >= c
        seen = [p for p in points if p[0] <= (c if reached else total)]
        best = max((raw for _, raw in seen), default=None)
        out.append({
            "evals": c, "frac": f,
            "best_train_nmse": raw_to_train_nmse(best, n_train, var_scaled),
            "reached": reached,
            "log_evals": seen[-1][0] if seen else None,
        })
    log_best = max((raw for _, raw in log_points), default=None)
    first = raw_to_train_nmse(first_score, n_train, var_scaled)
    log_nmse = raw_to_train_nmse(log_best, n_train, var_scaled)
    check = {
        "anytime_source": source,
        "rule": "100 * (-raw / n_train) / var(y_scaled)",
        "n_train": n_train,
        "var_scaled_target": var_scaled,
        "first_score": _real(first_score),
        "first_score_train_nmse": first,
        "first_train_nmse": first_train_nmse,
        "search_rel_diff": _rel_diff(first, first_train_nmse),
        "log_best_raw": log_best,
        "log_best_train_nmse": log_nmse,
        "log_best_is_first": (log_best is not None and _real(first_score) is not None
                              and log_best == float(first_score)),
        "log_best_rel_diff": _rel_diff(log_nmse, first_train_nmse),
        "log_evals_total": total,
        "log_evals_match_n_evals": None if n_evals is None else total == n_evals,
    }
    if traced:
        check.update(_trace_check(traced, log_best, first_train_nmse, n_train, var_scaled))
    return out, check


def _trace_check(traced: list[dict], log_best: float | None, first_train_nmse: float | None,
                 n_train: int, var_scaled: float | None) -> dict:
    """Server round 16 (the RV16 review, finding 1): the trace fields of `anytime_check` (see
    the module docstring). `traced` are the demes of `_deme_walk` with a trace, `log_best` the
    best raw score of all "generation" and "end" records."""
    tpoints = sorted(p for d in traced for p in d["trace"])
    best = max((raw for _, raw in tpoints), default=None)
    nmse = raw_to_train_nmse(best, n_train, var_scaled)
    well = dominates = True
    for d in traced:
        tr = d["trace"]
        if any(not 1 <= e - d["start"] <= d["requests"] for e, _ in tr) or any(
                a[0] >= b[0] or a[1] >= b[1] for a, b in zip(tr, tr[1:], strict=False)):
            well = False
        # the deme's trace best so far at the run evaluation of each of its records
        for at, r in d["points"]:
            if max((raw for e, raw in tr if e <= at), default=-math.inf) < r:
                dominates = False
    return {
        "trace_points": len(tpoints),
        "trace_first_evals": tpoints[0][0] if tpoints else None,
        "trace_best_raw": best,
        "trace_best_train_nmse": nmse,
        "trace_best_rel_diff": _rel_diff(nmse, first_train_nmse),
        "trace_best_is_log_best": best is not None and best == log_best,
        "trace_dominates_log": dominates,
        "trace_well_formed": well,
    }


def init_digest(events: Path) -> str | None:
    """Server round 16 (the RV16 review, nit 8): the `genotypes_sha256` of the first "init"
    event of a GOMEA log (the option `--gomea-trace 1`), or `None` without one."""
    for e in _read_events(events):
        if e.get("type") == "init":
            v = e.get("genotypes_sha256")
            return v if isinstance(v, str) else None
    return None


def _wants_anytime(job: dict) -> bool:
    """Server round 16: whether a job gets `demes`, `anytime`, `anytime_source` and
    `anytime_check` (the manifest key "anytime", a pyMoses `-a gomea` arm, an evaluation
    budget, no seed block). The RV16 review, nit 2: `-a hc-gomea` does not (its GOMEA log has
    only the GOMEA phase of each deme); `expand` refuses it."""
    return (bool(job.get("anytime")) and _is_pymoses(job["binary"])
            and _opt_algo(job["argv"]) == "gomea"
            and "evals" in job["budget"] and not job.get("seed_spec"))


# ---- server round 17: the best-so-far training NMSE of an HC run at deme resolution

HC_ANYTIME_SOURCE = "hc-demes"


# server round 18: `-a hc-capped` (HC-TLS-PEN) also runs one deme per expansion
HC_ANYTIME_ALGOS = ("hc", "hc-capped")


def _wants_hc_anytime(job: dict) -> bool:
    """Server round 17: whether a job gets the expansion hook of `hc_progress.py` and the fields
    `demes`, `anytime`, `anytime_source` and `anytime_check` from it (the manifest key
    "hc_anytime", a pyMoses `-a hc` arm, an evaluation budget, no seed block). Server round 18:
    a pyMoses `-a hc-capped` arm too (`HC_ANYTIME_ALGOS`)."""
    return (bool(job.get("hc_anytime")) and _is_pymoses(job["binary"])
            and _opt_algo(job["argv"]) in HC_ANYTIME_ALGOS
            and "evals" in job["budget"] and not job.get("seed_spec"))


def hc_progress_error(stderr: str | None) -> str | None:
    """Server round 17 (the RV16 review, F8): the first line of a run's stderr that starts with
    `hc_progress.ERROR_PREFIX` (the expansion hook could not write `hc_progress.jsonl` and
    stopped writing), cut to 300 characters, or `None` when there is no such line."""
    for line in (stderr or "").splitlines():
        if line.startswith(HC_PROGRESS_ERROR_PREFIX):
            return line.strip()[:300]
    return None


def _read_progress(path: Path) -> list[tuple[int, float | None]]:
    """The (n_evals, best_raw) of each line of `hc_progress.jsonl` in order. A line that is not
    a JSON object with an integer `n_evals` is left out (a run that stopped can leave a cut
    line)."""
    out = []
    for ev in _read_events(path):
        n = ev.get("n_evals")
        if isinstance(n, int) and not isinstance(n, bool):
            out.append((n, _real(ev.get("best_raw"))))
    return out


def _hc_end_check(events: Path, budget_evals: int, lines: list, n_train: int,
                  var_scaled: float | None) -> dict | None:
    """Server round 17: the fields of `anytime_check` that compare the HC "end" events of the
    GOMEA log (`-a hc --const-opt lm`, `hc_lm.py`) with the lines of the hook (see the module
    docstring), or `None` when the log has no HC "end" event."""
    ends = [e for e in _read_events(events)
            if e.get("type") == "end" and e.get("optimizer") == "hc"]
    if not ends:
        return None
    match = len(ends) == len(lines)
    best = None
    for k, e in enumerate(ends):
        req = _count((e.get("ledger") or {}).get("requests"))
        co = e.get("const_opt") or {}
        if req != _count(e.get("hc_evals")) + _count(co.get("tuning_evals")):
            match = False
        if k < len(lines) and budget_evals - _count(e.get("max_evals")) + req != lines[k][0]:
            match = False
        lm = co.get("lm") if isinstance(co.get("lm"), dict) else {}
        mse = _real(lm.get("mse") if lm.get("written_back") else lm.get("mse0"))
        if mse is not None and var_scaled:
            v = 100.0 * mse / var_scaled
            best = v if best is None else min(best, v)
    final = raw_to_train_nmse(lines[-1][1], n_train, var_scaled) if lines else None
    return {"hc_end_events": len(ends), "hc_end_evals_match": match,
            "hc_end_best_train_nmse": best, "hc_end_rel_diff": _rel_diff(best, final)}


def hc_anytime_records(progress: Path, budget_evals: int, n_train: int,
                       var_scaled: float | None, first_score: float | None = None,
                       first_train_nmse: float | None = None, n_evals: int | None = None,
                       events: Path | None = None) -> tuple[dict | None, list[dict], dict]:
    """Server round 17: the `demes`, `anytime` and `anytime_check` records of an HC run from
    the lines of its expansion hook (see the module docstring). `budget_evals` is the run's
    evaluation budget E; `n_evals` the run's evaluation count of MOSES's output (null: not
    known); `events` the run's GOMEA log, if any."""
    lines = _read_progress(progress)
    total = lines[-1][0] if lines else 0
    starts, reqs, prev = [], [], 0
    for n, _ in lines:
        if n > prev:
            starts.append(prev)
            reqs.append(n - prev)
        prev = max(prev, n)
    demes = None if not reqs else {
        "count": len(reqs), "start_evals": starts, "requests": reqs,
        "second_start_evals": starts[1] if len(starts) > 1 else None, "evals_total": total,
    }
    points = [(n, raw) for n, raw in lines if raw is not None]
    out = []
    for f in ANYTIME_FRACTIONS:
        c = max(1, round(f * budget_evals))
        reached = total >= c
        seen = [p for p in points if p[0] <= (c if reached else total)]
        best = max((raw for _, raw in seen), default=None)
        out.append({
            "evals": c, "frac": f,
            "best_train_nmse": raw_to_train_nmse(best, n_train, var_scaled),
            "reached": reached,
            "log_evals": seen[-1][0] if seen else None,
        })
    final = points[-1][1] if points else None
    first = raw_to_train_nmse(first_score, n_train, var_scaled)
    final_nmse = raw_to_train_nmse(final, n_train, var_scaled)
    check = {
        "anytime_source": HC_ANYTIME_SOURCE,
        "rule": "100 * (-raw / n_train) / var(y_scaled)",
        "n_train": n_train,
        "var_scaled_target": var_scaled,
        "first_score": _real(first_score),
        "first_score_train_nmse": first,
        "first_train_nmse": first_train_nmse,
        "search_rel_diff": _rel_diff(first, first_train_nmse),
        "log_best_raw": final,
        "log_best_train_nmse": final_nmse,
        "log_best_is_first": (final is not None and _real(first_score) is not None
                              and final == float(first_score)),
        "log_best_rel_diff": _rel_diff(final_nmse, first_train_nmse),
        "log_evals_total": total,
        "log_evals_match_n_evals": None if n_evals is None else total == n_evals,
        "expansions": len(lines),
        "best_raw_monotone": all(a[1] <= b[1] for a, b in zip(points, points[1:],
                                                                strict=False)),
    }
    if events is not None:
        check.update(_hc_end_check(events, budget_evals, lines, n_train, var_scaled) or {})
    return demes, out, check


# ---- Phase 1bn: the per-deme progress of a C++ MOSES run (the manifest key "cpp_progress")

CPP_PROGRESS_SOURCE = "moses-stats"
CPP_PROGRESS_FIELDS = ("evals", "seconds", "best_train_nmse", "expansion", "elapsed_s",
                       "metapop_size", "best_raw", "best_raw_stats", "complexity")
CPP_CONVERSION_TOL = 1e-5  # float32 scores: the differences are about 1e-7
# one log message: "[2026-12-01 13:20:56:383] [INFO] <text>"; the other lines of a message of
# several lines have no time stamp
_LOG_LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d):(\d{3})\] \[[A-Z]+\] (.*)$")
_STATS_ROW = re.compile(r"^Stats: (\d+)\t(.*)$")
_BEST_SCORE = re.compile(r"have the best score \[score=([^,\]]+)[,\]]")


def _log_time(stamp: str, ms: str) -> float:
    """The seconds of a log time stamp since 1970, without time zone or daylight saving rules
    (only the differences of two stamps are used)."""
    import datetime as _dt

    t = _dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    return (t - _dt.datetime(1970, 1, 1)).total_seconds() + int(ms) / 1000.0


def _float_or_none(text) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_moses_stats(text: str) -> tuple[float | None, list[dict]]:
    """Phase 1bn: the log time of the line "MOSES starts" (None without it) and the "Stats:"
    rows of a C++ MOSES log at the level INFO, in order. Each row has `expansion`, `evals`,
    `elapsed_s`, `metapop_size`, `best_raw_stats` (the text of the 6-digit score),
    `complexity`, `time` (its log time) and `best_full` (the text of the full-precision score of
    the line "... have the best score [score=..." of the same expansion, or None)."""
    t0, rows, best_full = None, [], None
    for line in text.splitlines():
        m = _LOG_LINE.match(line)
        if not m:
            continue
        msg = m.group(3)
        if msg.startswith("MOSES starts"):
            t0 = _log_time(m.group(1), m.group(2))
            continue
        b = _BEST_SCORE.search(msg)
        if b:
            best_full = b.group(1).strip()
            continue
        s = _STATS_ROW.match(msg)
        if s is None:
            continue
        f = s.group(2).split("\t")
        if len(f) < 5:
            continue
        rows.append({
            "expansion": int(s.group(1)), "evals": int(f[0]), "elapsed_s": int(f[1]),
            "metapop_size": int(f[2]), "best_raw_stats": f[3].strip(), "complexity": f[4].strip(),
            "time": _log_time(m.group(1), m.group(2)), "best_full": best_full,
        })
        best_full = None
    return t0, rows


def cpp_progress_records(log: Path, n_train: int, var_scaled: float | None) -> list[dict]:
    """Phase 1bn: the rows of `progress.csv` from the "Stats:" rows of `log` (see the module
    docstring). `best_raw` is the full-precision score when it prints as the 6-digit value of
    the row (`full_precision` true), else the 6-digit value."""
    if not log.exists():
        return []
    t0, rows = parse_moses_stats(log.read_text(errors="replace"))
    out = []
    for r in rows:
        stats = _float_or_none(r["best_raw_stats"])
        full = _float_or_none(r["best_full"])
        same = (full is not None and stats is not None
                and _float_or_none(f"{full:.6g}") == stats)
        raw = full if same else stats
        out.append({
            "evals": r["evals"],
            "seconds": None if t0 is None else round(r["time"] - t0, 3),
            "best_train_nmse": raw_to_train_nmse(raw, n_train, var_scaled),
            "expansion": r["expansion"], "elapsed_s": r["elapsed_s"],
            "metapop_size": r["metapop_size"], "best_raw": raw,
            "best_raw_stats": r["best_raw_stats"], "complexity": r["complexity"],
            "full_precision": same,
        })
    return out


def write_progress_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    """Phase 1bn: `rows` as a CSV file with the columns `fields` (an empty value for None)."""
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for r in rows:
            w.writerow(["" if r.get(k) is None else r[k] for k in fields])


def cpp_scaled_tables(train_scaled: Path, val, test, mean: float, sd: float) -> dict:
    """Phase 1bn: the train, val and test tables with the target as MOSES saw it: the rows of
    `train_scaled.csv`, and val and test mapped by the same y' = 10 (y - mean) / sd
    (`_write_scaled`)."""
    import dataclasses

    def scale(t):
        return dataclasses.replace(t, y=[10.0 * (v - mean) / sd for v in t.y])

    return {"train": sr_eval.read_table(str(train_scaled)), "val": scale(val),
            "test": scale(test)}


def raw_scores(program: str, scaled: dict, clip: bool = False) -> dict:
    """Phase 1bn, amendment A1: the NMSE of the program's own output (no a + b*f fit) on the
    rows "train", "val" and "test" of `scaled` (`sr_eval.nmse` with a = 0 and b = 1, which is
    `nmse_raw`); with `clip` also "test_clipped" (the test predictions clipped to
    `sr_eval.clip_range` of the scaled training target, as `sr_eval.nmse_clipped`). All values
    are inf when the program cannot be scored."""
    keys = ("train", "val", "test") + (("test_clipped",) if clip else ())
    try:
        tr = scaled["train"]
        out = {}
        for part in ("train", "val", "test"):
            t = scaled[part]
            if t.labels != tr.labels:
                raise ValueError("train and test feature columns differ")
            q = sr_eval.predict(program, t.X, t.labels, tr.bool_cols)
            out[part] = sr_eval.nmse(t.y, q)
            if part == "test" and clip:
                lo, hi = sr_eval.clip_range(tr.y)
                out["test_clipped"] = sr_eval.nmse_clipped(t.y, q, lo, hi)
        return out
    except Exception:  # one unscorable program must not stop the run's summary
        return dict.fromkeys(keys, math.inf)


def fit_selection(scored: list[dict], i_raw: int | None, clip: bool) -> dict | None:
    """Phase 1bn, amendment A1: the candidate that the part B rule selects (the first with the
    lowest `fit_val_nmse`), with its fitted values; None without candidates."""
    if not scored:
        return None
    i = min(range(len(scored)), key=lambda k: scored[k]["fit_val_nmse"])
    c = scored[i]
    out = {"index": i, "program": c["program"], "train_nmse": c["fit_train_nmse"],
           "val_nmse": c["fit_val_nmse"], "test_nmse": c["fit_test_nmse"],
           "same_as_raw": i == i_raw}
    if clip:
        out["test_nmse_clipped"] = c.get("fit_test_nmse_clipped")
    return out


def _raw_nmse(program: str, scaled: dict, part: str) -> float:
    """Phase 1bn: `nmse_raw` of `sr_eval.py` (the program's own output, no a + b*f fit) on the
    rows `part` ("train", "val" or "test") of `scaled`; inf when the program cannot be scored."""
    try:
        if part == "train":
            return sr_eval.evaluate(program, scaled["train"])["train"]["nmse_raw"]
        return sr_eval.evaluate(program, scaled["train"], scaled[part])["test"]["nmse_raw"]
    except Exception:  # one unscorable program must not stop the run's summary
        return math.inf


def cpp_progress_check(rows: list[dict], cands: list, scored: list[dict], n_evals: int | None,
                       n_train: int, var_scaled: float | None) -> dict:
    """Phase 1bn: the `progress_check` record of a C++ MOSES run (see the module docstring).
    `cands` are the printed (score, program) pairs and `scored` their records, in the same
    order."""
    printed = [(s, i) for i, (s, _p) in enumerate(cands) if _real(s) is not None]
    cand_raw, i_cand = max(printed, key=lambda t: t[0]) if printed else (None, None)
    cand_raw = None if cand_raw is None else float(cand_raw)
    end_raw = rows[-1]["best_raw"] if rows else None
    end_nmse = raw_to_train_nmse(end_raw, n_train, var_scaled)
    cand_nmse = raw_to_train_nmse(cand_raw, n_train, var_scaled)
    sr = scored[i_cand].get("raw_train_nmse") if i_cand is not None else None
    conv = _rel_diff(cand_nmse, sr)
    raws = [r["best_raw"] for r in rows]
    evals = [r["evals"] for r in rows]
    check = {
        "source": CPP_PROGRESS_SOURCE,
        "rule": "100 * (-raw / n_train) / var(y_scaled)",
        "n_train": n_train,
        "var_scaled_target": var_scaled,
        "rows": len(rows),
        "full_precision_rows": sum(bool(r["full_precision"]) for r in rows),
        "stats_6g_match": bool(rows) and all(r["full_precision"] for r in rows),
        "evals_monotone": all(a <= b for a, b in zip(evals, evals[1:], strict=False)),
        "best_monotone": all(a is not None and b is not None and a <= b
                             for a, b in zip(raws, raws[1:], strict=False)),
        "log_evals_total": evals[-1] if evals else None,
        "log_evals_match_n_evals": (None if n_evals is None or not evals
                                    else evals[-1] == n_evals),
        "end_best_raw": end_raw,
        "end_train_nmse": end_nmse,
        "cand_best_raw": cand_raw,
        "cand_best_index": i_cand,
        "cand_best_train_nmse": cand_nmse,
        "cand_best_raw_train_nmse_sr_eval": sr,
        "conversion_rel_diff": conv,
        "conversion_ok": conv is not None and conv <= CPP_CONVERSION_TOL,
        "end_not_worse_than_candidates": (end_raw is not None and cand_raw is not None
                                          and end_raw >= cand_raw),
        "end_is_cand_best": end_raw is not None and end_raw == cand_raw,
        "end_vs_cand_rel_diff": _rel_diff(end_nmse, cand_nmse),
    }
    check["pass"] = all(check[k] is True for k in (
        "log_evals_match_n_evals", "stats_6g_match", "evals_monotone", "best_monotone",
        "end_not_worse_than_candidates", "conversion_ok"))
    return check


# ---- Phase 1bn, amendment A3: the wall time of the progress of a pyMoses -a gomea run (the
# manifest key "wall_progress")

WALL_PROGRESS_FIELDS = ("evals", "seconds", "best_train_nmse", "point", "deme", "generation",
                        "termination_reason", "best_raw")


def _wants_wall_progress(job: dict) -> bool:
    """Phase 1bn, amendment A3: whether a job gets the hook of `wall_progress.py` and the fields
    of the module docstring (the manifest key "wall_progress", a pyMoses `-a gomea` arm, no seed
    block). `expand` refuses the key for any other arm."""
    return (bool(job.get("wall_progress")) and _is_pymoses(job["binary"])
            and _opt_algo(job["argv"]) == "gomea" and not job.get("seed_spec"))


def wall_progress_error(stderr: str | None) -> str | None:
    """Phase 1bn, amendment A3: the first line of stderr that starts with
    `wall_progress.ERROR_PREFIX` (the hook could not write its file and stopped writing), cut to
    300 characters, or `None` when there is no such line."""
    for line in (stderr or "").splitlines():
        if line.startswith(WALL_PROGRESS_ERROR_PREFIX):
            return line.strip()[:300]
    return None


def _walk_records(recs: list[tuple]) -> tuple[list[dict], list[tuple]]:
    """Phase 1bn, amendment A3: the demes of a sequence of GOMEA records, with the rule of
    `_deme_walk` (a deme starts at "invocation_start", or at a "generation" or "end" record
    without an open deme; an "end" record closes it). `recs` are (type, record) pairs; a record
    has the deme's evaluations so far in `requests` and, for "end", `termination_reason` and
    `generations`. A "trace" record (a trace line of `wall_progress.py`) is a point in the open
    deme, as a "generation" record without a generation. A pair of another type only gets a
    state. Returns the demes (`start`, `requests`, `ended`, `reason`, `generations`,
    `generation_events`) and, for each pair, the state after it: (the run's evaluations at a
    "generation", "trace" or "end" record, else None; the number of the deme, from 1, or of the
    last closed deme; the evaluations of the closed demes)."""
    demes: list[dict] = []
    state: list[tuple] = []
    cur, offset = None, 0
    for t, r in recs:
        if t == "invocation_start" or (cur is None and t in ("generation", "trace", "end")):
            if cur is not None:  # a deme without an "end" record
                demes.append(cur)
                offset += cur["requests"]
            cur = {"start": offset, "requests": 0, "ended": False, "reason": None,
                   "generations": None, "generation_events": 0}
        at = None
        if t in ("generation", "trace", "end"):
            req = _count(r.get("requests"))
            cur["requests"] = max(cur["requests"], req)
            at = offset + req
            if t == "generation":
                cur["generation_events"] += 1
            elif t == "end":
                g = r.get("generations")
                cur.update(ended=True, reason=str(r.get("termination_reason")),
                           generations=g if isinstance(g, int) and not isinstance(g, bool)
                           else None)
                demes.append(cur)
                offset += cur["requests"]
                cur = None
        state.append((at, len(demes) + (cur is not None), offset))
    if cur is not None:
        demes.append(cur)
    return demes, state


def _event_recs(evs: list[dict]) -> list[tuple]:
    """The records of a GOMEA log as the pairs of `_walk_records`."""
    out = []
    for e in evs:
        led = e.get("ledger")
        r = {"requests": led.get("requests") if isinstance(led, dict) else None}
        if e.get("type") == "end":
            r.update(termination_reason=e.get("termination_reason"),
                     generations=e.get("generations"))
        out.append((e.get("type"), r))
    return out


def deme_end_facts(events: Path) -> dict:
    """Phase 1bn, amendment A3: from the GOMEA log, for the demes with evaluations (the demes of
    `deme_summary`): `deme_end_reasons` (the count of each `termination_reason` of their "end"
    events; a deme without an "end" event counts as "no_end_event"), `generations` (their sum)
    and `generations_per_deme` (the `generations` of the "end" event, or the number of
    "generation" events of a deme without one); and `demes_without_evals`."""
    demes, _ = _walk_records(_event_recs(_read_events(events)))
    reasons: dict[str, int] = {}
    gens = []
    for d in demes:
        if d["requests"] <= 0:
            continue
        r = d["reason"] if d["ended"] else "no_end_event"
        reasons[r] = reasons.get(r, 0) + 1
        gens.append(d["generations"] if d["generations"] is not None
                    else d["generation_events"])
    return {"deme_end_reasons": dict(sorted(reasons.items())), "generations": sum(gens),
            "generations_per_deme": gens,
            "demes_without_evals": sum(d["requests"] <= 0 for d in demes)}


def wall_progress_records(progress: Path, events: Path, n_train: int,
                          var_scaled: float | None, n_evals: int | None = None,
                          first_score: float | None = None,
                          first_train_nmse: float | None = None) -> tuple[list[dict], dict]:
    """Phase 1bn, amendment A3: the rows of `progress.csv` and the summary fields of a run with
    the manifest key "wall_progress" (see the module docstring). `progress` is the file of
    `wall_progress.py`, `events` the GOMEA log, `n_evals` the count of MOSES's output."""
    lines = _read_events(progress)
    t_boot = next((_real(x.get("t")) for x in lines if x.get("kind") == "boot"), None)
    t_start = next((_real(x.get("t")) for x in lines if x.get("kind") == "moses_start"), None)
    zero = t_start if t_start is not None else t_boot
    # the values: the points of the GOMEA log with the rule of `anytime_records` (the trace of
    # a deme when it has one, else its "generation" and "end" records)
    walk = _deme_walk(_read_events(events))
    traced = [d for d in walk if d["trace"] is not None]
    untraced = [d for d in walk if d["trace"] is None and d["requests"] > 0]
    source = ("trace" if not untraced else "mixed") if traced else "generations"
    vals = sorted(p for d in walk for p in (d["trace"] if d["trace"] is not None
                                             else d["points"]))
    log_best = max((raw for _, raw in vals), default=None)

    def best_at(e: int) -> float | None:
        return max((raw for at, raw in vals if at <= e), default=None)

    # the run's evaluations at each line: the GOMEA events and the trace lines with the rule of
    # _deme_walk, and MOSES's own n_evals at the expansion lines
    kinds = {"event": None, "trace": "trace"}
    demes, state = _walk_records([(x.get("type") if x.get("kind") == "event"
                                   else kinds.get(x.get("kind")), x) for x in lines])
    rows: list[dict] = []
    stamped_trace = []
    expansion_ok = True
    for x, (at, k, closed) in zip(lines, state, strict=True):
        kind = x.get("kind")
        if kind in ("event", "trace") and at is not None:
            point = x.get("type") if kind == "event" else "trace"
            rows.append({"t": _real(x.get("t")), "evals": at, "point": point,
                         "deme": k, "generation": x.get("generation"),
                         "termination_reason": x.get("termination_reason"),
                         "best_raw": best_at(at)})
            if kind == "trace":
                stamped_trace.append((at, _real(x.get("raw"))))
        elif kind == "expansion":
            e = _count(x.get("n_evals"))
            expansion_ok = expansion_ok and e == closed
            rows.append({"t": _real(x.get("t")), "evals": e, "point": "expansion", "deme": k,
                         "generation": None, "termination_reason": None,
                         "best_raw": best_at(e)})
    for r in rows:
        t = r.pop("t")
        r["seconds"] = None if t is None or zero is None else round(t - zero, 6)
        r["best_train_nmse"] = raw_to_train_nmse(r["best_raw"], n_train, var_scaled)
    total = sum(d["requests"] for d in demes)
    secs = [r["seconds"] for r in rows]
    evals = [r["evals"] for r in rows]
    raws = [r["best_raw"] for r in rows if r["best_raw"] is not None]
    exp_rows = [r for r in rows if r["point"] == "expansion"]
    first = raw_to_train_nmse(first_score, n_train, var_scaled)
    log_trace = [p for d in walk if d["trace"] is not None for p in d["trace"]]
    check = {
        "rule": "100 * (-raw / n_train) / var(y_scaled) of the best raw score of the points at "
                "or before the evaluations",
        "source": source,
        "lines": len(lines),
        "moses_start_found": t_start is not None,
        "demes_match": ([(d["start"], d["requests"]) for d in demes]
                        == [(d["start"], d["requests"]) for d in walk]),
        "log_evals_total": total,
        "log_evals_match_n_evals": None if n_evals is None else total == n_evals,
        "expansions": len(exp_rows),
        "trace_lines": len(stamped_trace),
        "trace_lines_match": (stamped_trace == log_trace) if traced else None,
        "expansion_evals_match": (bool(exp_rows) and expansion_ok
                                  and (n_evals is None or exp_rows[-1]["evals"] == n_evals)),
        "seconds_monotone": None not in secs and all(
            a <= b for a, b in zip(secs, secs[1:], strict=False)),
        "evals_monotone": all(a <= b for a, b in zip(evals, evals[1:], strict=False)),
        "best_monotone": all(a <= b for a, b in zip(raws, raws[1:], strict=False)),
        "log_best_raw": log_best,
        "end_is_log_best": bool(rows) and rows[-1]["best_raw"] == log_best,
        "first_score_train_nmse": first,
        "first_train_nmse": first_train_nmse,
        "conversion_rel_diff": _rel_diff(first, first_train_nmse),
    }
    check["pass"] = bool(rows) and all(check[k] is True for k in (
        "moses_start_found", "demes_match", "log_evals_match_n_evals", "expansion_evals_match",
        "seconds_monotone", "evals_monotone", "best_monotone", "end_is_log_best")) and (
        source != "trace" or check["trace_lines_match"] is True)
    fields = {
        "actual_evals": n_evals if n_evals is not None else total,
        "progress_points": len(rows),
        "progress_source": source,
        "progress_zero": ("moses_start" if t_start is not None
                          else "boot" if t_boot is not None else None),
        "moses_start_s": (None if t_start is None or t_boot is None
                          else round(t_start - t_boot, 6)),
        "progress_last_s": secs[-1] if secs else None,
        "progress_check": check,
        "demes": deme_summary(events),
        **deme_end_facts(events),
    }
    return rows, fields


def _is_pymoses(binary: str) -> bool:
    return Path(binary).parent.name == "bin" and Path(binary).name == "moses"


def _apply_seed(job: dict, argv: list[str], run_dir: Path) -> tuple[dict, list[str]]:
    """GP-GOMEA seeds on `train_scaled.csv`, paid out of the arm's evaluation budget."""
    import gpgomea_seed as gs

    spec, b = job["seed_spec"], job["budget"]
    if "evals" not in b:
        raise ValueError("seeding needs an evaluation budget ({'evals': N})")
    opt_in = [x for x in ("reserve_empty_every", "reseed_after") if spec.get(x)]
    if opt_in and not _is_pymoses(job["binary"]):
        raise ValueError(f"seed block keys {opt_in} need pyMoses, not {job['binary']}")
    total = int(b["evals"])
    b_seed = int(spec["budget"]) if "budget" in spec else int(spec["share"] * total)
    rec = gs.make_seeds(
        "regression",
        spec["binary"] if os.path.isabs(spec["binary"]) else str(REPO / spec["binary"]),
        b_seed,
        int(spec.get("height", 3)),
        int(job["seed"]),
        int(spec.get("k", 5)),
        run_dir / "gpgomea",
        train_csv=run_dir / "train_scaled.csv",
        popsize=spec.get("popsize"),
        functions=spec.get("functions"),
        extra=spec.get("gpgomea_argv"),
        tol=float(spec.get("tol", 1e-5)),
    )
    with_empty = bool(spec.get("with_empty", True))
    moses_m = gs.shared_budget(total, rec["evaluations_used"])
    argv = gs.replace_max_evals(argv, moses_m)
    argv += gs.exemplar_argv("regression", [x["combo"] for x in rec["seeds"]], with_empty)
    if int(spec.get("reserve_empty_every", 0)) > 0:
        argv += ["--reserve-empty-every", str(int(spec["reserve_empty_every"]))]
    rec.update(total_budget=total, seed_budget=b_seed, moses_budget=moses_m,
               with_empty=with_empty)
    (run_dir / "seeds.json").write_text(json.dumps(rec, indent=2))
    return rec, argv


def _seed_summary(rec, run_dir: Path, final_program, train, val, test) -> dict:
    """Seeding fields of a seeded run's summary (empty for an unseeded one)."""
    if rec is None:
        return {}
    out: dict = {
        "seed_evals": rec["evaluations_used"],
        "seed_budget": rec["seed_budget"],
        "moses_budget": rec["moses_budget"],
        "gpgomea_cpu_s": rec["gpgomea"]["cpu_s"],
        "n_seeds": len(rec["seeds"]),
        "seed_n_score_matches": rec.get("n_score_matches"),
        "seed_n_rejected": rec.get("n_rejected"),
    }
    if rec["seeds"]:
        top = rec["seeds"][0]["combo"]
        try:
            on_val = sr_eval.evaluate(top, train, val)
            on_test = sr_eval.evaluate(top, train, test)
            out.update(
                seed_train_nmse=on_val["train"]["nmse_scaled"],
                seed_val_nmse=on_val["test"]["nmse_scaled"],
                seed_test_nmse=on_test["test"]["nmse_scaled"],
            )
        except Exception as exc:  # report, never fail the run
            out["seed_eval_error"] = f"{type(exc).__name__}: {exc}"[:300]
    lin_path = run_dir / "lineage.json"
    if lin_path.exists():
        import seed_lineage

        lin = json.loads(lin_path.read_text())
        out["expansions_by_lineage"] = lin.get("expansions_by_lineage")
        if "reserve_empty" in lin:
            out["reserve_empty"] = lin["reserve_empty"]
        out["best_train_lineages"] = lin.get("best_lineages")
        if final_program is not None:
            key = seed_lineage.key_of(final_program)
            out["final_lineage"] = lin.get("pool", {}).get(key, "not in final metapopulation")
    return out


def _check_terms_guard(arm: str, a: dict) -> None:
    """Server round 13: `"terms_guard"` must be "val", on an arm with `--linear-scaling terms`."""
    if "terms_guard" not in a:
        return
    if a["terms_guard"] != "val":
        raise ValueError(f"arm {arm}: terms_guard must be \"val\", got {a['terms_guard']!r}")
    if _linear_scaling(a.get("argv", [])) != "terms":
        raise ValueError(f"arm {arm}: terms_guard needs --linear-scaling terms in the argv")


def _check_profiler(arm: str, a: dict) -> None:
    """Server round 23: the arm key "profiler" is "py-spy" or "cprofile", on a pyMoses arm
    without a seed block (the seed hooks and the reseed process are not profiled)."""
    if "profiler" not in a:
        return
    if a["profiler"] not in sr_profiler.PROFILERS:
        raise ValueError(f"arm {arm}: profiler must be one of {sr_profiler.PROFILERS}, got "
                         f"{a['profiler']!r}")
    if "linear" in a or "standalone" in a or not _is_pymoses(a.get("binary", "")):
        raise ValueError(f"arm {arm}: the profiler needs a pyMoses arm")
    if a.get("seed"):
        raise ValueError(f"arm {arm}: the profiler does not support a seed block")


def profiler_of(a: dict) -> dict:
    """Server round 23: the job keys of an arm's profiler. With PROFILER_FALLBACK=cprofile in
    the environment (the py-spy self-check of S0 failed), py-spy becomes cProfile."""
    p = a.get("profiler")
    if p is None:
        return {}
    fb = os.environ.get(sr_profiler.ENV_FALLBACK)
    if p == "py-spy" and fb == "cprofile":
        return {"profiler": "cprofile", "profiler_requested": "py-spy"}
    return {"profiler": p}


def _check_linear(arm: str, a: dict) -> None:
    """Server round 14: `"linear"` must be "ols" or "ridge", on an arm with no other key (no
    `argv`: a linear arm has no MOSES run)."""
    if "linear" not in a:
        return
    if a["linear"] not in sr_linear.METHODS:
        raise ValueError(f"arm {arm}: linear must be \"ols\" or \"ridge\", got {a['linear']!r}")
    if "argv" in a:
        raise ValueError(f"arm {arm}: a linear arm has no argv (no MOSES run)")
    extra = sorted(set(a) - {"linear"})
    if extra:
        raise ValueError(f"arm {arm}: a linear arm has only the key \"linear\", got {extra}")


EXEMPLAR_PLACEHOLDER = "{exemplar}"  # server round 21


def _check_exemplars(manifest: dict) -> dict | None:
    """Server round 21: the manifest's `exemplars` ({dataset: {split: exemplar}}), or `None`
    when the key is absent. Refuses a malformed mapping, and the placeholder `{exemplar}` in
    an arm's argv without the key."""
    ex = manifest.get("exemplars")
    if ex is None:
        for arm, a in manifest["arms"].items():
            if EXEMPLAR_PLACEHOLDER in [str(x) for x in a.get("argv", [])]:
                raise ValueError(f"arm {arm}: the argv has {EXEMPLAR_PLACEHOLDER} but the "
                                 "manifest has no exemplars")
        return None
    if not isinstance(ex, dict) or not all(
            isinstance(v, dict) and all(isinstance(k, str) and isinstance(e, str) and e
                                        for k, e in v.items())
            for v in ex.values()):
        raise ValueError("exemplars must map each dataset to {split (a string): exemplar "
                         f"(a non-empty string)}}, got {ex!r}")
    return ex


def _put_exemplar(argv: list, exemplars: dict | None, ds: str, split: int, arm: str) -> list:
    """Server round 21: `argv` with each element `{exemplar}` replaced by the exemplar of
    (`ds`, `split`). Without the placeholder `argv` is returned as it is."""
    if EXEMPLAR_PLACEHOLDER not in [str(x) for x in argv]:
        return argv
    e = (exemplars or {}).get(ds, {}).get(str(split))
    if e is None:
        raise ValueError(f"arm {arm}: no exemplar for {ds} split {split} in the manifest")
    return [e if str(x) == EXEMPLAR_PLACEHOLDER else x for x in argv]


ORDERS = ("split-major",)  # server round 25 (review R25-1): the values of the key "order"


def _split_major(job: dict) -> tuple:
    """The sort key of `--split-major` and of the manifest key `"order": "split-major"`."""
    return (job["seed"], job["task"], job["arm"])


def _check_order(manifest: dict) -> str | None:
    """Server round 25 (review R25-1): the manifest key `order`, or `None` when the key is
    absent. Refuses a value that is not in `ORDERS` (also null)."""
    if "order" not in manifest:
        return None
    order = manifest["order"]
    if not isinstance(order, str) or order not in ORDERS:
        raise ValueError(f"order must be one of {list(ORDERS)}, got {order!r}")
    return order


def order_jobs(jobs: list[dict], manifest: dict, split_major: bool = False) -> list[dict]:
    """The jobs in the order in which `main` gives them to the pool. With `split_major` (the
    option `--split-major`) or the manifest key `"order": "split-major"`: split, then dataset,
    then arm. Else the order of `jobs` (that of `expand`: dataset, then arm, then split)."""
    if split_major or _check_order(manifest) == "split-major":
        return sorted(jobs, key=_split_major)
    return list(jobs)


def expand(manifest: dict, out_root: Path, repo: Path) -> list[dict]:
    ddir = (repo / manifest["datasets_dir"]).resolve()
    for arm, a in manifest["arms"].items():
        _check_linear(arm, a)  # server round 14: refuse the manifest before any run
        _check_standalone(arm, a)  # the IT linkage study
        _check_terms_guard(arm, a)  # server round 13
        _check_profiler(arm, a)  # server round 23
    _check_order(manifest)  # server round 25 (review R25-1); main() applies the order
    clip = manifest.get("clip_test_nmse", False)  # server round 13 (opt-in)
    if not isinstance(clip, bool):
        raise ValueError(f"clip_test_nmse must be true or false, got {clip!r}")
    plain = manifest.get("plain_nmse", False)  # backlog 12.2 (opt-in)
    if not isinstance(plain, bool):
        raise ValueError(f"plain_nmse must be true or false, got {plain!r}")
    anytime = manifest.get("anytime", False)  # server round 16 (opt-in)
    if not isinstance(anytime, bool):
        raise ValueError(f"anytime must be true or false, got {anytime!r}")
    if anytime:
        # the RV16 review, nit 2: the checkpoints need the GOMEA log of every evaluation of
        # each deme, which only plain -a gomea writes
        for arm, a in manifest["arms"].items():
            if "linear" in a or "standalone" in a:
                continue
            algo = _opt_algo(a.get("argv", []))
            if algo != "gomea":
                raise ValueError(
                    f"arm {arm}: the manifest key anytime needs -a gomea, got -a {algo} (the "
                    "GOMEA log of another algorithm does not have every evaluation of a deme)")
    hc_anytime = manifest.get("hc_anytime", False)  # server round 17 (opt-in)
    if not isinstance(hc_anytime, bool):
        raise ValueError(f"hc_anytime must be true or false, got {hc_anytime!r}")
    if hc_anytime:
        # the expansion hook needs pyMoses, and its rule is the rule of -a hc (one deme per
        # expansion); server round 18: -a hc-capped also runs one deme per expansion
        for arm, a in manifest["arms"].items():
            if "linear" in a or "standalone" in a:
                continue
            algo = _opt_algo(a.get("argv", []))
            if algo not in HC_ANYTIME_ALGOS or not _is_pymoses(a.get("binary", "")):
                raise ValueError(
                    f"arm {arm}: the manifest key hc_anytime needs a pyMoses -a hc arm (or -a "
                    f"hc-capped), got -a {algo} with the binary {a.get('binary')!r}")
    wall_progress = manifest.get("wall_progress", False)  # Phase 1bn, amendment A3 (opt-in)
    if not isinstance(wall_progress, bool):
        raise ValueError(f"wall_progress must be true or false, got {wall_progress!r}")
    if wall_progress:
        # the hook needs pyMoses, and the evaluations of its lines need the runner's GOMEA log
        # of -a gomea (every evaluation of each deme)
        for arm, a in manifest["arms"].items():
            if "linear" in a or "standalone" in a:
                continue
            argv = [str(x) for x in a.get("argv", [])]
            algo = _opt_algo(argv)
            if algo != "gomea" or not _is_pymoses(a.get("binary", "")):
                raise ValueError(
                    f"arm {arm}: the manifest key wall_progress needs a pyMoses -a gomea arm, "
                    f"got -a {algo} with the binary {a.get('binary')!r}")
            if (a.get("events", True) is not True or a.get("seed")
                    or any(x == "--gomea-log" or x.startswith("--gomea-log=") for x in argv)):
                raise ValueError(
                    f"arm {arm}: the manifest key wall_progress needs the runner's GOMEA log "
                    "(no \"events\": false, no own --gomea-log) and no seed block")
    cpp_progress = manifest.get("cpp_progress", False)  # Phase 1bn (opt-in)
    select_raw = manifest.get("select_raw", False)  # Phase 1bn, amendment A1 (opt-in)
    for key, val in (("cpp_progress", cpp_progress), ("select_raw", select_raw)):
        if not isinstance(val, bool):
            raise ValueError(f"{key} must be true or false, got {val!r}")
        if not val:
            continue
        # cpp_progress: the "Stats:" rows and their score are those of the C++ MOSES log;
        # select_raw: the output of a C++ MOSES program is the model (no linear scaling)
        for arm, a in manifest["arms"].items():
            if "linear" in a or "standalone" in a:
                continue
            if _is_pymoses(a.get("binary", "")):
                raise ValueError(
                    f"arm {arm}: the manifest key {key} needs a C++ MOSES binary, got "
                    f"the pyMoses binary {a.get('binary')!r}")
    exemplars = _check_exemplars(manifest)  # server round 21 (opt-in)
    jobs = []
    for ds in manifest["datasets"]:
        for arm, a in manifest["arms"].items():
            if "linear" in a:
                # server round 14: a linear baseline (no binary, no argv, no budget)
                jobs += [{
                    "run_id": f"{ds}__{arm}__s{seed}", "task": ds, "arm": arm, "seed": seed,
                    "linear": a["linear"],
                    "split_dir": str(ddir / ds / "splits" / f"s{seed}"),
                    "wall_cap_s": manifest["wall_cap_s"],
                    "mem_limit_mb": manifest.get("mem_limit_mb"),
                    "run_dir": str(out_root / manifest["name"] / "runs" / f"{ds}__{arm}__s{seed}"),
                    **({"clip_test_nmse": True} if clip else {}),
                    **({"plain_nmse": True} if plain else {}),
                } for seed in manifest["splits"]]
                continue
            if "standalone" in a:
                # the IT linkage study: stand-alone GOMEA (no binary, no argv, no budget)
                jobs += [{
                    "run_id": f"{ds}__{arm}__s{seed}", "task": ds, "arm": arm, "seed": seed,
                    "standalone": dict(a["standalone"]),
                    "split_dir": str(ddir / ds / "splits" / f"s{seed}"),
                    "wall_cap_s": manifest["wall_cap_s"],
                    "mem_limit_mb": manifest.get("mem_limit_mb"),
                    "run_dir": str(out_root / manifest["name"] / "runs" / f"{ds}__{arm}__s{seed}"),
                    **({"clip_test_nmse": True} if clip else {}),
                    **({"plain_nmse": True} if plain else {}),
                } for seed in manifest["splits"]]
                continue
            binary = a["binary"] if os.path.isabs(a["binary"]) else str(repo / a["binary"])
            for seed in manifest["splits"]:
                run_id = f"{ds}__{arm}__s{seed}"
                jobs.append(
                    {
                        "run_id": run_id,
                        "task": ds,
                        "arm": arm,
                        "seed": seed,
                        "binary": str(Path(binary).absolute()),
                        "argv": _put_exemplar(a.get("argv", []), exemplars, ds, seed, arm),
                        "budget": a["budget"],
                        "seed_spec": a.get("seed"),
                        "split_dir": str(ddir / ds / "splits" / f"s{seed}"),
                        "wall_cap_s": manifest["wall_cap_s"],
                        "mem_limit_mb": manifest.get("mem_limit_mb"),
                        "run_dir": str(out_root / manifest["name"] / "runs" / run_id),
                        **({"events": a["events"]} if "events" in a else {}),
                        **({"terms_guard": a["terms_guard"]} if "terms_guard" in a else {}),
                        **({"clip_test_nmse": True} if clip else {}),
                        **({"plain_nmse": True} if plain else {}),
                        **({"anytime": True} if anytime else {}),
                        **({"hc_anytime": True} if hc_anytime else {}),
                        **({"cpp_progress": True} if cpp_progress else {}),
                        **({"select_raw": True} if select_raw else {}),
                        **({"wall_progress": True} if wall_progress else {}),
                        **profiler_of(a),  # server round 23
                    }
                )
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("output_root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None, help="run only run ids matching this regex")
    ap.add_argument(
        "--mem-limit-mb", type=int, default=None, help="override the manifest's per-run limit"
    )
    ap.add_argument(
        "--split-major",
        action="store_true",
        help="schedule split by split (mixing datasets and arms in each batch) instead of "
        "dataset by dataset, so memory-heavy runs of one dataset do not all overlap (the "
        "manifest key \"order\": \"split-major\" gives the same order)",
    )
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    manifest = json.loads(Path(args.manifest).read_text())
    out_root = Path(args.output_root).resolve()
    jobs = expand(manifest, out_root, repo)
    if args.only:
        jobs = [j for j in jobs if re.search(args.only, j["run_id"])]
    if args.mem_limit_mb is not None:
        for j in jobs:
            j["mem_limit_mb"] = args.mem_limit_mb
    jobs = order_jobs(jobs, manifest, args.split_major)  # server round 25 (review R25-1)
    (out_root / manifest["name"]).mkdir(parents=True, exist_ok=True)
    (out_root / manifest["name"] / "manifest.json").write_text(json.dumps(manifest, indent=2))
    done = 0
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for s in pool.imap_unordered(_run_one, jobs):
            done += 1
            print(
                f"[{done}/{len(jobs)}] {s['run_id']}: {s['status']} evals={s['n_evals']} "
                f"train={s['train_nmse']} test={s['test_nmse']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
