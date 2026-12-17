# Server round 23: a fair CPU profile of BASE-TLS at 100K (phase 1bt)

Status: approved by the user (2026-12-17). The user chose the server plan after round 22b and approved py-spy (2026-12-15). On 2026-12-17 the user chose the agent's recommended changes after the RV16 review (amendment R1, section 10), and said: "for the profiling we should stick with how things are still defined" (BASE-TLS with LT-B, not RT).

## 1. Why

- Budget is the strongest quality lever that we measured: BASE-TLS at 100K has 26 % lower median test NMSE than at 20K (round 20).
- One BASE-TLS 100K run costs about 4,800 CPU s. A lower cost per evaluation gives more budget for the same CPU.
- No regression run has a CPU profile (ROADMAP E2). The only profile (2026-10-13) is of mux11.
- We must know where the CPU goes before we change code. A profile of one run on one dataset can mislead.

## 2. Origin of the ideas

| Idea | Origin |
|---|---|
| Speed per evaluation is the first next step | agent (2026-12-15), the user agreed |
| Profile on sampled runs across all datasets, to be fair | user (2026-12-15) |
| 12 runs (6 datasets x 2 splits), full 100K budget | agent |
| py-spy as the main profiler, cProfile on 2 runs only | agent; the user approved py-spy |
| Server plan after round 22b | user (2026-12-15) |
| Shares per run with equal weight; thirds of the run; identity and overhead checks | agent |

## 3. Arms

All arms use the BASE-TLS-100K arm of `configs/gomea/phase1bk/sr-100K.json` (round 16) without a change: the same binary, argv, budget (100,000 evaluations), mem limit (8,192 MB), wall cap (36,000 s), `anytime`, `clip_test_nmse` and `plain_nmse`. Only the profiler wrapper is new.

| Arm | Profiler | Datasets | Splits | Runs |
|---|---|---|---|---|
| PROF-SPY | `py-spy record --rate 50 --subprocesses --format speedscope` | Air, Con, EnC, EnH, Tow, Yac | 81, 86 | 12 |
| PROF-CPROF | cProfile (pstats dump) | Air, Tow | 81 | 2 |
| REF-PLAIN | none | Air, Tow | 81 | 2 |

- Total: 16 runs. Splits 81 and 86 are fixed here, before any run.
- Datasets: `../gomea-results/phase1f/datasets`, as round 16. No Dow (it is not in the 100K set).
- PROF-SPY uses the default blocking mode (correct stacks). The speedscope output keeps the order of the samples, so we can split the run into thirds.
- Compress each profile file with gzip after the run.

## 4. Fallback when py-spy cannot run

The server is a container. ptrace can be blocked there.

- S0 includes a py-spy self-check: `py-spy record` on a small Python script for about 2 s, with at least 20 samples and 0 errors.
- If the self-check fails, the plan does not stop. PROF-SPY runs with cProfile in place of py-spy. The plan records `profiler_fallback: cprofile` in the state folder.
- The report then states: "cProfile fallback: functions with many calls are inflated".

## 5. Plan and chain

- Plan `round23`, file `tools/server/plan23.json`, state folder `server-run23`, `"requires": ["plan-done:round22b"]`.
- `plan22b.json` gets `"then": "round23"`. This is the only change to round 22b. It changes no run of round 22b.
- Steps: S0 (pytest, repro and the py-spy self-check; the commit differs from round 22), then phase 1bt, then the report.
- `tools/server/setup.sh` installs `py-spy==0.4.4` in `.venv`, next to pytest.
- Requirements before phase 1bt: the 6 datasets with splits 81 and 86; at least 20 GB free in the results folder. No minimum for /tmp (amendment R2).

### Two ways to start

| Case | What the user does |
|---|---|
| (Not used: rounds 22 and 22b finished on 2026-12-16 from `build/round22-rt`.) Round 22 has not started on the server | Check out `build/round23-profile` in place of `build/round22-rt`, run `setup.sh`, then start round 22 as planned. The chain runs 22, 22b, then 23. Install the autostart with `--plan round22`; its chain then covers round 23. |
| Round 22 already runs from `build/round22-rt` | Do not pull during the run. After 22b is DONE: fetch, check out `build/round23-profile`, `git pull --ff-only`, run `setup.sh`, then `start.sh --plan round23`. |

## 6. What each run writes

- The normal run summary of the runner (evaluations, CPU s, wall s, final program, size). The report does not read NMSE.
- PROF-SPY: `<run>.speedscope.json.gz`. PROF-CPROF: `<run>.pstats.gz`.
- The py-spy or cProfile version, the profiler argv and the exit status.

## 7. Analysis (descriptive only; no hypothesis test)

Script: `tools/gomea/round23_profile_report.py`. It never prints NMSE.

### 7.1 Buckets

Each sample goes into one bucket. Walk the stack from the leaf to the root. The first frame that matches a bucket rule decides the bucket.

| Bucket | What it covers |
|---|---|
| eval | the evaluation of a program on the data rows (the combo interpreter) |
| tls | the per-term least squares and the plain linear scaling |
| reduct | the reduct rules and the normal form |
| knobs | knob building, representation, `get_candidate` |
| gomea | FOS, linkage learning, optimal mixing, the population |
| score | bscore, complexity, caches, hashes, the metapopulation merge |
| harness | the runner, the anytime snapshots, the data load |
| other | all other samples |

- The builder fixes the match rules (module and function patterns) in `tools/gomea/round23_buckets.json` before the run. The rules are part of this pre-registration.
- The report also gives the inclusive share of each bucket: the share of samples with that bucket anywhere in the stack.

### 7.2 Outputs

1. **Main table:** for each bucket, the mean exclusive share over the 12 PROF-SPY runs (each run has the same weight), with the min and the max. The harness bucket is shown, and the algorithm shares are also given without it.
2. The same table per dataset (2 runs each).
3. The same table per third of the samples of each run: early, middle, late.
4. The top 25 functions by exclusive share (mean over runs).
5. The CPU s of the eval bucket per evaluation per data row, per dataset.
6. From PROF-CPROF: the call counts and the time per call of the top 25 functions.
7. **Identity check:** PROF-SPY and REF-PLAIN on the same dataset and split must give the same evaluation count and the same final program string. A difference is reported; it shows non-determinism, not a py-spy effect.
8. **Overhead check (amended by R1):** the main check is the CPU ratio: `run_cpu_s` of PROF-SPY / `cpu_s` of REF-PLAIN on the same dataset and split. We expect at most 1.10. A higher value is flagged. The wall ratio is also given, but it is biased: REF-PLAIN runs after PROF-SPY, on a machine with less load.

### 7.3 What we do with the result (fixed now)

- Only the algorithm buckets can be targets: eval, tls, reduct, knobs, gomea and score (amended by R1). The harness and other buckets are reported, but they are never targets.
- An algorithm bucket with a mean exclusive share of at least 30 % is a primary target for the speed fix.
- If no algorithm bucket reaches 30 %, the two largest algorithm buckets are the targets.
- If the shares per dataset or per third differ by more than 20 percentage points, the speed design must cover the worst case, not only the mean.
- The speed fix gets its own pre-registration. Its test is equal search decisions (same programs, same evaluation counts) and lower CPU s per run.

## 8. Agent estimate (before any run)

- PROF-SPY and REF-PLAIN: about 1.3-1.5 h CPU each. PROF-CPROF: about 2.5-3 h each.
- Total about 25 CPU-h. The three manifests run one after the other (PROF-SPY, then PROF-CPROF, then REF-PLAIN). With S0: about 6.5-7.5 h of wall time (amended by R1), and more with the cProfile fallback.
- Disk: about 20-100 MB per compressed speedscope file; less than 1.5 GB in total.

## 9. What this round does not do

- No change to the search code. No speed fix.
- No NMSE comparison. The runs are not used in any verdict on quality.
- No C++ comparison.

## 10. Amendment R1 (2026-12-17, before any run)

The RV16 review of the build gave 3 Important findings and 5 Nits. The user chose the agent's recommendation. Changes:

| Finding | Change |
|---|---|
| I1 | The profile files (`*.speedscope.json.gz`, `*.pstats.gz`, `py-spy.log`) go into the final bundle, so the buckets can be checked locally. |
| I2 | If py-spy dies, the runner stops the orphan run by PID. |
| I3 | The CPU ratio is the main overhead check (7.2, item 8). |
| N1 | The standard stage-1 report of `phase_run.sh` is not used in round 23. It has `median_train_test_gap`; nobody reads it. |
| N2 | Only algorithm buckets can be targets (7.3). |
| N3 | At the wall cap, a cProfile run gets SIGTERM and a grace time before SIGKILL, so that it writes its pstats file. |
| N4 | The wall estimate is 6.5-7.5 h (section 8). |
| N5 | With call cycles, the cProfile bucket split is an approximation. It affects only PROF-CPROF and the fallback. |

Start: rounds 22 and 22b finished on 2026-12-16 from `build/round22-rt`, so round 23 does not start through the chain. The user starts it by hand (`start.sh --plan round23`). The guard `plan-done:round22b` is true on the server.

## 11. Amendment R2 (2026-12-17, before any run)

The server's `/tmp` is only 1 GB, and always was (the user, 2026-12-17). The rule "5 GB free in /tmp" can never be true there, so the orchestrator would skip phase 1bt. In round 22, S0 pytest filled `/tmp` (152 tests failed with "No space left on device"). The MOSES runs do not use `/tmp`.

The user approved this change ("yes, make the change and push after review"):

- S0 runs pytest with its temporary files in `{state}/pytest-tmp` on the results volume, not in `/tmp`. The orchestrator deletes that folder after S0. Only plans that ask for it get this setting, so other plans do not change.
- Phase 1bt requires only 20 GB free on the results volume. The `/tmp` minimum is removed.
- `SERVER-RUN.md`: the round 23 server steps no longer ask for 5 GB free in `/tmp`. The user still clears `/tmp/pytest-of-jovyan` before the start.
