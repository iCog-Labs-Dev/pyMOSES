# Server round 20: pre-registration (2026-12-10)

**Status: approved by the user (2026-12-11), with amendment A0 (2026-12-11, before any result;
see "Amendment A0" at the end).** The user's words, relayed by the coordinator: the user is away
for the weekend; "yes, build it and go with your recommendations". The decisions of 2026-12-10
(decisions 1 to 11, and O1 and O2) stay. A0 replaces the stop after the probe and the manual A1
by an automatic A1 step and one chain: round20, round20b, round20c, round21. The
round has two tools of the authors' C++ code base: GP-GOMEA (the draft of clone `pyMoses-gpg`)
and SB, semantic backpropagation with RDO (the draft of clone `pyMoses-sb`,
`SB-COMPARISON-PREREGISTRATION.md`, now merged here). Built on branch `build/round20-gpgomea`
(clone `pyMoses-gpg`), from `62c7b34`; the SB commit `1e6d2a7` came in by cherry-pick.

**The user's requests (2026-12-10):** compare pyMoses BASE-TLS with the authors' C++ GP-GOMEA on
paired data, on the server; compare BASE-TLS with an existing SB system (RDO with linear scaling,
GECCO 2019) on paired data.

## The user's decisions (2026-12-10, verbatim as relayed to the agent)

1. One round 20 with both the GP-GOMEA and the SB arms.
2. SB keeps `--caching` (the user wants no risk that removing it changes results). Memory plan,
   all three parts:
   a. A server memory probe as the FIRST step of the round: SB on Tow and Air, 20,000
      evaluations, split 81, per-run limit 24,576 MB, record the peak RSS. Then the plan STOPS.
      The user approves the per-run limits and the worker counts (an amendment, as round 17
      amendment A3), and then the main phases start. Fold the GP-GOMEA pilot checks of the
      draft (exact evaluation counts, GPG-CPU wall time, size field, GPG-SIZE size on Con) into
      this server pilot step; also add a check for the "NaN in the linear-scaling match" gap.
   b. Memory limits per dataset (small datasets many in parallel, Tow and Air few).
   c. SB in its own phase/step after the GP-GOMEA arms, with few workers.
3. Training rows: train + validation with `--validation` for BOTH GP-GOMEA and SB (as phase
   1bn), because BASE-TLS uses the validation rows to select its final program.
4. Function set `+_*_p/` for both tools. Note that the SB paper used `+ − × AQ`.
5. GP-GOMEA population 64.
6. SB population 500 and `--maxsize 500` (paper settings).
7. GPG-SIZE with heights per dataset (Yac 4, Tow 6, others 5).
8. GPG-CPU at the 20,000 level only. No SB equal-CPU arm.
9. No SB size-limited arm. Report SB program sizes.
10. Dow descriptive only.
11. Families: P = all equal-evaluation primary contrasts (GPG-20K, GPG-100K, SB-LS, SB-LS-100K
    against their BASE-TLS partners; Holm over the family); M = GPG-SIZE and GPG-CPU; S =
    secondary. Verdict rule as round 19.

## Items O1 and O2 (closed by the user on 2026-12-10)

The user's answer (2026-12-10, relayed by the coordinator): "go with your recommendations for O1
and O2". So: **O1 (a): SB uses `+_*_aq`; GP-GOMEA keeps `+_*_p/`. O2 (a): build D1** (the
diagnostic build of the RDO path, setup.sh step 6c, not fatal), with its D1 runs in the round20
probe step and a server check that D1 does not change the search.

| # | Item | Status | Decision |
|---|---|---|---|
| **O1** | **SB cannot use `p/`.** Decision 4 gives SB `+_*_p/`. In the source, the protected division `p/` (`OpNewProtectedDivision.h`) has no `Invert`. The base `Operator::Invert` throws `NotImplementedException` (`src/Operators/Operator.cpp:45-47`). Semantic backpropagation calls `parent->op->InvertAndPostproc` for each ancestor of the chosen node (`src/Genotype/Node.cpp:341`), and no code catches the exception (the only `catch` is in `src/Utils/KDTree.cpp:100`). So an SB run stops with an uncaught exception at the first RDO step whose node has a `p/` ancestor. With `--sbrdo 1.0` and random trees, the agent expects every SB run to fail in its first generation. This is from reading only; the agent did not run it (no SB runs on the local machine). `aq`, `+`, `-` and `*` have `Invert`. | Closed (the user, 2026-12-10). | **SB uses `+_*_aq`** (the user's set with AQ in place of `p/`; AQ is a / sqrt(1 + b²)). **GP-GOMEA keeps `+_*_p/`.** So the function sets of the two tools differ in the division (see "Differences", item 4, and "Findings plan"). |
| O2 | **Count the RDO constant inserts (the NaN gap, decision 2a).** The stock binary and its logs do not show it (below, "Known risk: NaN in the library match"). | Closed (the user, 2026-12-10). | **Diagnostic build D1** (setup.sh step 6c; below), 4 more probe runs and the D1 check. |

## Origin of the items

| Item | Origin |
|---|---|
| The comparison of BASE-TLS with C++ GP-GOMEA, on paired data | The user (2026-12-10) |
| The comparison of BASE-TLS with an existing SB system (RDO with LS, GECCO 2019) | The user (2026-12-10) |
| Decisions 1 to 11 above | The user (2026-12-10) |
| GPG-20K, GPG-100K, SB-LS, SB-LS-100K (equal evaluations at both budgets) | The user (2026-12-10; the SB request; for GP-GOMEA an agent proposal from the request) |
| GPG-SIZE and GPG-CPU as arms; their details | Agent proposals; the heights and the 20,000 level are user decisions 7 and 8 |
| The SB-LS argv (paper Table 1, RDOxLS+LS) | Agent-written (clone `pyMoses-sb`), with user decisions 4 and 6 |
| The MOSES-style size of a program of the C++ tools | Agent-written (new) |
| The exact evaluation limit of the C++ binary | Phase 1bn, amendment A1 (agent; approved by the user on 2026-12-01) |
| The memory classes of the SB manifests, the probe layout, the three plans | Agent-written, from user decision 2 |
| The SB secondary contrasts and the SB budget interaction in S | Agent proposal (the user named S as "secondary" only) |
| The findings O1 and O2, and the design of D1 | Agent (from reading the source, 2026-12-10) |
| O1: SB with `+_*_aq`, GP-GOMEA with `+_*_p/`; O2: build D1, its probe runs and the check that it does not change the search | The user (2026-12-10, "go with your recommendations for O1 and O2"; the check: the user through the coordinator) |
| The Dow rule, the estimate, the gate | Agent-written, as in rounds 17 to 19 |

## Why

* **Phase 1f part B (1,000 s per run, splits 1–10):** C++ GP-GOMEA was better than classic C++
  MOSES on all 10 data sets, with 3.7–24 million evaluations per run.
* **Phase 1bn (local, splits 81–90; `PHASE1BN-FINDINGS.md`):**
  * at 20,000 evaluations, BASE-TLS was better than GP-GOMEA with linear scaling (F3: ratio
    0.623, lower on 48 of 50 pairs, 5 data sets without Dow and Yac);
  * at 1,000 s (splits 1–10), BASE-TLS tied GP-GOMEA with linear scaling (F7: 0.941), with about
    400 times fewer evaluations; GP-GOMEA was better on Air and Con, BASE-TLS on EnC, EnH and Dow.
* **SB (`SB-COMPARISON-FEASIBILITY.md`):** the GECCO 2019 paper reports RDOxLS+LS as its best GP
  variant on our data sets (100 generations or 1,000 s, population 500). The same code base has
  it, and the phase 1bn binary runs it from the CLI. A local smoke (4 runs, `+_-_*_aq`) gave 2
  full runs (Yac, Dow) and 2 runs out of memory at 3,500 MB (Air, Tow), because of `--caching`.
* **What phase 1bn did not do:** 100,000 evaluations; a size match; a CPU match on the server;
  Yacht in the comparison with linear scaling; SB.

**Questions:**

1. At equal evaluations (20,000 and 100,000), is C++ GP-GOMEA better or worse than BASE-TLS on
   test NMSE? Is SB-LS better or worse?
2. When GP-GOMEA can build programs of about the BASE-TLS size, does the result change?
3. At equal CPU time, is GP-GOMEA better or worse than BASE-TLS?
4. What do the arms cost in size, CPU and the train–test gap?

**Expected (agent, from phase 1bn and the paper):** GPG-20K worse than BASE-TLS; GPG-CPU a tie,
or a split by data set; SB-LS at much larger size and CPU than BASE-TLS. This is not a rule. It
only shows what a surprise would be.

## Data

* **Data sets:** Air, Con, EnC, EnH, Tow, Yac and Dow (the data sets of rounds 16 to 19).
* **Splits:** 81–90, the same split files as the round 16 BASE-TLS runs (on the server:
  `../gomea-results/phase1f/datasets`, built by `setup.sh`; the `.dat` files are the GP-GOMEA
  form of the same rows).
* **Training rows (decision 3):** both tools read `trainval.dat` of the split (the train rows,
  then the validation rows) with `--validation f`, f = `gpgomea_validation_fraction` of
  `splits.json` (the runner key `"train": "trainval"`, as phase 1bn). The tool then holds out
  n_val rows at random with its own seeded RNG (`EvolutionState.cpp:19-31`). So it trains on as
  many rows as BASE-TLS, but not on the same rows, and it validates on other rows than `val.csv`.
  It is tested on `test.dat`, the BASE-TLS test rows.
  * **GP-GOMEA (IMS 4_1):** the validation rows choose the reported program among the elitists
    of the IMS runs (`IMSHandler::GetFinalElitist`, `IMSHandler.cpp:179-203`).
  * **SB (tree GP, no `--ims`):** the source supports `--validation` on this path: the hold-out
    is in `EvolutionState`, before the search, and the SB library and RDO use `TrainX` only. But
    without `--ims` there is one run (`IMSHandler.cpp:28-29`), so one elitist, and the validation
    rows choose nothing. For SB, decision 3 only changes the training rows (a random 2/3 of
    trainval, in place of `train.csv`). The stdout and the summary get the validation fit.
* **Target:** standardized as the MOSES arm does it, y' = 10 (y − mean) / sd of `train.csv`
  (`"standardize_target": true`, as phase 1bn). An affine map does not change an NMSE.
* **Pairing:** each run pairs with the round 16 run of the same data set and split: GPG-20K,
  GPG-SIZE, GPG-CPU and SB-LS with BASE-TLS; GPG-100K and SB-LS-100K with BASE-TLS-100K
  (`../gomea-results/phase1bk/`).

## The build

* GP-GOMEA@750220c with the exact evaluation limit of phase 1bn
  (`docs/gomea/phase1bn-results/GPGOMEA-EVALLIMIT.md`, patch SHA-256 `e0f47bb9…3bb`). The stock
  binary checks `--evaluations` only once per IMS cycle (GOMEA) or generation (tree GP). The patch
  gives +inf without an evaluation after the limit, in the path of GOMEA and of tree GP.
* **On the server:** `setup.sh` step 6b clones the step 6 source, applies the patch, builds
  with the toolchain route of step 6 into `../gomea-results/gpgomea-evallimit-build/gpgomea`, and
  runs `tools/server/gpgomea_evallimit_smoke.py` (Yac split 1, seed 7, `--evaluations 5000`). The
  search must stop at exactly 5,000 (stdout 5,001). The record is
  `server-run/gpgomea-evallimit-build.json`.
* **The requirement `gpgomea-evallimit`:** a phase step runs only when that record says `ok` and
  `exact`, and the binary exists. Else the step is skipped with the reason.
* Both tools use this one binary. The manifests have no `binary_sha256` key: a server build has
  another hash. The build record keeps the hash, and the bundle keeps the record.

## Arms (400 runs: 270 GP-GOMEA, 130 SB; no new BASE-TLS run)

All arms: the keys `"train": "trainval"`, `"standardize_target"`, `"progress"` (the end check:
the log count is the budget, stdout the budget plus 1) and `"moses_size"` (all true); the runner
adds `--prob symbreg --train <trainval_std.dat> --test <test_std.dat> --seed <split> --parallel 1`
before the arm argv, the flags of the data set after it, and `--validation f` at the end.

**GP-GOMEA** (`--linearscaling --functions +_*_p/ --erc --gomea --ims 4_1 --popsize 64
--generations -1`):

| Arm | Budget | Height | Data sets | Runs | Partner |
|---|---|---|---|---|---|
| **GPG-20K** | `--evaluations 20000` | 4 | 7 | 70 | BASE-TLS |
| **GPG-SIZE** | `--evaluations 20000` | Yac 4, Tow 6, others 5 (decision 7) | 7 | 70 | BASE-TLS |
| **GPG-100K** | `--evaluations 100000` | 4 | 6 (no Dow) | 60 | BASE-TLS-100K |
| **GPG-CPU** | `--time T` per data set (below) | 4 | 7 | 70 | BASE-TLS |

**SB** (the paper's Table 1 with RDOxLS+LS, and decisions 2 and 6, and O1):

```
--functions +_*_aq --erc --popsize 500 --initmaxtreeheight 6 --maxtreeheight 12 --maxsize 500
--tournament 4 --elitism 1 --subcross 0 --submut 0 --sbrdo 1.0 --unifdepthvar
--sblibtype p_12_9999_l_n --linearscaling --caching --evaluations N --generations -1
```

| Arm | Budget | Data sets | Runs | Partner |
|---|---|---|---|---|
| **SB-LS** | N = 20,000 | 7 | 70 | BASE-TLS |
| **SB-LS-100K** | N = 100,000 | 6 (no Dow) | 60 | BASE-TLS-100K |

* The library is population-based, height ≤ 12, size ≤ 9,999 (the authors' example file; the
  paper gives no cap). `--maxsize 500` is the paper's limit, not a BASE-TLS-like limit.
* **The functions (O1):** `+_*_aq`, not the `+_*_p/` of decision 4, because `p/` has no inverse
  in the SB code. The paper used `+_-_*_aq`; this set has no minus, as GP-GOMEA and pyMoses.

**GPG-SIZE heights (decision 7).** BASE-TLS median size at 20,000 (the node count plus
`n_terms`, round 16, splits 81–90): Air 71.5, Con 65, EnC 64, EnH 66, Tow 153, Yac 39.5, Dow
61.5. GP-GOMEA at height 4 (phase 1bn) had a MOSES-style size of 38–44.5 (Yac 28). The agent
expects about 80 at height 5 and about 160 at height 6 (an estimate; the probe measures Con). On
Yac, GPG-SIZE is the same run as GPG-20K (the same seed and argv: identical results).

**GPG-CPU time limits (decision 8).** T is the median CPU seconds of BASE-TLS at 20,000 on that
data set (round 16, the same server, splits 81–90), rounded: Air 560, Con 425, EnC 320, EnH 345,
Tow 1,896, Yac 305, Dow 366. GP-GOMEA's `--time` is wall time, checked at the top of each IMS
cycle. Each run has one thread and W is less than the CPU quota, so wall time is near CPU time.
The report gives `cpu_s`, so a mismatch shows.

## The probe (the first step of round 20; decision 2a)

The plan `round20` runs the probe step, then the D1 check (a choice step), then S0, and then it
**stops**. (Amendment A0, 2026-12-11: it does not stop. The A1 step follows S0, and the plan
chains to `round20b`.) The probe step is phase `phase1bp-probe` (`configs/gomea/phase1bp-probe/`): 15 runs,
the argv and keys of the main arms. `phase_run.sh` runs the manifests in this order.

| Manifest | Runs | Limit MB (W) | Purpose |
|---|---|---|---|
| `gp.json` | GPG-20K, GPG-SIZE on Con and Yac, old split 1 | 2,048 (11) | GP-GOMEA pilot |
| `gp-100K.json` | GPG-100K on Con and Yac, old split 1 | 2,048 (11) | GP-GOMEA pilot |
| `gp-CPU.json` | GPG-CPU on Tow, Con and Yac, old split 1 (full T) | 6,144 (9) | GP-GOMEA pilot |
| `gp-sb-diag.json` | SB-LS (the build of step 6b) and SB-LS-DIAG (the D1 build of step 6c) on Con and Yac, old split 1, 20,000 evaluations; the same argv and seed | 8,192 (7) | O2: the counters, and the check that D1 does not change the search |
| `gp-sb.json` | SB-LS on Tow and Air, split 81, 20,000 evaluations | 24,576 (2) | SB memory probe |

The GP-GOMEA pilot keeps the old split 1 of the draft. The SB probe uses split 81 (decision 2a);
phase 1bp runs these two runs again in its own directory. Nobody reads an NMSE for the gate.

**The D1 check** (step `rdodiag-check` of `round20`, `tools/server/rdodiag_compare.py`): for Con
and Yac, the SB-LS run and the SB-LS-DIAG run must both be ok and have the same final program,
the same search evaluation count (`actual_evals`), the same stdout count (`evaluations`) and the
same node count; the D1 run must have the counters (`rdo_diag`). The expected pairs come from the
manifest `gp-sb-diag.json` (Con and Yac, split 1), so a missing run or summary fails the check
(RV16 F1). The check also compares the SHA-256 of the D1 binary with the record
`server-run/gpgomea-rdodiag-build.json`, which must say ok. The record is
`server-run20/rdodiag-check.json`. A failure marks the step "failed"; the plan goes on.

**One failed run (RV16 F2).** The runner catches the error of each run: a missing binary, a bad
`RDO diagnostics:` line or another exception gives a summary with status "error" and the reason.
The other runs of the manifest go on. A run's GP-GOMEA process gets SIGKILL when its worker dies,
so no run is left as an orphan. If step 6c failed, setup.sh leaves no D1 binary (F3). Then the 2
D1 runs get an error summary, the 2 SB-LS reference runs of `gp-sb-diag.json` run as normal, and
the D1 check fails. The rest of the probe does not change. When a runner itself exits non-zero,
`phase_run.sh` writes the line into `<phase>/runner-errors.txt`, runs the next manifests and exits
3 at the end. The orchestrator then retries the step once and marks it "failed".

**Gate (the agent reads the bundle of `round20`):**

1. Every run ends ok (exit 0, no memory error, no wall cap).
2. GPG-20K, GPG-SIZE, GPG-100K and SB-LS: the search count equals the budget and the progress
   check passes (log N, stdout N + 1).
3. GPG-CPU: the wall time is between T and 1.2 T; the report gives `cpu_s` / T.
4. GP-GOMEA: the peak RSS of each run is at most 50 % of its limit.
5. SB: the peak RSS of Tow and Air (`ru_maxrss_kb` of the summary). This is a measurement, not a
   pass or fail. It sets the amendment values.
6. `moses_style_size` is set in every run (GP-GOMEA and SB).
7. GPG-SIZE on Con: the size is between 0.67 and 1.5 times the BASE-TLS median (65). If not, the
   agent proposes another height in the amendment.
8. `--validation` is on in every run (`val_nmse` is set in the summary).
9. The D1 check passes (same program and evaluation counts with both builds).
10. The NaN gap (O2), from `rdo_diag` of the 2 D1 runs: the share of RDO steps with a non-finite
    query mean (`lib_query_nonfinite / rdo_calls`) and the share that insert the constant after a
    library search with distance infinity (`const_inserts_after_inf / rdo_calls`). A measurement,
    not a pass or fail. It shows how often the gap acts on Con and Yac.

**Amendment A1 (after the probe; the user approves it before `round20b` starts).** The agent
writes the probe results and these values. The configs and plans change in one commit; then the
user starts `round20b` by hand. (Amendment A0, 2026-12-11: the code applies the rules of this
table in the A1 step of `round20`; the exact rules are in "Amendment A0". No person acts between
the plans.)

| Value | Provisional (in the configs now) | Agent rule for the proposal |
|---|---|---|
| Limit and W of `gp-sb1-small.json` (SB-LS: Con, Dow, EnC, EnH, Yac) | 8,192 MB, W 7 | Not probed (decision 2a names Tow and Air only). The local smoke peaks at 20,000: Dow 2,154 MB, Yac 624 MB (train rows, `+_-_*_aq`). Keep 8,192 unless the probe shows more than 3,500 MB on Air. |
| Limit and W of `gp-sb2-small-100K.json` (SB-LS-100K: Con, EnC, EnH, Yac) | 8,192 MB, W 7 | As above, times 1.5 if the Air or Tow peak grows faster than the evaluations. |
| Limit and W of `gp-sb3-Air.json` (both SB arms on Air) | 16,384 MB, W 3 | The smallest value of the list ≥ 3 × the Air probe peak. |
| Limit and W of `gp-sb4-Tow.json` (both SB arms on Tow) | 24,576 MB, W 2 | The smallest value of the list ≥ 3 × the Tow probe peak. |
| Wall cap of each SB manifest | 36,000 s; Tow 172,800 s | 3 × the longest expected run (from the seconds per evaluation of the last 5,000 evaluations in `progress.csv`). |
| The SB estimate at 100,000 | below | The probe's time at 20,000 plus 80,000 × the seconds per evaluation at its end. |
| GPG-SIZE heights | decision 7 | Change only if gate item 7 fails. |
| A fourth plan | none | If `round20c` is over 20 h, the user may split Tow into its own plan (the rule of rounds 17 to 19). |

Limit list (MB) and W on the server (`resources.py`: W = min(11, floor((65,536 − 6,553) / MB))):
8,192 → 7; 12,288 → 4; 16,384 → 3; 20,480 → 2; 24,576 → 2; 28,672 → 2; 32,768 → 1; 49,152 → 1.
"3 × the peak" leaves room for the larger trees of 100,000 evaluations (the trees grow up to
`--maxsize 500`) and keeps the peak under 50 % at 20,000. If a probe run fails at 24,576 MB, the
agent reports it and proposes W 1 with a higher limit, or a smaller arm set.

## Known risk: NaN in the library match (decision 2a, O2)

* **What the source shows (read only; not tested).** With `--sblibtype p_12_9999_l_n` (linear
  library parse and normalization), RDO builds the query `vals` with one value per row: the first
  non-infinite desired value; a NaN ("any value") row stays NaN (`SubtreeVariator.cpp:274-289`).
  `SemanticLibrary::GetClosestSubtree` takes the mean of the query (`SemanticLibrary.cpp:256-261`).
  One NaN row makes the mean NaN, so every distance is NaN, no `dist < best_min_dist` is true, and
  the search returns no tree with distance infinity (`SemanticLibrary.cpp:299-301`). RDO then
  inserts the constant (the mean of the non-NaN desired values) when its distance is finite
  (`SubtreeVariator.cpp:350-352`). The SB discussion agent found this; the merge agent read the
  same lines and agrees.
* **Effect:** when NaN rows are frequent, RDO inserts constants in place of library trees. This
  is the authors' code as published, so it is part of the tool, not of our set-up. But it can
  make SB-LS weaker than the paper's numbers suggest.
* **Count:** the stock binary prints nothing per RDO step, so its logs cannot count it.
* **D1 (O2, the user's decision of 2026-12-10).** `docs/gomea/round20/gpgomea-rdodiag.diff`
  (SHA-256 `1afae6a0…bd3c23`), applied after the exact-limit patch. It adds the header
  `src/Include/GPGOMEA/Utils/RDODiag.h` with 7 atomic counters and increments them; it calls no
  random number and changes no value. `IMSHandler::Terminate` prints them in one stdout line
  after `Evaluations:` (not in `result.txt`):

  `RDO diagnostics:	rdo_calls=…	rdo_impossible=…	rdo_no_branch=…	lib_query_nonfinite=…	lib_search_inf=…	const_inserts=…	const_inserts_after_inf=…`

  | Counter | Where | Counts |
  |---|---|---|
  | `rdo_calls` | `SubtreeRDO` | RDO steps (one per offspring) |
  | `rdo_impossible` | `SubtreeRDO` | the desired output is impossible (an inverse gave inf): no change of the tree |
  | `rdo_no_branch` | `SubtreeRDO` | no subtree and no constant: no change of the tree |
  | `lib_query_nonfinite` | `SemanticLibrary::GetClosestSubtree` | linear library match: the mean of the query is NaN or inf (the NaN gap) |
  | `lib_search_inf` | `FindSubtreeForSemanticBackpropagationReplacement` | the library search gave distance infinity (or did not run, at a depth near the height limit) |
  | `const_inserts` | same | RDO inserted a constant |
  | `const_inserts_after_inf` | same | ... after a library search with distance infinity |

  `gpgomea_sr_runner.py` puts the line into the summary key `rdo_diag`. `setup.sh` step 6c
  checks the SHA-256 of both patches and builds D1 into `gomea-results/gpgomea-rdodiag-build/`
  (record `server-run/gpgomea-rdodiag-build.json`, in the bundle); it is not fatal. Only the
  2 SB-LS-DIAG runs of the probe use D1; every other run uses the build of step 6b. The agent
  compiled the patched source on the local machine (nice 19, 4 GB cap, rc 0) and did not run
  it.

## Differences that remain (every one known to the agent)

1. **Evaluation count.** Both C++ tools count each full-tree evaluation on the training rows,
   with no memory of earlier trees. BASE-TLS (`--gomea-genotype-memo 1`) does not charge a
   repeated genotype. For SB, the library build, the backpropagation and the library search do
   not count as evaluations (`Fitness::evaluations`). The paper measured RDO 20 to 100 times
   slower than standard GP per generation. So the SB arms compare search per evaluation, not per
   CPU second (decision 8: no SB CPU arm).
2. **Linear scaling.** Both C++ tools fit a + b·f on their training rows; SB also scales inside
   the library search. BASE-TLS fits one least-squares weight to each term of the top-level sum.
   This is the largest known difference for GP-GOMEA.
3. **Validation rows.** BASE-TLS picks its reported program on `val.csv`. The C++ tools hold out
   their own random rows of trainval (decision 3). GP-GOMEA picks among its IMS elitists on
   them; SB has one elitist and picks nothing.
4. **Functions.** pyMoses has + × ÷ after `-n sin -n exp -n log`; a division by zero makes a
   candidate invalid; it has no minus. `p/` is protected (x / (1e-6 + |y|) with the sign of y).
   GP-GOMEA has `+_*_p/` (decision 4). SB has `+_*_aq` (O1: `p/` has no inverse in the SB
   code); AQ is a / sqrt(1 + b²), smooth and bounded, not a protected division. The SB paper
   used `+ − × AQ`. So the SB arms differ from the GP-GOMEA arms in the division too.
5. **Constants.** The C++ ERCs are drawn from ±5 · max |x| over the features (the paper says
   U[min, max]: a mismatch between paper and code). GOMEA only copies them; SB makes new ones in
   RDO (constant inserts and the a, b of the library match). pyMoses constants are contin knobs,
   only copied (`--gomea-contin copy`).
6. **Size.** GP-GOMEA has a fixed template (height 4: at most 31 nodes); SB has `--maxsize 500`;
   BASE-TLS has no cap. See "Size".
7. **Population.** GP-GOMEA 64 with IMS 4_1 (phase 1bn's choice for an exact limit); SB 500
   (the paper). At 20,000 evaluations SB has about 39 generations; the paper used 100.
8. **Time and machine.** The partners ran in round 16 on the same server, at another time. CPU
   noise between identical runs can reach 1.6 times (finding 1t). This affects GPG-CPU most.
9. **The binary.** It is built on the server; its hash differs from the local binary.
10. **Language and runtime.** C++ against Python. CPU contrasts measure the two implementations,
    not only the two methods.

## Size

* **BASE-TLS:** the round 13 rule (the node count of the combo program, "(" plus atoms, plus
  `n_terms` of the per-term fit).
* **The C++ tools (the arm key `"moses_size"` of `gpgomea_sr_runner.py`):** `moses_style_size` =
  the MOSES-style node count of the printed program, plus 2 for the outer a and b. The count
  rewrites the tree as MOSES would hold it: a subtree with no variable is one constant; a chain of
  + (or of ×) is one node; a − b is +(a, ×(−1, b)); `p/` and `aq` count as one binary node. It is
  an approximation; MOSES reduces more. The tool's own count stays in `final_program_nodes`.
  For SB, the a + b × T nodes that RDO inserts are in the tree and count (decision 9).
* **The report** uses `moses_style_size` for the runs of both tools (spec key
  `"gpgomea_moses_size": true`) and gives the raw counts in `runs.csv`.

## Statistics (as in rounds 12 to 19)

* Failed runs count as infinitely bad. Paired Wilcoxon signed-rank on log(A / B), two-sided,
  Holm in each family, α = 0.025. "Better" or "worse" also needs a ratio at least 10 % from 1
  (≤ 0.9 or ≥ 1.111). A is the C++ arm, B the BASE-TLS partner. "Better" means the C++ arm has
  the lower value.
* **The Dow rule (decision 10):** Dow is out of every verdict. Round 16 has no BASE-TLS result on
  Dow at 100,000. Every family with verdicts pools Air, Con, EnC, EnH, Tow and Yac (60 pairs).
  Dow is descriptive. The 100,000 arms do not run on Dow.
* Power: with 60 pairs and Holm over 4, the lowest p is far below 0.025 / 4.

## Contrasts (60 pairs each; decision 11)

* **Primary P (4), Holm across the 4:** on test NMSE, GPG-20K against BASE-TLS; GPG-100K against
  BASE-TLS-100K; SB-LS against BASE-TLS; SB-LS-100K against BASE-TLS-100K.
* **Matched M (2), Holm across the 2:** GPG-SIZE against BASE-TLS and GPG-CPU against BASE-TLS,
  on test NMSE. This family cannot change a primary verdict.
* **Secondary S (one family, 22):** each of the 6 arms against its partner on training NMSE, size
  and CPU (18); the budget interaction of each tool on test NMSE (2; the round 16 rule: "A1 gains
  more" if the ratio at 100,000 is at least 10 % lower than at 20,000); GPG-SIZE against GPG-20K
  on test NMSE and size (2).
* **Descriptive:** the P and M contrasts per data set (D); Dow (DD: GPG-20K, GPG-SIZE, GPG-CPU and
  SB-LS against BASE-TLS); the train–test gap; the evaluations, CPU, peak memory and size of each
  run (`runs.csv`); the progress per generation (`progress.csv`, in the bundle); the
  generations per SB run.

## What the agent proposes after the round (the user decides)

There is no adoption rule. This round changes no default.

* **GPG "worse" in P:** the phase 1bn result holds on the server and at 100,000.
* **GPG tie or "better" at 100,000:** GP-GOMEA closes the gap with more evaluations. Proposal: a
  look at the budget interaction and the progress curves before a new design.
* **SB-LS "better" at both budgets, at much larger size and CPU:** record it as a reference point;
  a CPU-matched look decides if SB is worth a MOSES knob type (B2, `ROADMAP` T3.3).
* **SB-LS tie or "worse":** B2 drops in priority.
* **M (GPG-SIZE) differs from GPG-20K:** the template size limits GP-GOMEA at this budget.
* **M (GPG-CPU) "better":** at equal CPU, the C++ tool wins by throughput, not by search.
* Each verdict comes with size, CPU and the train–test gap (the user's accuracy-size rule).

## Memory and time (agent estimate before the probe; server: cgroup 65,536 MB, CPU quota 12)

W = min(11, floor((65,536 − 6,553) / per-run MB)) (`resources.py`, round 19 `environment.json`).

| Plan / manifest | Runs | Limit MB | W | CPU-h | Wall |
|---|---|---|---|---|---|
| `round20`: probe, GP-GOMEA part | 9 | 2,048 / 6,144 | 11 / 9 | 0.8 | 0.6 h (Tow GPG-CPU 1,896 s) |
| `round20`: probe, D1 runs | 4 | 8,192 | 7 | 0.2 | 0.1 h |
| `round20`: probe, SB part | 2 | 24,576 | 2 | 0.3–0.8 | 0.3–0.7 h (Tow) |
| `round20`: S0 | – | – | – | – | 1.3 h |
| `round20b`: limited S0 | – | – | – | – | a few minutes |
| `round20b`: `gp.json`, `gp-100K.json` | 200 | 2,048 | 11 | < 0.5 | < 0.5 h |
| `round20b`: `gp-CPU.json` | 70 | 6,144 | 9 | 11.7 | 1.5 h |
| `round20c`: `gp-sb1-small.json` | 50 | 8,192 | 7 | 1.8 | 0.3 h |
| `round20c`: `gp-sb2-small-100K.json` | 40 | 8,192 | 7 | 9–20 | 1.5–3 h |
| `round20c`: `gp-sb3-Air.json` | 20 | 16,384 | 3 | 5–11 | 2–4.5 h |
| `round20c`: `gp-sb4-Tow.json` | 20 | 24,576 | 2 | 22–111 | 11–55 h |
| **Total** | 415 | | | **about 50–160** | **probe plan about 2.5 h; then 2 h; then 15–63 h** |

* **The basis (low confidence for SB).** GP-GOMEA: phase 1bn (0.4–2.3 s per GPG-20K run; 28–29
  MB) and the sum of T. SB: the local smoke at 20,000 (busy machine, nice 19, train rows): Yac
  53 CPU s, Dow 170 s, Air about 210 s (18,000 in 186 s), Tow 81 s for its first 3,000. The agent
  scales by the training rows (Con 165 s, EnC and EnH 125 s), takes Tow at 20,000 as 1,000–2,500
  s (the trees grow), and 100,000 as 7–15 times 20,000 (5 times the evaluations, times 1.4–3 for
  larger trees). Tow at 100,000 (2–10 h per run, W 2) is the main unknown. The amendment replaces
  these values with the probe values.
* **Memory (SB).** With `--caching` the memory grows with the training rows and the tree sizes.
  The agent's upper bound for Tow (not measured): 2 populations of 500 trees of up to 500 nodes,
  2,501 rows × 8 B per cached output, about 10 GB, plus the library. The probe measures it.
* **Wall caps** (guards only): 3,600 s (`gp.json`, `gp-100K.json`), 7,200 s (`gp-CPU.json`),
  36,000 s (SB small and Air), 172,800 s (SB Tow; provisional).
* `round20c` can be over 20 h. The rule of rounds 17 to 19 splits such a round into chained
  plans; here the probe and the GP-GOMEA plan already come first. The amendment can add a plan
  for Tow (see A1).

## Plans and implementation (on `build/round20-gpgomea`)

* **`round20`** (`tools/server/plan20.json`, state `server-run20`): the probe step, the D1 check
  (`rdodiag-check`), then S0. No `then`: the plan stops. (Amendment A0: then the A1 step; `then`
  is `round20b`.)
* **`round20b`** (`plan20b.json`, state `server-run20b`; the user starts it after A1): a limited S0
  (`tests/server/test_plan20.py` and the round 20 runner tests; no repro check), then phase 1bp
  with `config_dir` `configs/gomea/phase1bp-gpg` (the full spec and the 3 GP-GOMEA manifests; an
  interim report). `then`: `round20c`.
* **`round20c`** (`plan20c.json`, state `server-run20c`): phase 1bp with `configs/gomea/phase1bp`
  (all 7 manifests). The runner keeps the 270 GP-GOMEA runs of `round20b` and runs the 4 SB
  manifests, one at a time, each with its own W (`manifest_per_run_mb`). The report covers all
  400 runs.
* **The smoke** (`plan20-smoke.json`, `--plan smoke20`): all three plans in miniature in one plan,
  on old splits 1 and 2. It is a local rehearsal only; the user's rule of 2026-12-10 allows no
  GP-GOMEA or SB run on the local machine, so it did not run.
* **Code.** `tools/gomea/gpgomea_sr_runner.py` (the arm keys `"argv_by_dataset"` and
  `"moses_size"`), `tools/gomea/phase_report.py` (the spec key `"gpgomea_moses_size"`),
  `tools/gomea/phase_run.sh` (`gp-<name>.json` manifests; a phase with GP-GOMEA manifests only),
  `tools/server/setup.sh` step 6b and its smoke, step 6c (D1) and `docs/gomea/round20/
  gpgomea-rdodiag.diff`, `tools/server/rdodiag_compare.py` (the D1 check), the runner key
  `rdo_diag`, `orchestrate.py` (the requirement
  `gpgomea-evallimit`; the bundle keeps `progress.csv` and the build records; new: a `config_dir`
  with `spec.json` and `gp.json` and no `sr.json` is valid). The plan names `round20b` and
  `round20c`.
* **Configs.** `configs/gomea/phase1bp/` (spec and 7 manifests: `gp.json`, `gp-100K.json`,
  `gp-CPU.json`, `gp-sb1-small.json`, `gp-sb2-small-100K.json`, `gp-sb3-Air.json`,
  `gp-sb4-Tow.json`), `phase1bp-gpg/`, `phase1bp-probe/` and their smoke copies
  `server-smoke20-1bp*`. The SB manifests of clone `pyMoses-sb` (`configs/gomea/sb-comparison/`)
  moved into `phase1bp/`. The design is `tests/gomea/round20_design.py`.
* **Tests.** `tests/server/test_plan20.py`, `tests/gomea/test_round20_sb_manifests.py` (was
  `test_sb_comparison_manifests.py`), `tests/gomea/test_round20_runner.py`, and the round 9 and
  16 plan tests.
* Not done yet: the RV16 review. The push needs a fresh approval.

## Findings plan (what the findings report states)

* The verdicts of P, M and S by the rules above, with size, CPU and the train–test gap.
* **The function sets differ (O1):** GP-GOMEA `+_*_p/`, SB `+_*_aq`, the paper's SB `+_-_*_aq`,
  pyMoses + × ÷. Each SB result names its set, and the report does not read a GP-GOMEA against
  SB difference as a search effect only.
* The probe and amendment A1 values, and the D1 check.
* The NaN gap (O2): the counters of the 2 D1 runs (Con and Yac, old split 1, 20,000), as shares
  of `rdo_calls`. They describe these 2 runs only, not the main runs.
* For SB, `--validation` only changes the training rows (one elitist).

## Limits

* **Open (RV16 F4, pre-existing; the user, 2026-12-10: fix later):** a run without a summary drops
  out of its pair (`phase_report.py`: the pairs are the seeds that both arms have). "Failed runs
  count as infinitely bad" holds only for a run with a summary that is not ok. After F2 every run
  that starts writes a summary, but a run that never starts (for example a stopped round) has
  none. The report shows the number of pairs. The findings report checks that each family has
  60 pairs and names each missing pair.

* Paired with round 16, not run beside it (difference 8).
* Linear scaling differs (difference 2), so a GPG-20K "worse" does not separate the search from
  the fit.
* The MOSES-style size is an approximation.
* One population size and one setting for each tool; no tuning.
* SB: no CPU-matched or size-limited arm (decisions 8 and 9), so a better SB-LS test NMSE does
  not show that SB is worth its CPU.

## Amendment A0 (2026-12-11, before any result)

**Origin: the user** (2026-12-11, relayed by the coordinator). The user is away for the weekend
and said: "yes, build it and go with your recommendations". The user decided the mechanism, the
fallbacks and the chain; the agent wrote the exact rules below (agent recommendations, approved
with that answer). No run of round 20 or round 21 existed.

**What changes.** Only the time and the way the A1 values are set, and the start of the plans.
The arms, the argv, the seeds, the datasets, the budgets, the families and the report rules do
not change.

1. **One chain, no human step:** `round20` → `round20b` → `round20c` → `round21`
   (`plan20.json` `then: round20b`; `plan20b.json` `then: round20c`; `plan20c.json`
   `then: round21`). One chain lock (`server-run20/chain.lock`) for the 4 plans, so never two
   plans at the same time. Each plan writes its summary, final bundle and `DONE`, then starts
   the next. Round 21 keeps its guard `plan-done:round20c`; `DONE` of round20c exists before the
   chain starts round 21. A stopped plan does not start the next one (`stop.sh`).
2. **Failed runs and failed steps do not stop the chain.** A failed probe run, a failed D1
   check, a failed S0 or a failed A1 step is recorded. The chain goes on. Round 21 starts when
   round20c is `DONE`.
3. **The A1 step** (`a1`, a choice step of `round20` after S0; `tools/server/round20_a1.py`).
   It reads the probe summaries and `progress.csv` of `phase1bp-probe`, the record
   `server-run20/rdodiag-check.json`, and the provisional values of `configs/gomea/phase1bp/` and
   `plan20c.json`. It writes `server-run20/a1.json` (every gate item 1 to 10, the probe numbers,
   each rule input, each chosen value and each fallback reason; in the bundle of round20) and
   `server-run20/a1-limits.json`. It changes no repository file. **It reads no NMSE or MSE
   value** (the user's rule: no pilot NMSE): it removes each such key from a summary before use;
   gate item 8 records only whether `val_nmse` is set.
4. **How round20c uses the values.** The phase step of `plan20c.json` has
   `"limits_from": "{results}/server-run20/a1-limits.json"`. The orchestrator copies
   `configs/gomea/phase1bp/` to `server-run20c/phase1bp-limits/` and changes only
   `mem_limit_mb` and `wall_cap_s` of the 4 SB manifests. Those manifests get the A1 value as
   their `manifest_per_run_mb`, so W comes from `resources.py` with it. The manifest names do not
   change, so the result directories do not change: the 270 GP-GOMEA runs of round20b have
   their summaries and do not run again. When the file is missing or not valid, round20c uses the
   provisional values and the log says why. It never blocks.

**The rules (as coded).** LIMITS = 8,192; 12,288; 16,384; 20,480; 24,576; 28,672; 32,768;
49,152 MB. pick(x) = the smallest value of LIMITS that is ≥ x (49,152 when x is above all).

| Value | Rule |
|---|---|
| Probe peak | `ru_maxrss_kb` / 1,024 of SB-LS on Air or Tow, split 81. Usable when the status is "ok" (or "timeout": then a lower bound, recorded) and the peak is > 0. |
| `gp-sb3-Air.json`, `gp-sb4-Tow.json` | pick(3 × the peak of that dataset). |
| A failed SB probe run | Another status, or no peak: "failed at 24,576 MB". That manifest gets 49,152 MB (W 1). |
| `gp-sb1-small.json` | 8,192 MB when the Air peak is ≤ 3,500 MB; else max(8,192, pick(3 × the Air peak)). No usable Air peak: the provisional value (recorded). |
| `gp-sb2-small-100K.json` | The `gp-sb1-small.json` value; pick(1.5 × that value) when the Air or the Tow run "grows faster than the evaluations". `progress.csv` has no memory column, so the rule uses the elitist size `best_size`: with the last row (E1, S1) and the first row with evals ≥ E1 / 2 (E0, S0), k = ln(S1 / S0) / ln(E1 / E0); "grows faster" is k > 1. No k for both runs: "not faster" (recorded). No usable Air peak: the provisional value. |
| Seconds per evaluation | From `progress.csv`: the last row (E1, T1) and the last row with evals ≤ E1 − 5,000 (else the first row): (T1 − T0) / (E1 − E0). |
| Expected run time at budget B | `wall_s` + max(0, B − E1) × the seconds per evaluation. |
| Wall cap | max(provisional cap, 3 × the longest expected run of the manifest, rounded up to a whole hour). Air and Tow manifests: their dataset at 100,000. `gp-sb1-small.json`: Air at 20,000. `gp-sb2-small-100K.json`: Air at 100,000 (Air has more rows than each small dataset). Never below the provisional cap. Never above 2 × the provisional cap (the ceiling, see below). No numbers, or a failed probe run: the provisional cap. |
| W | From `resources.py` at the start of round20c, with the A1 per-run MB. On the server: 8,192 → 7; 12,288 → 4; 16,384 → 3; 20,480 to 28,672 → 2; 32,768 and 49,152 → 1. |
| GPG-SIZE heights | No change (decision 7), also when gate item 7 fails; the record says so. |
| Gate items 1–4, 6, 8, 9 | Recorded (pass or fail, and the runs). A failure never stops the chain. |
| Missing value | The provisional value of that manifest, with the reason. |
| The script fails | The record has the error; there is no `a1-limits.json`; round20c uses the provisional values (logged). |

**Why "never below the provisional cap".** The cap is a guard. A cap below the provisional
value saves no time for a normal run, and it can stop a slow normal run.

**The wall cap ceiling (2026-12-11, origin: the user, review A0-1).** cap = min(2 × the
provisional cap, max(the provisional cap, 3 × the expected run rounded up to a whole hour)). So
`gp-sb4-Tow.json` is never above 345,600 s (96 h) and each other SB manifest never above 72,000 s
(20 h). Without the ceiling, a slow Tow probe gave caps of 450,000 to 540,000 s, and round20c
with W 1 could take weeks. `a1.json` records for each manifest `wall_cap_ceiling`: whether the
ceiling applied, the ceiling and the uncapped value; a fallback line also says so. A run that
reaches the cap counts as failed, as this pre-registration says. The chain goes on. No run of
round 20 or round 21 existed.

**The fourth plan of the A1 table** ("the user may split Tow into its own plan"): not used. The
user is away; Tow stays in round20c.

**Risks (agent).** The growth proxy uses the elitist size, not memory. A small dataset with a
larger peak than Air (for example Dow, with 57 features) is not measured; the local smoke peaks
(Dow 2,154 MB at 20,000) are under the 8,192 MB value. When the Air probe fails, the small
manifests keep 8,192 MB. A run that hits its memory limit counts as infinitely bad.
