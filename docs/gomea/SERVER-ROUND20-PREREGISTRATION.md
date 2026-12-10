# Server round 20: pre-registration (2026-12-10)

**Status: DRAFT, NOT APPROVED.** Do not run the round or the pilot before the user approves this
text. The agent wrote the details. The open choices for the user are in "Open choices" (C1 to
C7). Built on branch `build/round20-gpgomea` (clone `pyMoses-gpg`), from `62c7b34`.

**The user's request (2026-12-10):** compare pyMoses BASE-TLS with the authors' C++ GP-GOMEA on
paired data, on the server.

**Origin of the ideas:**

| Item | Origin |
|---|---|
| The comparison of BASE-TLS with C++ GP-GOMEA, on paired data | The user (2026-12-10) |
| GPG-20K and GPG-100K (equal evaluations at both budgets) | Agent proposal, from the user's request |
| GPG-SIZE (a template height near the BASE-TLS size) and its heights | Agent proposal; the heights are a user choice (C3) |
| GPG-CPU (equal CPU time for each data set) | Agent proposal; a user choice (C4) |
| The function set `+_*_p/`, the training rows, population 64 | Agent proposal; user choices C1, C2 and C5 |
| The MOSES-style size of a GP-GOMEA program | Agent-written (new) |
| The exact evaluation limit of GP-GOMEA | Phase 1bn, amendment A1 (agent; approved by the user on 2026-12-01) |
| The Dow rule, the families, the estimate, the pilot gate | Agent-written, as in rounds 17 to 19 |

## Why

* **Phase 1f part B (1,000 s per run, splits 1–10):** C++ GP-GOMEA was better than classic C++
  MOSES on all 10 data sets, with 3.7–24 million evaluations per run.
* **Phase 1bn (local, splits 81–90; `PHASE1BN-FINDINGS.md`):**
  * at 20,000 evaluations, BASE-TLS was better than GP-GOMEA with linear scaling (F3: ratio
    0.623, lower on 48 of 50 pairs, 5 data sets without Dow and Yac);
  * at 1,000 s (splits 1–10), BASE-TLS tied GP-GOMEA with linear scaling (F7: 0.941), with about
    400 times fewer evaluations; GP-GOMEA was better on Air and Con, BASE-TLS on EnC, EnH and Dow.
* **What phase 1bn did not do:** 100,000 evaluations; a size match; a CPU match on the server; the
  BASE-TLS training rows for GP-GOMEA (it trained on train + validation, with its own random
  validation rows); Yacht in the comparison with linear scaling (Yacht was removed after A2).
* This round asks the same question on the server, paired with the round 16 BASE-TLS runs, at both
  budgets and under two more matches (size and CPU).

**Questions:**

1. At equal evaluations (20,000 and 100,000), is C++ GP-GOMEA better or worse than BASE-TLS on
   test NMSE?
2. When GP-GOMEA can build programs of about the BASE-TLS size, does the result change?
3. At equal CPU time, is GP-GOMEA better or worse than BASE-TLS?
4. What do the arms cost in size, CPU and the train–test gap?

**Expected (agent, from phase 1bn):** GPG-20K worse than BASE-TLS; GPG-CPU a tie, or a split by
data set. This is not a rule. It only shows what a surprise would be.

## Data

* **Data sets:** Air, Con, EnC, EnH, Tow, Yac and Dow (the data sets of rounds 16 to 19).
* **Splits:** 81–90, the same split files as the round 16 BASE-TLS runs (on the server:
  `../gomea-results/phase1f/datasets`, built by `setup.sh`; the `.dat` files are the GP-GOMEA
  form of the same rows).
* **Training rows:** GP-GOMEA trains on `train.dat` of the split, the rows on which BASE-TLS
  trains. There is no `--validation` (C2). It is tested on `test.dat`, the BASE-TLS test rows.
* **Target:** standardized as the MOSES arm does it, y' = 10 (y − mean) / sd of the training rows
  (`"standardize_target": true`, as phase 1bn). An affine map does not change an NMSE.
* **Pairing:** each run pairs with the round 16 run of the same data set and split: GPG-20K,
  GPG-SIZE and GPG-CPU with BASE-TLS, GPG-100K with BASE-TLS-100K (`../gomea-results/phase1bk/`).

## The GP-GOMEA build

* GP-GOMEA@750220c with the exact evaluation limit of phase 1bn
  (`docs/gomea/phase1bn-results/GPGOMEA-EVALLIMIT.md`, patch SHA-256 `e0f47bb9…3bb`). The stock
  binary checks `--evaluations` only once per IMS cycle and goes up to 26 % over the limit.
* **On the server:** `setup.sh` step 6b (new) clones the step 6 source, applies the patch, builds
  with the toolchain route of step 6 into `../gomea-results/gpgomea-evallimit-build/gpgomea`, and
  runs `tools/server/gpgomea_evallimit_smoke.py`: Yac split 1, seed 7, the round 20 setting,
  `--evaluations 5000`. The search must stop at exactly 5,000 (the stdout count 5,001). The
  output is compared with the local patched binary (SHA-256 `96d5c8cc…323d`); a difference is a
  warning only. The record is `server-run/gpgomea-evallimit-build.json`.
* **The requirement `gpgomea-evallimit`:** the step runs only when that record says `ok` and
  `exact`, and the binary exists. Else the step is skipped with the reason.
* The manifests have no `binary_sha256` key: a server build has another hash. The build record
  keeps the hash, and the bundle keeps the record.

## Arms (270 GP-GOMEA runs; no new BASE-TLS run)

Common argv (all arms): `--linearscaling --functions +_*_p/ --erc --gomea --ims 4_1 --popsize 64
--generations -1`, plus the runner's `--prob symbreg --train <train_std.dat> --test
<test_std.dat> --seed <split> --parallel 1`. The arm keys: `"train": "train"`,
`"standardize_target"`, `"progress"` and `"moses_size"` (all true).

| Arm | Budget | Height | Data sets | Runs | Partner |
|---|---|---|---|---|---|
| **GPG-20K** | `--evaluations 20000` | 4 | 7 | 70 | BASE-TLS |
| **GPG-SIZE** | `--evaluations 20000` | per data set (below, C3) | 7 | 70 | BASE-TLS |
| **GPG-100K** | `--evaluations 100000` | 4 | 6 (no Dow) | 60 | BASE-TLS-100K |
| **GPG-CPU** | `--time T` per data set (below, C4) | 4 | 7 | 70 | BASE-TLS |

**GPG-SIZE heights (C3).** The facts:

* BASE-TLS median size at 20,000 (the node count plus `n_terms`, round 16, splits 81–90): Air
  71.5, Con 65, EnC 64, EnH 66, Tow 153, Yac 39.5, Dow 61.5.
* GP-GOMEA at height 4 (phase 1bn, GPG-LS-20K): its own node count has medians 23–29 (the
  template has 31). The MOSES-style size (below) has medians 38–44.5 (Yac 28), about 1.54 times
  its own count.
* So the agent expects a MOSES-style size of about 80 at height 5 (63-node template) and about 160
  at height 6 (127). This is an estimate, not a measurement. The pilot measures it.
* **Proposal:** Yac 4, Tow 6, the other five data sets 5. On Yac, GPG-SIZE is then the same run
  as GPG-20K (the same seed and argv: identical results). The alternative is height 5 for all.

**GPG-CPU time limits (C4).** T is the median CPU seconds of BASE-TLS at 20,000 on that data set
(round 16, the same server, splits 81–90), rounded: Air 560, Con 425, EnC 320, EnH 345, Tow 1,896,
Yac 305, Dow 366. GP-GOMEA's `--time` is wall time (`arma::wall_clock`), checked at the top of
each IMS cycle. Each run has one thread and W is at most the usable CPUs, so wall time is near CPU
time. The report gives `cpu_s` and the CPU contrast, so a mismatch shows.

## Differences that remain (every one known to the agent)

1. **Evaluation count.** GP-GOMEA counts each evaluation of a tree with a changed active node,
   with no memory of earlier trees. BASE-TLS (`--gomea-genotype-memo 1`) does not charge a repeated
   genotype. So BASE-TLS can see a repeat for free; GP-GOMEA pays for it. GP-GOMEA evaluates the
   final tree once more for its "Train fit" line; the runner reports the search count
   (`actual_evals`) and checks that the stdout count is that plus 1.
2. **Linear scaling.** GP-GOMEA fits a + b·f on its training rows. BASE-TLS fits one
   least-squares weight to each term of the top-level sum (`--linear-scaling terms`). This is the
   largest known difference; phase 1bn could not separate it from the search.
3. **Validation rows.** BASE-TLS picks its reported program among its final candidates on the
   validation rows (25 % of the data). GP-GOMEA (C2 proposal) reports its best training tree and
   does not use the validation rows.
4. **Functions.** pyMoses has + × ÷ after `-n sin -n exp -n log`. GP-GOMEA has no plain
   division; `p/` is protected (x / (1e-6 + |y|) with the sign of y). MOSES makes a candidate that
   divides by zero invalid. pyMoses has no minus; it uses negative constants and weights. The
   proposal `+_*_p/` has no minus either (C1).
5. **Constants.** GP-GOMEA's ERCs are drawn from ±5 · max |x| over the features and are only
   copied by GOM. pyMoses constants are contin knobs, also only copied (`--gomea-contin copy`).
6. **Size.** GP-GOMEA has a fixed template (height 4: at most 31 nodes); BASE-TLS has no cap. The
   counts differ: MOSES counts each "(" and each atom, and reduces its programs; GP-GOMEA counts
   tree nodes and does not reduce. See "Size".
7. **Population.** 64 with IMS 4_1 (phase 1bn's choice for an exact limit), not the paper's 500
   (C5).
8. **Time and machine.** The partners ran in round 16 on the same server, at another time. CPU
   noise between identical runs can reach 1.6 times (finding 1t). This affects GPG-CPU most.
9. **The binary.** It is built on the server; its hash differs from the local binary. The smoke
   checks the exact limit and compares the output with the local binary.

## Size

* **BASE-TLS:** the round 13 rule (the node count of the combo program, "(" plus atoms, plus
  `n_terms` of the per-term fit).
* **GP-GOMEA (new, the arm key `"moses_size"` of `gpgomea_sr_runner.py`):** `moses_style_size` =
  the MOSES-style node count of the printed program, plus 2 for a and b. The count rewrites the tree
  as MOSES would hold it: a subtree with no variable is one constant; a chain of + (or of ×) is one
  node; a − b is +(a, ×(−1, b)); `p/` and `aq` count as one binary node. It is an approximation;
  MOSES reduces more. GP-GOMEA's own count stays in `final_program_nodes`.
* **The report** uses `moses_style_size` for the GP-GOMEA runs (the new spec key
  `"gpgomea_moses_size": true`).

## Statistics (as in rounds 12 to 19)

* Failed runs count as infinitely bad. Paired Wilcoxon signed-rank on log(A / B), two-sided, Holm
  in each family, α = 0.025. "Better" or "worse" also needs a ratio at least 10 % from 1 (≤ 0.9 or
  ≥ 1.111). A is the GP-GOMEA arm, B the BASE-TLS partner. "Better" means GP-GOMEA has the lower
  value.
* **The Dow rule (C6, as rounds 17 to 19):** Dow is out of every verdict. Round 16 has no BASE-TLS
  result on Dow at 100,000 (all runs ran out of memory at 8,192 MB). To keep the same 60 pairs at
  both budgets, every family with verdicts pools Air, Con, EnC, EnH, Tow and Yac. Dow is
  descriptive (GPG-20K, GPG-SIZE and GPG-CPU against BASE-TLS on Dow). GPG-100K does not run on
  Dow.
* Power: with 60 pairs and Holm over 2, the lowest p is far below 0.0125.

## Contrasts (60 pairs each)

* **Primary P (2), Holm across the 2:** GPG-20K against BASE-TLS on test NMSE; GPG-100K against
  BASE-TLS-100K on test NMSE.
* **Matched M (2), Holm across the 2:** GPG-SIZE against BASE-TLS and GPG-CPU against BASE-TLS, on
  test NMSE. This family cannot change a primary verdict.
* **Secondary S (one family, 15):** each of the 4 arms against its partner on training NMSE, size
  and CPU (12); the budget interaction [GPG-100K, BASE-TLS-100K, GPG-20K, BASE-TLS] on test NMSE
  (the round 16 rule: "A1 gains more" if the GP-GOMEA ratio at 100,000 is at least 10 % lower than
  at 20,000); GPG-SIZE against GPG-20K on test NMSE and size.
* **Descriptive:** the P and M contrasts per data set (D); Dow (DD); the train–test gap; the
  evaluations, CPU, peak memory and size of each run (`runs.csv`); GP-GOMEA's progress per
  generation (`progress.csv`, in the bundle).

## What the agent proposes after the round (the user decides)

There is no adoption rule. This round changes no default.

* **P "worse" (GP-GOMEA worse at equal evaluations):** the phase 1bn result holds on the server and
  at 100,000. BASE-TLS uses its evaluations better.
* **P tie or "better" at 100,000:** GP-GOMEA closes the gap with more evaluations. Proposal: a
  look at the budget interaction and the progress curves before any new design.
* **M (GPG-SIZE) differs from GPG-20K:** the template size limits GP-GOMEA at this budget.
* **M (GPG-CPU) "better":** at equal CPU, the C++ tool wins by throughput. This is a speed result,
  not a search result.
* Each verdict comes with size, CPU and the train–test gap (the user's accuracy-size rule).

## Local pilot (a gate, not a selection; after approval only)

* On the build commit, the local patched binary
  (`../gomea-results/phase1bn/gpgomea-build/gpgomea`), at nice 19: Con and Yac, old split 1, all 4
  arms (GPG-CPU at its full T); Tow, old split 1, GPG-CPU (the memory probe, 1,896 s). 9 runs,
  about 45 CPU-min. Do not read the NMSE.
* **Gate:**
  1. every run ends ok;
  2. GPG-20K, GPG-SIZE and GPG-100K: the search count equals the budget, and the progress check
     passes;
  3. GPG-CPU: the wall time is between T and 1.2 T; the report gives `cpu_s` / T;
  4. the peak RSS of each run is at most 50 % of its limit (GPG-CPU: 6,144 MB);
  5. `moses_style_size` is set in every run;
  6. GPG-SIZE on Con: the size is between 0.67 and 1.5 times the BASE-TLS median (65). If not, the
     agent proposes another height to the user before the round.
* If an item fails, the agent reports to the user before the server round.

## Memory and time (agent estimate, before the pilot)

* **Memory:** GP-GOMEA used 28–29 MB at 20,000 (phase 1bn). At 1,000 s with population 500 it
  used a median of 0.4–1.6 GB and at most 3.0 GB (part B). Limits: 2,048 MB for `gp.json`
  (GPG-20K, GPG-SIZE) and `gp-100K.json`; 6,144 MB for `gp-CPU.json`. On the 12-CPU 64 GB server:
  W 11 (CPU-bound) and W 9 (memory-bound).
* **CPU:** GPG-20K 0.4–2.3 s per run (phase 1bn), GPG-SIZE a few times more, GPG-100K about 5–10
  times GPG-20K: all three under 0.5 CPU-h. GPG-CPU: 10 × the sum of T = 42,170 s, about 11.7
  CPU-h. **About 12 CPU-h in total.**
* **Wall:** S0 about 1.3 h; `gp.json` and `gp-100K.json` under 15 min; `gp-CPU.json` about 1.5 h
  at W 9 (the 10 Tow runs of about 32 min start first). **About 3–4 h in total: one plan, no
  chain.**
* Wall caps (a guard only): 3,600 s (`gp.json`, `gp-100K.json`), 7,200 s (`gp-CPU.json`).

## Implementation (as built, on `build/round20-gpgomea`)

* `tools/gomea/gpgomea_sr_runner.py`: the arm keys `"argv_by_dataset"` (the flags of each data
  set after the arm argv; GPG-CPU's `--time`, GPG-SIZE's height) and `"moses_size"` (the size
  fields). Opt-in: without them the command line and the summary do not change.
* `tools/gomea/phase_report.py`: the spec key `"gpgomea_moses_size"`. Opt-in.
* `tools/gomea/phase_run.sh`: extra stage-1 manifests `gp-<name>.json`, and a phase with GP-GOMEA
  manifests only.
* `tools/server/setup.sh` step 6b, `tools/server/gpgomea_evallimit_smoke.py` and its expected file;
  `orchestrate.py`: the requirement `gpgomea-evallimit`, and the bundle keeps `progress.csv` and
  the build record.
* `configs/gomea/phase1bp/` (`spec.json`, `gp.json`, `gp-100K.json`, `gp-CPU.json`),
  `configs/gomea/server-smoke20-1bp/`, `tools/server/plan20.json`, `plan20-smoke.json`, the plan
  names `round20` and `smoke20`.
* Tests: `tests/gomea/test_round20_runner.py`, `tests/server/test_plan20.py` (the design is in
  `tests/gomea/round20_design.py`), and the round 9, 16 and 19 plan tests.
* Not done yet: the full test suite, the smoke plan, the pilot, the RV16 review. The push needs a
  fresh approval.

## Open choices for the user

| # | Choice | Proposal | Alternatives |
|---|---|---|---|
| C1 | Function set | `+_*_p/` (the closest to pyMoses) | `+_-_*_p/`; the paper's `+_-_*_aq` (phase 1bn) |
| C2 | GP-GOMEA training rows | `train.dat`, no validation | `trainval.dat` with `--validation` (phase 1bn: its own random validation rows) |
| C3 | GPG-SIZE heights | Yac 4, Tow 6, others 5 | height 5 for all; also a GPG-SIZE at 100,000 |
| C4 | GPG-CPU time | BASE-TLS median CPU at 20,000 per data set | the 100,000 level (2,290–23,077 s; about 126 CPU-h more); no CPU arm |
| C5 | Population | 64 (as phase 1bn) | 500 (the paper) for GPG-CPU |
| C6 | Dow | descriptive, no GPG-100K on Dow | — |
| C7 | Families | P = the two equal-evaluation contrasts; M = size and CPU | one family of 4 |

## Limits

* Paired with round 16, not run beside it (difference 8).
* Linear scaling differs (difference 2), so a GPG-20K "worse" does not separate the search from
  the fit.
* The MOSES-style size is an approximation.
* One population size, one IMS setting, no tuning of GP-GOMEA.
