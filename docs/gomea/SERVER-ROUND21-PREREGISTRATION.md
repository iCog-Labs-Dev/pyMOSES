# Server round 21 (level A): pre-registration (2026-12-10)

**Status: approved by the user (2026-12-10).** The user's words: "yes to both, go ahead" (the
pre-registration and the cost), with the condition "I want the round 21 not to disturb the round
20". Nothing of this round has run. The user decided the choices C1 to C9 on 2026-12-10 (see
"Choices", below). Phase `phase1bq`, plan `round21`. Round 20 uses `round20`, `round20b`,
`round20c` and `phase1bp`. The round 21 code is on top of the round 20 code (branch
`build/round21-on-20`). Round 21 starts only after round20c is `DONE`; the server does not pull
the round 21 code while round 20 runs (`SERVER-RUN.md`, "Round 21").
**Amendment A1 (2026-12-10, revised 2026-12-11, before any result):** the effect size and the
verdict rule changed (see "Amendment A1" at the end). The user approved it.
**Start by the chain (2026-12-11; round 20 amendment A0):** the chain of round 20
(round20 → round20b → round20c → round21) starts this round when round20c is `DONE`. No person
starts it. The guard `plan-done:round20c` stays. No rule of this round changes.

**The user's question (2026-12-10):** "Can we see if larger population increases the accuracy of
linkage learning? How can we test that theory fairly now?" The user then approved the
coordinator's proposal as "write the level A pre-registration draft".

**Origin of the parts:**

| Part | Origin |
|---|---|
| The question: does a larger population make linkage learning better? | The user (2026-12-10) |
| Level A: one frozen deme, LT-B against RT, N = 16, 256 and 1,024, a fixed budget, the interaction contrast, the decision rule for level B | The coordinator's proposal, approved by the user for this draft (2026-12-10) |
| Restarts with a new population to use the full budget (`--gomea-restarts`) | Agent design (from GP-GOMEA, which starts again with a new population); built opt-in; chosen by the user (C1) |
| The error transform, the fixtures of mux11 and Con, the budget, the metric | Agent recommendations (C2 to C9), decided by the user on the coordinator's recommendation (2026-12-10, "go with your recommendations") |
| The sizes: maj5 40 pairs, mux11 12, Con 10 | The user (2026-12-10, C5 changed from the agent's recommendation "S") |
| The estimate, the plan flow, the report | Agent-written |

## Why

* **Phase 1h (frozen maj5, one deme, no cap):** LT-B beat the random tree (RT) only at N = 1,024
  (160 new pairs: 36 lower, 109 ties, 15 higher; mean −0.13 wrong rows; p = 0.0033). At N = 16
  to 256 there was no significant difference. LT-MI did not beat RT at N = 1,024.
* **But the budget was not fixed.** Each run stopped on GOMEA's own criteria. A run at N = 1,024
  used a median of 88,234 scorer calls (LT-B), a run at N = 16 used 854. So "a larger N" was
  also "about 100 times more evaluations". The phase 1h result cannot say if the gain comes from
  the larger sample per linkage model or from the larger budget.
* **Inside MOSES, LT-B ties RT** (1g, 1m, 1al, 1ay, round 6: 12 ties). Demes use N = 16 or a
  dynamic N, and most demes learn few linkage models.
* **Round 15 (fixed genome, no MOSES loop):** LT-B and node proximity gained about 4 % over RT on
  GP-GOMEA's template. So learned linkage can help when the search is long enough.
* **Level A asks the narrow question first:** at the same evaluation budget, does the gain of
  LT-B over RT grow with N? If it does not, a larger N in the full MOSES loop ("level B") has no
  linkage reason, and level B does not run.

## Question and expected result

**Q (primary):** at a fixed evaluation budget, on one frozen deme, is the LT-B/RT error ratio at
N = 1,024 lower than at N = 16?

* **Expected (agent):** a small growth on maj5 (phase 1h), unknown on mux11 and Con. With
  restarts, N = 16 gets about 100 to 200 independent runs inside the budget. That can make N = 16
  strong for both FOS, so the interaction can be small.
* **What each outcome changes:** see "Decision rule (level B)".

## What exists in the code (facts)

* **The frozen deme:** `-e <exemplar> -g 1` gives one deme on the fixed representation around
  the exemplar (phase 1, phase 1h). The run budget `-m B` is the deme's budget when there is no
  per-deme cap.
* **The same initial population for every FOS:** the deme draws its init, linkage and variation
  streams from `randGen()` in that order (`optimizer._draw_streams`). The FOS uses only the
  linkage stream. Check on phase 1h's own logs (2026-12-10): the "init" event is identical for
  LT-B and RT in all 320 (fixture, seed, N) groups. Round 21 also sets `--gomea-trace 1`, so each
  "init" and "restart" event carries the SHA-256 of its population, and the report checks the
  pairing run by run.
* **GOMEA stops early:** on convergence, stagnation (5 generations with no gain), 100 generations,
  the target or the budget (`engine.py`). Before this round no option used the rest of the budget.
* **New, opt-in: `--gomea-restarts R`** (commit `523eaf8`, `tests/gomea/test_restarts.py`, 11
  tests). When GOMEA ends on convergence, stagnation or its generation limit and budget is left,
  the deme draws a new initial population of the same N from the same start rule (the sampler
  around the exemplar) and runs GOMEA again, at most R times. All runs share the deme's
  evaluation ledger, budget, memo and deme store. Each run learns its linkage again. Restart k
  has the same population for every FOS (a test checks the digests). A restart that charges no
  evaluation ends the deme. The default (R = 0) does not change a run: the GOMEA tests and the
  identity tests of earlier rounds pass (128 tests in `test_optimizer.py`, `test_engine.py`,
  `test_gomea_trace.py`, `test_contin_start.py`, `test_rv_step_identity.py` and
  `test_pop_size_identity.py`).
* **Telemetry exists for the improvement rate** (backlog section 2, item 8): each "generation"
  event has `stats.trials`, `stats.evaluated`, `stats.accepted_improving`,
  `stats.accepted_neutral` and `stats.rejected` of GOM, and `fos_size`. With restarts, each
  generation event also has its `restart` index. No new telemetry code is necessary.
* **Phase 1h's cost of maj5 (local machine, 800 runs):** 0.040 to 0.046 CPU-s per scorer call
  in every arm and N. At N = 1,024, generation 0 alone used a median of 38,123 (LT-B) and 41,587
  (RT) distinct genotypes. A full run used 43,355 (LT-B) and 50,205 (RT). At N = 16 a full run
  used about 500 distinct genotypes; at N = 256 about 8,500 to 10,200.

## Design

### Arms (6 per problem)

| Arm | FOS | N |
|---|---|---|
| LTB-N16, RT-N16 | `lt-b`, `rt` | 16 |
| LTB-N256, RT-N256 | `lt-b`, `rt` | 256 |
| LTB-N1024, RT-N1024 | `lt-b`, `rt` | 1,024 |

* **Boolean argv (maj5, mux11):** `-l WARN -H <problem> -k <k> -e <exemplar> -g 1 -a gomea
  --gomea-pop-size N --gomea-skip-inactive 0 --gomea-fos lt-b|rt --gomea-genotype-memo 1
  --gomea-restarts 100000 --gomea-trace 1 -m B -r <seed>`. The memo and the
  restarts follow C1 and C4. The runner adds `--gomea-log`.
* **Regression argv (Con):** the round 16 BASE-TLS argv (`configs/gomea/phase1bk/sr.json`)
  with `--gomea-pop-size dynamic --hc-fraction-of-nn 0.05` replaced by `--gomea-pop-size N`,
  `--gomea-fos lt-b|rt`, plus `-e <exemplar> -g 1` and `--gomea-restarts 100000`. BASE-TLS
  already has the memo, `--gomea-trace 1`, `--linear-scaling terms` and PEN125.
* **One difference per contrast:** the FOS (in S1 and S2) or N (in the primary interaction).
  R = 100,000 is a limit that no run can reach before the budget ends; it is not a tuned value.

### Problems, fixtures and seeds

| Problem | Fixtures | Seeds or splits | Pairs per cell | Extension |
|---|---|---|---|---|
| maj5 | phase 1h's `maj5-x0` to `x3` (`configs/gomea/phase1/frozen_fixtures.json`) | 21001–21010 | 40 | seeds 21011–21020 (40 more) |
| mux11 | 4 new fixtures (C6) | 21001–21003 | 12 | seeds 21004–21006 (12 more) |
| Con | 1 new fixture per split (C6) | splits 81–90 (the runner's seed is the split) | 10 | the second fixture of each split (10 more, for the splits that have one) |

* **A pair** is (fixture, seed) for Boolean and (split) for Con. Every arm of a pair has the same
  fixture and seed, so at each N the two FOS start from the same population.
* **The sizes (C5, the user's decision):** maj5 has 10 seeds for each of the 4 fixtures (40
  pairs), nearer to phase 1h's 160 pairs. mux11 has 3 seeds for each of its 4 fixtures (12
  pairs). Con has one fixture for each split (10 pairs).
* **The fixture rule is fixed before any result (C6).** The recommended rule is phase 1's rule.
  Phase 1 captured maj5 with stock HC (`-m 20000 -l WARN`) at seeds 901 and 902, dropped the
  initial exemplar, and took the exemplars at list indices 2 and 6 of each capture (else the
  last). For round 21:
  * **mux11:** `benchmarks.gomea.fixtures.capture_exemplars` with `-H mux -k 3 -a hc -m 20000
    -l WARN` at seeds 911 and 912, the same index rule. An exemplar with 0 wrong rows is left
    out (a frozen run would end at once). If fewer than 4 remain, seeds 913, 914 and so on are
    added in order until there are 4.
  * **Con:** for each split 81–90, one HC capture on that split's scaled training rows, with the
    runner's regression setup and `-a hc --linear-scaling terms --const-opt none -m 20000`, at
    seed 900 + split (981–990). Take index 2 (else the last; never index 0, the start). The
    second fixture (the extension) is index 6 when it differs from the first, else the last index
    that is not 0 and not the first fixture. A split with no second fixture has no extension pair.
  * The capture runs on the server as the first step of the plan, because this machine runs no
    MOSES search. It reads no result of round 21.
* **Seeds 21001–21020** are not in any other manifest (checked with `grep` on `configs/gomea`).
* **Each exemplar must parse** (`str_to_combo_tree`); Con exemplars use the `$n` names of the
  runner's data. The capture script checks this and fails when a fixture is missing.

### Budget

* **The same budget B for every N and FOS** of a problem: `-m B`, B = 100,000 (C3).
  * At N = 1,024 on maj5 with the memo, one full GOMEA run uses about 43,000 to 50,000 distinct
    genotypes, of which about 40,000 in generation 0. So B = 100,000 gives about two full runs
    (generation 0 and about 5 more generations each). At N = 16 it gives about 200 runs.
  * The same B holds for mux11 and Con. Their cost per generation at N = 1,024 is not measured.
    The report gives the generations per run of each arm, so a too-small B shows.
* **How a run uses the rest of the budget (C1):** restarts with a new population (recommended).
* **Evaluations:** with the memo (C4), a genotype that the deme already scored is free. So B
  counts distinct programs. The report gives the charged evaluations and the memo hits.
* **Stops:** a run ends at the budget, at the target (Boolean: 0 wrong rows), or on the wall cap.
  A run that reaches the target stops; its evaluations to target are reported.

### Metric

* **Boolean error e:** the wrong rows of the deme's best program (`-best_raw`; maj5 of 32, mux11
  of 2,048). It can be 0, so the ratios use e + 1 (C2).
* **Con error e:** the training NMSE (C7, the user's decision). Exactly: `first_train_nmse` of
  the runner's summary, the training NMSE of the program with the best training score. The report
  also gives `train_nmse` and `test_nmse` of the program that the runner selects, and the gap. It
  is above 0, so no pseudo-count.
* **Failed runs** (status not `ok`) count as infinitely bad, as in earlier rounds. In a ranked
  test an infinite value gets the most extreme rank.

## Contrasts and statistics

### Primary (3 contrasts, Holm across the 3, α = 0.025)

For each problem and pair i:

d_i = log(ẽ(LTB-N1024) / ẽ(RT-N1024)) − log(ẽ(LTB-N16) / ẽ(RT-N16)),

with ẽ = e + 1 for Boolean and ẽ = e for Con.

* **Test:** paired Wilcoxon signed-rank on the d_i, two-sided, with
  `benchmarks.gomea.stats.wilcoxon_signed_rank` (as in earlier rounds: pairs with d_i = 0 are
  dropped, exact p up to 25 nonzero pairs).
* **Effect size (replaced by amendment A1, below):** the geometric mean ratio G = exp(mean d_i). The mean is used, not the median,
  because many Boolean pairs tie (phase 1h: 109 of 160 at N = 1,024), so the median of d is
  often 0.
* **Verdict per problem (changed by amendment A1, below):**
  * **"grows":** Holm p < 0.025 and G ≤ 0.9 (LT-B's relative advantage at N = 1,024 is at least
    10 % larger than at N = 16).
  * **"shrinks":** Holm p < 0.025 and G ≥ 1.1 (amendment A1 changed the band to 1.111).
  * **"tie":** all other results.
  * **Extension (one time, that problem only):** Holm p in [0.025, 0.25). Then the stage 2 test
    uses all pairs of that problem, with the same Holm family.
* **Power check:** the lowest two-sided p is 2/2^12 = 0.00049 (12 pairs) and 2/2^10 = 0.00195
  (10 pairs). Times 3 (Holm) both are below 0.025. With 12 or 10 pairs, a "tie" means "no growth
  shown". It does not mean "no growth": phase 1h needed 160 pairs to show a mean of −0.13 rows.
  maj5 has 40 pairs (80 with the extension).

### Secondary (cannot change a primary verdict)

* **S1, LT-B vs RT at each N (9 contrasts, one Holm family):** paired Wilcoxon on log(ẽ_LTB /
  ẽ_RT).
* **S2, the improvement rate (9 contrasts, one Holm family):** per run, the share of evaluated
  GOM trials that improve (Σ `accepted_improving` / Σ `evaluated` over all generations and
  restarts). LT-B against RT at each N, paired Wilcoxon on the difference. Also, descriptive:
  the rate in generation 0 only, and the rate per restart.
* **S3, N within each FOS (descriptive):** error at N = 1,024 against N = 16, for LT-B and for
  RT. This is the user's direct question ("does a larger population increase the accuracy").
* **S4, cost and size (descriptive, per arm):** final size (Boolean: `best_cpx`; Con: the node
  count plus `n_terms`), CPU, evaluations to target (Boolean; an unsolved run counts as
  infinitely bad), restarts and generations per run, memo hits, the train–test gap (Con).

### Reported per arm (exact values, not only ratios)

For each problem and arm: mean and median error; solved count (Boolean); median and mean size;
median and mean CPU; median charged evaluations; median evaluations to target (Boolean); median
restarts; median generations per run; the improvement rate; Con also the test NMSE and the
train–test gap. Per fixture: mean error and solved count.

## Decision rule (level B)

* **At least one problem "grows" and no problem "shrinks":** the agent proposes level B (the full
  MOSES loop with larger demes) for the problems that grow. The user decides.
* **No problem "grows":** level B does not run. The finding is "at a fixed budget, the gain of
  learned linkage does not grow with N at this size" (with the power limit above).
* **A problem "shrinks":** level B does not run for that problem. The agent reports the
  mechanism (S2) before any next step.
* No automatic adoption. Nothing in the base or the defaults changes.

## Choices (decided by the user, 2026-12-10)

The user said "go with your recommendations" on the coordinator's recommendation (2026-12-10),
with one change to C5. The decisions:

| # | Choice | Decision | The other options (not chosen) |
|---|---|---|---|
| C1 | How a run uses the rest of the budget | **Restarts with a new population**, `--gomea-restarts 100000` | one run with an early stop; no stagnation stop |
| C2 | Boolean error transform | **Wrong rows + 1** in the log ratio; the raw values in the report | a sign test on the differences |
| C3 | Budget B | **100,000** | 50,000 |
| C4 | Genotype memo | **On** | off |
| C5 | Size | **maj5 40 pairs** (4 fixtures × seeds 21001–21010), **mux11 12 pairs** (4 fixtures × seeds 21001–21003), **Con 10 pairs** (one fixture per split 81–90); each with its extension | the agent's "S" (12 / 12 / 10); "L" (40 / 40 / 10) |
| C6 | Fixtures of mux11 and Con | **A capture step on the server with phase 1's rule** (above) | earlier runs' final programs; a local capture |
| C7 | Con metric | **Training NMSE** (`first_train_nmse`), with the test NMSE and the gap reported | test NMSE |
| C8 | N = 256 | **Keep** | drop |
| C9 | Restart content | **A new population only** | a new population plus the best so far |

## Estimate (agent, before any smoke)

Cost per scorer call, from earlier runs:

| Problem | CPU-s per evaluation | Source |
|---|---|---|
| maj5 | 0.045–0.06 | phase 1h, 800 runs (0.040–0.046), plus a margin for the memo hits |
| mux11 | 0.05–0.25 | end-to-end mux11 runs: HC 0.035–0.09, GOMEA 0.05–0.33 (phases 1j to 1u, 1ae) |
| Con | 0.02–0.055 | round 19, server: 0.021 at 20,000 and 0.052–0.054 at 100,000 |

At B = 100,000 and the decided sizes (C5), if no run stops early on the target:

| Problem | Runs | CPU per run | CPU-h |
|---|---|---|---|
| maj5 | 240 | 4,500–6,000 s | 300–400 |
| mux11 | 72 | 5,000–25,000 s | 100–500 |
| Con | 60 | 2,000–5,500 s | 33–92 |
| **Total** | **372** | | **about 430–990** |

* Runs that reach the target stop early, so the real cost is lower. mux11 sets the range.
* **Server:** cgroup 64 GB, CPU quota 12, so W = 11 for the Boolean manifests (3,072 MB per run)
  and W = 7 for Con (8,192 MB per run, `resources.py`). Wall time: about 40–95 h, plus the
  extension (maj5: 240 more runs, about 300–400 CPU-h; mux11: 72 more; Con: up to 60 more).
* **Memory:** phase 1h's peak RSS was 368 MB at N = 1,024 (maj5, 132,000 scorer calls, all kept
  in the deme). Round 19's Con peak at 100,000 was 2.8 GB (several demes). One deme of at most
  100,000 programs, with the memo, is expected below those limits.
* **The capture step (C6a):** 2 or more mux11 HC runs and 10 Con HC runs at 20,000 evaluations,
  about 1–3 CPU-h. They run in parallel (11 workers), so the wall time is about the longest HC
  run. Its time limit in the plan is 6 h.

## Implementation (branch `build/round21-on-20`, on top of round 20)

* `--gomea-restarts` (code `523eaf8`; `b8d0709` before the move onto round 20), with tests (`tests/gomea/test_restarts.py`).
* **The capture script** `tools/gomea/round21_fixtures.py`. It runs the HC captures of C6 in
  parallel, applies the rule, checks that each exemplar parses, and writes
  `STATE/round21/fixtures.json` and the stage-1 configuration `STATE/phase1bq`: `spec.json`,
  `bool.json` (maj5, 240 runs), `bool-mux11.json` (72 runs) and `sr.json` (Con, 60 runs). The
  Boolean manifests name the code commit of the checkout (git HEAD). It exits with 1 when the rule
  gives fewer than 4 mux11 fixtures or a split has no Con fixture.
* **The Con exemplar of each split:** the regression runner has a new opt-in manifest key
  `exemplars` ({dataset: {split: exemplar}}). An argv element `{exemplar}` gets the split's
  exemplar. A manifest without the key does not change.
* **`-e <exemplar> -g 1` with the regression runner and `--linear-scaling terms`** (checked by a
  read of the code, and by a test that parses each command line with the real CLI):
  `problem_params` parses `-e` into the exemplars; the table problem uses the first exemplar only
  for the output type; `_regression` gives the exemplars to `metapop_moses_results`;
  `--linear-scaling terms` changes only the score and does not depend on the exemplar. So it
  works. The risk is an exemplar with variable names that the data does not have; the capture
  uses the same data, and the script checks that each exemplar parses.
* **Launcher and orchestrator (opt-in):** `phase_run.sh` also runs stage-1 manifests
  `bool-<name>.json`. A phase step accepts a configuration with `bool.json` and no `sr.json`. A
  choice step can have its own `timeout_s` (default 3,600 s, as before).
* **A Boolean runner with runs that are not ok (review R1 of the round 20 build):** the Boolean
  runner exits 1 when it ended every run but one or more runs are not "ok" (timeout or error).
  `phase_run.sh` then checks the runner's dry run: when the code check passes and every run has
  a summary, it writes the manifest into `<phase>/runs-not-ok.txt` and does not count a failure.
  Every other non-zero exit stays the round 20 F2 failure (`runner-errors.txt`, exit 3 at the
  end). A timeout or error run counts as infinitely bad, as registered.
* **The report** `tools/gomea/round21_report.py`: the per-arm exact values, the primary
  interaction with Holm, S1, S2, S3, the pairing check by digest, and the verdicts. At stage 1 it
  writes the extension configuration `STATE/phase1bq-ext` for each problem with "extend".
* **`configs/gomea/phase1bq/spec.json` and `phase1bq-ext/spec.json`:** a descriptive spec for
  `phase_report.py`, which `phase_run.sh` calls. It has no contrasts; the verdicts come from
  `round21_report.py` only.
* **`tools/server/plan21.json`** (plan `round21`): S0, the capture, phase 1bq, report 1, phase
  1bq-ext, report 2. **The plan goes on after the capture without a stop.** Reasons: the rule is
  fixed before any run and reads no result of round 21; the script fails (so the phase is
  skipped) when it cannot give all fixtures; and the user's rule is one server round in one go.
  The fixtures are in the bundle (`fixtures.json`), so the user can check them after the round.
* The 14 Boolean manifests of rounds 4, 6 and 12 name the new code commit `523eaf8`, so S0's pin
  tests pass.
* Tests: `tests/gomea/test_round21.py` and `tests/server/test_plan21.py`.
* Still to do: the RV16 review, and the push only with a fresh approval from the user.

## Limits and risks

* **Few pairs.** A "tie" at 10 or 12 pairs cannot exclude an effect of phase 1h's size.
* **Restarts change the N = 16 arm the most.** About 200 independent runs inside the budget can
  make N = 16 strong for both FOS. This is the fair comparison at a fixed budget, but it is not
  the "N = 16 deme" of MOSES, which gets about 250 evaluations.
* **Floors.** If most runs reach 0 wrong rows (mux11 from a good exemplar, or maj5 with many
  restarts), the error contrast has many ties. The evaluations to target (S4) then carry the
  information. The fixture rule drops exemplars that are already solved.
* **The mux11 and Con costs per generation at N = 1,024 are not measured.** If B gives fewer than
  about 3 generations at N = 1,024, the N = 1,024 arms learn few linkage models. The report shows
  the generations per arm.
* **Not comparable with phase 1h number by number:** phase 1h had no memo, no restarts and no
  fixed budget.
* **CPU noise between server rounds** can reach 1.6 times (finding 1t). All arms of round 21 run
  in the same round, so the contrasts do not depend on it.
* **Domain independence:** the restarts and the linkage models act on knobs only, so they do not
  depend on the problem type. The ant (action) problem is not in pyMoses yet, so it is out of
  scope for this round.

## Not checked in this draft

* No GOMEA run of the new option on a real problem (the user's rule: no MOSES runs on this
  machine). The tests use the small `pa` -3 problem.
* The cost of mux11 and Con in one frozen deme at N = 1,024.
* The capture script and the plan on the server (no smoke plan; the tests use fake captures).
* The full test suite (only the tests that the change touches ran).

## Amendment A1 (2026-12-10, revised 2026-12-11, before any result)

**Status:** approved by the user. The first version (2026-12-10) used G = exp(HL). The user
replaced it with the rule below on 2026-12-11. No run of round 21 existed at either date.
Origin: review findings F1, R1 and R2 (`agent-reviews/self-build-round21-on-20-2026-12-10.md`).

**Reason (review F1):** G = exp(mean d) over all pairs lets one failed run decide G. A failed run
counts as infinitely bad, so its d is ±infinite and the mean is ±infinite. Example: 39 of 40 maj5
pairs grow, and one LT-B-N1024 run reaches the wall cap. Then G = 1e304 and the verdict is
"shrinks". The same defect is in S1 and S3.

**History: the HL rule (commit `75a530e`, 2026-12-10), replaced before any result.** The first
version of A1 set G = exp(HL), with HL the Hodges-Lehmann estimate of d (the median of all
Walsh averages, failed runs included). A re-review found two defects:

* **R1:** near the median edge, half of the Walsh averages contain a failed run. Then HL is
  about ±1e12 / 4 but under the "not finite" limit. The report crashed (OverflowError in exp),
  or G = 0.0 and the verdict came from failed runs. Example: n = 20 pairs, 6 with a failed run.
* **R2:** with about 71 % or more tied pairs, HL = 0 and no verdict is possible, whatever p is.
  Phase 1h had 68 % ties. This is the reason that the pre-registration used the mean, not the
  median (see "Effect size", above).

So the user dropped HL on 2026-12-11. The code and the report have no HL column.

**The rule (2026-12-11; for the primary contrasts, S1 and S3):**

1. The test does not change. The paired Wilcoxon signed-rank test keeps "a failed run is
   infinitely bad"; the ranks give it the most extreme rank.
2. G = exp(mean d) over the finished pairs only. A finished pair is a pair in which all runs of
   the contrast finished (both sides finite). No exp is applied to a failed-run value.
3. A verdict ("grows", "shrinks"; S1 "LT-B better", "LT-B worse") needs all three: Holm p <
   0.025; G ≤ 0.9 or G ≥ 1.111; and the sign of mean d (finished pairs) is equal to the
   direction of the signed-rank statistic (the sign of W+ − W−). If the signs are different, the
   verdict is "tie".
4. The verdict is "undecided", with a note, when more than 25 % of the pairs have a failed run on
   at least one side, or when no pair finished on both sides. Exactly 25 % is not "undecided".
5. The report gives the failed runs of each arm and the number of finished pairs next to each
   verdict.

**The band:** before A1 the pre-registration said "shrinks: G ≥ 1.1". A1 changed it to G ≥ 1.111
(= 1/0.9), so that the band is symmetric in log with "grows: G ≤ 0.9".

The extension rule (Holm p in [0.025, 0.25)) does not change. S3 stays descriptive (no
verdict); its G is also exp(mean d) over the finished pairs, with the same note.

**Implementation:** `tools/gomea/round21_report.py` (`effect`, `direction`, `rule`; the columns
`finished_pairs`, `failed_pairs`, `mean_d_finished`, `G`, `sign`, `failed_runs` and `note`;
`verdict.json` keys `primary_finished_pairs` and `secondary_S1_finished_pairs`). In the code, a
failed side is ±1e12 in d; only the signed-rank test uses it. Tests: `tests/gomea/test_round21.py`
(39 of 40 with one failed run gives "grows"; the R1 cases give "undecided" and no crash; the R2
case with 29 of 40 ties gives "grows"; 10 of 40 failed is not "undecided", 11 of 40 is; no
finished pair gives "undecided"; a sign mismatch gives "tie"; G = 1.105 gives "tie").
