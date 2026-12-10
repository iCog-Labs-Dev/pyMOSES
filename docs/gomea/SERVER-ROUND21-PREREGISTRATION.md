# Server round 21 (level A): pre-registration DRAFT (2026-12-10)

**Status: draft, not approved.** Nothing of this round has run. The open choices C1 to C9 (below)
are the user's. The agent's recommendation is marked for each choice. Phase `phase1bq`, plan
`round21`. (Round 20 uses `round20`, `round20b`, `round20c` and `phase1bp`, on another branch.)

**The user's question (2026-12-10):** "Can we see if larger population increases the accuracy of
linkage learning? How can we test that theory fairly now?" The user then approved the
coordinator's proposal as "write the level A pre-registration draft".

**Origin of the parts:**

| Part | Origin |
|---|---|
| The question: does a larger population make linkage learning better? | The user (2026-12-10) |
| Level A: one frozen deme, LT-B against RT, N = 16, 256 and 1,024, a fixed budget, the interaction contrast, the decision rule for level B | The coordinator's proposal, approved by the user for this draft (2026-12-10) |
| Restarts with a new population to use the full budget (`--gomea-restarts`) | Agent design (from GP-GOMEA, which starts again with a new population); built opt-in, not yet chosen (C1) |
| The error transform, the fixtures of mux11 and Con, the sizes, the estimate | Agent-written (C2 to C9) |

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
* **New, opt-in: `--gomea-restarts R`** (commit `b8d0709`, `tests/gomea/test_restarts.py`, 11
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
  --gomea-restarts 100000 --gomea-trace 1 -m B -r <seed>`. The flags of the memo and the
  restarts depend on C1 and C4. The runner adds `--gomea-log`.
* **Regression argv (Con):** the round 16 BASE-TLS argv (`configs/gomea/phase1bk/sr.json`)
  with `--gomea-pop-size dynamic --hc-fraction-of-nn 0.05` replaced by `--gomea-pop-size N`,
  `--gomea-fos lt-b|rt`, plus `-e <exemplar> -g 1` and `--gomea-restarts 100000`. BASE-TLS
  already has the memo, `--gomea-trace 1`, `--linear-scaling terms` and PEN125.
* **One difference per contrast:** the FOS (in S1 and S2) or N (in the primary interaction).
  R = 100,000 is a limit that no run can reach before the budget ends; it is not a tuned value.

### Problems, fixtures and seeds

| Problem | Fixtures | Seeds or splits | Pairs per cell | Extension |
|---|---|---|---|---|
| maj5 | phase 1h's `maj5-x0` to `x3` (`configs/gomea/phase1/frozen_fixtures.json`) | 21001–21003 | 12 | seeds 21004–21006 (12 more) |
| mux11 | 4 new fixtures (C6) | 21001–21003 | 12 | seeds 21004–21006 (12 more) |
| Con | 1 new fixture per split (C6) | splits 81–90 (the runner's seed is the split) | 10 | the second fixture of each split (10 more) |

* **A pair** is (fixture, seed) for Boolean and (split) for Con. Every arm of a pair has the same
  fixture and seed, so at each N the two FOS start from the same population.
* **Why 12 and not 10 Boolean pairs:** 3 seeds for each of the 4 fixtures keeps the fixtures
  balanced. The project rule is 10, then 10 more (C5 gives the larger option).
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
    seed 900 + split (981–990). Take index 2 (else the last). The second fixture (the extension)
    is index 6 (else the last but one).
  * The capture runs on the server as the first step of the plan, because this machine runs no
    MOSES search. It reads no result of round 21.
* **Seeds 21001–21006** are not in any other manifest (checked with `grep` on `configs/gomea`).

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
* **Con error e:** the training NMSE of the final program (C7; the alternative is the test
  NMSE). It is above 0, so no pseudo-count.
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
* **Effect size:** the geometric mean ratio G = exp(mean d_i). The mean is used, not the median,
  because many Boolean pairs tie (phase 1h: 109 of 160 at N = 1,024), so the median of d is
  often 0.
* **Verdict per problem:**
  * **"grows":** Holm p < 0.025 and G ≤ 0.9 (LT-B's relative advantage at N = 1,024 is at least
    10 % larger than at N = 16).
  * **"shrinks":** Holm p < 0.025 and G ≥ 1.1.
  * **"tie":** all other results.
  * **Extension (one time, that problem only):** Holm p in [0.025, 0.25). Then the stage 2 test
    uses all pairs of that problem, with the same Holm family.
* **Power check:** the lowest two-sided p is 2/2^12 = 0.00049 (12 pairs) and 2/2^10 = 0.00195
  (10 pairs). Times 3 (Holm) both are below 0.025. With so few pairs, a "tie" means "no growth
  shown". It does not mean "no growth": phase 1h needed 160 pairs to show a mean of −0.13 rows.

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

## Open choices for the user

| # | Choice | Options | Agent recommendation |
|---|---|---|---|
| C1 | How a run uses the rest of the budget | (a) restarts with a new population, `--gomea-restarts` (built, opt-in); (b) one run, stop allowed, report the evaluations used (no code; N = 16 uses about 1 % of the budget, so the confound stays); (c) no stagnation stop (`--gomea-stall-gens` and `--gomea-max-gens` very large; no code; converged populations still stop, and a stagnant population uses the budget without new linkage samples) | **(a):** the budget is really equal, and each restart learns linkage again from a new sample |
| C2 | Boolean error transform | (a) wrong rows + 1 in the log ratio; (b) a sign test on the differences of the differences (no transform, less power) | **(a)**, with the raw differences in the report |
| C3 | Budget B | 100,000 (the coordinator's value; about two full N = 1,024 runs on maj5); 50,000 (about one run; half the CPU) | **100,000** |
| C4 | Genotype memo | on (the current base; B counts distinct programs); off (as phase 1h; repeats are charged) | **on**. The CPU per budget is about the same; the arms get more distinct search per budget |
| C5 | Size | S: 12 / 12 / 10 pairs (204 runs); L: 10 seeds per fixture, 40 / 40 / 10 pairs (540 runs, about 2.6 times the CPU) | **S**, with the extension |
| C6 | Fixtures of mux11 and Con | (a) a capture step on the server with phase 1's rule (above); (b) the final programs of earlier runs (Con: round 16 BASE-TLS, splits 81–90; mux11: unsolved HC runs), no capture; (c) a one-time local capture (needs a waiver of the user's rule "no MOSES runs on this machine") | **(a)**: the same rule as the maj5 fixtures, and mid-search exemplars leave room for the search |
| C7 | Con metric | training NMSE (what the search optimizes; linkage acts there); test NMSE (the usual primary of regression rounds) | **training NMSE**, with test NMSE and the gap reported |
| C8 | N = 256 | keep (the trend of the gain with N); drop (the primary needs only 16 and 1,024; one third less CPU) | **keep** |
| C9 | Restart content | (a) a new population only (built); (b) a new population plus the best so far | **(a)**: independent restarts; the deme keeps every evaluated program, so MOSES still sees the best |

## Estimate (agent, before any smoke)

Cost per scorer call, from earlier runs:

| Problem | CPU-s per evaluation | Source |
|---|---|---|
| maj5 | 0.045–0.06 | phase 1h, 800 runs (0.040–0.046), plus a margin for the memo hits |
| mux11 | 0.05–0.25 | end-to-end mux11 runs: HC 0.035–0.09, GOMEA 0.05–0.33 (phases 1j to 1u, 1ae) |
| Con | 0.02–0.055 | round 19, server: 0.021 at 20,000 and 0.052–0.054 at 100,000 |

At B = 100,000 and size S, if no run stops early on the target:

| Problem | Runs | CPU per run | CPU-h |
|---|---|---|---|
| maj5 | 72 | 4,500–6,000 s | 90–120 |
| mux11 | 72 | 5,000–25,000 s | 100–500 |
| Con | 60 | 2,000–5,500 s | 33–92 |
| **Total** | **204** | | **about 220–710** |

* Runs that reach the target stop early, so the real cost is lower. mux11 sets the range.
* **Server:** cgroup 64 GB, CPU quota 12, so W = 11 for the Boolean manifests (3,072 MB per run)
  and W = 7 for Con (8,192 MB per run, `resources.py`). Wall time: about 20–65 h, plus the
  extension (up to about 50 % more).
* **Memory:** phase 1h's peak RSS was 368 MB at N = 1,024 (maj5, 132,000 scorer calls, all kept
  in the deme). Round 19's Con peak at 100,000 was 2.8 GB (several demes). One deme of at most
  100,000 programs, with the memo, is expected below those limits.
* **The capture step (C6a):** 2 or more mux11 HC runs and 10 Con HC runs at 20,000 evaluations,
  about 1–3 CPU-h.

## Implementation (after approval, by subagents in a separate clone)

Done in this draft (branch `build/round21-linkage-n`):

* `--gomea-restarts` (code `b8d0709`), with tests.
* `configs/gomea/phase1bq/bool.json` (maj5 only, 72 runs, seeds 21001–21003, B = 100,000, code
  commit `b8d0709`) and `bool-ext-maj5.json` (seeds 21004–21006). The runner's dry run lists 72
  runs and the code check passes. These manifests follow the recommended choices; a different
  choice changes them.

Still to build after approval (the choices change it):

* The capture script (C6) and the manifest writer: it adds the mux11 tasks to `bool.json` (and
  `bool-ext-mux11.json`), and writes the Con manifests into the state directory.
* The Con exemplar per split: the regression runner takes one argv per arm. Either one manifest
  per split, or a new placeholder `{exemplar}` in the arm argv with an `exemplars` key per
  (dataset, split) (opt-in, with tests).
* `configs/gomea/phase1bq/spec.json`, a report `tools/gomea/round21_report.py` (the interaction,
  the Holm families, the pairing check by digest, the tables above), `tools/server/plan21.json`,
  its test, and the SERVER-RUN section.
* Then: the RV16 review, and the push only with a fresh approval from the user.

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
* That `-e <exemplar> -g 1` works with the regression runner and `--linear-scaling terms`.
* The full test suite (only the tests that the change touches ran).
