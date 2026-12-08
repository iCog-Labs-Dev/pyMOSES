# Server round 19: pre-registration (2026-12-07)

**Status:** approved by the user on 2026-12-07: "approved, go ahead and build it"
(`APPROVALS.md`). The agent wrote the details; the user chose the arms, the scale and the tolerance
arms. Built on 2026-12-08 (branch `build/round19`; code commit `8c479b2`), with amendment A1 (below).

**The user's request (2026-12-07):** "Next should be the idea we didn't test yet under the numeral
heading 3. We test how to make new contin values during a deme, as HC does, or use a larger start
population." Then, from the agent's options: the arms TLS-STEP and TLS-MUT, a server round directly
(no local check first), and TLS-MUT on the deme best only. Then (2026-12-07): two more arms with a
tolerance rule ("accept as long as the improvement is with in the minimum improvement treshold just
like the hill climber does for both arms"), with the tolerance rule and 20,000 only chosen from the
agent's options.

**Origin of the ideas:**

| Item | Origin |
|---|---|
| New contin values during a deme, as HC does | The user (D1b plan, 2026-11-26; chosen 2026-12-07) |
| TLS-STEP: HC's one-step contin move on the deme best | Agent design, chosen by the user (2026-12-07) |
| TLS-MUT: the existing `--const-opt mutate`, on the deme best only | Agent proposal; "deme best only" chosen by the user (2026-12-07) |
| A server round directly, both budgets | The user (2026-12-07) |
| The trigger, the budget cap, the contrasts and the estimate | Agent-written |
| The tolerance arms TLS-STEP-TOL and TLS-MUT-TOL, 20,000 only | The user (2026-12-07); the tolerance of 0.01 % comes from HC's minimum improvement for regression (`bscores.py`, `contin_bscore::min_improv`, −1e-4) |
| The larger start population (TLS-POP) | The user's idea; not chosen for this round |

## Why

* **GOMEA only copies constants** (`--gomea-contin copy`). The start population gives each constant
  only c and c ± 1 (D1, `BACKLOG.md` 15.4). So a deme cannot reach a constant that is not in its
  start population.
* **HC makes new values.** After each center move, HC's next neighbourhood goes one level deeper on
  the contin path (`generate_contin_neighbor`). HC-TLS uses about 24 demes per run at 20,000
  evaluations; BASE-TLS uses about 3 (round 18).
* **D1b (Yacht, local):** a wide contin start gives far values (45 % of the live genes at path
  length 2 to 5), but not values nearer to the local optimum (the LM probe still gains 34 %). So
  more values at the start are not enough. The values must move toward the optimum during the
  deme.
* **Earlier tests of new values during a deme:** LM on each new deme best (BASE-LME, round 12:
  0.929, tie) and RV-GOMEA generations on the constants (T3.2, round 16: ties). Both used LM-VAL or
  RV, not HC's step. `--const-opt mutate` exists in the code but has no recorded result, and the
  code refuses it with `--linear-scaling terms` (round 12 rule).

**Questions:**

1. Does HC's one-step contin move on the deme best (TLS-STEP) lower the test error of BASE-TLS? At
   20,000 and at 100,000 evaluations.
2. Does a Gaussian change of the constants of the deme best (TLS-MUT) lower the test error of
   BASE-TLS? At both budgets.
3. What do the two moves cost in size and CPU, and do they move the constants toward the optimum?
4. At 20,000: does a tolerance rule (a move may lose up to 0.01 % of the score) help either move?

## The two moves (facts from the code and the new rules)

* **The trigger (the same for all arms):** the hook of `--const-opt-during elite`
  (`optimizer.py`, `_elite_tuner`, round 12). It gets each GOM offspring. It acts only when the
  offspring is a new deme best (the deme's best under the MOSES score strictly improved since the
  last call). Else it returns the offspring unchanged.
* **TLS-STEP (new code, not a port):** a first-improvement walk on the new deme best.
  * Moves: for each active contin gene with a code that is not 0, the contin neighbours at
    distance 1 of the classic neighbourhood (`generate_contin_neighbor`, all its encodings).
  * Zero genes (an absent term) stay out: a step from 0 adds a term, so it changes the structure.
  * Order: genes in a random order from a separate random stream, so the GOM stream does not change.
  * A move is kept if the score is strictly better under the deme's comparator (the penalty ratio
    0.125), as HC moves its center. After a kept move, the walk starts again from the new genotype.
  * The walk ends when a full pass keeps no move, or at the budget cap.
* **TLS-MUT (existing code, two changes):** the `--const-opt mutate` pass (one Gaussian change
  c + N(0, σ), σ = max(0.1 |c|, 0.1), to each active constant in turn, kept if not worse), with:
  * the pass only on the new deme best (the elite trigger), not on each offspring;
  * `--linear-scaling terms` allowed. A test must show that the per-term weights are fitted again
    for each mutated program (the scorer's rule), as for any other evaluation.
* **The tolerance rule (TLS-STEP-TOL and TLS-MUT-TOL):** a move is kept if the new score is at
  least the current score − 10⁻⁴ × |current score| (under the deme's comparator). The 10⁻⁴ is the
  size of HC's minimum improvement for regression, but HC uses it the other way (HC moves only on a
  gain larger than 0.01 %). The walk keeps its best genotype so far and returns it, so the deme best
  never gets worse. TLS-STEP-TOL does not visit a genotype twice in one walk.
* **The budget cap (all arms):** in each deme, a move runs only while the move evaluations of that
  deme are at most 10 % of all the evaluations of that deme so far. Every move evaluation counts
  against the run budget, and the deme cap and stall rules apply.
* **Write-back:** the kept genotype replaces the offspring in the population and is marked `keep`
  (`--gomea-deme-store accepted`), as LM does with `elite`. TLS-STEP uses legal path codes only;
  TLS-MUT uses free contin values (`register_contin_value`).
* **Records:** per run, the move calls, the attempts, the kept moves and the move evaluations (as
  the `elite` counters). TLS-STEP also records the path length of the kept moves.

## Amendment A1 (2026-12-08, before any server run)

**Origin:** the agent, found in the build; the RV16 build review (F1) asked for this record. The
user approved the agent's recommendation (2026-12-08): "Go with thought recommendation".

* **The value-0 rule (replaces "a code that is not 0").** The text above selects the STEP genes
  by code ≠ 0. Code 0 is the exemplar's value, not the value 0. So that text moved zero
  coefficients and left real constants at code 0 alone. The intent was "a move changes
  constants, not structure". The build uses the decoded value:
  * STEP moves each active contin gene with a legal path code whose decoded value is not 0. A
    constant at code 0 with a value that is not 0 is moved. A neighbour whose value is 0 is not
    tried.
  * MUT (a third change to the existing code) skips a gene whose value is 0, and does not try a
    new value of exactly 0 (as LM with `elite`, which tunes only the constants that are not 0).
* **The mechanism check is deferred to a local step after the round** (RV16 F2). The probe
  (`tools/gomea/d1_grid_report.py`, part b) needs the field `best_genes` of each deme's "end"
  event, which only runs with `--gomea-log-best-genes 1` write. The server arms and the round 16
  partners do not set it. So the check re-runs, locally, 10 runs per arm (BASE-TLS and the four
  20,000 arms) on Yac, Tow and EnH at 20,000 with that flag added, on splits 81–90, after the
  bundle comes back. It stays descriptive and cannot change a verdict.
* **The local smoke ran before the push** (2026-12-07): 12 of 12 runs ok, full budgets, kept moves
  in each run, the highest per-deme move share 0.099, peak RSS at most 29 % of its limit. The NMSE
  was not read.

## Rules

* As in rounds 16 to 18: one phase, the 7 data sets, splits 81–90, `-m` 20,000 or 100,000, Dow at
  20,000 only and out of every verdict. W from `resources.py`. Needs the 64 GB pod.
* **Arms:** the round 16 BASE-TLS argv (`configs/gomea/phase1bk/sr.json`) plus one flag each. The
  flag names come with the build (for example `--const-opt-during step` and
  `--const-opt-during mutate`).
* **Pairing:** each run pairs with the round 16 BASE-TLS run of the same data set, split and budget
  (`../gomea-results/phase1bk/`).
* **Statistics:** as in rounds 12 to 18: failed runs count as infinitely bad; paired Wilcoxon on
  log(A / B), two-sided, Holm in each family, α = 0.025; "better" or "worse" also needs a ratio at
  least 10 % from 1. Size: the node count plus `n_terms`. Dow is out.
* S0: full pytest and the reproducibility check; not a gate. Before the round, the user clears
  `/tmp/pytest-of-jovyan` on the server.

## Arms (400 new runs)

| Arm | Budget | Change from BASE-TLS | Runs |
|---|---|---|---|
| **TLS-STEP** | 20,000 | the one-step contin walk on each new deme best | 70 |
| **TLS-STEP-100K** | 100,000 | the same | 60 (no Dow) |
| **TLS-MUT** | 20,000 | the Gaussian pass on each new deme best | 70 |
| **TLS-MUT-100K** | 100,000 | the same | 60 (no Dow) |
| **TLS-STEP-TOL** | 20,000 | TLS-STEP with the tolerance rule | 70 |
| **TLS-MUT-TOL** | 20,000 | TLS-MUT with the tolerance rule | 70 |

## Contrasts (60 pairs each)

* **Primary (4), Holm across the 4:** TLS-STEP against BASE-TLS on test NMSE (20,000), the same at
  100,000; TLS-MUT against BASE-TLS on test NMSE (20,000), the same at 100,000.
* **Tolerance (one family, Holm across 2):** TLS-STEP-TOL against BASE-TLS and TLS-MUT-TOL against
  BASE-TLS on test NMSE (20,000). This family cannot change a primary verdict.
* **Secondary (one family):** each arm against BASE-TLS on training NMSE, size and CPU, at both
  budgets; TLS-STEP against TLS-MUT on test NMSE at both budgets; each tolerance arm against its strict arm
  on test NMSE, size and CPU (20,000).
* **Descriptive:** per data set; Dow at 20,000; the train–test gap; demes and generations per run;
  the best-so-far training error; the move records (share of the budget, kept moves, path length).
* **Mechanism check (descriptive):** the D1 probe on the final models of 10 runs per arm (Yac, Tow
  and EnH, the data sets where D1 found that constants cost accuracy): the gain of a local LM on
  the constants. A move that works should leave a smaller LM gain than BASE-TLS.

## What the agent proposes after the round (the user decides)

* **An arm "A better" at one or both budgets:** it becomes a candidate for the reference, under the
  reference rule of round 14 (a confirmation on fresh splits first).
* **Both arms tie, and the mechanism check shows smaller LM gains:** the constants are nearer to the
  optimum, but this does not lower the test error. The constants are then not the limit of BASE-TLS.
* **Both arms tie, and the LM gains do not change:** the moves are too weak at this budget share.
  Next: the larger start population (TLS-POP), or a larger share.
* **An arm "A worse":** stop that move.
* **A tolerance arm "A better" at 20,000:** run it at 100,000 in a later round before any decision.
  A tolerance arm that ties while its strict arm ties: keep the strict rule (it is simpler).
* No automatic adoption. Each verdict comes with size, CPU and the train–test gap.

## Implementation (by subagents, in a separate clone, after approval)

* The two moves and the tolerance rule behind new opt-in flags (a default run does not change), with tests:
  * a default run gives the same output as before;
  * TLS-STEP keeps only strict improvements, uses only legal path codes and leaves zero genes;
  * TLS-MUT with `--linear-scaling terms` fits the per-term weights again for each trial;
  * the 10 % cap holds in each deme;
  * the tolerance rule keeps a move that loses at most 0.01 %, never returns a genotype worse than
    the start, and the STEP walk visits no genotype twice;
  * the GOM random stream does not change.
* `configs/gomea/phase1bo/` (the run lists, `spec.json` with the round 16 partners),
  `plan19.json` (and `plan19b.json` if needed), the smoke plans, tests, the SERVER-RUN section.
* Then: the full test suite, a local smoke (not a gate on NMSE), the RV16 review, and the push only
  with a fresh approval.

## Local smoke (a gate, not a selection)

* Con and Yac, old split 1, both budgets, all four arms (the tolerance arms at 20,000 only). Do not read the NMSE.
* Gate: every run ends ok; every run uses its full budget; the move records show kept moves; the
  move evaluations stay at most 10 % in each deme; peak RSS at most 50 % of its limit.

## Memory and time (agent estimate, before the smoke)

* Limits: the round 16 BASE-TLS limits (20,000: 5,120 MB; 100,000 and Dow: 8,192 MB; wall cap
  36,000 s). Round 16 BASE-TLS peaks: 1,379 MB, 3,814 MB and 551 MB.
* Round 16 BASE-TLS CPU: 10.5 CPU-h (20,000 without Dow), about 1.0 CPU-h (Dow), 126.3 CPU-h
  (100,000). The moves use at most 10 % of the evaluations, but a move evaluation can cost more than
  a GOM evaluation (a new program for each trial). Estimate: 1.0–1.3 times BASE-TLS per arm.
* **The round: about 300–390 CPU-h, about 45–60 h with W 11 and 7** (the 100,000 list sets the
  time). The round 18 restart shows that a pod with less memory can make this much longer.

## Limits

* The partners ran in round 16, on the same machine and code base, but at another time. CPU noise
  between rounds can reach 1.6 times (finding 1t).
* The cap of 10 % and the trigger (new deme best only) are agent choices, not tuned.
* The tolerance arms run at 20,000 only, so they cannot answer the questions at 100,000.
* No local check of the effect runs before the server round (the user's choice).
