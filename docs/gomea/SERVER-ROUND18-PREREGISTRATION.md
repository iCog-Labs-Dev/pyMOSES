# Server round 18: pre-registration (2026-12-01)

**Status:** approved by the user on 2026-12-01: "approved, run both budgets use subagent for your
building." (`APPROVALS.md`). The agent wrote the details; the user approved them as a whole and chose
both budgets (20,000 and 100,000). Not built yet.

**The user's request (2026-12-01):** "I would like us to set up the HC-TLS again with the penality
included".

**Origin of the ideas:**

| Item | Origin |
|---|---|
| HC-TLS with the complexity penalty of BASE-TLS | The user (2026-12-01) |
| Both budgets (20,000 and 100,000) | The user (2026-12-01), from the agent's two options |
| The route (`-a hc-capped` with no cap and `--gomea-accept-complexity-ratio 0.125`), the questions, the contrasts, the estimate | Agent-written, approved as a whole |

## Why

* **Round 17** (`SERVER-ROUND17-FINDINGS.md`): with the same per-term fit, HC-TLS ties BASE-TLS on
  test error (BASE-TLS against HC-TLS 1.083 at 20,000 and 0.988 at 100,000). But HC-TLS makes
  larger programs (BASE-TLS against HC-TLS: size 0.543 and 0.664) and uses more CPU (0.418 and
  0.378).
* BASE-TLS has a complexity penalty in GOMEA's acceptance (`--gomea-accept-complexity-ratio
  0.125`). HC-TLS has none (finding 1t). So round 17 compared the two searches with different size
  pressure.

**Questions:**

1. With the same penalty, does HC-TLS still tie BASE-TLS on test error? At 20,000 and at 100,000.
2. With the same penalty, are the programs of HC-TLS as small as those of BASE-TLS?
3. What does the penalty change in HC-TLS (test error, size, CPU)?

## The penalty in HC (facts from the code)

* `-a hc-capped` (`pymoses/gomea/capped_hc.py`) is the MOSES hill climber with an optional deme
  cap. With `--gomea-accept-complexity-ratio R`, it sets `hill_climbing.accept_key` to
  raw − complexity / R. HC then uses this key in place of the penalized score to choose the best
  neighbour of each step (`hill_climbing.py:1344`). So the climb moves only when raw −
  complexity / R improves.
* This is the rule of GOMEA's acceptance in BASE-TLS (`optimizer.py`, `accept_worse`). In both
  arms, MOSES's own merge and exemplar choice do not change (the composite score, `-z` 3.5).
* With no `--gomea-max-evals-per-deme` and no `--gomea-deme-share`, `-a hc-capped` has no cap.
* `-a hc` does not read the penalty flag. So the route needs no change to the search code.
* **Probe (agent, 2026-12-01, not a gate):** HC-TLS flags, Con and Yac, old split 1, 2,000
  evaluations. With no penalty, `-a hc-capped` with no cap gives the same run as `-a hc` (the same
  final program, score and evaluations on both data sets). With R = 0.125, the final programs
  differ.

## Rules

* As in round 17: one phase (1bm), the 7 data sets, splits 81–90, `-m` 20,000 or 100,000, Dow at
  20,000 only and out of every verdict. W from `resources.py`. Two plans that chain if the pilot
  estimate is over 20 h.
* **Pairing:** each run pairs with the round 16 BASE-TLS run and the round 17 HC-TLS run of the same
  data set, split and budget. The report reads `../gomea-results/phase1bk/` and
  `../gomea-results/phase1bl/` beside its own.
* **Statistics:** as in rounds 12 to 17: failed runs count as infinitely bad; paired Wilcoxon on
  log(A / B), two-sided, Holm in each family, α = 0.025; "better" or "worse" also needs a ratio at
  least 10 % from 1. Size: the node count plus `n_terms`.
* S0: full pytest and the reproducibility check; not a gate.

## Arm (130 new runs)

| Arm | Budget | Flags | Runs |
|---|---|---|---|
| **HC-TLS-PEN** | 20,000 | `-a hc-capped --knob-probe-baseline reduced --linear-scaling terms --const-opt none --gomea-accept-complexity-ratio 0.125` | 70 |
| **HC-TLS-PEN-100K** | 100,000 | the same | 60 (no Dow) |

No deme cap (the user's rule for HC, 2026-11-26).

## Contrasts (60 pairs each)

* **Primary (4), Holm across the 4:** BASE-TLS against HC-TLS-PEN on test NMSE (Q1, 20,000), the
  same at 100,000; BASE-TLS against HC-TLS-PEN on size (Q2, 20,000), the same at 100,000.
* **Secondary (one family):** HC-TLS-PEN against HC-TLS on test NMSE, size and CPU, at both budgets
  (Q3); BASE-TLS against HC-TLS-PEN on training NMSE and CPU, at both budgets.
* **Descriptive:** per data set; Dow at 20,000; the train–test gap; the best-so-far training error
  at deme resolution; demes per run; the `terms` record.

## What the agent proposes after the round (the user decides)

* **Q1 tie and Q2 tie (or HC-TLS-PEN smaller):** with the same fit and the same penalty, GOMEA has
  no advantage in accuracy or size. Only the CPU stays to compare.
* **Q1 tie and Q2 "A better":** GOMEA makes smaller programs at the same accuracy, also under the
  same penalty.
* **Q1 "A worse":** HC-TLS-PEN becomes a candidate for the reference, under the reference rule of
  round 14.
* No automatic adoption. Each verdict comes with size, CPU and the train–test gap.

## Implementation (by subagents, in a separate clone, after approval)

* The runner's progress hook (`hc_anytime`, `tools/gomea/hc_progress.py`) accepts only `-a hc`.
  Change: accept `-a hc-capped` too (one expansion is one deme there as well), with tests. The
  hook only reads, so the runs do not change.
* `configs/gomea/phase1bm/` (the run lists, `spec.json` with the round 16 and round 17 partners),
  `plan18.json` (and `plan18b.json` if needed), the smoke plans, tests, the SERVER-RUN section.
* An identity test: `-a hc-capped` with no cap and no penalty gives the same output as `-a hc`.
* Then: the full test suite, the local pilot, the RV16 review, and the push only with a fresh
  approval.

## Local pilot (a gate, not a selection)

* Con and Yac, old split 1, both budgets; Tow at 100,000 (the memory and time probe). Do not read
  the NMSE.
* Gate: every run ends ok; peak RSS at most 50 % of its limit; every run uses its full budget; the
  final model uses the per-term fit.

## Memory and time (agent estimate, before the pilot)

* Round 17 HC-TLS peaks: 1,271 MB at 20,000 (limit 4,096 MB), 3,840 MB at 100,000 (limit 6,553 MB),
  3,640 MB on Dow (limit 8,192 MB). The same limits and W (11, 9, 7), and the wall cap of
  72,000 s for the 100,000 list.
* Round 17 HC-TLS CPU: 22.8 CPU-h (20,000), 282.1 CPU-h (100,000), 5.0 CPU-h (Dow). The penalty
  can make the programs smaller and the runs cheaper, but the pilot must show it. **Upper estimate:
  about 310 CPU-h, about 36 h in two plans** (100,000 list 31 h at W 9).
* **Cheaper option for the user:** 20,000 only (70 runs, about 28 CPU-h, about 4 h). It answers Q1
  to Q3 at 20,000 only.

## Limits

* The partners ran in rounds 16 and 17 (same machine and code).
* The penalty acts in HC's step choice and in GOMEA's acceptance. These are the same rule, but in
  different searches.
* Dow is out of every verdict.
