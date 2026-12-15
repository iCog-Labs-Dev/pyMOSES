# Server round 22b (level B for maj5): pre-registration (2026-12-15)

**Status: DRAFT, not approved. Do not start.** The configs and the plan use the agent's
recommended defaults for the decisions D1 to D9 (below). The user decides each one.

Phase `phase1bs`, plan `round22b` (`tools/server/plan22b.json`, state `server-run22b/`). Branch
`build/round22-rt`. `round22` chains to `round22b` (`"then": "round22b"`). The guard
`plan-done:round22` stops a start while round 22 is not `DONE`.

**The user's request (2026-12-15):** "Add the Level B for the maj5 in the next rounds of
execution."

**Origin of the parts:**

| Part | Origin |
|---|---|
| Level B for maj5 in the next rounds | The user (2026-12-15) |
| Level B as "the full MOSES loop with larger demes" | Round 21 pre-registration, "Decision rule (level B)" (the coordinator's proposal, approved 2026-12-10) |
| A second plan after round 22, its guard and its chain | The coordinator (2026-12-15) |
| The design: arms, budget, seeds, metric, verdict rule, report, estimate (D1 to D9) | Agent proposal |

## Why

* **Round 21 (level A, one frozen deme, 100,000 evaluations, maj5 4 fixtures × 10 seeds):**
  * the interaction "grows": G 0.737, Holm p 0.005 (19 lower, 15 ties, 6 higher of 40 pairs);
  * LT-B against RT at N = 1,024: G 0.832, p 0.018 (Holm p 0.163 in its family of 9): "tie";
    solved 26 of 40 (LT-B) against 16 of 40 (RT);
  * at N = 16: G 1.129 (LT-B a little worse than RT; "tie"); solved 10 against 17;
  * mux11 and Con: "tie". So the round 21 rule proposes level B for maj5 only.
  * Results: `pyMoses-suite-tmp/round21/server/b21/gomea-results/server-run21/round21-report-stage2/`.
* **Level A used one frozen deme.** The full MOSES loop is different: the exemplar changes from
  deme to deme, the representation is built for each deme, and the budget is shared by the
  demes. At N = 1,024 a deme costs much more, so a run has fewer demes.
* **Earlier full-loop results on maj5 (phase 1, 20,000 evaluations, N = 16):** HC solved 20 of
  30, LT-B 6 of 30, UNI 19 of 30, RT 3 of 30 (RT against LT-B: not significant).

**Questions:**

1. In the full MOSES loop on maj5, does the advantage of LT-B over RT at N = 1,024 against
   N = 16 still grow (the level A interaction)?
2. At N = 1,024 in the full loop, is LT-B better than RT?
3. How do N and the FOS change the solved runs, the evaluations to target, the demes per run
   and the CPU?

## Design (recommended defaults; see the decisions)

* **Arms (6):** LTB-N16, RT-N16, LTB-N256, RT-N256, LTB-N1024, RT-N1024.
* **Argv:** the round 12 Boolean base (`configs/gomea/phase1bg/bool.json`, arms LTB and RT) with
  `--gomea-pop-size N` in place of `--gomea-pop-size dynamic --hc-fraction-of-nn 0.05`, plus
  `--gomea-trace 1`:

      -l WARN -H maj -k 5 -a gomea --gomea-fos lt-b|rt --gomea-pop-size N
      --gomea-skip-inactive 0 --gomea-max-evals-per-deme 0 --gomea-genotype-memo 1
      --knob-probe-baseline reduced --gomea-trace 1 -m 100000 -r SEED

  The runner adds `--gomea-log`. No `-e`, no `-g 1` and no `--gomea-restarts`: this is the full
  loop. LT-B and RT of the same N differ in the FOS value only (a test checks this).
* **Budget:** `-m 100000` evaluations (the level A budget), no time limit, wall cap 43,200 s.
* **Seeds:** 22001–22040 (40 pairs). No other manifest uses them (a test checks this). A pair is
  one seed: the 6 arms of a seed start from the same MOSES seed.
* **Manifest:** `configs/gomea/phase1bs/bool.json` (240 runs; code commit `523eaf8`, as the 14
  other Boolean manifests; this branch does not change `pymoses`).

## Metric and verdict rule (the round 21 rule with amendment A1)

* **Error e:** the wrong rows of the best program of the run (of 32); ẽ = e + 1.
* **P1, the interaction (as round 21):** d = log(ẽ(LTB-N1024) / ẽ(RT-N1024)) −
  log(ẽ(LTB-N16) / ẽ(RT-N16)) per seed. Verdicts "grows", "shrinks", "tie", "undecided".
* **P2, LT-B against RT at N = 1,024:** d = log(ẽ(LTB-N1024) / ẽ(RT-N1024)). Verdicts
  "LT-B better", "LT-B worse", "tie", "undecided".
* **Family P:** Holm across P1 and P2, α = 0.025.
* **Rule (A1 of round 21):** paired Wilcoxon signed-rank test on d, two-sided; a failed run is
  infinitely bad; G = exp(mean d) over the finished pairs; a verdict needs Holm p < 0.025,
  G ≤ 0.9 (or ≥ 1.111) and the same sign for the signed-rank statistic; "undecided" when more
  than 25 % of the pairs have a failed run, or no pair finished.
* **Secondary S1 (Holm across 2):** LT-B against RT at N = 16 and at N = 256, the same rule.
* **Descriptive:** S3 (N = 1,024 against N = 16 within each FOS); per arm the solved runs, the
  mean and median error, the evaluations to target, the demes per run (the "end" events), the
  generations, the improvement rate, the size and the CPU.
* **No extension.**
* **Why both P1 and P2 (D5):** P1 asks if the level A finding survives in the loop. But the
  level A interaction also came from LT-B being a little worse at N = 16. P2 asks the useful
  question: does learned linkage pay at a large N in the loop? Level A gave P2-type values of
  G 0.832, p 0.018, which a family of 2 can detect. Holm across 2 costs little power.
* **The report:** `tools/gomea/round22b_report.py` (the plan's choice step `report`, into
  `server-run22b/round22b-report/`). It uses the functions of `round21_report.py` for the
  statistics. `phase_run.sh` also runs `phase_report.py` with a descriptive spec.

## What each outcome changes (the user decides; no automatic adoption)

| Outcome | What the agent proposes |
|---|---|
| P2 "LT-B better" | Learned linkage pays at N = 1,024 in the loop. Next: compare LTB-N1024 with the current base (the dynamic population) before any change. |
| P1 "grows", P2 "tie" | The growth comes from the small-N side. No change. |
| Both "tie" | The level A gain does not survive in the full loop at this budget. Stop the N line for maj5. |
| P2 "LT-B worse" or P1 "shrinks" | Keep the current base; report the mechanism (demes, improvement rate). |
| "undecided" | Report the failed runs; the user decides on a repeat. |

## Decisions for the user (agent recommendation first)

| # | Decision | Recommendation (built) | Other options |
|---|---|---|---|
| D1 | Base argv | The round 12 Boolean base (1bg) with a fixed N and `--gomea-trace 1` | The level A argv in the loop (no `--gomea-max-evals-per-deme 0`, no `--knob-probe-baseline reduced`) |
| D2 | N values | 16, 256 and 1,024 (as level A) | add 4,096; drop 256 |
| D3 | Budget | 100,000 evaluations (as level A; about 1–3 demes per run at N = 1,024) | 300,000 (more demes at N = 1,024; about 3 times the cost) |
| D4 | Seeds and size | 40 seeds (22001–22040), no extension | 80 seeds (22001–22080) |
| D5 | Primary family | P1 and P2, Holm across 2 | P1 only (as level A); P2 only |
| D6 | Metric | Wrong rows + 1 of the best program (as level A) | evaluations to target (unsolved = infinite) |
| D7 | A reference arm of the current base (dynamic population) | No (the question is LT-B against RT at a fixed N) | Add LTB-DYN and RT-DYN, descriptive (80 runs, about 15 CPU-h) |
| D8 | Per-deme cap | None (`--gomea-max-evals-per-deme 0`, as the round 12 base) | a cap of 2,000 or budget/10 |
| D9 | When it runs | Chained after round 22 (`round22` → `round22b`), no human step | Its own start after the round 22 results |

## Memory and time (agent estimate, before any run)

* **Round 21 maj5 (one frozen deme, 100,000 evaluations):** a median of about 700 s CPU per
  run, at most 0.30 h; 40.7 CPU-h for 240 runs. No run failed (3,072 MB per run).
* **The full loop** builds a representation for each deme and shares the budget. Estimate 1–2
  times the level A cost per run.
* **The round: about 40–95 CPU-h, about 4–9 h with W 11** (3,072 MB per run; cgroup 65,536 MB,
  CPU quota 12). Wall cap 43,200 s.
* **Memory:** phase 1h's peak RSS was 368 MB at N = 1,024 (maj5). 3,072 MB is the default of the
  Boolean manifests.
* **Rounds 22 and 22b together:** about 180–265 CPU-h, about 24–35 h.

## Plan (`tools/server/plan22b.json`)

1. **phase1bs:** `configs/gomea/phase1bs/bool.json` (240 runs), then `phase_report.py` with the
   descriptive spec.
2. **report:** `tools/gomea/round22b_report.py --results {results} --out
   {state}/round22b-report` (a choice step; the record is `verdict.json`).

* No S0: round 22 ran it on the same commit.
* `"requires": ["plan-done:round22"]`. While `server-run22/DONE` does not exist, the
  orchestrator runs no step and exits 4.

## Implementation (branch `build/round22-rt`)

* `configs/gomea/phase1bs/` (`bool.json`, `spec.json`), `tools/gomea/round22b_report.py`,
  `tools/server/plan22b.json`, `"then": "round22b"` in `plan22.json`, the plan name `round22b`
  in `chain.py` and `_common.sh`, one help line in each server script.
* `tests/server/test_plan22b.py` (fake runners and made-up summaries only): 240 runs; the argv
  is the round 12 base with a fixed N; LT-B and RT differ in the FOS only; fresh seeds; each
  command line parses with the real CLI; the report verdicts on made-up runs ("grows" and "LT-B
  better"; "tie"; "undecided" with 11 of 40 failed pairs); Holm across 2; the plan, the guard,
  and the chain from round 22.

## Limits

* One problem (maj5) and one budget. A tie means "no effect shown", not "no effect".
* At N = 1,024 and 100,000 evaluations a run has few demes, so the "full loop" is short (D3).
* No local smoke: this machine runs no MOSES search. The arms have not run in this form before.
