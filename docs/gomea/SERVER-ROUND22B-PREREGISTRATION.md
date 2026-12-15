# Server round 22b (level B for maj5): pre-registration (2026-12-15)

**Status: approved by the user (2026-12-15):** "yes, fix them and push after the
re-review" (after the RV16 review, `agent-reviews/self-build-round22-rt-2026-12-15.md`, and its
fixes I1, I2 and N1). The decisions were decided by the user on 2026-12-15 ("Go with
your recommendations"; see "Decisions"). D3 = 300,000 evaluations and D7 = the two reference arms.
Round 22 chains to round 22b (`round22` → `round22b`).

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
| The decisions D1 to D9 (D3 = 300,000, D5 = P1 and P2, D7 = the reference arms, D9 = the chain; the others as recommended) | The user, 2026-12-15 ("Go with your recommendations") |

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

## Design (as decided; see "Decisions")

* **Arms (8):** LTB-N16, RT-N16, LTB-N256, RT-N256, LTB-N1024, RT-N1024, and the reference arms
  LTB-DYN and RT-DYN (D7).
* **Argv:** the round 12 Boolean base (`configs/gomea/phase1bg/bool.json`, arms LTB and RT) with
  `--gomea-pop-size N` in place of `--gomea-pop-size dynamic --hc-fraction-of-nn 0.05`, plus
  `--gomea-trace 1`:

      -l WARN -H maj -k 5 -a gomea --gomea-fos lt-b|rt --gomea-pop-size N
      --gomea-skip-inactive 0 --gomea-max-evals-per-deme 0 --gomea-genotype-memo 1
      --knob-probe-baseline reduced --gomea-trace 1 -m 300000 -r SEED

  The runner adds `--gomea-log`. No `-e`, no `-g 1` and no `--gomea-restarts`: this is the full
  loop. LT-B and RT of the same N differ in the FOS value only (a test checks this).
* **The reference arms (D7):** the round 12 Boolean base unchanged (`--gomea-pop-size dynamic
  --hc-fraction-of-nn 0.05`), plus `--gomea-trace 1`. They are the current Boolean base. They
  are descriptive only; they are in no verdict.
* **Budget (D3):** `-m 300000` evaluations (3 times the level A budget, so that a run at
  N = 1,024 has more demes), no time limit, wall cap 43,200 s.
* **Seeds:** 22001–22040 (40 pairs). No other manifest uses them (a test checks this). A pair is
  one seed: the 8 arms of a seed start from the same MOSES seed.
* **Manifest:** `configs/gomea/phase1bs/bool.json` (320 runs; code commit `523eaf8`, as the 14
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
* **Descriptive R (the reference arms, raw p, no verdict):** LTB-DYN against RT-DYN, LTB-N1024
  against LTB-DYN, RT-N1024 against RT-DYN.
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
| P2 "LT-B better" | Learned linkage pays at N = 1,024 in the loop. Read the descriptive R (LTB-N1024 against LTB-DYN); a change of the base needs a confirmation round. |
| P1 "grows", P2 "tie" | The growth comes from the small-N side. No change. |
| Both "tie" | The level A gain does not survive in the full loop at this budget. Stop the N line for maj5. |
| P2 "LT-B worse" or P1 "shrinks" | Keep the current base; report the mechanism (demes, improvement rate). |
| "undecided" | Report the failed runs; the user decides on a repeat. |

## Decisions (decided by the user, 2026-12-15: "Go with your recommendations")

The column "Decided" is the user's decision. D3 and D7 differ from the agent's first
recommendation; the user chose the other option.

| # | Decision | Decided | Other options (not chosen) |
|---|---|---|---|
| D1 | Base argv | The round 12 Boolean base (1bg) with a fixed N and `--gomea-trace 1` | The level A argv in the loop (no `--gomea-max-evals-per-deme 0`, no `--knob-probe-baseline reduced`) |
| D2 | N values | 16, 256 and 1,024 (as level A) | add 4,096; drop 256 |
| D3 | Budget | **300,000 evaluations** (more demes at N = 1,024; about 3 times the cost) | 100,000 (as level A; about 1–3 demes per run at N = 1,024; the agent's first recommendation) |
| D4 | Seeds and size | 40 seeds (22001–22040), no extension | 80 seeds (22001–22080) |
| D5 | Primary family | P1 and P2, Holm across 2 | P1 only (as level A); P2 only |
| D6 | Metric | Wrong rows + 1 of the best program (as level A) | evaluations to target (unsolved = infinite) |
| D7 | Reference arms of the current base (dynamic population) | **Add LTB-DYN and RT-DYN, descriptive** (80 runs) | No reference arms (the agent's first recommendation) |
| D8 | Per-deme cap | None (`--gomea-max-evals-per-deme 0`, as the round 12 base) | a cap of 2,000 or budget/10 |
| D9 | When it runs | Chained after round 22 (`round22` → `round22b`), no human step | Its own start after the round 22 results |

## Memory and time (agent estimate, before any run)

* **Round 21 maj5 (one frozen deme, 100,000 evaluations):** a median of about 700 s CPU per
  run, at most 0.30 h; 40.7 CPU-h for 240 runs. No run failed (3,072 MB per run).
* **The budget of 300,000:** at most 3 times the cost per run. A run that solves maj5 stops
  early, so the real cost is lower.
* **The full loop** builds a representation for each deme and shares the budget. Estimate 1–2
  times the level A cost per evaluation.
* **Per run:** about 0.5–1.2 CPU-h; the longest run at most about 1.8 h (0.30 h × 3 × 2), well
  below the wall cap of 43,200 s (12 h).
* **The round (320 runs): about 150–380 CPU-h, about 14–35 h with W 11** (3,072 MB per run;
  cgroup 65,536 MB, CPU quota 12).
* **Memory:** phase 1h's peak RSS was 368 MB at N = 1,024 and 132,000 scorer calls (maj5). At
  300,000 evaluations a deme with the memo is expected below about 1 GB. 3,072 MB is the
  default of the Boolean manifests.
* **Rounds 22 and 22b together:** about 260–550 CPU-h, about 32–61 h.

## Plan (`tools/server/plan22b.json`)

1. **phase1bs:** `configs/gomea/phase1bs/bool.json` (320 runs), then `phase_report.py` with the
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
* `tests/server/test_plan22b.py` (fake runners and made-up summaries only): 320 runs; the argv
  is the round 12 base with a fixed N, or the round 12 base unchanged for the reference arms;
  LT-B and RT differ in the FOS only; fresh seeds; each
  command line parses with the real CLI; the report verdicts on made-up runs ("grows" and "LT-B
  better"; "tie"; "undecided" with 11 of 40 failed pairs); Holm across 2; the descriptive R
  rows of the reference arms; the plan, the guard,
  and the chain from round 22.

## Limits

* One problem (maj5) and one budget. A tie means "no effect shown", not "no effect".
* At N = 1,024 a deme costs much; at 300,000 evaluations a run still has only a few demes.
* No local smoke (the user's rule: no MOSES runs on the local machine). The arms have not run in
  this form before.
