# Server round 22: pre-registration (2026-12-15)

**Status: approved by the user (2026-12-15):** "yes, fix them and push after the
re-review" (after the RV16 review, `agent-reviews/self-build-round22-rt-2026-12-15.md`, and its
fixes I1, I2 and N1). The decisions were decided by the user on 2026-12-15 ("Go with
your recommendations"; see "Decisions").

Phase `phase1br`, plan `round22` (`tools/server/plan22.json`, state `server-run22/`). The branch
`build/round22-rt` is on top of `build/round21-on-20` (`e58e8ee`). Round 22 changes no round 20
or round 21 config, plan or pre-registration. It starts only after round 21 is `DONE` (a code
guard, "Plan").

**The user's question (2026-12-15):** "I meant RT in place of LT-B in the full BASE-TLS loop and
see it's effect." The coordinator proposed the design below. The user asked to go on with the
pre-registration ("Use a subagent to continue with the pre-regisration").

**Origin of the parts:**

| Part | Origin |
|---|---|
| The question: RT in place of LT-B in the full BASE-TLS loop | The user (2026-12-15) |
| One change only (`--gomea-fos rt`), the two budgets, the 7 and 6 datasets, splits 81–90 | The coordinator's proposal |
| Pairing with BASE-TLS and BASE-TLS-100K of round 16 (no new partner runs) | The coordinator's proposal (as rounds 19 and 20) |
| The verdict rule, the families P, S and D, Dow out of every verdict | The coordinator's proposal (the rules of rounds 17 to 20) |
| What each outcome changes (no automatic adoption) | The coordinator's proposal |
| One plan with S0, the guard `plan-done:round21`, the disk check | The coordinator's proposal |
| The train–test gap as a descriptive item (not a test) | Agent (the log-ratio test needs a positive metric; see "Contrasts") |
| The estimate, the configs, the spec, the tests | Agent-written |
| The decisions 1 to 4 (the gap descriptive, the disk minimums, no local smoke, no Dow pair at 100K) | The user, 2026-12-15 ("Go with your recommendations") |

## Why

* **BASE-TLS uses LT-B.** LT-B learns a linkage tree from the population of each generation. RT
  (`--gomea-fos rt`) is a random tree: the same shape of FOS, with no statistics. So RT against
  LT-B measures what the *learned* linkage adds.
* **Earlier full-loop tests found ties, but not with the current base:**
  * 1f, 1g (2026-10): LT-B was the only arm that beat HC, but random trees did as well in 1f.
    "Grouping rather than learned grouping seems to matter."
  * 1m (2026-10-15): learned and random linkage tie (budget-derived demes).
  * 1af (server 1): LONG-TOP against LONG-TOP-RT ties on mux11 and Con.
  * 1al (server 2): at the knob cap, LT-B against UNI and RT, 12 ties (Holm p ≥ 0.40).
  * 1ay (server 6): LT-B against RT, 12 ties (mux11, Con, EnH).
  * These tests used mux11, Con and EnH only. None used BASE-TLS (`--linear-scaling terms`, the
    dynamic population, the accepted deme store, the complexity ratio 0.125).
* **Learned linkage helps only on a frozen deme at a large N:**
  * 1h: LT-B beat RT on frozen maj5 only at N = 1,024 (p = 0.0033, a small effect).
  * Round 21 (1bq, one frozen deme, 100,000 evaluations, N = 16, 256 and 1,024): maj5 "grows"
    (the gain of LT-B over RT grows with N); mux11 and Con tie (`pyMoses-suite-tmp/round21/
    server/b21/`, `round21-report-stage2/verdict.json`).
  * BASE-TLS demes use the dynamic population, which is much smaller than 1,024.
* **A related result:** TLS-NP (node-proximity FOS, also no statistics) tied BASE-TLS in rounds
  13 and 14 (1.023 and 1.029) at 0.82–0.84 times the CPU.

**Questions:**

1. Does RT in place of LT-B change the test error of BASE-TLS, at 20,000 and at 100,000
   evaluations?
2. Does RT change the training error, the program size, the CPU or the train–test gap?
3. Is the effect of RT different at 100,000 than at 20,000 (the budget interaction)?

## Rules

* As in rounds 16 to 20: one phase, splits 81–90, `-m` 20,000 or 100,000, no `--max-time`. W
  from `resources.py`. Needs the 64 GB pod.
* **Arms:** the round 16 BASE-TLS argv (`configs/gomea/phase1bk/sr.json`, arm BASE-TLS) with
  `--gomea-fos rt` in place of `--gomea-fos lt-b`. Nothing else changes (a test checks that the
  argv differs in that one value only).
* **Data:** 20,000 on 7 datasets (Air, Con, Dow, EnC, EnH, Tow, Yac); 100,000 on 6 (no Dow), as
  BASE-TLS-100K of round 16 (`phase1bk-sr-100K`). Round 16 also ran BASE-TLS-100K on Dow; this
  round does not pair it.
* **Pairing:** each run pairs with the round 16 run of the same dataset, split and budget
  (`../gomea-results/phase1bk/`). The seed of a run is its split, as in round 16. The partners
  do not run again. The phase step needs their 130 summaries (the `summaries:` requirements).
* **Statistics** (as in rounds 17 to 20): a failed run counts as infinitely bad; paired Wilcoxon
  signed-rank test on log(A / B), two-sided; Holm in each family; α = 0.025. "A better" needs
  Holm p < 0.025 and a ratio ≤ 0.9; "A worse" needs Holm p < 0.025 and a ratio ≥ 1.111. Else
  "tie". Size: the node count plus `n_terms`.
* **Dow is out of every verdict.** It is descriptive only (family DD).
* No extension, no choice step, no adoption rule. The plan chains to `round22b` (level B).

## Arms (130 new runs)

| Arm | Budget | Manifest | Datasets | Runs | Partner (round 16) |
|---|---|---|---|---|---|
| **BASE-TLS-RT** | 20,000 | `sr.json` | Air, Con, EnC, EnH, Tow, Yac | 60 | BASE-TLS (`phase1bk-sr`) |
| **BASE-TLS-RT** | 20,000 | `sr-Dow.json` | Dow | 10 | BASE-TLS (`phase1bk-sr-Dow`) |
| **BASE-TLS-RT-100K** | 100,000 | `sr-100K.json` | Tow, Air, Con, EnC, EnH, Yac | 60 | BASE-TLS-100K (`phase1bk-sr-100K`) |

The argv of both arms (the `-m` value comes from the budget):

    -a gomea --gomea-fos rt --gomea-pop-size dynamic --hc-fraction-of-nn 0.05
    --gomea-skip-inactive 0 --gomea-genotype-memo 1 --gomea-contin copy
    --knob-probe-baseline reduced --linear-scaling terms --const-opt none
    --gomea-accept-complexity-ratio 0.125 --gomea-deme-store accepted --gomea-trace 1

The manifests copy every other key of the round 16 manifests: `datasets_dir`
(`../gomea-results/phase1f/datasets`), the splits, `wall_cap_s` 36,000, `mem_limit_mb` (5,120;
8,192 for Dow and 100,000), `clip_test_nmse`, `plain_nmse` and `anytime`.

## Contrasts (`configs/gomea/phase1br/spec.json`; 60 pooled pairs each, Dow out)

* **Primary P (Holm across 2), test NMSE:**
  * BASE-TLS-RT against BASE-TLS (20,000);
  * BASE-TLS-RT-100K against BASE-TLS-100K (100,000).
* **Secondary S (one family, Holm across 7):**
  * training NMSE, program size and CPU, at each budget (6 contrasts);
  * the budget interaction on test NMSE: log(RT-100K / BASE-TLS-100K) − log(RT / BASE-TLS) per
    (dataset, split). "A better" means that RT gains more at 100,000 than at 20,000.
  * S cannot change a P verdict.
* **Descriptive D (per dataset, no verdict):** the two P contrasts and the interaction, for each
  of the 6 datasets.
* **Descriptive DD:** BASE-TLS-RT against BASE-TLS on Dow.
* **Descriptive, other:** the train–test gap (`aggregate.csv`, `median_train_test_gap`, per
  dataset and arm); demes and generations per deme (`demes.csv`); the best-so-far training curve
  (`anytime_ratios`); the size terms; the run table.
* **Why the gap is descriptive:** the gap (test NMSE − training NMSE) can be 0 or negative. The
  log-ratio test needs a positive metric. So the gap is not in the family S.
* The CPU contrast compares runs at different times (round 16 against round 22). CPU noise
  between rounds can reach 1.6 times (finding 1t). Read the CPU contrast with care.

## What each outcome changes (the user decides; no automatic adoption)

| Outcome on P | What the agent proposes |
|---|---|
| **Both tie** | Learned linkage adds nothing in the full loop. Consider RT as the base: it is simpler and skips the linkage statistics (a CPU gain, see S). The user decides. |
| **RT "A worse" at one or both budgets** | Keep LT-B. |
| **RT "A better" at one or both budgets** | Check the mechanism before any change (for example: FOS subset sizes, demes per run, the anytime curves). No change of the base from this round alone. |
| **Mixed (one budget better, one worse)** | Keep LT-B; report the interaction S; the user decides on a follow-up. |

Each verdict comes with training NMSE, size, CPU and the train–test gap.

## Plan (`tools/server/plan22.json`)

1. **S0:** the full pytest and the repro check, as in earlier rounds. Not a gate.
2. **phase1br:** the three manifests, in the order `sr.json`, `sr-100K.json`, `sr-Dow.json`
   (`phase_run.sh`). Then `phase_run.sh` runs the report (`phase_report.py --stage 1`) into
   `../gomea-results/phase1br/report-stage1/`. Requirements: the datasets of splits 81–90 and the
   130 partner summaries of round 16. When a requirement is not met, the step is skipped with the
   reason in the log.

* **The chain:** `"then": "round22b"` (level B for maj5,
  `SERVER-ROUND22B-PREREGISTRATION.md`). No plan chains to `round22`.
* **The guard:** `"requires": ["plan-done:round21"]`. While `../gomea-results/server-run21/DONE`
  does not exist, the orchestrator runs no step, writes no state and exits 4 with the reason.
  Round 21 itself requires `plan-done:round20c`, so the guard also covers the round 20 chain.
* **Memory:** `per_run_mb` 5,120; `sr-100K.json` and `sr-Dow.json` 8,192 (the round 16
  BASE-TLS limits).

## Memory and time (agent estimate, before any run)

* **Round 16 BASE-TLS CPU** (the partner runs, from the round 20 report
  `phase1bp/report-stage1/runs.csv`): 10.5 CPU-h (20,000, 6 datasets), 1.0 CPU-h (Dow),
  126.3 CPU-h (100,000). Total 137.8 CPU-h. Tow at 100,000: 63.3 CPU-h, 6.3 h per run on average,
  7.2 h at most.
* **RT CPU:** RT takes no linkage statistics, so a generation costs less. TLS-NP (also no
  statistics) used 0.82–0.84 times the CPU of BASE-TLS. Estimate: 0.8–1.2 times BASE-TLS.
* **The round: about 140 CPU-h (110–170).**
* **Workers** (`resources.py`; the server: cgroup 65,536 MB, CPU quota 12; reserve 6,553 MB):

| Manifest | `mem_limit_mb` | W | Wall time at 1.0 times round 16 |
|---|---|---|---|
| `sr.json` | 5,120 | min(11, 11) = 11 | about 1.0 h |
| `sr-100K.json` | 8,192 | min(11, 7) = 7 | about 18.2 h |
| `sr-Dow.json` | 8,192 | 7 | about 0.2 h |

* The wall times come from a simulation of the runner's job order (Tow first in `sr-100K.json`)
  with the round 16 CPU of each partner run.
* **Expected wall time: about 20 h with S0 (range 18–26 h).** The 10 Tow runs at 100,000 set
  the time: 7 start at once, then 3 more after about 6.4 h.
* **Wall cap:** 36,000 s, as round 16. The longest round 16 run took 7.2 h (25,740 s CPU). RT
  reaches the cap only if a Tow run is more than 1.4 times slower.
* **Memory:** round 16 BASE-TLS peaks were 1,379 MB (20,000), 3,814 MB (100,000) and 551 MB
  (Dow). RT keeps no linkage matrix, so the peak is not expected to grow.

## Server notes (`SERVER-RUN.md`, "Round 22")

* The server disk was full during rounds 20 and 21: S0 pytest failed with "No space left on
  device" (round 21 `pytest.log`: 19 failed, an INTERNALERROR on write). The results volume had
  about 188 GB free, so the full disk was `/tmp`.
* Before the start: `rm -rf /tmp/pytest-of-jovyan`, then a disk check with a minimum free space
  (5 GB in `/tmp` and 20 GB on the volume of `../gomea-results`; decision 2).

## Implementation (branch `build/round22-rt`)

* No code change in `pymoses`, `benchmarks` or `pyproject.toml`. So the commit of the 14 Boolean
  manifests of S0 does not change.
* `configs/gomea/phase1br/` (`spec.json`, `sr.json`, `sr-Dow.json`, `sr-100K.json`).
* `tools/server/plan22.json`; the plan name `round22` in `chain.py` and `_common.sh`; one help
  line in `_common.sh`, `start.sh`, `stop.sh`, `status.sh` and `install_autostart.sh`.
* `tests/server/test_plan22.py` (fake runners and made-up summaries only): 130 jobs; the RT argv
  differs from BASE-TLS in the FOS value only; seeds, splits and run keys equal the partners;
  each command line parses with the real CLI; the spec families; a report on made-up runs with
  the round 16 partners; the plan steps and requirements; the guard (refuses when round 21 has
  no state, stopped, or runs; runs when round 21 is DONE).
* Small edits of earlier tests: `test_plan9.py` (plan22 sets `per_run_mb`), `test_plan16.py`
  (1br reuses splits 81–90 on purpose), `test_plan21.py` (plan22 also has a `requires` key).

## Limits

* The partners ran in round 16, on the same machine, but at another time and on an older commit.
  The `pymoses` changes after round 16 (backlog 15.4 D1 and D1b, rounds 19 and 21) add opt-in
  options that the BASE-TLS argv does not set. Rounds 19 and 20 paired with round 16 in the same
  way.
* RT draws its tree from the GOM random stream, so the RT run and its partner do not share the
  random numbers after the first tree. The pairs share the split, the seed and the data only.
* One seed per split and 10 splits per dataset. A small effect (less than 10 %) is a tie by rule.
* No local smoke runs before the server round (decision 3: the user's rule, no MOSES runs on the
  local machine). The combination of RT with the BASE-TLS flags has not run before.

## Decisions (decided by the user, 2026-12-15: "Go with your recommendations")

| # | Decision | Decided |
|---|---|---|
| 1 | The train–test gap | Descriptive only (`aggregate.csv`, `median_train_test_gap`); not in the family S |
| 2 | The disk minimums before the start | 5 GB free in `/tmp`, 20 GB free on the volume of `../gomea-results` |
| 3 | A local smoke before the push | No (the user's rule: no MOSES runs on the local machine) |
| 4 | Dow at 100,000 | No Dow pair at 100,000 (round 16 ran BASE-TLS-100K on Dow; round 22 does not pair it) |
