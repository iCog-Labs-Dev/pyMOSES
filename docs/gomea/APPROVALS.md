# Approval log

The handoff contract (`00_START_HERE.md`, in the untracked handoff pack
`MOSES_GOMEA_LOCAL_AGENT_HANDOFF/moses_gomea_plan/`, not committed) requires every increment to be approved by the
user, and says the agent must not write its own approvals. This log records the user's own
words verbatim, with the scope that I (the agent) took them to cover. Anything the user did
not state is labelled "agent-proposed" and is not an approval.

| # | When (UTC date) | Increment(s) | Exact user instruction | Base commit | Scope as understood | Compute cap |
|---|---|---|---|---|---|---|
| 1 | 2026-09-24 | P1.0 → P1.5 (all of Phase 1), plus a written plan for Phase 2 (planning only) | "So I have this document exported with prompts, context and plan on how to implement a GP GOMEA extension for the current pyMOSES version. Please use your superpower skill to come up with a task breakdown and plan for the whole thing including phase 2 and continue your execution until you are done with phase 1 entirely and give me the correct deliverables?" | `0410881acee053a449d0b03d1b9781411a9cf9d7` | Write the task breakdown and plan for Phases 1 and 2. Execute Phase 1 end to end without stopping at the per-increment gates, which this instruction explicitly overrides. Create `experiment/moses-gomea-discrete`. **Do not start Phase 2 implementation.** Do not merge, push or rebase. | **Not stated by the user.** Agent-proposed: ≤ 20 concurrent single-threaded processes, ≤ 6 GiB aggregate RAM, ≈ 6 h total wall time for pilot plus confirmation; results outside the source tree at `../gomea-results/phase1/` |
| 2 | 2026-09-24 (mid-turn) | execution style | "use mutli agents whenever you feel it's appropriate" | same | Subagents may implement or review individual plan tasks, and experiment seeds may run as parallel processes. The agents work in this checkout on this branch; there is no `git worktree`, per the handoff's git policy. | same as #1 |
| 3 | 2026-09-24 | P1.5 confirmation compute envelope | Answered the agent's question "How much compute should the confirmation run use?" with: "Trimmed, ~2.5–3 h (Recommended)" (the option read: 30 seeds × 6 arms on maj5 + mux6 at 20k evals, plus pa4 at 20 seeds, plus the cheap frozen-representation replay comparison) | branch head at the time | the confirmation matrix as described in the option | ≈ 2.5–3 h wall on ≤ 20 workers (user-selected) |
| 4 | 2026-09-26 | P1.5 execution venue | "Okay so I tired running it on the server but I couldn't can you do the bentchmarking yourself please?" | `4ae644a` (manifests pin code `c6301cb`) | Run the committed, pre-registered manifests locally, unchanged, with the committed driver (`tools/gomea/run_phase1.sh`) | Not restated; the agent chose 14 workers (about one per physical core) and a 512 MB per-run memory limit. The earlier 2.5–3 h envelope (#3) was based on an estimate the agent later corrected to about 4 h |
| 5 | 2026-09-26 | Phase 1b (new experiment) | "What if we do another experiment? An experiment where we check if the normal GP-GOMEA without being integrated into MOSES beats the normal hillcimbing integrated into MOSES on similar problems, what if we check that? Can you do that and do similar analysis." | `51cb422` | Build and run the authors' GP-GOMEA stand-alone on the Phase 1 Boolean tasks; compare with the Phase 1 MOSES HC runs using a pre-registered analysis | not stated; the C++ runs take minutes |
| 6 | 2026-09-26 | Armadillo download | Chose "Allow the download (Recommended)" when the agent asked how to build GP-GOMEA (the download of Armadillo 14.0.2 source had been blocked by the permission classifier) | same | Fetch Armadillo 14.0.2 source from its official GitLab, pinned and checksummed, into `gomea-results/`, use it header-only; no system install; the user's GP-GOMEA checkout stays untouched | — |
| 7 | 2026-09-26 | Phase 1c (scalability experiment) | "So it looks like GP-GOMEA sovles problems but requires more budget, can we check on bigger problems that can test the scalability of using GP-GOMEA please? I wanna see how that goes instead." | `4aa3efe` | Measure how stand-alone GP-GOMEA's success and evaluations-to-solve scale over parity 3–7, majority 5–9 and multiplexer 6–11 at a large budget, with classic C++ MOSES hill climbing as a same-language reference (agent's design choice) | not stated; agent-estimated about 2–3 h wall on 14 workers |
| 8 | 2026-09-27 | Phase 1d (why MOSES HC beat embedded GOMEA) | "The next experiment should be trying to figure out why this is the case." then, after the agent proposed a two-stage ablation (hypotheses A–E), "yes go ahead with the full design" | `ce698be` | Implement opt-in options for the ablation (uniform initialization, strict acceptance, per-deme genotype memo) plus a harness-side duplicate counter; pre-register; stage 1 on frozen representations; stage 2 end-to-end on maj5, mux6, pa4 with the supported factors | agent-estimated 2–3 h for stage 1 and 3–4 h for stage 2 |
| 9 | 2026-09-27 | Phase 1e (make embedded GOMEA beat HC; then larger problems) | "What else do you think we do for gomea to beat hill climbing? Shall we test it with more problems instead?" then, after the agent proposed a two-stage plan, "Go ahead then what are you waiting for" | `9472b66` | Add a stall-based deme stop and an HC→GOMEA hybrid (opt-in); stage 1 on dev seeds over maj5, mux6 and pa4 to choose the best setup by a pre-registered rule; stage 2 pits it against HC on maj7, pa5 and mux11 | agent-estimated about 3 h for stage 1 and 4–5 h for stage 2 |
| 10 | 2026-09-28 | Phase 1e stage 2 re-runs | Chose "Complete it (~10 h) (Recommended)" when the agent reported that 25 stage 2 runs were time-, memory- or recursion-limited, then "Go ahead with the reruns" | `63023d9` | Re-run only the 25 affected runs with the same code, seeds and budget under a 36,000 s wall cap, a 2,048 MB memory limit and a recursion limit of 100,000; disclose as a deviation in `PHASE1E-PREREGISTRATION.md` | about 10 h (agent estimate, accepted) |
| 11 | 2026-09-28 | Phase 1f (the GP-GOMEA paper's own benchmarks) | "Now instead of using the demo problems MOSES was tested on, we need to test the demo problems GP-GOMEA was tested on for the research paper..." (four parts: pyMoses GOMEA vs the literature; replicate GP-GOMEA C++ at small scale; GP-GOMEA vs classic C++ MOSES; pyMoses GOMEA vs pyMoses HC; "reduce the number of seeds from 20 to 10 or lower if that's justifiable"; "maximum resources"). Then chose "Paper-style constants (Recommended)" and "Allow downloads (Recommended)" | `28a118a` | Download the 10 regression datasets of Virgolin et al. 2021 (checksummed, outside the repo). Add an opt-in `--gomea-contin copy` so GOMEA can run on representations with constants, treating each constant as a gene that mixing copies but never mutates, as the paper does; this is the only Phase 2-adjacent code approved. No real-valued model | not stated; agent to estimate in the pre-registration |
| 12 | 2026-09-29 | Phase 1f parts C and D rescope after an out-of-memory crash | Chose "Drop LTMI, keep 10k" | recorded in `332d3fe` | Keep 10,000 evaluations per run; run HC, LTB and RT only on the 7 remaining datasets (no LTMI there); re-run the failed and unfinished runs; LTB vs LTMI rests on Air, Bos and Con. Recorded as a deviation in `PHASE1F-PREREGISTRATION.md` | agent-proposed: 11 workers, a 3,072 MB address-space cap per run |
| 13 | 2026-09-30 | Phase 1f parts C and D, after memory pressure | Chose "Restart with 7 workers" | recorded in `fee65a2` | Restart the runner with 7 workers; the design is unchanged | 7 workers |
| 14 | 2026-09-30 | Phase 1f parts C and D early stop | Chose "Report now on what's done" | recorded in `fee65a2` | Stop the runner (at 181 of 330 runs) and analyse what finished: Air, Bos and Con confirmatory (Holm over 3), the rest descriptive | no further compute |
| 15 | 2026-09-30 | Phase 1f parts C and D extension | Chose "Finish 4 medium datasets" | registered in `b56c148`, before these runs | Complete Dow, EnC, EnH and Yac to 10 splits with HC, LTB and RT, same code and arguments; Tow, WiR and WiW stay descriptive | agent-proposed: pass 1 on 5 workers with a 3,072 MB cap, pass 2 (Dow LTB and RT) on 2 workers with a 5,120 MB cap |
| 16 | 2026-09-30 | Dow LTB in the extension | Chose "Drop Dow LTB, report it" | recorded in `8451af3` | Do not run the remaining Dow LTB runs; report Dow as "LTB does not fit in 5 GB on this machine"; part D confirmatory on the other 6 datasets. Dow RT was later stopped at 6 of 10 splits after the user asked: "Why are we running the random-tree GOMEA for Dow if the Bias-corrected GOMEA is dropped because of memory? There's no point" (`8fdf163`) | no further Dow LTB compute |
| 17 | 2026-10-11 | Phase 1g (short demes or linkage?) | "let's just check whether the performance gain we observed is actually from the smaller deme or from the usage of a linkage tree in the first place with as small of a benchmark as possible on few of selected demo probelms to make the run finish with in the next hour" | `1d6e3e0` | Add an opt-in `-a hc-capped` (hill climbing with GOMEA's per-deme cap) and run a small exploratory comparison (`PHASE1G-PREREGISTRATION.md`) | about an hour |
| 18 | 2026-10-11 | Phase 1h (bigger linkage sample) | "I want you to somehow increase the number of candidates the linkage learning gets so we can see it in action ... If this just requires you to increase the global budget and the deme cap then do it. Repeat the process until it is conclusive if either the thing is true or not is correct." | `7860f64` | Frozen maj5, LT-B/LT-MI/RT at growing population sizes with a larger budget and no deme cap; escalate per `PHASE1H-PREREGISTRATION.md` until a conclusive rule fires | user: "repeat until conclusive"; agent-estimated about 1 h, then about 5 h, for the first two steps |

**Not user-approved.** Two Phase 1f code changes outside GOMEA were bug fixes the agent
made on its own, disclosed as deviations in `PHASE1F-PREREGISTRATION.md`: the
`reduce_factorize_fraction` port-bug fix (`484e302`) and the regression runner's raised
recursion limit (`8b23deb`). No row above approves them.

**Also not user-approved (2026-10-15):** the `twiddle_contin_bit` fix. Hill climbing on a
contin-only deme crashed with `IndexError` when the last contin field's last pseudo-bit was
twiddled. C++ makes the same out-of-range read (`neighborhood_sampling.cc:46-47`,
`field_set.h:412-416`) without a bounds check, which is undefined behaviour. The port now
treats that "next" position as invalid, as the C++ header documents
(`neighborhood_sampling.h:82-83`), marked as a DIVERGENCE. Only calls that used to crash
change; no completed earlier run could have been affected. The user asked for the speed-up
work to proceed autonomously; this fix was made along the way and is disclosed here.

**Also not user-approved as code (2026-10-16):** four opt-in options, built by the agent while
working through the backlog, which the user asked it to do autonomously ("please do not stop
before finishing our backlog"). All four are off by default. With them off, outputs are
byte-identical to the previous code (identity harness, all 8 cases).

* `--knob-probe-baseline reduced` (knob-collapse fix): a DIVERGENCE from C++ `disc_probe`
  (`build_knobs.cc:311-341`), opt-in only.
* `--gomea-fos-topk K` / `--gomea-fos-topk-mode`.
* `--simplify-exemplar-numeric TOL`.
* GP-GOMEA elite seeding: `tools/gomea/gpgomea_seed.py` and the seed block in the runners.

Each is used only in a pre-registered phase that names it.

**Also agent-built (2026-10-19):** `--gomea-accept-complexity-ratio R` now also applies to
`-a hc-capped` (commit `ebd77c0`), for Phase 1t.

* **What changed:** a deme-local penalty in hill climbing's ranking of new instances. It is
  an extension hook, not a C++ divergence, and is off by default.
* **Checks:** byte-identical on all 8 identity-harness cases.
* **The user's request:** an experiment testing the penalty on hill climbing ("Run both of
  them as different experiments"). The code itself was not separately approved.

**Also not user-approved as code (2026-10-19):** two opt-in seeding options, built by the
agent from the Phase 1r follow-ups (backlog item 9) at the coordinator's request. Both are
off by default. With them off, outputs are byte-identical to the previous code (identity
harness, all 8 cases).

* `--reserve-empty-every K`: lineage tracking in the metapopulation and every K-th
  expansion restricted to the empty program's lineage (`pymoses/moses/metapopulation/
  lineage.py`); seed-block key `reserve_empty_every`.
* Re-seeding on stagnation: `tools/gomea/reseed.py`, the port-only
  `local_moses.expansion_hooks` list and `metapopulation.inject_candidates`; seed-block
  keys `reseed_after`, `reseed_share`, `max_reseeds`. A fresh GP-GOMEA run per re-seed
  (not seeded from the metapopulation).

Neither is used in a pre-registered phase yet.

**Also not user-approved as code (2026-10-20):** the `-B 3` crash fix (BACKLOG section 4,
item 2). At effort 3, `reduce_remove_subtree_equal_tt` could cut the last child of the root
`and`/`or` and then assert while evaluating the empty junctor; C++ has the same latent bug
(`logical_rules.cc:847-849`, `OC_ASSERT` at `vertex.h:710`). The port now treats that cut as
truth-table-changing and keeps the child, marked as a DIVERGENCE. Only inputs that used to
crash change; the default `-B 2` never reaches the rule, and the identity harness is
byte-identical on all 8 cases.

**Also not user-approved as code (2026-10-21):** the opt-in long-deme options for Phase 1af
(backlog item 19), written by an agent at the coordinator's request:
`--gomea-long-deme-cap C`, `--gomea-long-deme-rule {top,random}` and
`--gomea-long-deme-prob p` (`pymoses/gomea/long_deme.py`, the cap choice in
`pymoses/gomea/optimizer.py` and a port-only `prepare_deme` call in `local_moses.expand_deme`).
A deme picked by the rule runs with cap C instead of `--gomea-max-evals-per-deme`, still bounded
by the evaluations left; N is unchanged. Telemetry adds `long`, `deme_cap_used`,
`long_deme_rule`, `n_demes` and `n_long_demes` to each deme's "invocation_start" and "end"
events when the option is on. Off by default, and `random` with p = 0 draws nothing; both give
output byte-identical to the previous code. In the same branch, `tools/gomea/moses_sr_runner.py`
now passes `--gomea-log RUN_DIR/events.jsonl` to pyMoses GOMEA arms (on by default, `"events":
false` turns it off); MOSES's output is unchanged. Not used in a pre-registered phase yet.

**Also not user-approved as code (2026-10-21):** `--linear-scaling {0,1}` (BACKLOG item 10,
Phase 1ag in `PHASE1AC-1AG-PREREGISTRATION.md`), built by a subagent at the coordinator's
request on branch `feat/linear-scaling`. With `1`, the regression scorer (`contin_bscore`,
shared by `hc`, `hc-capped`, `gomea` and the hybrid) scores each program `f` on `a + b·f`,
the least-squares fit on the training rows (`b = cov(y, f) / var(f)`, `a = mean(y) − b·mean(f)`;
`b = 0` for a constant `f`), the formula `tools/gomea/sr_eval.py` uses when it reports NMSE.
It is an extension with no C++ counterpart, off by default. With it off, outputs are
byte-identical to the previous code (the identity harness's `con-hc` and `con-gomea`, the
same two with `--knob-probe-baseline reduced`, and the Phase 1v/1r regression arm argvs on
Con split 1 at 1,500 evaluations). Phase 1ag is pre-registered, but the code itself was not
separately approved.

**Also not user-approved as code (2026-10-21):** `--knob-probe-baseline reduced` is now the
code default (BACKLOG item 15), a disclosed DIVERGENCE from C++ `disc_probe`
(`build_knobs.cc:311-341`), marked in `problem_params.py`, `deme_params.py` and
`build_knobs.py`. The user asked for this as a plan in BACKLOG item 15 (2026-10-19: "make it
the code default (a disclosed DIVERGENCE) once it has run in two phases without a loss"),
which this log does not count as approval of the code change. The default changed for the
`moses` command line (`add_gomea_options`, `parse_options`) and `deme_parameters`; the ported
`build_knobs` and `representation` constructors still default to `classic`.
`--knob-probe-baseline classic` gives the old behaviour. Every arm since Phase 1u passes
`--knob-probe-baseline reduced` explicitly, so their outputs do not change (checked
byte-identical before and after on `mux11-gomea`, `maj5-hc`, `con-hc`, `con-gomea` and the
Phase 1v/1r regression arm argvs, each with the flag; `classic` given explicitly reproduces
the old default byte for byte).

**Server round (2026-10-25):** the user asked for every remaining and confirmatory
experiment to run unattended on a Debian Jupyter pod ("Give me a no human no ai interruption
needed workflow for running all of the experiment that are needed to confirm ...").
The scope request is the user's. Not user-approved: the designs of the new phases 1ah, 1ai
and 1aj, the changes to 1ae and 1ag, and the server tooling (`tools/server/`,
`data/gomea-sr/`, the `phase_run.sh` GP-GOMEA manifests). All are agent-written and are
pre-registered in `SERVER-ROUND-PREREGISTRATION.md`. The long-deme and linear-scaling code
was merged into this branch (`514f602`) for the round; it is opt-in and was not separately
approved.

Deviations from the handoff's gate procedure that follow from instruction #1:

* The P1.0 → P1.5 stops are replaced by the review packets committed under `docs/gomea/`
  (one section per increment in `PHASE1-GATES.md`). They record what each gate would have
  asked for, so the user can review after the fact.
* The confirmatory manifest's practical-effect criterion and statistical protocol are
  **agent-proposed and pre-registered before confirmatory runs** (`PREREGISTRATION.md`).
  They are not user-approved thresholds.

**Server round 2 (2026-10-27):** the user asked for a second server round: "Okay using this
let's try this as one of the explorations and also what were that small test you recommended
for the linkage learning itself? Lets create a second set of experiments we can run on our
server to verify these please". After reading the draft, the user replied "Yes but I also
want to see the difference using a fitness as the generatio 0 helps or not so add another
test with a different way of ranking the knobs at generation 0", and then "With that you can
go ahead and give me insturctions to start this on my server". The scope requests are the
user's. Not user-approved: the details of phases 1ak-pilot, 1ak, 1al and 1am (written by the
agent and pre-registered in `SERVER-ROUND2-PREREGISTRATION.md`; the entropy and random
generation-0 rankings of 1am were the agent's choice), and the knob-cap code
(`--gomea-knob-cap` and related flags; opt-in, off by default).

**Server round 3 (2026-10-30):** the user asked: "So what about on continous domains,
according to their optimization, is there a better approach for continous domain's
integration? That requires low compute and as well as acceptalbe accuracy?". To the offer
of a literature review and a pre-registration draft, the user answered "Both". The user
then asked "Can you also add few more benchmarks that we didn't get around to testing yet
but are logged in our backlogs, let me see it and pick some of them to be incorporated in
this run" and selected A (size control), B (uniform start), C (four new datasets) and D
(Yac). To the full draft and its questions (including the 10 % accuracy limit in 1ap) the
user answered "Yes. It will be designed to run on our server over the weekends right?".
User-approved: the design in `SERVER-ROUND3-PREREGISTRATION.md` (phases 1an–1ar). The
design itself, the adoption rule of 1ap and the method settings are agent-written, from
the literature review `reports/Constant optimization in symbolic regression.md` (not
committed). Not user-approved: the constant-tuning code (`--const-opt`), which is still to
be written.

**Server round 3 amendment (2026-10-30):** for 1ap, the agent proposed adding
`--gomea-deme-store accepted` to the penalty arm (a correction for BACKLOG bug 4.3) and a
weaker penalty arm (0.001). The user chose "Add a 0.001 arm (Recommended)".

**Correction (2026-11-03):** the agent described the 0.001 arm as weaker when the user chose it.
It is 5× stronger than 0.005 (the penalty is `complexity / R`). The user's choice rested on the
agent's wrong description.

**Server round 4 (2026-11-03):** the user asked: "What if we remove the 250 evaluation per deme ...
And can we not test on different caps of the knobs? Not only on the 16?" The agent proposed the
design. The user answered: "1. Yes I approve this design." The user declined LM in the K arms
("3. No."), and about the constant-tuning round: "2. Discard this experiment entirely I don't think
it's worth exploring now. Maybe some other time when we are out of any other ideas." Agent-written,
not user-approved in detail: the adoption rule of 1as and the two secondary contrasts.

**Server round 5 (2026-11-03):** the user asked for three follow-up experiments, and that rounds 4
and 5 report their results separately. The agent wrote the design and the adoption rules. The user
answered: "Yes, I approve the round 5 design". Not user-approved: the code of the guard and of the
chain from round 4 to round 5, which are still to be written.

**Decisions on rounds 4 and 5 (2026-11-06):** the agent presented the results phase by phase.
* No evaluation cap: "lets make the no cap the default for all problems for now and move on to the
  LM option." This is against the 1as adoption rule, which kept BASE. The code default of
  `--gomea-max-evals-per-deme` is already no cap, so only the base arm of later rounds changes.
* LM-VAL: "Okay let's keep the LM-Val version as a good one and keep the experiment to test that
  with no evalaution cap one of the next experiments." LM stays not the default (2026-11-03).
* PEN125: "Keep PEN125, now go to the next experiment"
* LM with a penalty: "Add LM-VAL with PEN125 to the backlog that could be the next thing to test."

**Server round 6 (2026-11-06):** the agent proposed phase 1aw (arms, contrasts and adoption rules,
all agent-written). The user answered: "Yes I think for the next one, we should run the follow up
exepriments and the one last confirmation round of the combined settings." User-approved: the
design in `SERVER-ROUND6-PREREGISTRATION.md`. Not yet designed or approved: the confirmation round.

**Server round 7 (2026-11-06):** the agent proposed the confirmation round 1ax (fresh splits 21–30,
the pooled primary test, the choice of FINAL, all agent-written) and asked if the chain should stop
after round 6 for a decision. The user answered: "Yes I approve, and keep the chain without a
pause". User-approved: the design in `SERVER-ROUND7-PREREGISTRATION.md`. Not user-approved: the
code of the choice script and of the pooled test, which are still to be written.

**Population round and new order (2026-11-06):** the user asked: "I want the N=16 and a no
population size capped version. I also want a re-run of the round 4 which was trying to test the
knob cap with a limited population size when we raised the evaluation cap. We need to make sure
that the search isn't being constrainted with a limited population size from now on." On how to
size the population, the user said: "NOt an upper limit. Isn't there a constant we can tune in the
hill climbing to reduce the number of population we get by sampling? ... we need to reuse every
piece of code at our disposal in the classic and make the number of population size dynamic." The
agent proposed `--gomea-pop-size dynamic` from the classic hill-climbing count with
`--hc-fraction-of-nn`. On the order, the user said: "Yes yes we do that first. Then after that we
can make the remaining run next." On a control arm: "I would like to have one control experiment in
the Rounds 7 and 8 with the dynamic population. Not as dynamic as the previous runs but just to make
the comparison realistic for us." To the agent's reading of that request and the round 6 design,
the user answered: "Yes, that's what I mean, and I approve round 6". User-approved: the design in
`SERVER-ROUND6-PREREGISTRATION.md` (1ay, 1az, the pick rules, option A for rounds 7 and 8, the
control arms). The renumbering puts the LM-VAL round (1aw) as round 7 and the confirmation (1ax) as
round 8. Agent-written, not user-approved in detail: the fractions 2.0, 0.25 and 0.05, the
median-rank rule and the tie rule. Not user-approved: the code of the dynamic population, still to
be written.

**Decisions on rounds 6 to 8 (2026-11-09):** the agent presented the results of 1ay, 1az, 1aw and
1ax (`SERVER-ROUND6-FINDINGS.md` to `SERVER-ROUND8-FINDINGS.md`) and asked four questions. The user
answered: "No, I want the population to stay dynanmic, we will test it on other datasets as well.
Yes keep the LM-VAL as the default and we also would like to keep the PEN125 as it showed small
improvements still for not too much of compute."
* Population: dynamic. This is against the 1ay pick rule, which chose N = 16 (no fraction
  qualified). The user plans tests on other datasets.
* LM-VAL: the default.
* PEN125: kept.
* Agent's reading, not confirmed by the user: these three settings form the base of later
  regression experiments (dynamic with F = 0.05, the DYN pick of 1ay; LM-VAL; PEN125). They do not
  change the code defaults: `--const-opt-guard val` needs a validation file, which the runners
  make, so a code default needs its own design. The three settings never ran together. The
  closest arm is FINAL-DYN of 1ax, without PEN125.

**Server round 9 (2026-11-09):** the agent proposed a draft with phases 1ba, 1bb and 1bc and three
open points. The user answered: "1. Remove the time limit, we should measure the time it took yes
but we shouldn't cap it at a time limit. 2. Yes add one more arm. 3. Yes I approve."
* Point 1: no time limit. The agent chose an evaluation budget of 20,000 per run in its place (no
  run can stop without one), and kept a wall cap of 36,000 s only as a guard against a hung
  process.
* Point 2: the user approved one more arm in 1bc, with the cap at N = 16. The agent added two arms
  (N16 and N16-C250), because one arm alone cannot separate the cap from the population.
* User-approved: the design in `SERVER-ROUND9-PREREGISTRATION.md`. Agent-written, not
  user-approved in detail: the budget of 20,000, the second N = 16 arm, the datasets, splits and
  adoption rules. Not user-approved: the outcome of the Dow memory check.

**Round 9, Dow memory outcome (2026-11-09):** the agent reported that the reduced-candidate cache
(`representation.py`, `REDUCED_CANDIDATE_CACHE_SIZE`) holds most of the memory of GOMEA demes on
Dow (0 hits in the search; with the cache off, the output of one run was identical). It proposed
three options. The user first answered: "Yes, go with option 1" (the cache off for GOMEA only).
The agent explained why the cache exists and that it only changes CPU and memory. The user then
said: "So I guess instead of removing the cache, we should increase the memory limit for it."
* Option 1 is cancelled. The cache stays on for GOMEA and HC. No change under `pymoses`.
* The agent proposed the limits, and found a flaw in its own pre-registration (1bc: the secondary
  family of 18 can never give a verdict with 10 pairs). The user answered: "Yes to both, go ahead
  with your proposals".
  * `mem_limit_mb` 5,120 in every round 9 manifest except Dow (W stays 11); 8,192 for Dow (1ba
    and its extension) in its own plan step with `PER_RUN_MB` 8192 (W = 7).
  * 1bc: the 6 contrasts N16-C250 vs N16 form their own Holm family.
* Not user-approved: the code of the per-step `PER_RUN_MB`, still to be written.

**Decisions on round 9 (2026-11-10):** the agent presented the results of 1ba, 1bb and 1bc
(`SERVER-ROUND9-FINDINGS.md`) and asked four questions. The user answered: "1. Yes I agree with
the rule. Lets keep the dynamic population. 2. What do you mean by T1.2? 3. Leave it out. 4. Never
mind we have enough data." The agent explained T1.2 (`ROADMAP.md`). The user answered: "I want the
BASE-S please."
* Population: dynamic (F 0.05) stays the base, by the 1ba rule.
* Seeding: BASE-S is an arm of T1.2, against the 1bb rule (better on 1 of 4).
* Cap of 250: left out, by the 1bc rule.
* Memory at N = 16: no backlog item for the cache size.

**Round 10 (T1.2) draft (2026-11-10):** the user asked: "Yes, push it and write the T1.2
pre-registration". While the agent wrote it, the user added: "Wait if seeding didn't help quite as
we hopped it would, please add it as a separate control experiment on the next integration
experiment as we don't want to get a lower score only because of an oversight."
* BASE-S is a control arm with its own Holm family. The main result uses BASE only.
* Not user-approved: the rest of `SERVER-ROUND10-PREREGISTRATION.md` (arms, splits 31–40, memory
  limits, adoption rule).
* The user then said: "It's not fair to test the GOMEA with LM and the HC with LS. We need to make
  that fair for HC as well. Also we need to add another run for the HC with the widen search
  enabled, historically on another experiment, that gave a small rise to the result."
  * The HC arms get LM-VAL (HC-LM), which needs `--const-opt lm` for `-a hc` (a code change under
    `pymoses`). A second HC arm adds widen search (HC-LM-W).
* The user answered the open points: "1. Yes. With the new hill climbing option also added. 2. No
  fresh splits necessary. 3. Sure that works. The server has 64GB so I think that's fine. 4. No why
  do we need to establish that rule? I just want to see the results this time, we will talk about it
  when it's finished."
  * User-approved: the arms BASE, NOCAP, HC-LM, HC-LM-W and the control BASE-S; no fresh splits;
    the memory limits (Dow 16,384 MB, Tow 8,192 MB); no adoption rule.
  * The agent's reading, not confirmed: "the new hill climbing option" is LM for `-a hc`, so the
    code change is approved. The agent chose splits 1–10.
* **Review of the implementation (2026-11-10):** HC-LM-W did no LM. With widen search, HC used all
  20,000 evaluations in 1 deme, so LM had no budget (local check on Air, Bos, Tow and Yac). The agent
  asked what to do with HC-LM-W. The user chose the option "Reserve LM budget (Recommended)": with
  widen search plus LM, HC stops 500 evaluations early, so LM runs once on the best program.
  * Agent-written, not user-approved: the reserve is min(500, budget // 2), so a small smoke budget
    still leaves evaluations for the climb.

**Round 10 results and the next round (2026-11-11):** the agent presented the 1bd results and the
deme counts and sizes. The agent recommended: "1. Keep BASE as the compact reference. 2. Use HC-LM
as the accuracy baseline that every GOMEA change must be compared with. 3. Make the next experiment
test the deme count in GOMEA, with the program size controlled." The user answered: "Agreed to the
1 and 2. Not sure what you meant by 3". The agent explained point 3. The user answered: "Yes, check
the code and write the draft".
* User-approved: BASE stays the compact reference; HC-LM is the accuracy baseline.
* User-approved: a draft for a round on the deme count in GOMEA.
* Not user-approved: the content of `SERVER-ROUND11-PREREGISTRATION.md` (arms, values, splits 31–40,
  contrasts, verdicts, pilot gate, memory limits).
* The agent asked four questions on the round 11 draft. The user answered: "1. Results only. 2.
  Explain what you mean by that. 3. Yes let's do split this time. 4. Yes let's go with that."
  * User-approved: results only (no adoption rule); fresh splits 31–40; the arm BASE-R (an LM
    reserve for GOMEA, a code change under `pymoses`).
  * Open: the values of the deme-length arms (question 2).
* The agent explained question 2 and showed that `--gomea-stall-gens 1` saves only about 3 % of the
  budget. It proposed deme caps D5 and D10 in place of BASE-STALL1, and offered D20. The user
  answered: "All three."
  * User-approved: the arms BASE-D5, BASE-D10 and BASE-D20; BASE-STALL1 leaves the round.
  * Not user-approved: the BASE-R rule (`--const-opt-reserve 500`, the HC-LM-W formula), the
    contrasts and Holm families, the pilot gate and the memory limits.
* **Review of the round 11 implementation (2026-11-11):** the pilot gate passed. The agent's RV16
  review found two errors in its own pre-registration text: after the first deme, every D10 and
  D20 deme stops inside generation 0, as C250 did; and BASE-R also adds a few tiny demes with
  repeated LM, so it does not change only the LM budget. The agent asked two questions. The user
  chose the options "Run as built (Recommended)" for the D arms and "Keep, fix the text
  (Recommended)" for BASE-R.
  * User-approved: run BASE-D5, BASE-D10 and BASE-D20 as built; keep BASE-R; correct the
    pre-registration text.
  * Agent-written, not user-approved: the wording of the corrections in
    `SERVER-ROUND11-PREREGISTRATION.md`.
  * Not user-approved by this answer: the unplanned code changes 709b27f (the deme-share fix under
    `pymoses`) and 5ee8c83 (the split-range requirement in `orchestrate.py`). The agent reported
    them in the review.

**Round 11 results (2026-11-16):** the agent presented the results and the per-dataset values. The
user asked: "Due to a lower program size and a better running time, is it fair to pick the base
configuration for the time being? While the HC-LM being next in line incase the GOMEA can't find
further tailored improvements?" The agent answered yes, with limits (large losses on Con, Air and
Tow; no LM budget in 12 BASE runs on Dow and Tow), and offered to record the decision once the
user confirms it.
* Not yet a decision: the user has not confirmed "BASE stays the default, HC-LM next in line".
* The user then wrote: "Check the BASE-R failure case to consider it as a replacement for Base if it
  works really well on datasets that BASE is now failing. Add this to the next set of actions."
  * User-approved: task T1.5 in `ROADMAP.md` (explain the BASE-R failure case; compare BASE-R on
    the datasets where BASE is weak).
  * Agent-written, not user-approved: the steps of T1.5 and the choice of Con, Air, Tow and Dow as
    the datasets where BASE is weak.
* The user confirmed: "Yes, record the decision and push the commits."
  * User-approved: BASE stays the default for the time being; HC-LM is next in line if GOMEA finds
    no further improvements.
  * User-approved: the push of the round 11 findings, the T1.5 roadmap task and this record.
* **LM on more programs of a deme (2026-11-16):** the user asked: "What would happen if we actually
  make sure that every unique population that is about to get merged into the meta population gets
  it's own LM tunning? Instead of only one? Would that improve accuracy?" The agent answered that
  LM on every kept program would cost 2.5–8 times the run budget, and proposed LM on the top k
  programs of each deme. The user answered: "Yes, add it to the roadmap after T1.5".
  * User-approved: task T1.6 in `ROADMAP.md`, after T1.5.
  * Agent-written, not user-approved: the T1.6 proposal (k = 5, the arms, the datasets, the measures).
* **T1.5 and round 12 (2026-11-16):** the user wrote: "Okay good. Go ahead with the T1.5 and T1.6.
  And if possible I would also like for us to set up a sequential test for the next tier of ideas,
  the T2.* ideas. Can you tell me how we can do both so the final run can finish both in the end?"
  The agent did T1.5 steps 1 and 2 (`SERVER-ROUND11-FINDINGS.md`, "Follow-up: T1.5"), proposed one
  round 12 plan, and asked four questions. The user chose:
  1. Reference: "BASE stays, BASE-R as an arm".
  2. T2 reference: "Fixed now (Recommended)".
  3. Splits: "Fresh splits 41–50 (Recommended)".
  4. Scope: "T1.6 and all of T2.1–T2.4 (Recommended)".
  * User-approved: BASE stays the reference; BASE-R is an arm of round 12; one fixed reference for
    all arms; fresh splits 41–50; round 12 includes T1.6 and T2.1–T2.4; an idea whose code is not
    ready leaves the round.
  * Agent-written, not user-approved: the round 12 layout (one regression phase with 8 arms and a
    mux11 phase for T2.1), the code grouping for the subagents, and the time estimate. The round 12
    pre-registration needs the user's approval before the implementation.
  * Agent reading, not confirmed: "Okay good" approves the update of the out-of-date records
    (findings log, roadmap status, backlog, README) before T1.5.
* **Round 12 pre-registration (2026-11-16):** the agent presented the draft
  (`SERVER-ROUND12-PREREGISTRATION.md`, commit f87b782) with its own choices listed (BASE-TLS
  without LM, BASE-LME with genotype write-back, P = 6 × training rows for BASE-DIV, the mux11
  phase, results only, the pilot gate, about 17–20 h). The user answered: "I approve."
  * User-approved: the round 12 pre-registration as drafted, and the start of the implementation by
    subagents in separate clones.
  * Not approved by this answer: any push.
* **Round 12 implementation review (2026-11-16):** the three code clones reported. Clone A found
  that T2.3 also tunes the zero coefficients that knob building inserts (very large programs), and
  that T1.6 gets no LM budget when the last deme uses the whole budget. The agent asked two
  questions. The user chose "Tune non-zero constants only (Recommended)" and "Add the reserve to
  BASE-K5 (Recommended)".
  * User-approved: BASE-LME tunes only non-zero constants; BASE-K5 = BASE + `--const-opt-reserve
    500` + `--const-opt-top-k 5`, with its main contrast against BASE-R.
  * The agent said that it would fix the T2.3 deme-end fault (removal of wrong deme entries) in a
    separate code path for that arm, unless the user objects. The user did not object.
* **Round 12 pilot gate (2026-11-16):** all pilot runs ended ok and BASE-LME stayed far below the
  50 % LM limit. The BASE-DIV penalty passed on Con (median 2.4–10.8 % of the selection window) and
  failed on Dow (0.10 %), because Dow has one deme. The agent asked. The user chose "Run BASE-DIV
  as built (Recommended)".
  * User-approved: BASE-DIV runs with P = 6 × training rows; the report states that it cannot act
    on one-deme datasets.
* **Round 12 push and server run (2026-11-16):** the agent gave the RV16 findings of the round 12
  build, the smoke result and the test evidence, and asked: "Do you approve the push of these 25
  commits to `origin/experiment/moses-gomea-discrete`?" The user answered: "Yes".
  * User-approved: the push of `bdd056e..c26a3c5`. The user then ran the server steps, and round
    12 ran at `c26a3c5` (2026-11-16 14:33Z to 2026-11-17 10:33Z).
* **Round 12 results (2026-11-18):** the agent presented the results (`SERVER-ROUND12-FINDINGS.md`)
  and asked whether to write the findings and update the records. The user answered: "Yes, write
  the findings and update the records. And set up the next set of tests we had planned next."
  * User-approved: the round 12 findings file and the record updates (findings log, roadmap,
    backlog, README), committed locally; the set-up of the next tests.
  * Not approved by this answer: any push; a change of the reference. BASE stays the reference
    until the user decides (agent reading).
  * Agent reading, not confirmed: "the next set of tests we had planned next" is the round that
    combines the round 12 winners (round 12 pre-registration, "Limits"). Its scope needs the
    user's choices before a pre-registration.
* **Round 13 frame (2026-11-18):** after the round 12 records, the agent asked three questions. The
  user chose:
  1. Reference: "Keep BASE, confirm TLS (Recommended)".
  2. Arms with BASE, HC-LM and BASE-TLS: "TLS + NP (Recommended), TLS + guard (Recommended), TLS
     + LM per term (T3.1)".
  3. Data: "Fresh splits 51–60 (Recommended)".
  * The user then wrote: "I also want us to add few more ideas from the backlog so we can start
    testing new ideas as well." The agent asked two more questions. The user chose "ε-lexicase
    selection (Recommended), Pole safeguard (Recommended)" for round 13, and "No tier 2 note now".
  * User-approved: BASE stays the reference and round 13 repeats BASE-TLS; round 13 arms TLS + NP,
    TLS + guard, TLS + LM per term (T3.1), ε-lexicase selection and the pole safeguard; fresh
    splits 51–60; no tier 2 feasibility note other than T3.1.
  * Agent-written, not user-approved: `T3.1-FEASIBILITY.md` and the round 13 pre-registration draft
    (`SERVER-ROUND13-PREREGISTRATION.md`: the option rules, the guard at the final choice, the
    pole-check thresholds, the ε rule, the confirmation rule, the contrasts, the pilot gate and the
    time estimate). Both need the user's decision before the implementation.
* **Round 13 pre-registration and T3.1 (2026-11-18):** the agent presented the draft
  (`SERVER-ROUND13-PREREGISTRATION.md`, commit 70a810a) with its own choices listed (TLS-G guards
  only the final choice; the pole check with 256 probes, a 10 % margin and the factor 10, one
  evaluation for each probe pass; the MAD ε and the Boltzmann pool for ε-lexicase, recomputes not
  counted; TLS size = nodes + terms; the confirmation rule; clipped test NMSE for all arms; about
  15–18 h) and the T3.1 note (`T3.1-FEASIBILITY.md`). It asked: "Do you approve the round 13
  pre-registration (`docs/gomea/SERVER-ROUND13-PREREGISTRATION.md`) and T3.1 as the arm TLS-LM?"
  The user answered: "Yes."
  * User-approved: the round 13 pre-registration as drafted; T3.1 as the arm TLS-LM; the start of
    the implementation by subagents in separate clones (E, F, then G).
  * Not approved by this answer: any push.
* **Scratch deletion (2026-11-18):** the agent asked to delete 4 old scratch folders to free
  `/tmp` for the full suite and a new smoke run (the old smoke rig `r13smoke`, 1.2 GB;
  `r13g/pt-full`; `r13g/dry13`; `../pyMoses-round13g-scratch`). The user answered: "Delete all 4
  (Recommended)". The agent deleted them.
* **Round 13 push and server run (2026-11-18):** the agent gave the RV16 findings of the round 13
  build (no blocking finding, 4 nits), the full-suite, smoke and dry-run evidence, and asked: "Do
  you approve the push of the 20 commits (706b447..593b600) to `origin
  experiment/moses-gomea-discrete`?" The user answered: "yes and give me the step by step server
  instructions".
  * User-approved: the push of `c26a3c5..593b600`. The user then ran the server steps, and round
    13 ran at `593b600` (2026-11-18 13:53Z to 2026-11-19 04:21Z).
  * User instruction on the server steps: "No no no, I want to run everything in one go. What the
    heck is wrong with you? That's what we have been doing until now, I don't want to remember
    having to run the next run after the smoke run". The server steps are: check that no round
    runs, `git pull --ff-only`, `setup.sh`, then `start.sh --plan roundNN`. No separate server
    smoke run.
* **Round 13 results (2026-11-19):** before the round the agent wrote that it writes the findings
  and records the push approval and the review nits when the bundle comes back. The user answered:
  "That's more like it. Thanks", and later: "Test finished. Result stored in the MOSES folder".
  * Agent reading, not confirmed: this is the go-ahead for the round 13 findings file and the
    record updates (findings log, roadmap, backlog, README), committed locally.
  * Not approved: any push; a change of the reference. The confirmation rule proposes BASE-TLS as
    the new reference; BASE stays the reference until the user decides.
* **Round 13 decision: the reference (2026-11-19):** the agent gave the round 13 results, the
  proposal of the confirmation rule (BASE-TLS), the per-run table of BASE-TLS against TLS-NP, and
  the options (BASE-TLS, keep BASE, TLS-NP). The user answered: "I want to make BASE-TLS as a
  default for now. But the TLS-NP needs to follow it next."
  * User-approved: BASE-TLS (the BASE flags with `--linear-scaling terms --const-opt none`) is the
    reference and the default of later regression experiments, for now. TLS-NP (BASE-TLS with
    `--gomea-fos np`) is next in line.
  * Agent reading, not confirmed: "default" means the default of the experiments, as for BASE
    before; the code defaults of the CLI do not change. "Next in line" for TLS-NP is as HC-LM was
    before (the first alternative to the reference). HC-LM stays the accuracy baseline.
  * Not approved by this answer: any push.
* **Round 14 scope and the fix (2026-11-19):** the agent listed the open backlog items (section 12
  and stage 3) and recommended: fix 12.1 and the four nits first; then a round with T3.1 plus the
  LM reserve, TLS-NP with LM, NP without LM and linear baselines; the T3.4 note in parallel. It
  asked: "Do you want me to draft the round 14 frame like this, or do you want a different
  choice?" The user answered: "Okay let's go with the fix and run all the smaller ideas in more
  than on round if we have to but the runs if they need to be more than one round, they need to
  run sequentially."
  * User-approved: the fix of 12.1 (started in clone H); the smaller ideas of backlog section 12
    in the next round or rounds; if more than one round is needed, they run one after the other.
  * Agent reading, not confirmed: "the fix" includes the four RV16 nits (12.2), as in the
    recommendation; "all the smaller ideas" are 12.3, 12.4, 12.6, 12.7 and 12.10; ε-lexicase
    (12.5) stays out, as the agent recommended; the T3.4 note is not started (the answer did not
    name it); "run sequentially" means that a second round starts by itself after the first (a
    chain), so that the user starts the rounds only once.
  * Not approved by this answer: any push; the round 14 pre-registration (a draft).
* **Round 14 pre-registration (2026-11-19):** the agent presented the draft
  (`SERVER-ROUND14-PREREGISTRATION.md`, commit 9e32ecc) with its choices listed (the reserve of 500
  for the three LM arms; the relative pole rule S(tuned) > 10 · max(S(old), R) on NP-LMR; the ridge
  grid 10^-6 to 10^3 chosen on the validation rows; the reference rule; the pilot gate; ε-lexicase,
  12.8, 12.9 and the T3.4 note left out; the four nits in the fix; one round of about 14–16 h). It
  asked: "Do you approve the round 14 pre-registration
  (`docs/gomea/SERVER-ROUND14-PREREGISTRATION.md`)?" The user answered: "Yes".
  * User-approved: the round 14 pre-registration as drafted; the implementation by subagents in
    separate clones (H in progress, then I, then J).
  * Not approved by this answer: any push.
* **Origin of the pole rule (2026-11-19):** the user asked where the idea for PSR (the relative pole
  rule `box-rel`) came from. The agent answered that it is its own idea, designed after the round 13
  rejections, not from a paper, and named related published methods. The user answered: "Okay
  track it's origin so we can approve or rejct it in the future."
  * Done: the origin is recorded in `BACKLOG.md` 12.3, the round 14 pre-registration (NP-LMR-PSR)
    and `ROADMAP.md`.
  * User decision pending: approve or reject the rule after the round 14 results. Until then it
    is not a setting. The round 14 arm NP-LMR-PSR runs as approved.
* **Round 14 RV16 findings and push (2026-11-19):** the agent gave the five RV16 nits unchanged
  (no blocking finding) and recommended: text corrections for findings 1, 2 and 5; the two missing
  LM counts of finding 3 counted from `summary.json` in the findings; for finding 4 a choice
  between (a) no change and (b) a descriptive contrast TLSNP-LMR vs BASE-TLS added before the run.
  The user answered: "Sure let's go wit hthe fixes and option b for the item 4. Then you can push
  and notify me so we can start a server run".
  * User-approved: the corrections of findings 1, 2, 3 and 5 as recommended; option b of finding 4
    (the contrast is descriptive, 14 descriptive contrasts, the primary family stays at 5); the
    push of the branch with these changes to `origin/experiment/moses-gomea-discrete`; the round
    14 server run after the push.
  * Agent reading, not confirmed: the reporting rule for the added contrast (the agent reports it
    if its Holm p is below 0.025 and its ratio at least 10 % below 1; the user decides).
* **Scratch deletion after the round 14 push (2026-11-19):** the agent listed 8 folders with their
  sizes (the clones `pyMoses-round14h`, `pyMoses-round14i`, `pyMoses-round14j`,
  `pyMoses-round14j-smoke` and `pyMoses-rv16-r14`; the scratchpad folders `r13smoke2` and `r13g`;
  the contents of `pyMoses-suite-tmp`) and asked to delete them. The user answered: "Yesssssssss".
  * Done: the 8 folders are deleted; no running process used them. `/` had 22 GB free after it.
  * Not approved by this answer: the 19 older clones (rounds 2–13, `pyMoses-dowmem`,
    `pyMoses-agent-guide`); they stay.
* **Round 14 results (2026-11-20):** the user wrote "Run finished. Result in MOSES as usual." The
  agent analyzed the bundle `bundle-final-20261120T003450Z.tar.gz` against the pre-registration
  (`SERVER-ROUND14-FINDINGS.md`). This message is not a decision.
  * Rule result: BASE-TLS stays the reference; TLS-NP stays next in line.
  * User decision pending: approve or reject the relative pole rule (`box-rel`; agent
    recommendation: reject); the scope of the next round (`BACKLOG.md` section 13).
  * Not approved: any push.
* **Round 14 decisions and push (2026-11-20):** the agent asked: (1) approve or reject the relative
  pole rule (`box-rel`; recommendation: reject); (2) the scope of the next round (`BACKLOG.md`
  section 13); (3) the push of `b301b17`. The user answered: "1. Yes let's reject it. 2. Don't start
  any of these 3. Push it yes and we should chat about the next set of ideas."
  * User decisions: the relative pole rule is rejected as a setting (the code stays opt-in);
    nothing of `BACKLOG.md` section 13 starts; the next ideas are discussed with the user first.
  * User-approved: the push of the branch to `origin/experiment/moses-gomea-discrete`.
  * Agent reading, not confirmed: the push includes this record of the decisions (one commit on
    top of `b301b17`).
* **T3.4 feasibility note requested (2026-11-20):** the user asked "What happened to the new way of
  representation building?" The agent answered that T3.4 was not started (its reading of the
  round 14 scope, not confirmed). The user then wrote: "Let's see the note on the IT first, how it
  would integrate into our current latest reference and how we should build it? Does our current
  search also consider non linear programs when searching or only consider linear alone? Can you
  tell me from the logs if that's the case or not?"
  * Done: `T3.4-FEASIBILITY.md` (a note only; nothing designed or built), with the answer from the
    round 14 logs.
  * User decision pending: the choices at the end of the note.
  * Not approved: any design, code or push.
* **T3.4 order: IT with GOMEA outside MOSES first (2026-11-20):** after the T3.4 note and a
  discussion, the user said that the linkage research question is the reason for T3.4 ("No I think
  I like the research question"), then: "Okay add this to the backlog so we first explore IT with
  GP-GOMEA before using it in our pyMOSES to reduce noise."
  * User decision: IT is first explored with GOMEA outside the MOSES loop; T3.4 in pyMOSES waits
    for that result (`BACKLOG.md` 13.9).
  * Open, for the user: which code runs it (the authors' GP-GOMEA C++, or the GOMEA engine ported
    in `pymoses/gomea` with a stand-alone IT harness).
  * Not approved: any design, code or push.
* **Backlog 13.9, the code (2026-11-20):** the agent recommended option (b), the GOMEA engine ported
  in `pymoses/gomea` with a stand-alone IT harness outside the MOSES loop. The user answered:
  "Option b."
  * User decision: option (b) for backlog 13.9.
  * Not approved: any design, code or push.
* **IT linkage study design (2026-11-20):** the agent explained that GP-GOMEA's tree template also
  has fixed positions and recommended IT only. The user answered: "I want to test the first two
  options. [...] replace the GOMEA's template with IT to see the linkage learning it uses has an
  effect, keeping this switch we test it with different type of linkage learning, the UNI, RT, LT,
  LT-B and the structural [...] and if we don't have the numbers for the GOMEA's performance with
  the template used alone for those different tests, we also need to run that experiment as well.
  [...] Don't do any implementation yet, just write a document that another agent can use to start
  it's implementation in detail from and let me know when you are done."
  * User decisions: a 2 × 5 design (IT and the template; UNI, RT, LT, LT-B, node proximity); no
    implementation yet.
  * Done: `IT-LINKAGE-STUDY-PLAN.md`; `BACKLOG.md` 13.9 points to it.
  * User decisions pending: D1–D7 of the plan.
  * Not approved: any implementation, pre-registration or push.
* **IT linkage study decisions and push (2026-11-20):** the agent asked whether the user accepts
  D1–D7 of `IT-LINKAGE-STUDY-PLAN.md` and whether to push the four local commits. The user answered:
  "Accept D1–D7 as recommended and push the commits and does the 400 CPU hours still a thing? How
  many days does this estimate take to finish?"
  * User-approved: D1–D7 as recommended; the push of the branch to
    `origin/experiment/moses-gomea-discrete`.
  * Agent correction before the push: the CPU estimate assumed 500 training rows; corrected for the
    real row counts (plan, section 9).
  * Agent reading, not confirmed: the push includes this record and the estimate correction (one
    commit on top of the four).
  * Not approved: any implementation start; a server run.
* **IT linkage study: build (2026-11-20):** after the plan and D1–D7, the user wrote (in this
  chat): "So I have made a plan on what we need to test next in a different chat. Can you see it?
  Build everything you need to make the test happen and let me know when you are done so we can set
  it up on the server."
  * User-approved: the implementation of `IT-LINKAGE-STUDY-PLAN.md` by subagents in separate clones
    (clone K, sections 4–6 and 8.1–8.2; clone L, splits 71–80, configs, plan, pilot, gates, dry
    run, local smoke run), the merge, the full suite and the RV16 review.
  * Agent reading, not confirmed: "everything you need" includes the pre-registration, written after
    the pilot (plan, section 10; `BACKLOG.md` 13.9), for the user's approval before the server run.
  * Not approved: any push; a server run; the pre-registration itself.
* **Round 15 decisions, pre-registration and push (2026-11-20):** the agent reported the build
  (clones K, G and L), the gates (gate 1 passed, 15 of 15 pairs; gate 2 passed by the plan's wording;
  gates 3 and 4 passed), the full suite (10,419 passed, 6 skipped) and the RV16 review (no blocking
  finding, 5 nits, given unchanged), and asked five questions with recommendations: (1) accept gate
  2 as passed by the plan's wording; (2) approve the stop-rule amendment (10 generations with no new
  evaluation; 300 generations at most); (3) apply the five RV16 recommendations before the push;
  (4) approve `SERVER-ROUND15-PREREGISTRATION.md`; (5) push. The user answered: "Yes I agree with
  your recommendations for the above 5 decisions. Go ahead".
  * User-approved: gate 2 counts as passed by the plan's wording ("finds the true terms"); the stop
    rule (c) and (d); the five RV16 recommendations (nit 1: the round summary and the scoreboard show
    the contrast name and all four arms of an interaction row; nit 2: correct the docstring of
    `linkage_report.py`; nit 3: a warning in `SERVER-RUN.md` to start `round15` only and not to use
    a partial report; nit 4: correct the stall-rule argument and make the pilot numbers agree; nit 5:
    a limit line that sizes are not comparable across the genomes); the round 15 pre-registration;
    the push of the branch after the nit fixes; the server run of round 15 (`round15`, which starts
    `round15b`).
* **Round 15 results (2026-11-23):** the user wrote "All runs have finished, the files have been
  copied into MOSES's folder. Can you review them and tell me what the findings are along with why
  we needed to run those experiments in the first place? Thanks." The agent analyzed the two bundles
  against the pre-registration (`SERVER-ROUND15-FINDINGS.md`). This message is not a decision.
  * User decisions pending: phase B and T3.4 (`BACKLOG.md` section 14, item 1; agent
    recommendation: do not build them for the linkage reason).
  * Not approved: any push.
* **Round 15 push and the next direction (2026-11-23):** the agent asked whether to push the round 15
  findings (`97b4ea6`) and whether to stop the linkage line, and proposed two tracks for the next
  work (track 1: a small round 16 on the round 14 gaps, backlog 13.2–13.5; track 2: a feasibility
  note for T3.2, real-valued GOMEA on the constants). The user answered: "Push it, and let's go
  straight to the real-valued GOMEA please."
  * User-approved: the push of the branch to `origin/experiment/moses-gomea-discrete`; track 2:
    T3.2 is next.
  * Agent reading, not confirmed: "go straight to" means T3.2 before track 1 (round 16 is not
    started), and T3.2 starts with its feasibility note (`ROADMAP.md`, stage 3 rule); phase B and
    T3.4 are not chosen now (the user did not answer the stop question directly).
  * Not approved: any design or code for T3.2 before the user decides on the note.
* **T3.2 option (2026-11-23):** the agent presented `T3.2-FEASIBILITY.md` (options A, B and C, and
  the build order: spike, design note and code pre-registration, clone, pilot, round). The user
  asked what the other options were, then answered: "Okay let's start from C but we will be trying A
  later on."
  * User decisions: T3.2 starts with option C (keep the codes, add RV steps on the non-zero genes);
    option A (split each gene into an on/off bit and a real value) is tried later.
  * Agent reading, not confirmed: the answer approves the next step of the note's build order, the
    code spike (no commit to the branch); the other choices of the note (the real-valued FOS, the
    guard, the rivals) stay open until the design note and the pre-registration.
  * Not approved: any code on the branch, a pre-registration, a push.
* **T3.2 spike 2 (2026-11-23):** after the first spike, the agent recommended a second spike with
  controls, and said that the first spike had no AMS and AVS because its brief made them optional.
  The user asked about the structure-only convergence rule, how GP-RV-GOMEA handles it, the absorbed
  constants, and whether the spike started from GP-RV-GOMEA code (none is public), then wrote: "Then
  you might benefit from using the RV-GOMEA paper to draw inspiration of how these features are
  implemented because I don't think the GP-RV-GOMEA reliably explains that piece of the algorithm."
  * Done: the RV-GOMEA core (Bouter et al. 2017, Algorithms 1–4) is in `T3.2-FEASIBILITY.md` (appendix).
  * Agent reading, not confirmed: the message approves the second spike with the RV-GOMEA core and the
    controls. The agent started it, and fixed its gate before the runs (old splits s1–s3 of Con, EnH,
    Yac, Dow, Tow; training NMSE only; an arm passes if its median ratio against `off` is at most
    1.00 and it is lower in at least 8 of 15 runs). The user can stop or change it.
  * Not approved: any code on the branch, a pre-registration, a push.
* **T3.2 spike 2 result and the budget round (2026-11-23):** the agent reported that all three arms
  of spike 2 failed the gate (`rvg` 1.234, `rvg-cap` 1.285, `rvg-late` 1.027), the seed confound,
  the deme counts and the progression of the best-so-far training error, and recommended to stop
  T3.2. The user asked whether the fixed problems would give a better result, how GP-RV-GOMEA
  compares with GP-GOMEA, whether the per-generation cap was set (the agreed cap was per deme, 15 %,
  in `rvg-cap` only; it held), and how many demes the RV arms had. Then the user asked: "Can we test
  if increasing the number of evaluation for everyone has a better effect in the long term? [...] I
  don't want to run this on the local machine if you think it would take longer but I do want to
  know how much better the result is going to be in the end and make sure we cover all of our bases
  so that we can understand this better." The agent proposed a server round (arms `off`, `rvg`,
  `rvg-late`; 20,000 and 100,000 evaluations; 7 data sets; 10 fresh splits; the seed fix first) and
  asked about 7 or 10 data sets and TLS-LMR. The user answered: "Yes I agree lets run it on the
  server, let me know when you are done with all the fixes you need to do so I can start setting it
  up on the server."
  * User decisions: server round 16 with 20,000 and 100,000 evaluations for every arm (the user's
    idea); the agent builds everything first.
  * Agent reading, not confirmed: "I agree" approves the proposal as written: 7 data sets, no
    TLS-LMR (the user did not answer these two questions). The pre-registration draft
    (`SERVER-ROUND16-PREREGISTRATION.md`) says so.
  * Not approved: the pre-registration text, a push.
* **Round 16 RV16 review, finding 1 and the nits (2026-11-23):** the review of 2d407b2..f121da0 (a
  review subagent that did not write the code) found 1 blocking finding (the `anytime` checkpoints
  have the resolution of one generation, up to 7,700 evaluations) and 7 nits. The agent gave all
  findings unchanged and recommended option a (an opt-in exact best-so-far trace for all 6 arms)
  and fixes for nits 2–7 (no change for nit 8). The user answered: "Yes go ahead with the a option
  and you can fix the Nits."
  * User decisions: option a; the nits are fixed.
  * Agent reading, not confirmed: "the Nits" includes nit 8; the agent fixes it with a digest of
    the initial genotypes in the same opt-in log option, so the pilot can compare genotypes.
  * Not approved: the pre-registration text, a push.
* **Round 16 hand-over and push (2026-11-24):** the agent reported the pilot result (gate item 3
  failed; the 100,000 arms get 8,192 MB), the new estimate (about 36–40 h, two plans that chain) and
  the RV16 findings of rounds 2 and 3 unchanged (6 nits, no blocking finding), and asked to approve
  the pre-registration and the push. The user answered: "Leave out the nits please. Just tell me the
  exact steps left to set it up on the server.", then "Yes" to the push.
  * User decisions: the 6 nits are not fixed now.
  * User-approved: the push of the branch to `origin/experiment/moses-gomea-discrete`
    (`45d5ca5..6dc84b3`).
  * Not confirmed: an explicit approval of the pre-registration text (the user asked for the set-up
    steps and approved the push).
* **HC-TLS to the backlog (2026-11-24):** the user asked: "Did we use similar settings and test it
  against HC?" The agent answered that every HC comparison since round 11 used HC-LM (plain scaling,
  LM, no deme cap) and proposed HC-TLS. The user answered: "Yes add it to the backlog".
  * Done: `BACKLOG.md` 15.1 (`cb4d25b`). Not started, not approved as a round.
* **TLS-LMR next in line (2026-11-24):** the user asked: "Why did we pick the BASE-TLS over the
  TLS-LMR if TLS-LMR was still a lot better?" The agent explained the reference rule (TLS-LMR 0.980,
  63/23, Holm p 2.6e-6, inside the 10 % band: a tie) and recommended to name TLS-LMR next in line
  with TLS-NP. The user answered: "Name TLS-LMR next in line with TLS-NP".
  * User decision: TLS-LMR (the round 14 arm: BASE-TLS + `--const-opt lm --const-opt-guard val
    --const-opt-reserve 500`) is next in line with TLS-NP. BASE-TLS stays the reference.
  * Agent reading, not confirmed: the reserve of 500 is part of TLS-LMR as named; the reserve as a
    setting of its own stays undecided.
  * Not changed: round 16 (pushed, its arms stay) and the CLI defaults.
* **HC-LM at 100,000 evaluations as the round after round 16 (2026-11-24):** the user asked whether
  more evaluations can show the difference between BASE-TLS and HC-LM. The agent showed the late
  progress per dataset (rounds 13 and 14), said that round 16 has no HC-LM arm, and proposed a
  follow-up round paired with round 16. The user answered: "Yes".
  * User decision: the follow-up round goes in the backlog as the next round after round 16
    (`BACKLOG.md` 15.2, `ROADMAP.md`).
  * Not approved: its design, a pre-registration, any code.
* **The SRBench 2025 comparison to the backlog (2026-11-25):** the user gave a task text ("MOSES
  Continuous Domain Benchmarking": MOSES, MOSES with GOMEA, and MOSES with GOMEA and constant
  optimization, against GP-RV-GOMEA, Operon and PySR on SRBench 2025) and wrote: "Add it in the
  backlog for future experimentation".
  * Done: `BACKLOG.md` 15.3 (the user's text unchanged, then agent notes) and a line in
    `ROADMAP.md`.
  * Not approved: the arm mapping, GP-GOMEA as an extra arm, the budget, any design or code.
* **The open points of backlog 15.3 (2026-11-26):** the user answered: "existing MOSES is C++ MOSES
  but if comparison of run time isn't fair with that we can go with pyMoses." / "yes gp-gomea should
  join as an extra arm." / "ideally time and evaluation both but if comparing time isn't fair we can
  resort to evalaution" / "SRBench data is better imo."
  * User decisions: existing MOSES = C++ MOSES (pyMoses HC if the run-time comparison is not fair);
    GP-GOMEA joins; both budgets, or evaluations only if time is not fair; SRBench data.
  * Agent reading, not confirmed: the pyMoses contrasts use equal evaluations; C++ MOSES gets both
    budgets against the compiled methods; contrast 1 uses pyMoses HC; "SRBench data" means the
    SRBench 2025 sets (both tracks).
  * Done: `BACKLOG.md` 15.3. Still not approved: a design, a pre-registration, any code.
* **HC with no deme cap (2026-11-26):** the agent listed the HC deme cap as an open point of the
  round after round 16 (backlog 15.2). The user answered: "I don't want HC to have a deme cap that
  was a limitation created because of the other algorithms and HC doesn't seem to need it."
  * User decision: HC arms (HC-LM, HC-TLS) run with no deme cap. This replaces the rule of
    2026-10-15 (HC with the GOMEA arm's per-deme cap).
  * Done: `BACKLOG.md` 15.1 and 15.2. Not approved yet: the design and the pre-registration of the
    round.
* **Round 17 pre-registration (2026-11-26):** the agent asked whether "normal HC" means HC-LM or
  classic HC, and whether to write the pre-registration of the HC round now. The user answered:
  "HC-LM, and write the pre-registration now."
  * User decisions: "normal HC" is HC-LM; the pre-registration is written now
    (`SERVER-ROUND17-PREREGISTRATION.md`, draft).
  * Agent-written, not approved: the questions and contrasts, the Dow rule (Dow out of every
    verdict), the proposal to leave out HC on Dow at 100,000, the HC-TLS check, the pilot gate,
    the memory limits and the estimate (about 250 CPU-h).
  * Not approved yet: the text of the pre-registration, any code.
* **Round 17 approved (2026-11-26):** the agent asked for approval of the pre-registration and
  recommended to leave out HC on Dow at 100,000. The user answered: "Approved, leave out Dow at
  100K".
  * User decisions: the pre-registration text is approved (`SERVER-ROUND17-PREREGISTRATION.md`);
    HC does not run on Dow at 100,000 (260 runs).
  * Next: the implementation by subagents in separate clones, the pilot, the RV16 review, and the
    push only with a fresh approval. Round 17 starts on the server only after round 16b has ended.
* **Knob diagnostics D1–D3 to the backlog (2026-11-26):** the user asked whether the knob format is
  the bottleneck and whether the knobs can take a format that uses a distribution, as in the
  GP-RV-GOMEA paper. The agent proposed D1 (grid statistics, no new runs), D2 (scale-aware contin
  knobs) and D3 (the constant distribution carried across demes) before option A. The user
  answered: "Yes, add them to the backlog. Don't start D1 yet. Specially if it uses more memory as
  memory is busy right now."
  * Done: `BACKLOG.md` 15.4, a line in `ROADMAP.md`. Not started; D1 waits for free local memory.
* **Round 17 RV16 findings and amendment A2 (2026-11-26):** the agent gave the user the full RV16
  report (2 blocking findings: F1, the recovery command; F2, amendment A2; nits F3–F10). The user
  answered: "Yes go with the approved version and fix the doc fixes as well. Anything else ?" Asked
  which version "the approved version" means, the user chose "A2: terms record".
  * User decisions: A2 is approved (the `terms` record of the final model in place of the per-term
    fit counters); the doc fixes are made (F1, F3, F4 in part, F9; commit `75200e4`).
  * Agent check of F4: its first point is refuted by the code (`update_best_candidates` replaces
    the best candidate only for a higher raw score), so only its other points were fixed.
  * Not decided: the nits F7 (a check that round 16b is DONE), F8 (a guard on the hook's file
    write) and F10 (test cosmetics).
* **Round 16 final results, the pilot and F8 (2026-11-26):** the user wrote "Btw the round 16b has
  finished, what was we supposed to do when that is done?" The agent listed the planned steps (the
  final round 16 analysis, the page update, the round 17 pilot with F5 and F6, the nits, RV16 round
  2, the push). The user answered: "Yes start step 1, go for the pilot and F8. Using subagents
  please spead up the rest of the work as I will be reading the result after you update it I don't
  want you to wait for me building stuff".
  * User-approved: the final analysis (`SERVER-ROUND16-FINDINGS.md`); the round 17 local pilot; the
    F8 fix (a guard on the HC progress file write); subagents for the other work.
  * Not decided: F7 and F10; stopping T3.2 (the pre-registered proposal of round 16); the Dow
    memory item in the backlog. Not approved: any push.
* **T3.2 continues; the Dow memory item (2026-11-26):** after the round 16 findings (the
  pre-registered proposal: stop T3.2), the user wrote: "No we are not giving up on the T3.2 yet. I
  want us to keep pushing. What is F7 and F10 and yes keep the Dow memory item in the backlog".
  * User decisions: T3.2 continues (the proposal to stop it is not taken); the Dow memory failure is
    a backlog item (`BACKLOG.md` 15.6).
  * Asked: what F7 and F10 are (not a decision).
  * Agent correction: the round 16 findings and a chat answer described TLS-RVL wrongly; fixed in
    `SERVER-ROUND16-FINDINGS.md`.
* **RV16 round 2 findings and the RV deme-end test (2026-11-27):** the agent gave the user the full
  RV16 round 2 report unchanged (no blocking finding; nits G1–G5; record
  `../agent-reviews/self-experiment-moses-gomea-discrete-2026-11-26-r2.md`) with its recommendations
  (fix G1–G4, G5 optional; skip F7; F10 the user's choice) and asked for a go for the TLS-RVE test
  (backlog 15.7). The user answered: "ok let me know when it's ready to push".
  * Agent reading, stated to the user: fix G1–G5; F7 skipped; F10 left as it is; the TLS-RVE test may
    run after D1b. The user can correct this reading.
  * Not approved: any push (the user asked to be told when it is ready).
* **Round 17: F8 and the local pilot, done (the approval of 2026-11-26 is the entry "Round 16
  final results, the pilot and F8" above):**
  * Done: F8 (clone commit `5fb1da1`, `9c87e4e` on this branch; origin: the RV16 review, agent);
    the smoke F5 on the clone commit `f82ee91` (`74faa4f` on this branch; origin: the RV16 review,
    agent); the pilot run list `configs/gomea/phase1bl-pilot/` (clone `8dda181`, `b16eee2` here).
* **Round 17 pilot: no time limit on the memory wait, and the full pilot (2026-11-27, relayed by
  the main agent):** the agent's pilot script stopped after 60 min of low free memory (a stop rule
  that the agent wrote into the script). The user asked for a memory wait with no time limit: "I
  want you to fix the pilot restart if it's script stops after 60mins of waiting. Can you make that
  waiting infinit?" The user chose "Full pilot" (all 6 runs at 100,000, not fewer).
  * User decisions: no 60-min stop on the memory wait; the full pilot.
  * Agent action (the main agent): a supervisor service (`r17-pilot-supervisor`,
    `pilot_supervisor.sh`; a copy is in `pyMoses-suite-tmp/round17/pilot/`) that waited until the script ended and then
    ran the 4 remaining runs (Yac and Tow at 100,000) with the same command and memory caps. It
    ended on 2026-11-28 at 08:28Z. The reason: the user's request, without a change to the
    running script.
  * Result: the gate passed (`SERVER-ROUND17-PREREGISTRATION.md`, amendment A3).
  * Agent-written, not approved (A3): the new memory limits (4,096, 6,144 and 8,192 MB) and W
    (11, 9 and 7), the estimate (about 433 CPU-h, about 49 h in two plans), and the proposal of a
    wall cap of 72,000 s for the 100,000 arms.
* **Round 17, amendment A3 decided (2026-11-28):** the RV16 review, round 4, of the pilot values
  (`agent-reviews/self-experiment-moses-gomea-discrete-2026-11-28-r4.md`) had no blocker. The main
  agent recommended a fix for each finding. The user answered: "Fix your recommendation then
  finish it."
  * R1: `sr-100K.json` 6,553 MB, W stays 9 (the draft had 6,144 MB). Origin: the RV16 round 4
    reviewer (agent).
  * R2: `wall_cap_s` 72,000 s for `sr-100K.json` in `phase1bl` and `phase1bl-a` only; `sr.json`
    and `sr-Dow.json` keep 36,000 s; the smoke sets keep 300 s. Origin: the agent proposal in A3.
  * R5: `sr-Dow.json` keeps 8,192 MB. Origin: the agent (A3); the reviewer offered a larger limit.
  * R3: run smoke17 and smoke17b again on the head, after the fixes. Origin: the reviewer (agent).
  * R14: the 14 Boolean manifests name the newest code commit (`1f01c3a`), as in rounds 15 and
    16, so the 4 pin tests pass. Origin: the reviewer (agent).
  * R4, R6–R13, R15: fix all (text, traceability, lint). Origin: the reviewer (agent).
  * Done in the clone `pyMoses-r17f`: `152ecdc` (R1, R2, R12), `80a307a` (R14) and the docs commit
    (A3, SERVER-RUN, BACKLOG, ROADMAP, this entry). The smoke on the head follows (R3).
* **Round 17 findings (2026-12-01):** the user brought back the two bundles and said "yes write the
  findings doc" (`SERVER-ROUND17-FINDINGS.md`). Primary 1 "A1 gains more" (0.872), primary 2
  "A better" (0.793), primary 3 and 4 "tie" (1.083 and 0.988). The pre-registered proposals (a
  larger budget; the standard budget) are not decided.
  * The user's next request: "I would like us to set up the HC-TLS again with the penality
    included". The design follows; it is not written yet.
* **Round 18 pre-registration approved (2026-12-01):** `SERVER-ROUND18-PREREGISTRATION.md`, HC-TLS
  with the complexity penalty of BASE-TLS (HC-TLS-PEN: `-a hc-capped` with no cap,
  `--gomea-accept-complexity-ratio 0.125`). The user: "approved, run both budgets use subagent for
  your building."
  * Both budgets: 20,000 and 100,000 (the user's choice of the agent's two options).
  * The build goes to a subagent in a separate clone; the main agent keeps the design, the review
    and the verification.
* **BASE-TLS stays the default, pending round 18 (2026-12-01):** the user: "the accuracy of the two
  is close to being a tie however the program size and the cpu time is much smaller for the BASE-TLS
  so I still think that should be the default. We should ofcourse first check the penlity we used
  for it before anything." No new HC progress outputs for round 18 ("I have what I needed").
* **Phase 1bn approved (2026-12-01):** `PHASE1BN-PREREGISTRATION.md`, C++ GP-GOMEA vs C++ MOSES at
  20,000 evaluations, local. The user: "Yes I approve. And check again for the memory liit I think
  we can fit 4 or more."
  * 20,000 only for now, and GP-GOMEA without linear scaling: the user's choices.
  * Start population 64 for GP-GOMEA (the overshoot of its evaluation limit): the agent's
    recommendation, approved with the plan.
  * 6 runs at a time: 6.1 GB was free at the check.
* **Phase 1bn amendment A1 approved (2026-12-01):** no a + b·f fit at scoring for MOSES (selection and
  test NMSE on the program's own output), and a GP-GOMEA patch for an exact evaluation limit. The
  user: "Yes let's approve the changes."
* **Phase 1bn amendment A2 approved (2026-12-01):** two GP-GOMEA arms, GPG-LS-20K (splits 81–90) and
  GPG-NOLS-1000S (splits 1–10, against the part B partners, MOSES rescored without the fit). The
  user: "yes let's do that. Let's run both the GP-GOMEA with linearscaling at 20K and GP-GOMEA without
  one at the 1000s limit".
* **Phase 1bn: Yacht removed from every comparison (2026-12-02, after the A2 results):** 8 of the 10
  GPG-NOLS-1000S runs on Yacht went above the 4,096 MB limit. The agent offered a rerun of the 8 runs
  at 6,144 MB; the user chose: "Just write the findings excluding the Yacth from every run so it's a
  fair comparison for all." The pre-registered outputs with Yacht stay in `phase1bn-results/` and
  `phase1bn-results/a2/`.
* **Phase 1bn amendment A3 approved (2026-12-02):** BASE-TLS-1000S (pyMoses BASE-TLS with a 1,000 s
  stop, splits 1–10, 6 datasets without Yacht) against the two 1,000 s GP-GOMEA arms; families F7 and
  F8. The user asked: "Can you compare the BASE-TLS with GP-GOMEA on the same 1000s time limit? I want
  to see how far the computation goes for this one." and then: "Please proceed."
* **Round 18 findings (2026-12-07):** `SERVER-ROUND18-FINDINGS.md` written after Part B; the user
  asked to fix the RV16 findings ("Fix the \"should fix\" issues only", then "if the others aren't
  intensive please fix them as well"): F1-F14 fixed. The re-review nits N1-N3 wait for the user.
  The proposals of Parts A and B are not decided.
* **Round 19 pre-registration approved (2026-12-07):** `SERVER-ROUND19-PREREGISTRATION.md`, new contin
  values during a deme (`BACKLOG.md` 15.4, the user's idea): TLS-STEP and TLS-MUT on each new deme
  best, both budgets, and the tolerance arms TLS-STEP-TOL and TLS-MUT-TOL at 20,000 only (400 runs).
  The user: "approved, go ahead and build it". The user's choices: the arms, a server round directly,
  TLS-MUT on the deme best only, the tolerance rule, 20,000 only for the tolerance arms. The build goes
  to subagents in a separate clone.
* **Round 19 amendment A1 (2026-12-08):** after the RV16 build review, the user: "Go with thought
  recommendation" (fix F1, F2, F4 and F8; F3 answered by the local smoke; leave the other nits).
  A1 records the value-0 rule of both moves (decoded value, not code) and defers the mechanism
  check to local re-runs with `--gomea-log-best-genes 1` after the round.
* **Round 20 decisions (2026-12-10), origin: the user (relayed by the main agent; recorded
  verbatim in `SERVER-ROUND20-PREREGISTRATION.md`, "The user's decisions"):** (1) one round 20
  with both the GP-GOMEA and the SB arms; (2) SB keeps `--caching`, with a server memory probe as
  the first step (SB on Tow and Air, 20,000 evaluations, split 81, 24,576 MB; then the plan stops
  and the user approves the per-run limits and worker counts as an amendment), memory limits per
  dataset, and SB in its own step after the GP-GOMEA arms with few workers; (3) train +
  validation with `--validation` for both tools; (4) the function set `+_*_p/` for both tools;
  (5) GP-GOMEA population 64; (6) SB population 500 and `--maxsize 500`; (7) GPG-SIZE heights Yac
  4, Tow 6, others 5; (8) GPG-CPU at 20,000 only, no SB equal-CPU arm; (9) no SB size-limited arm,
  report SB sizes; (10) Dow descriptive only; (11) families P (the four equal-evaluation
  contrasts, Holm), M (GPG-SIZE, GPG-CPU), S (secondary), the verdict rule of round 19. **Not an
  approval to run:** the merged pre-registration waits for the user's answer on blocker O1 (`p/`
  has no inverse in the SB code) and for the user's approval of the text.
* **Round 20 O1 and O2 decided (2026-12-10), origin: the user, on the coordinator's
  recommendation:** "go with your recommendations for O1 and O2". O1 (a): SB uses `+_*_aq`
  (`p/` has no inverse in the SB code); GP-GOMEA keeps `+_*_p/`; the difference is recorded in
  the pre-registration and its findings plan. O2 (a): build D1, the diagnostic patch with the
  RDO counters (`docs/gomea/round20/gpgomea-rdodiag.diff`), as a second build in `setup.sh` step 6c
  (SHA-256 check of the patch, not fatal), with its D1 runs in the round20 probe step and a server
  check that D1 gives the same final program and evaluation counts as the build of step 6b (same
  seed). Still not an approval to run: the pre-registration waits for the user's approval.
* **Round 20 RV16 build fixes (2026-12-10), origin: the user, on the coordinator's
  recommendation:** "go with your recommendations". The review is
  `agent-reviews/self-build-round20-gpgomea-2026-12-10.md`. Fixed: F1 (the D1 check takes its
  pairs from the manifest and checks the D1 binary against its build record), F2 (one failed
  run gives an error summary and does not stop the other runs; no orphan GP-GOMEA process;
  `phase_run.sh` records a runner that exits non-zero), F3 (steps 6b and 6c record and compare
  measured hashes; a rebuild moves the old binary away), F5 (the plan time estimates equal the
  pre-registration). F4 (a missing summary drops a pair; pre-existing) stays open and is in the
  pre-registration, "Limits". Still not an approval to run.
* **Round 21 choices decided, pre-registration still a draft (2026-12-10):**
  `SERVER-ROUND21-PREREGISTRATION.md` (level A: LT-B against RT at N = 16, 256 and 1,024 on one
  frozen deme at a fixed budget). The user's question: "Can we see if larger population increases
  the accuracy of linkage learning? How can we test that theory fairly now?" Origin of the
  decisions: the user, on the coordinator's recommendation: "go with your recommendations". C1
  restarts with a new population; C2 wrong rows + 1; C3 100,000; C4 the memo on; C5 changed by the
  user: maj5 40 pairs, mux11 12 pairs, Con 10 pairs (one per split 81–90); C6 a capture step on the
  server with phase 1's rule; C7 training NMSE; C8 keep N = 256; C9 a new population only. This is
  not the approval of the full document: the status stays "draft" until the user approves it.
* **Round 21 pre-registration and cost approved (2026-12-10), origin: the user:** "yes to both,
  go ahead" (`SERVER-ROUND21-PREREGISTRATION.md` and the cost of about 430-990 CPU-h). The
  user's condition: "I want the round 21 not to disturb the round 20". So the round 21 code is on
  top of the round 20 code (branch `build/round21-on-20`, no change to a round 20 config, plan or
  pre-registration), round 21 starts only after round20c is `DONE`, and the server does not pull
  the round 21 code while round 20 runs. Review R1 of the round 20 build (a Boolean runner with
  runs that are not ok made `phase_run.sh` exit 3) is fixed on this branch, as the coordinator
  asked. The push needs a fresh approval.
* **Round 21 amendment A1 approved (2026-12-10), origin: review finding F1, approved by the
  user:** in `SERVER-ROUND21-PREREGISTRATION.md` ("Amendment A1"), G = exp(mean d) becomes
  G = exp(HL) (the Hodges-Lehmann estimate of d). The reason: one failed run gave G = 1e304 and
  could invert the verdict. The signed-rank test keeps "failed run = infinitely bad". A verdict
  needs Holm p < 0.025, G ≤ 0.9 or G ≥ 1.111, and the sign of HL that agrees with the
  signed-rank statistic. HL not finite gives "undecided". The report gives the failed runs of
  each arm. The same rule applies to S1 and S3. No result of round 21 existed.
* **Round 21 amendment A1 revised (2026-12-11), origin: review findings R1 and R2, approved by
  the user:** the HL rule above (commit `75a530e`) is replaced before any result. Review R1: HL
  near the median edge overflowed, or gave a verdict from failed runs. Review R2: HL = 0 at about
  71 % tied pairs (phase 1h had 68 %), so no verdict was possible. The new rule: the signed-rank
  test keeps "failed run = infinitely bad"; G = exp(mean d) over the pairs where both sides
  finished; a verdict needs Holm p < 0.025, G ≤ 0.9 or G ≥ 1.111, and the sign of that mean
  equal to the direction of the signed-rank statistic (else "tie"). "Undecided", with a note,
  when more than 25 % of the pairs have a failed run or no pair finished. The report gives the
  failed runs of each arm and the finished pairs. The same rule applies to S1 and S3. The band
  changed from 1.1 (the pre-registration before A1) to 1.111 (= 1/0.9), so that it is symmetric.
  No result of round 21 existed.
* **Round 20 pre-registration approved (2026-12-11), origin: the user** (relayed by the
  coordinator): the user is away for the weekend; "yes, build it and go with your
  recommendations". `SERVER-ROUND20-PREREGISTRATION.md` changes from "draft" to "approved", with
  amendment A0.
* **Round 20 amendment A0 approved (2026-12-11), origin: the user** (the same answer; the exact
  rules are agent recommendations): the automatic A1 step (`tools/server/round20_a1.py`, after
  S0 of `round20`) applies the A1 rules of the pre-registration to the probe results by code and
  writes `server-run20/a1.json` and `server-run20/a1-limits.json`; round20c reads the limits
  (`limits_from`) and changes only `mem_limit_mb`, `wall_cap_s` and W of the 4 SB manifests.
  Fallbacks: a probe run that failed at 24,576 MB gives 49,152 MB (W 1); a missing value or a
  failed script gives the provisional values; gate failures are recorded and never stop the
  chain; no NMSE is read. One chain with no human step: round20 → round20b → round20c → round21;
  failed runs or steps do not stop it; round 21 keeps its guard `plan-done:round20c`. The push
  needs a fresh approval.
* **Round 20 amendment A0: the wall cap ceiling (2026-12-11), origin: the user** (review A0-1):
  the A1 wall cap = min(2 × the provisional cap, max(the provisional cap, 3 × the expected run
  rounded up to a whole hour)): Tow ≤ 345,600 s (96 h), the other SB manifests ≤ 72,000 s (20 h).
  `a1.json` records when the ceiling applied, with the uncapped value. A run that reaches the cap
  counts as failed; the chain goes on.
* **Round 22 decisions (2026-12-15), origin: the user** (relayed by the coordinator: "Go with
  your recommendations"): (1) the train-test gap stays descriptive only; (2) the disk minimums
  before the start are 5 GB free in `/tmp` and 20 GB free on the volume of `../gomea-results`;
  (3) no local smoke (the user's rule: no MOSES runs on the local machine); (4) no Dow pair at
  100,000. `SERVER-ROUND22-PREREGISTRATION.md` stays DRAFT until the RV16 review is done and the
  user approves the push. These are decisions on open items, not an approval of the round.
* **Round 22b (level B for maj5) decisions (2026-12-15), origin: the user** (the request "Add the
  Level B for the maj5 in the next rounds of execution", then "Go with your recommendations"):
  D3 budget 300,000 evaluations; D5 primary family P1 (the interaction) and P2 (LT-B against RT
  at N = 1,024), Holm across 2; D7 add the reference arms LTB-DYN and RT-DYN (the current Boolean
  base with the dynamic population, descriptive); D9 keep the chain round22 -> round22b; D1, D2,
  D4, D6 and D8 as the agent recommended. 320 runs. `SERVER-ROUND22B-PREREGISTRATION.md` stays
  DRAFT until the RV16 review is done and the user approves the push.
* **Rounds 22 and 22b pre-registrations approved (2026-12-15), origin: the user** (relayed by
  the coordinator): "yes, fix them and push after the re-review". Scope: `SERVER-ROUND22-PREREGISTRATION.md` and
  `SERVER-ROUND22B-PREREGISTRATION.md` change from DRAFT to approved; the RV16 findings I1
  (the branch checkout steps), I2 (the old-state step) and N1 (the autostart step, with a test
  for the chain round22 -> round22b) are fixed; N2 stays as it is. The push of
  `build/round22-rt` follows after the re-review.
