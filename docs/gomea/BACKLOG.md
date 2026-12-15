# GOMEA backlog: ideas to come back to

Collected 2026-10-13 while Phases 1i and 1k run. None of these is implemented or
registered yet. Each experiment follows the usual process: pre-register, 10 seeds first and
10 more only if borderline, fact-check the findings.

## 1. Cost per evaluation (from profiling, 2026-10-13)

**Measurement:** mux11, seed 3001, 3,000 evaluations. GOMEA used 354 ms of CPU per evaluation,
hill climbing (HC) 69 ms (5.1×; Phase 1j measured 5.5×). Profiles and logs are in
`docs/gomea/profile-2026-10-13/` (per-deme timings and runner scripts; the cProfile files were not kept).

| GOMEA CPU, ms per evaluation | GOMEA | HC |
|---|---|---|
| Knob building per deme (mostly `build_knobs.disc_probe`) | 240 (68 %) | 15 |
| Scoring: truth table (~51 %) + candidate reduction (~49 %) | 89 | 39 |
| Merging into the metapopulation | 15 | 15 |
| Linkage learning | 8 | – |
| GOM mixing and bookkeeping | < 1 | – |

**Causes:**
* GOMEA builds about 3× as many demes, because of the 250-evaluation cap.
* Its exemplars grow about 2× faster: 70 nodes and 1,488 knobs by deme 11, against 30 nodes
  and 742 knobs for HC.
* Knob-building cost rises faster than exemplar size.

**Fixes, largest expected saving first:**
1. **Fewer, longer demes:** e.g. a cap of about 750, or continuing a deme rather than
   rebuilding it. About −45 % CPU per evaluation, but it changes the search, so it needs a
   test (see 2.1).
2. **Cheaper disc probing:** ~~memoise probe results across demes~~. **Tried 2026-10-15: no
   effect.** An exact memo got 0 hits in 12,716 probes on mux11, because each probe
   simplifies the *whole* exemplar with one knob turned, and that tree differs for every knob
   and deme. The patch is kept unmerged in `../patches/probe.patch`. What remains:
   * incremental simplification (risky for C++ fidelity);
   * fewer demes, i.e. the budget-derived cap (item 2.1), which cuts knob building in
     proportion.
3. **Exemplar growth:** find out why GOMEA's best programs grow about 2× faster than HC's at
   equal evaluations. Size drives knob building and reduction.
4. **Bit-parallel truth-table scoring** with Python int bitmasks: about −40 ms per evaluation
   for GOMEA and −20 ms for HC.
5. **Cache reduced candidates** by the unreduced-tree key that `phenotype_key` already
   computes: up to about −40 ms per evaluation.
6. **Linkage:** compute the marginals in one pass, and reuse `calibrate`'s entropy matrix for
   the first `learn`: about −5 ms per evaluation.
7. **`to_instance`:** it runs twice per evaluation (scoring and the deme append), with
   per-gene validation. About −1 ms per evaluation.

GOM bookkeeping and telemetry are not worth optimising.

## 2. Experiments to run

1. **Derive the per-deme cap from the total budget.** Fix the total (e.g. 10,000 or 40,000)
   and set the cap to total / D, with D = 10, 20, 40 and 80 exemplar expansions. This tests
   fewer, longer demes with several full GOMEA generations against many short demes with one
   partial generation each. It has never been tested on regression, where GOMEA wins.
   Combine it with fix 1.1.
2. **Regression with a cap of about 1,000** (4–5 full generations per deme) instead of 250,
   on Con, EnH and EnC.
   * **Closed (server round 1, 1ae, 2026-10-27):** on Con, caps 500 and 1,000 were worse than
     250 (43.4 and 44.9 against 35.2, 15/20 each). Keep 250 for regression.
3. **A shared linkage model across demes:** learn the knob groups from a pool of good
   programs that persists between demes, so the model sees thousands of programs, not 16.
   Phase 1h showed LT-B needs N ≈ 1,024 to beat a random tree. Knobs differ between demes,
   so this needs a mapping, e.g. by knob position or by the subtree a knob inserts.
   * **Lower priority (server round 2, 2026-10-30):** learned linkage gave no benefit at 3–5
     generations per deme or at N = 64 (1al). This idea is the only untested route to a
     much larger linkage sample.
4. **Cheaper GOM generations:** use only the k strongest linkage groups per generation (e.g.
   8–16), or a random k, instead of all of them (about 2 per knob). With N = 16 and k = 8 a
   generation costs about 128 evaluations.
   * **Closed:** top-k subsets were worse (1w), and a FOS over a cap of 16 knobs was worse on
     mux11, Con and EnH (server round 2, 1ak, 2026-10-29).
5. **Population size tied to the deme:** scale N with the knob count or the per-deme budget,
   or port GP-GOMEA's interleaved multistart scheme (doubling populations, no fixed N).
6. **Stronger knob-building reduction:** `-B 3` gave implausibly few knobs (1 on maj5-x3),
   because the fixture exemplars were simplified only at effort 2. Simplify the exemplars at
   effort 3 first, then test `-B 3` as a third knob setting next to Phase 1k's.
7. **More equal-time tests (Phase 1j follow-up):** further regression datasets (EnH, EnC) and
   Boolean problems (maj7, pa5), or a longer limit, before generalising "GOMEA wins on
   regression at equal time".
   * **Answered for regression (server round 1, 1ah, 2026-10-26):** GOMEA beats capped HC at
     equal time on Air, EnC and EnH, and ties on Bos and Yac. maj7 and pa5 stay untested.
8. **Improvement rate as a standing metric:** the share of GOM trials that improve. LT-B's is
   higher than RT's even when final errors tie (Phase 1h step 1). Report it routinely,
   because it is more sensitive than final error.

9. **Seed the metapopulation with GP-GOMEA elites** (user's idea, 2026-10-14).
   * **Idea:** run stand-alone GP-GOMEA first, with a fixed small tree height (2 or 3, i.e. at
     most 7 or 15 nodes), and put its elite solutions into MOSES's starting metapopulation
     instead of starting from the empty program alone.
     * MOSES then builds knobs around those elites, and its embedded GOMEA still learns knob
       linkage inside each deme.
     * The metapopulation level gains node-level improvements at a fixed, small size: a
       "smart restart".
     * The empty exemplar (`and()` / `+()`) is added as a control, so MOSES can still grow its
       own kind of solution if the seeds are misleading.
   * **Why it is promising:** stand-alone GP-GOMEA beat C++ MOSES on all 10 regression
     datasets (Phase 1f part B) with small fixed-shape trees. MOSES's strength is refining a
     good exemplar. On the Boolean tasks, GP-GOMEA solved maj5/mux6 given enough evaluations
     (Phase 1b).
   * **Feasible with little code.**
     * `-e` already accepts several exemplars (`problem_params.py:598`, a multi-value option).
     * We already run the C++ GP-GOMEA binary (Phase 1f tooling) and parse its output.
     * Needed: a translator from GP-GOMEA's output to combo syntax.
   * **Design points to settle first:**
     1. **The control may never be used.** MOSES picks the exemplar to expand by score with a
        complexity penalty, so the empty program would almost never be chosen over good
        seeds. Make the control a separate arm (unseeded MOSES), or reserve a share of
        expansions for it. Mixing it in alone does not guarantee it is explored.
     2. **Fair budget:** GP-GOMEA's evaluations must count against the same total budget,
        e.g. 20 % for seeding and 80 % for MOSES. Otherwise seeding gets free work.
     3. **Translation:**
        * The function set must be one both systems share: +, −, ×, protected /, sin, exp,
          log; for Boolean, AND/OR/NOT.
        * GP-GOMEA's analytic quotient has no MOSES equivalent, so it must be excluded when
          seeding.
        * GP-GOMEA applies linear scaling (a + b·f(x)). The scaled form must be written into
          the seed, because MOSES's fitness has no linear scaling.
        * MOSES reduces each seed on entry (reduct), so seeds may change form.
     4. **How many seeds and which:** the best only, or the top-k distinct elites. More seeds
        give more diversity but spend metapopulation slots.
     5. **Where the final best comes from:** log whether each final program descends from a
        seed or from the empty exemplar, to see whether MOSES refines the seeds or abandons
        them.
   * **Experiment sketch:**
     * Arms: MOSES-HC and MOSES-GOMEA (cap 250), each unseeded and seeded (four arms), at an
       equal total budget that includes the seeding cost.
     * Problems: Con, EnH, EnC (+ mux11 or maj7).
     * Seeds: 10 + 10.
     * Metrics: test NMSE (or solved / evaluations to solve), final size, and seed lineage.
   * **Tooling (2026-10-16):** `tools/gomea/build_gpgomea_seed.sh` builds `gpgomea-seed`
     (GP-GOMEA that dumps every IMS elitist and the active populations, with full-precision
     constants and linear-scaling terms); `tools/gomea/gpgomea_seed.py` translates the dump
     to combo, checks every translation against pyMoses's own scorer and keeps the k best
     distinct seeds; an arm's optional `seed` block (`{"binary", "share" | "budget",
     "height", "k", ...}`) in `benchmarks.gomea.runner` and `tools/gomea/moses_sr_runner.py`
     runs it out of the arm's `-m` and passes `-e SEED ... -e and|+`;
     `tools/gomea/seed_lineage.py` records which exemplar each expansion and the final
     programs descend from. Pilot manifests: `configs/gomea/seed/`.
   * **Dropped (user, 2026-10-20; DECISIONS.md D4):** the later extension below was tested in
     Phase 1ab (a tie) and is not pursued further in any form.
   * **Later extension:** re-run seeding when MOSES stagnates, using the current
     metapopulation's best programs as GP-GOMEA's starting population, for repeated smart
     restarts.
     * **Built (2026-10-19), opt-in, untested in a phase:** `tools/gomea/reseed.py`
       (seed-block `reseed_after`/`reseed_share`/`max_reseeds`). Fallback design: each
       re-seed is a fresh GP-GOMEA run with a new seed, not seeded from the metapopulation
       (that needs GP-GOMEA C++ changes). Also `--reserve-empty-every K` (design point 1's
       "reserve a share of expansions"). See `USAGE.md`.

10. **From the two literature reviews** (2026-10-14; `reports/Building blocks for symbolic
    regression.md` and `reports/Redundancy based simplification in SR.md`, kept outside git).
    * **Check first:**
      * Linear scaling: **checked 2026-10-15, not in pyMoses's fitness.** The search scores raw
        predictions, and linear scaling is applied only when the error is reported
        (`tools/gomea/sr_eval.py`). In the literature it gave larger gains than
        building-block libraries (e.g. Dow NMSE 65 → 23 for RDO), so adding it to the
        regression fitness, for HC and GOMEA alike, is a strong candidate experiment.
        **Tested (server round 1, 1ag, 2026-10-27):** `--linear-scaling 1` was better for HC
        (38.6 against 60.4, 10/10) and GOMEA (25.9 against 37.1, 8/10) on Con. Recommended
        as the default with GOMEA for regression. Open: equal-time test (item 5.1).
      * How many evaluated candidates are exact duplicates after reduct? Our duplicate
        counters already record part of this.
      * Do final models contain redundant constants or near-constant subtrees?
    * **Most promising change:** every few generations, replace near-constant subtrees in
      exemplars with constants before building knobs.
      * Set the threshold relative to the noise level, and accept a change only if a held-out
        split shows no loss.
      * Expect any gain in accuracy rather than size: Aldeia et al. 2024 reported −18–20 %
        test MSE on Airfoil, Concrete, Energy, Boston and Yacht.
      * Use 10 + 10 seeds; Wine is the guard against a loss.
    * **IEBL-style building blocks for regression:** no published equivalent exists. If tried,
      follow GP-GOMEA's feature construction: at most 3 small terms, each refitted jointly with
      the others, no nesting, at equal size and evaluations against plain GOMEA.
    * **Feature selection:** low priority. Our regression sets have 5–13 inputs (Dow and Tower
      are the exceptions). MOSES's default `simple` scorer ignores redundancy and would likely
      hurt on parity and mux.

11. **Phase 1i follow-ups** (the uniform-distance start helped LT-B at about 6–8× the
    evaluations).
    * **Equal-cost test:** compare the uniform and default starts at equal evaluations, e.g.
      cap the uniform start at the default's ~20k, or give the default start ~150k (larger N
      or restarts). This shows whether the uniform start is a better use of the budget.
    * **End to end:** does the uniform start help inside full MOSES runs with capped demes?
      Its ~37k evaluations per generation may be prohibitive there. Try cheaper mixtures,
      e.g. `2:0.25,4:0.25,8:0.25,max:0.25` or uniform over distances 1..8.
    * **Combine with a shared linkage model (item 3):** diverse samples pooled across demes.

12. **Population size derived from the deme's budget** (user's design, 2026-10-15).
    * **Design:**
      * Each deme gets a cap C. The sampler draws N programs once, with N a fraction of C
        (e.g. C = 250 → N = 50) instead of the fixed 16.
      * That population is the deme's population for its whole life; GOM only modifies its
        members.
      * Each generation's linkage model is learned from the current N programs, until the
        deme's evaluations run out.
    * **Constraint (measured):** a generation costs about 12–13 evaluations per individual.
      So the starting population plus g full generations needs about
      N + 13·N·g ≤ C, i.e. N ≤ C / (1 + 13g). For example:
      * C = 250 allows N ≈ 9 for 2 generations; with N = 50 the deme still ends inside
        generation 1, with one model learned from 50 unselected programs.
      * C = 1,000 allows N ≈ 37 for 2 generations.
      * C = 2,500 allows N ≈ 93 for 2 generations.
    * **Pair with the budget-derived cap (item 2.1):** at a fixed total, fewer and longer
      demes, with N set from C, give the linkage model both more programs and later,
      fitness-shaped populations.
    * **Code needed (small):**
      * `--gomea-pop-fraction F`: N = max(2, floor(F · cap)), with the cap taken as
        min(per-deme cap, remaining budget).
      * `--gomea-deme-share D`: cap = total budget / D.
    * **Experiment sketch:**
      * Regression: Con, EnH and EnC at a fixed total of 10k evaluations.
      * mux11 at 40k.
      * Arms: HC; current GOMEA (C = 250, N = 16, LT-B); budget-derived GOMEA (e.g. C = 1,000,
        N ≈ 40) with LT-B and with RT.
      * Seeds: 10 + 10.
      * Questions: does it beat the current setting, does LT-B beat RT once N is larger and
        generations complete, and does it close the gap to HC?

13. **Curb GOMEA's exemplar growth** (analysis 2026-10-15, `exemplar-growth-2026-10-15/REPORT.md`).
    * **Cause on mux11:**
      * GOMEA runs about 4× more demes per evaluation than HC.
      * Each deme adds about 1.85× more literals per row gained: 5.5 against 3.0 per 100
        rows. A capped GOM deme behaves like first-improvement search, taking the first
        not-worse trial; HC takes the best neighbour.
      * The default complexity penalty (`-z 3.5`, 0.29 per literal) barely binds on mux11,
        which has 2,048 rows.
    * **Not the cause:** merging, exemplar selection and large group copies.
    * **No gap on maj5** (32 rows, where the penalty binds).
    * **Pilot with `-z 0.125`** (8 rows per literal), 3 seeds:
      * exemplars about half the size and knob-building CPU 2–17× lower;
      * 2 of 3 seeds solved sooner;
      * 1 seed failed, because `-z` also changes exemplar selection.
    * **Proposed experiment:** a stronger complexity penalty only inside GOMEA's acceptance
      (`_OracleEvaluator.worse`), with merge and selection unchanged. Optionally add a short
      end-of-deme pass that removes literals.
    * **Side finding to check:** knob counts sometimes collapse for large exemplars (a
      138-node exemplar got 123 knobs; a 58-node one got 248). Representations may
      occasionally be built incomplete.

14. **Seeded GOMEA on mux11: does seeding close the Boolean time gap?** (user, 2026-10-19)
    * **Why:**
      * In Phase 1r, seeding cut GOMEA's CPU per run in every pair, about 4× on Con (20/20)
        and 6.3× on EnH (10/10).
      * It also brought GOMEA's CPU from 4.6–5.2× capped HC's down to 1.65–1.9×. Exemplars
        stay small, and knob building scales with exemplar size.
      * mux11 is the problem where GOMEA loses at equal time because of CPU: Phase 1p,
        2,568 s against 1,311 s to solve.
    * **Caution:** one earlier pilot (seeded capped HC, mux11, seed 3001) needed about twice
      the evaluations to solve, so Boolean seeds may mislead.
    * **Sketch:**
      * Arms: capped HC and GOMEA (cap 250), each seeded and unseeded, at equal time
        (`--max-time`, as in Phase 1p).
      * Seeding: `gpgomea_seed.py --bool`, AND/OR/NOT, its time counted in the budget.
      * Metric: wall time to solve. Report CPU per evaluation and exemplar size.
      * Seeds: 10 + 10.
    * **Closed (server round 1, 1aj, 2026-10-27): no.** At 3,600 s, seeded GOMEA tied capped HC
      (351 against 293 s CPU to solve, 7/20) and lost to plain HC (77 s, 0/10).

15. **Adopt `--knob-probe-baseline reduced` as the default** (user, 2026-10-19).
    * **Evidence:** Phase 1q.
    * **Plan:** from the first phase after 1s and 1t, add it to every arm, GOMEA and HC
      alike, and say so in each pre-registration.
    * **Adoption:** make it the code default (a disclosed DIVERGENCE) once it has run in two
      phases without a loss. Track the status in `FINDINGS-LOG.md` → "Candidate defaults".

16. **Confirm PEN's CPU-to-solve gain on mux11** (after Phase 1s, 2026-10-19).
    * **Phase 1s:** a registered tie. Over 20 pooled seeds PEN's median was 37 % lower,
      13 / 7 pairs, p 0.097.
    * **If wanted:** 20 fresh seeds on the merged, faster code, same metric, single primary
      contrast.
    * **Cost:** about 40 runs, about 1 h with the knob speed-ups.

17. **Confirm the uniform start on a second regression dataset** (after Phase 1v).
    * **Phase 1v:** Con test NMSE 37.1 → 29.2, 10/10 splits.
    * **Check:** EnH (and EnC), 10 splits, GOMEA vs GOMEA-UNI, test NMSE.
    * **Also try:** UNI with seeding (Phase 1r), and UNI with the acceptance penalty to curb
      the larger programs.

18. **Caps 500 and 1,000** (after Phase 1x; cap 1,000 added by the user, 2026-10-20).
    * **Phase 1x:**
      * mux11 at cap 500: CPU to solve 1,000 against 1,464 s, 6/4 pairs, Holm p 0.252, just
        outside the extension band.
      * The trend: longer demes mean fewer knob rebuilds and cheaper evaluations (0.29 → 0.12 s
        per evaluation from 250 to 500), but more evaluations to solve.
      * On Con, 500 was worse by median (41.8 against 37.1).
    * **Follow-up:** caps 250, 500 and 1,000 on mux11 and Con, 10 + 10 seeds.
      * Primary: 500 vs 250 and 1,000 vs 250.
      * Report generations per deme too: does 1,000 start to give second linkage models (see
        item 19)?
    * **Bound:** Phase 1m's cap 4,000 (with N up to 200) was much worse on mux11, so the useful
      range is likely somewhere between 500 and a few thousand.
    * **Cost:** about 2–3 h.
    * **Closed (server round 1, 1ae, 2026-10-27):** mux11 cap 1,000 better (278 against 627 s,
      19/20), cap 500 tie; Con both worse. Cap 1,000 gave a second generation to 12.6 % of
      mux11 demes and 44.7 % of Con demes. Keep 250 as the default.

19. **Fewer, longer demes for promising exemplars, so linkage is relearned** (user,
    2026-10-20).
    * **Why:** run telemetry shows that with cap 250 and N = 16, 97–100 % of GOMEA demes
      learn their linkage model once, from the unselected initial population (1u, 1v, 1x).
      * Repeated relearning happened only in top-k (1w, worse) and in uncapped frozen
        single-deme runs (1h). Only the latter showed learned linkage beating a random tree
        (N = 1,024).
      * So inside MOSES, GOMEA currently "learns once and mixes in groups".
    * **Idea:** give most demes the usual short budget, but give the demes of the most
      promising exemplars (e.g. the top 1–3 by penalized score, or exemplars that improved
      the run's best) a much larger budget, so that GOM completes several generations and
      relearns linkage from a selected population.
    * **Prior evidence to respect:**
      * 1m: making every deme long (cap 4,000, N up to 200) was much worse on mux11
        (5.6× the evaluations) and a tie on regression. With N = 200, demes still stopped
        inside generation 1.
      * 1x: cap 500 already gave 3 % of demes a second generation.
      * So the idea is long demes for a few, with small N (16–32), not long demes for all.
    * **Sketch:**
      * An opt-in rule for the per-deme cap, e.g. `--gomea-long-deme-cap C_long` plus a
        selection rule for which demes get it.
      * Arms: current GOMEA; LONG-TOP (top exemplars get C_long = 2,000–4,000); a
        random-selection control with the same number of long demes; LONG-TOP with RT
        linkage (does learned linkage now beat random?).
      * Problems: mux11 (CPU to solve) and Con (test NMSE), 10 + 10 seeds, the usual rule.
      * Report generations per deme and the share of long demes that complete 2 or more.
    * **Status:** to build (subagent), then pre-register.
    * **Closed (server round 1, 1af, 2026-10-27): all ties.** LONG-TOP tied GOMEA on mux11 and
      Con, and tied LONG-RAND and LONG-TOP-RT. The options stay opt-in.

## 3. Ideas outside Phase 1's scope

* **IEBL-style building blocks** (Input-space Entropy-based Building-block Learning;
  Virgolin, Alderliesten, Witteveen and Bosman, GECCO 2017, the first GP-GOMEA paper).
  * **Method:** score small Boolean subtrees by the entropy of the *unused* inputs over the
    fitness cases they still get wrong (lower is better), then add the best ones as new
    terminals and new functions.
  * **Results:** it helped most on modular problems (Even Parity, 14-bit solved in under an
    hour).
  * **Availability:** it is not in the C++ GP-GOMEA we ported (`750220c`); the 2017 code is
    on Bosman's website.
  * **For MOSES:** score subtrees of good metapopulation programs the same way, and offer the
    best as new inputs or operators to later demes.
* **Phase 2, real-valued constants:** planned; needs explicit approval.

## 4. Bugs and anomalies to investigate later

1. **Knob counts collapse for some exemplars: classic MOSES behaviour, not a port bug**
   (investigated 2026-10-16; exemplars and scripts in `knob-collapse-2026-10-16/`).
   * **Same in C++:** pyMoses and C++ MOSES build identical representations on the
     collapsing exemplars, e.g. 135, 250 and 114 fields in both.
   * **Cause:** `disc_probe` (`build_knobs.py:526`, C++ `build_knobs.cc:311`) disallows a
     setting when reducing the whole decorated exemplar lowers its complexity. That assumes
     the exemplar is already a fixpoint of the reducer, but effort-2 Boolean reduction is not
     confluent.
     * `build_logical` wraps literals in single-child flip junctors as it walks the tree.
     * Once one wrapper lets the reducer find a context simplification it missed on the plain
       tree, every later probe sees a reducible baseline, and almost every later knob is
       thrown away. Example: 117 knobs built before the trigger, 20 of 1,364 probes after it.
     * Signature: instance 0 (the exemplar itself) reduces to a lower complexity.
   * **Frequency on mux11:** in 2–4 of 11–20 GOMEA demes per run; none in the HC runs
     examined; fewer with a stronger complexity penalty, since exemplars stay smaller.
   * **Effect:**
     * a collapsed deme searches a much smaller neighbourhood but still pays the full probing
       cost;
     * per-deme knob statistics and per-deme budgets work on representations of very
       different sizes.
   * **Mitigation (opt-in, diverges from C++): `--knob-probe-baseline reduced`** (USAGE.md,
     "Knob probing baseline"). A setting is disallowed only if it loses more complexity under
     reduction than the baseline (knob at 0) does; with an irreducible baseline this is
     classic's test.
     * Knob counts, classic → reduced, default perm ratio, RNG seed 1: c3001_7 135 → 1,048;
       c3002_11 250 → 1,234; c3003_11 114 → 2,704. Controls n3001_6 (832) and n3002_10
       (1,193) are unchanged, knob for knob, disallowed settings included. On the collapsing
       exemplars every knob classic builds is still built with the same disallowed settings.
     * Reducing the exemplar before decorating it does not help: all five exemplars are
       already fixpoints of the effort-2 reducer (c3001_7 stays at 135 knobs). The
       reducibility appears only after decoration.
     * Comparing reduced complexities directly (`c(R(T_setting)) < c(R(T_0))`) was also
       tried and rejected: it lets genuinely redundant settings through (n3001_6 832 → 1,160).
     * Pilot, mux11 `-k 3 -m 3000`, seeds 3001–3003, capped GOMEA (lt-b, N 16, cap 250, memo)
       and `-a hc-capped` (cap 250), classic → reduced:
       * GOMEA: collapsed demes (knobs per node < 10) 1/3/2 → 0/0/0; best raw −162/−132/−164 →
         −164/−128/−183; CPU 738/919/2,357 s → 1,318/1,207/4,507 s, almost all of it knob
         building on the now-full representations. CPU was measured on a loaded machine
         (load ≈ 16–20 on 22 cores) and repeated runs of identical work differed by up to 2×.
       * HC: no deme collapsed with either option, and outputs and per-deme knob counts are
         identical.
       * No accuracy gain shows in three seeds; the option is a correctness fix for the
         representation, not a tuning win.
   * **Related:** the earlier `-B 3` result (1 knob on maj5-x3) has the same mechanism, since
     the exemplars were not fixpoints at effort 3.
2. **`-B 3` crash: a latent effort-3 reduction bug, also in C++** (found 2026-10-20 in Phase
   1aa; diagnosed the same day).
   * **Where:** `reduce_remove_subtree_equal_tt` (`logical_rules.py:1667-1685`), run only at
     effort 3 (`logical_reduction.py:192-195`).
   * **What happens:**
     1. It cuts the children of the root junctor one at a time and keeps a cut when the
        truth table is unchanged.
     2. That can leave a childless root `and()`/`or()`; `remove_dangling_junctors` never
        removes the root.
     3. The interpreter returns `id::logical_and`/`or` for an empty junctor (as C++
        `interpreter.cc:66-76` does).
     4. `builtin_to_bool` asserts (C++ `OC_ASSERT`, `vertex.h:710`).
   * **Reproduction:** `or(and($1 $2) $1)` crashes the rule alone. A natural case under full
     `logical_reduce(3, ·)` was found by fuzzing.
   * **Not caused by `--knob-probe-baseline reduced`.** The classic probe runs the same code
     at `-B 3`. The default `-B 2` never reaches the rule, so no earlier result is affected.
   * **Phase 1aa:** exactly one real crash (HC-B3, seed 3004); the other errors were runs
     terminated when the phase was stopped.
   * **Fix:** built in commit "fix: keep the last child of the root junctor in
     reduce_remove_subtree_equal_tt". A cut that would leave an empty root junctor counts as
     "truth table changed" and the child is restored. Marked DIVERGENCE (C++ aborts here).
     Only inputs that crashed change; identity harness byte-identical. Then rerun Phase 1aa.

3. **Rejected GOM trials are stored in the deme and merged.**
   * **What happens:** every scored trial is appended to the deme, whether GOM accepted it
     or not. MOSES's merge then ranks them with its own complexity penalty.
   * **Impact today:** this matches HC, which also stores every evaluated neighbour, and is
     not a bug now.
   * **When it becomes one:** any change that penalises complexity *inside* GOMEA's
     acceptance (backlog item 13). The merge would then bring back bloated rejected trials
     with higher raw scores, unless it ranks them under the same penalty or keeps only
     accepted and elite individuals.
4. **(Fixed 2026-10-15, `a42d5c8`):** `twiddle_contin_bit` crashed on contin-only demes; C++
   has the same out-of-range read as undefined behaviour. Kept here for the record; disclosed
   in `APPROVALS.md`.

## 5. Open items after the server rounds (2026-10-30)

From `SERVER-ROUND-FINDINGS.md` and `SERVER-ROUND2-FINDINGS.md`.

1. **GOMEA-LS against HC-LS at equal time** (regression).
   * **Why:** 1ag showed linear scaling helps both, at equal evaluations. GOMEA-LS had the
     lowest error on Con (25.9 against 38.6 for HC-LS) but used about 8× the CPU (916 against
     114 s). The recommendation (GOMEA with linear scaling) rests on this comparison.
   * **Sketch:** GOMEA-LS vs HC-LS (capped and uncapped), 1,000 s, the 1ah datasets plus Con,
     10 + 10 splits. Report size, gap and evaluations (D1).
2. **Yac: why GOMEA loses.**
   * **Why:** in 1ah, GOMEA's median test NMSE on Yac was 8.0 against 4.5 (HC-C250) and 4.4
     (HC), lower than HC-C250 in only 8/20 splits. Its gap was 1.3 against 0.4. Yac is the
     only 1ah dataset that leans to HC.
   * **First step:** a descriptive look at the Yac runs (exemplar growth, overfitting, number
     of demes), before any new phase.
3. **Size control for regression.**
   * **Why:** GOMEA's programs are 3.0–3.9× capped HC's and 1.8–2.2× HC's (1ah), and 5–10×
     GP-GOMEA's with linear scaling (1ai). The user accepts a moderate accuracy loss for
     smaller programs (`DECISIONS.md`).
   * **Candidates:** the acceptance penalty with linear scaling (UNI-PEN was a D1
     candidate in 1ad); linear scaling alone already made programs smaller (1ag).
4. **Knob-cap linkage-score cost (only if the knob-cap code is kept).**
   * **What:** in `explore`, `LinkageModel.knob_strengths` (`pymoses/gomea/fos.py`) builds the
     entropy matrix over all linked search positions in every generation, not only the K
     selected knobs. On mux11 (about 1,600 positions) linkage was 50 % of the engine time and
     about 19 % of KC's total CPU (1ak).
   * **Status:** the knob cap is not recommended (1ak worse on all problems), and it is off by
     default. Fix the cost only if a later experiment uses the cap.

## 6. Open items after server round 3 (2026-11-03)

From `SERVER-ROUND3-FINDINGS.md`. Section 5 items 1 to 3 have their answers there, except a
penalty that is weaker than R 0.005.

1. **LM against mutation at equal CPU.** 1an compared them at equal evaluations only (ties).
2. **Why LM lowers CPU and size.** 1an shows both, but no run measures the cause.
3. **Print `a` and `b` with the final program.** With `--linear-scaling 1` the printed program is
   `f`, not `a + b·f`. A user needs the training data to get the predictions right. This changes
   the output only.
4. **Early rejection of bad candidates.** Score a candidate on a sample of rows, with `a` and `b`
   fitted on that sample, and stop if it is clearly bad. Program evaluation is more than 99 % of
   the scoring time (timing on Con, EnH, Air, 2026-11-03). It can reject good programs, and it is
   not tested. Check the literature first.
5. **A regression profile of CPU.** Section 1 is from mux11. Regression has no such profile.
6. **Parked by the user (2026-11-03): the constant-tuning round** ("Maybe some other time when we
   are out of any other ideas"). It compared none, LM, mutation and polish at equal CPU on all 10
   datasets, splits 11–30. Also not selected: real-valued genes in place of the step knobs, because
   100 % of the genes in the Con, EnH and Air demes of 1ao are contin knobs (weight 0 removes a term).

## 7. Open items after server rounds 4 and 5 (2026-11-06)

The user's decisions on rounds 4 and 5 are in `APPROVALS.md`. No evaluation cap is now the base for
all problems. LM-VAL and PEN125 (R 0.125) are the preferred settings, and neither is a default.
Rounds 4 and 5 used the cap of 250 in all arms.

1. **LM-VAL with PEN125, the next candidate (user, 2026-11-06).** 1av tested LM with R 0.005 and
   0.025 only: 16–27 % smaller programs than LM, NMSE −2 % to +4 %, better on size on Air only
   (EnH Holm p 0.028). 1au chose PEN125 later. No run combines the guard with a penalty.
   **Done:** 1aw (round 7). PEN125 with LM-VAL did not qualify (size better on Air only), but
   the user kept it in the base (2026-11-09).
2. **LM-VAL with no evaluation cap (user, 2026-11-06).** LM runs once per deme. Without the cap,
   regression runs built 5.5–7 demes in 1,000 s (NOCAP, 1as) against 35.5–45 with the cap, so a
   run gets far fewer LM calls. The 1at result can change. **Done:** 1aw. LM-VAL qualifies with
   no cap. See section 9, item 1 for the cap-250 hint.
3. **LT-B against RT with no cap (user, 2026-11-06).** Partly covered by round 6 (1ay
   secondary contrasts: LT-B vs RT at N 16 and at three dynamic population sizes). **Closed by
   1ay:** all 12 contrasts tie.
4. **One GOMEA run with all the good findings combined (user, 2026-11-06).** One MOSES-GOMEA
   setting that combines every setting that helped, from the local phases and the server rounds,
   tested against MOSES hill climbing and plain GOMEA. Candidates to review when it is designed:
   no per-deme cap, linear scaling (1ag), `--knob-probe-baseline reduced` (1q), LM with the
   validation guard (1at), PEN125 (1au), the dynamic population (user, 2026-11-09), and seeding with
   GP-GOMEA elites (1r, 1u: lower error on EnH and less CPU, but 15–20 % higher error on Con).
   Settings that did not help stay out (uniform start with linear scaling, knob caps, long demes,
   top-k FOS, `-B 3`). Round 8 (confirmation) covers part of this; the difference is the local
   findings, seeding first of all. **Seeding is an arm pair in this experiment:** the combined
   setting with and without GP-GOMEA seeds. Its result (item 5) decides if the final setting uses
   seeding (user, 2026-11-06).
5. **Done (1bb, 2026-11-10): better on Yac only, medians lower on all 4; BASE-S joins T1.2 (user).** **GP-GOMEA seeding with the current settings (user, 2026-11-06).** Run stand-alone GP-GOMEA
   first and start MOSES from its elites instead of the empty program (item 2.9). It was the
   biggest lever of the local phases: 1r (lower error on EnH; GOMEA CPU 4–6× lower, programs 7–8×
   smaller), 1u (mux11 CPU to solve −41 %). But on Con GOMEA's error stayed 15–20 % higher (1y,
   1ab), and on mux11 at equal time it lost to plain HC (1aj). All seeding phases ran before linear
   scaling, LM, no cap and PEN125, so the result can differ now. Test seeded against unseeded with
   the current base, with the seeding cost in the budget. Tools: `tools/gomea/gpgomea_seed.py`,
   `tools/gomea/build_gpgomea_seed.sh`, the `seed` block of the runners. The result decides if
   item 4 uses seeding.

## 9. Open items after server rounds 6 to 8 (2026-11-09)

The user's decisions are in `APPROVALS.md` (2026-11-09): the population stays dynamic (F 0.05),
LM-VAL is the default and PEN125 is kept. The agent reads these as the base of later regression
experiments; the code defaults do not change. These three settings never ran together.

1. **Done (1bc, 2026-11-10): better on Tow only, left out.** **LM-VAL with the cap of 250 against no cap (agent, from 1aw).** In 1aw the C250 arm tied with
   LMVAL on all 6 datasets (secondary), but its medians were lower on 4 of 6 (Con 19.3 against
   23.0, EnH 6.03 against 6.74, Tow 11.3 against 17.6 in 10 of 10 splits). A run with the cap has
   11.5–107.5 demes against 2–28 without it, and LM runs once per deme end, so it gets many more
   LM calls. Test it as a primary contrast. Related: A2 (LM during the search, section 8), which
   gives more LM calls without the cap.
2. **Done (1ba, 2026-11-10): kept.** **The dynamic population on other datasets (user, 2026-11-09).** 1ay tested only mux11, Con
   and EnH at one budget. In 1ax, FINAL-DYN was within 3 % of FINAL (pooled ratio 1.03), with
   25–70 % smaller programs on all 10 datasets. A larger budget gives a large population more demes.
3. **The new base never ran together.** Dynamic population + LM-VAL + PEN125. The first round with
   this base needs a reference arm for it.
4. **Done (2026-11-09): the reduced-candidate cache; limits raised, see `SERVER-ROUND9-PREREGISTRATION.md`. N = 16 still failed at 8 GB on Dow in 1ba.** **Dow memory with no cap (from 1ax).** 3 of 30 Dow runs of the GOMEA arms ended with an error at
   a peak RSS of 3.07–3.11 GB (limit 3,072 MB). Dow has 57 inputs. Check where the memory goes
   (deme store, genotype memo, LT-B statistics) before the next 10-dataset round, or raise the
   limit for Dow.
5. **The time limit inside a generation (from 1ay).** With a large N, one GOMEA generation is longer
   than the time left, so runs pass `--max-time` (regression: median CPU up to 1,810 s for 1,000 s;
   mux11 DYN2: the hard stop at 5,400 s). A time check inside the generation would make equal-time
   comparisons fair. It changes results only when the limit is reached.
6. **A small report fix (from 1aw and 1ax).** `set_final.py` prints the stage-2 Holm p next to the
   stage-1 verdict when a contrast was not extended (EnH size: "tie (Holm p 0.009)"). Print the p
   of the stage that gives the verdict.

## 10. Open items after server rounds 9 to 11 (2026-11-16)

The user's decisions are in `APPROVALS.md` (2026-11-11 and 2026-11-16): BASE is the reference,
HC-LM the accuracy baseline; round 12 runs T1.6, BASE-R and T2.1–T2.4 (`ROADMAP.md`).

1. **Poles in LM-tuned programs (from 1be, T1.5).** The one very bad BASE-R run (Bos split 35, test
   NMSE 60,309) has a denominator that crosses zero just outside the training range of one input.
   The validation guard cannot see a pole that no validation row comes near. Possible safeguards
   (agent ideas, not tested): a check of the tuned program on a box around the training inputs,
   or a clip of the predictions to a range around the training targets. Report any run with an
   extreme test NMSE in round 12. **Round 13 (1bh):** the box check (BASE-PS) ties and rejected
   good tunings; the clipped test NMSE changed no verdict; no run was above 100 (section 12, item 3).
2. **Single bad runs (from 1be).** Four runs had a test NMSE above 100 with normal training and
   validation NMSE (Bos BASE-R, WiR and WiW BASE-D10, Con HC-LM). The medians hide them.
3. **Knob growth on Dow and Tow (from 1be).** With short demes, the knob count of a deme grew to
   thousands (up to 25,216 on Dow). This caused the memory failures and long runs of the D arms.
4. **No knob count for HC (user question, 2026-11-16).** The HC-LM events log no knob count, so
   HC and GOMEA deme sizes cannot be compared. A small logging change: add the deme's knob count to
   the HC-LM "end" event.
5. **What a deme hands back (local probe, 2026-11-16).** A BASE deme on Con handed back 1,237–1,635
   programs; 288–746 passed the score window (0.3 × `-v`, with `-v` = 60 × training rows) and
   entered the metapopulation. Many are near-copies that differ in one constant. LM tunes only the
   best one (T1.6 tests more).
6. **Still open from section 9:** item 6 (the `set_final.py` report fix).

## 11. Open items after server round 12 (2026-11-18)

Results: `SERVER-ROUND12-FINDINGS.md`. BASE stays the reference (user, 2026-11-18). Round 13
(`SERVER-ROUND13-PREREGISTRATION.md`, draft) takes items 1, 2, 3, 5 and 7 below, ε-lexicase
(item 6) and the pole safeguard (section 10, item 1).

1. **Per-term least squares with LM (B4-split, T3.1).** BASE-TLS won without LM, and
   `--linear-scaling terms` refuses `--const-opt lm`. On Bos and Yac the final programs have one
   term, so BASE-TLS lost the LM step there (Yac 1.61). LM on the inner constants of each term,
   then least squares for the term weights, would keep both.
2. **A guard for per-term least squares (agent idea).** BASE-TLS has no validation guard. The WiW
   gap was 11.93 against 2.21 for BASE, and the largest term weights reached 22,600 on Tow. Ideas:
   fall back to `a + b·f` when the per-term fit is worse on the validation rows, or a small ridge
   term in the solve.
3. **Program size of BASE-TLS.** The node count does not include the term weights. Report the
   size with the weights (node count + terms) in later rounds.
4. **The fallback share of BASE-TLS during the search** is not in the telemetry.
5. **Node-proximity linkage as a cost saver.** 26 % less CPU at 6 % higher NMSE on regression; the
   fastest median on mux11. It combines with BASE-TLS without new code.
6. **The diversity step costs CPU that is not counted as evaluations** (BASE-DIV 2.44× the CPU).
   ε-lexicase selection (A4, second arm) is not built.
7. **Report fix:** `phase_report.py` does not list the runs with a test NMSE above 100, and it has
   no knob, term or `lm_elite` columns (RV16 finding 1 of the round 12 build).
8. **Still open from section 10:** item 4 (knob count for HC) and item 6 (the `set_final.py` report
   fix).

## 12. Open items after server round 13 (2026-11-19)

Results: `SERVER-ROUND13-FINDINGS.md`. BASE-TLS is the reference and the default for now, and
TLS-NP is next in line (user, 2026-11-19). Round 13 tested items 1, 2, 5 and 6 of section 11 and section 10,
item 1, and built items 3 and 7 of section 11 (size with the term weights; the report tables).

1. **Fixed (`2739cba`, round 14).** **Bug: the guard loads its validation table with its own column types.** `load_rows`
   (`pymoses/gomea/const_opt.py`, from round 5) infers the types from the first 20 lines of the
   validation file. On Dow splits 11 and 56 the first 19 values of `x13` are 0, so `x13` becomes
   boolean and a later row (801.904) gives `ValueError`. Dow HC-LM split 56 failed in round 13. Fix:
   load the validation table with the input types of the training table, with an identity test
   (no change on the other 598 dataset-split pairs, where the types already agree).
2. **RV16 nits of the round 13 build** (given to the user on 2026-11-18, unchanged):
   * the plain-scaling fields of the TLS arms (`plain_val_nmse`, `plain_test_nmse`) are not
     opt-in (`moses_sr_runner.py`);
   * the runner identity tests skip silently when commit cb1ccfe is missing
     (`test_round13_runner_report.py:328`); on the server all 48 ran;
   * the lexicase docstring overstates the pool: the float32 Boltzmann weight underflows to 0 for
     large score gaps, so the lexicase pool is wider than the pool Boltzmann can use
     (`metapopulation.py:1150`);
   * `verdict.json` gives verdicts to the descriptive family (`spec.json` of 1bh).
3. **The pole safeguard rule.** It rejected 19 of 171 tunings, and BASE-PS was worse in 12 of the
   13 pairs that differ. In 14 of the 19 rejections the old program already had S > 10R. Ideas:
   reject only when S(new) > factor × max(S(old), 10R); or probe near the data (training rows with
   noise) in place of the whole box. Round 13 had no run with a test NMSE above 100. Round 14 tests
   the first idea (`box-rel`, arm NP-LMR-PSR).
   **Correction (2026-11-19, RV16 finding 2):** round 14 tests the rule
   S(new) > 10 · max(S(old), R) (`const_opt.py` `pole_rejects`, the round 14 pre-registration,
   USAGE). The form "factor × max(S(old), 10R)" above is the first sketch; with the factor 10 it
   is max(10·S(old), 100·R), a different rule that does not run.
   **Origin (tracked for the user's decision, 2026-11-19):**
   * Round 11 (2026-11-12): one BASE-R run, Bos split 35, test NMSE 60,309; the agent traced it to
     an LM pole (a denominator at zero just outside the training range of one input).
   * 2026-11-16: the agent proposed the box check and the clip (section 10, item 1, "agent ideas,
     not tested").
   * 2026-11-18: the user chose "Pole safeguard (Recommended)" for round 13; the agent designed the
     rule `box` (BASE-PS) and the clipped test NMSE.
   * 2026-11-19: the agent designed the relative rule `box-rel` from the round 13 rejections
     (post hoc: shaped on the round 13 data; round 14 tests it on fresh splits 61–70).
   * Not from a paper and not from the user. Related published methods (agent's knowledge, not
     checked again): interval arithmetic over the input box (Keijzer, EuroGP 2003) and the analytic
     quotient a / √(1 + b²) (Ni, Drieberg and Rockett, IEEE TEC 2013).
   * **Status: not approved as a setting.** The user approves or rejects it after the round 14
     results (arm NP-LMR-PSR).
   * **Rejected by the user (2026-11-20)** after the round 14 results ("Yes let's reject it";
     `SERVER-ROUND14-FINDINGS.md`, `APPROVALS.md`). It is not a setting. The code stays opt-in.
4. **T3.1 needs LM budget.** 99 of 239 TLS-LM calls had no budget at the deme end, and 66 had no
   constant inside the terms. A new test needs a budget for LM, for example with the LM reserve
   (`--const-opt-reserve`).
5. **ε-lexicase at this budget.** About one exemplar selection per run (0 on one-deme runs).
   More runs make sense only with more demes per run.
6. **A linear-regression baseline (agent idea).** On Dow, BASE-TLS programs are linear regressions
   on selected inputs (26 terms, 96 % single inputs). Add ordinary least squares and ridge on all
   inputs as report baselines (no search, little CPU) to show what the search adds.
7. **TLS-NP as the cheap variant.** 16 % less CPU at 2.3 % higher NMSE, the same size; small
   linear programs on Tow (26 nodes against 155). A candidate if the user prefers cost.
8. **S0 is not a gate.** The orchestrator records an S0 failure as a flag and still runs the
   phase. A hard gate needs an orchestrator change (agent idea; the user decides).
9. **Still open from section 11:** item 4 (the fallback share of the per-term fit during the
   search), item 8 (knob count for HC; the `set_final.py` report fix).
10. **The effect of LM with node-proximity linkage (user, 2026-11-19).** The user wants to see
    what LM adds when the FOS is node proximity (`--gomea-fos np`).
    * Done so far: BASE-NP (round 12, 1bf) had LM-VAL with plain scaling: a tie with BASE (1.058),
      0.744× the CPU, LM share 0.16 %. TLS-NP (round 13, 1bh) had no LM.
    * Not tested: (a) NP with plain scaling and no LM (`--const-opt none`), against BASE-NP, for the
      LM effect under NP; (b) TLS-NP with LM on the inner constants (`--const-opt lm
      --const-opt-guard val`, the TLS-LM flags with `--gomea-fos np`), against TLS-NP.
    * No new code is needed. At 20,000 evaluations LM gets little budget (item 4). A fair test
      needs an LM budget, for example `--const-opt-reserve`; without it, expect many identical
      pairs, as for TLS-LM.

## 13. Open items after server round 14 (2026-11-20)

Results: `SERVER-ROUND14-FINDINGS.md`. BASE-TLS stays the reference and TLS-NP stays next in line
(the reference rule). **The user (2026-11-20): "Don't start any of these"; the next ideas are to be
discussed first.** Round 14 tested items 3, 4, 6, 7 and 10 of section 12 and built items 1
and 2. All items below are agent ideas unless a line says otherwise; none is a setting until the
user decides.

1. **The relative pole rule (PSR, `box-rel`): rejected by the user (2026-11-20).** Origin: 12.3
   (agent idea, post hoc). Round 14: a tie (1.000, 7/16); 15 of 386 tunings rejected; in the 12 runs with a
   rejection, 3 lower, 7 higher, 2 identical; it missed both runs of its arm with a test NMSE above
   100. Agent recommendation: reject it as a setting. The code stays opt-in (no change needed).
2. **The last LM call of a reserve run is lost.** In 74–83 % of the reserve runs, the run's budget
   ended during the last LM call, before the guard check, so the tuning was not written back.
   Idea: end the deme chain when the budget that is left is smaller than one LM call plus the two
   guard passes. Not tested.
3. **The reserve adds demes (seen in rounds 11 and 14).** The LM arms have 5 demes against 2 and
   2.4–2.6 times more knobs per deme. So the round 14 LM contrasts measure LM plus the extra demes.
   Idea: a control arm that has the reserve and the extra demes, but no LM write-back. Needs code.
4. **Dow: a plain linear model is better than the search.** Ridge 15.05 and OLS 15.72 against
   BASE-TLS 17.16 (0/10, ratio 1.114). The TLS program `+($x1 … $xk)` with the per-term fit is
   the OLS model. Idea: give MOSES this program as an extra start exemplar, so that the search
   starts from the linear model. Not tested; it is a change of the search start, not of the
   scorer.
5. **TLSNP-LMR as a cost variant (not registered).** The accuracy of BASE-TLS (0.996, 52/48) at
   0.823 of its CPU, with programs 1.038× (nodes 1.057×). A candidate for a registered test on
   fresh splits if the user prefers cost (see the user's accuracy-against-size preference).
6. **The linear baselines in later rounds.** They cost seconds and show what the search adds per
   dataset. Idea: keep LIN-RIDGE as a report baseline in each regression round.
7. **Runs with a test NMSE above 100.** 9 runs in round 14 (none in round 13); clipping brings each
   back into range. The clip is a report metric only. Idea: test the clip as a model setting (the
   prediction is clipped to the widened training target range).
8. **Still open:** 12.5 (ε-lexicase), 12.8 (a hard S0 gate), 12.9 (the telemetry items); the T3.4
   feasibility note (offered, not requested).
9. **IT with GOMEA outside MOSES first, then in pyMOSES (user, 2026-11-20).** The user: "Okay add
   this to the backlog so we first explore IT with GP-GOMEA before using it in our pyMOSES to reduce
   noise."
   * **Origin:** the order is the user's. The IT form is from a paper (de França and Aldeia,
     Evolutionary Computation 2021). The research question (does learned linkage pay off when every
     deme has the same genome?) came from the agent's T3.4 discussion with the user
     (`T3.4-FEASIBILITY.md`); the user chose it as the reason for T3.4. ITEA itself uses mutation
     only, with no crossover and no linkage model. Two web searches (2026-11-20, one extended) found
     no paper that combines the IT or TIR form with GOMEA or linkage learning; that is not a full
     literature check.
   * **Why first outside MOSES:** inside pyMOSES, the exemplar choice, the demes and the
     metapopulation add noise to any linkage effect. A GOMEA run on a fixed IT genome, with no MOSES
     loop, tests the linkage question directly. pyMOSES T3.4 waits for this result.
   * **Agent proposal for the content (not designed, not approved):** the same IT genome under the
     FOS options UNI, RT, LT-B and a fixed "one group per term slot" FOS; population sizes up to
     about 1,024 (the size at which LT-B beat RT in 1h); the round datasets and splits; the term
     weights by least squares, as `--linear-scaling terms` does.
   * **Which code runs it: option (b), chosen by the user (2026-11-20, "Option b.").** The two options were:
     (a) the authors' GP-GOMEA C++ code (built on the server since Phase 1F); its genome is a tree
     template, so an IT genome means changes to third-party code; or
     (b) the GOMEA engine already ported in `pymoses/gomea` (the GP-GOMEA linkage statistics and FOS
     builders with golden parity, commit 55cff00), driven by a stand-alone IT harness outside the
     MOSES loop. Agent reading: (b) is less work and tests the same GOMEA code that pyMOSES uses.
   * **Design problems to solve first:** terms can sit in different slots in different genomes (the
     slot-swap problem, which breaks the stable meaning of a position that GOMEA needs); inactive
     boxes (a power next to "none", an empty term) in the linkage statistics; the size of the form.
   * **The user's design (2026-11-20):** both genomes, the IT form and GP-GOMEA's template, each
     with the linkage models UNI, RT, LT, LT-B and the structural one (node proximity); the
     objective is to see whether IT is better for linkage learning than the template, and to find
     linkage models that work better with IT. The implementation plan is
     `IT-LINKAGE-STUDY-PLAN.md`.
   * **Status:** not started. The plan is written; the user accepted its decisions D1–D7 as
     recommended (2026-11-20). Next: the implementation by subagents, then the pre-registration
     after the pilot (plan, section 10).
   * **Done (server round 15, 2026-11-21; `SERVER-ROUND15-FINDINGS.md`):** learned linkage does not
     help more on IT than on the template (the template gains more); node proximity equals LT-B on
     both genomes. See section 14.

## 14. Open items after server round 15 (2026-11-23)

Results: `SERVER-ROUND15-FINDINGS.md`. All items are agent ideas unless a line says otherwise; none
is started or approved.

1. **Phase B and T3.4: the user's decision.** The round tested the most favourable case for a
   learned, run-long linkage model (one genome for the whole run, no MOSES loop, N = 1,000). Learned
   linkage gave no more than node proximity, a fixed structural model that pyMOSES already has
   (`--gomea-fos np`). Agent recommendation: do not build phase B's learned global model, and do not
   start T3.4 for the linkage reason.
2. **The score fault of the stand-alone harness.** The search scores an IT model with SSE = Syy −
   explained, which loses all precision for nearly equal columns (WiR IT-RT split 73: score 0.0,
   exact training NMSE 25,314). Fix if the harness is used again: score from the residuals, or check
   the identity against the exact SSE and use the exact value when they differ; and make the
   cross-check fail when `search_rel_diff` is large (RV16 nit 2 of round 15).
3. **The server's `/tmp`.** S0 of round 15 failed in 1,404 tests and 98 errors with "No space left
   on device" in `/tmp/pytest-of-jovyan/`. Before the next round, check `df -h /tmp` on the server
   (the user's server; the agent does not touch it). Agent idea: let S0 put pytest's temporary files
   on the results disk (as the local suite does with `TMPDIR`).
4. **Node proximity reaches its result faster on IT** (anytime area 0.987 against LT-B, 74/26;
   descriptive). If a later round compares FOS models inside MOSES, the anytime metric is worth
   keeping.
5. **Plain mutual information (LT) collapses the population** (IT-LT ends with one model; LT stalled
   or converged in 162 of 200 runs). LT is not a candidate for MOSES.
6. **The slot-swap problem** (a monomial in 3–3.75 slots, up to 8) is real; a canonical slot order or
   a set-based IT genome would be needed before any further IT linkage work.

## 15. Open items during server round 16 (2026-11-24)

1. **HC-TLS: GOMEA against HC with the reference's settings.** Origin: the user's question
   (2026-11-24: "Did we use similar settings and test it against HC?"); the user asked to add it to
   the backlog. The arm design is agent-written. **Status (2026-11-26): part of round 17
   (approved, `SERVER-ROUND17-PREREGISTRATION.md`); the check passed (amendment A1).**
   * **The gap:** since round 11, the HC arm is HC-LM (`-a hc --linear-scaling 1 --const-opt lm
     --const-opt-guard val`, no deme cap). It is an accuracy baseline, not a matched control.
     BASE-TLS ties it (0.949 in round 13, 0.947 in round 14). No HC arm has used `--linear-scaling
     terms`. The last matched comparisons used plain scaling on both sides: GOMEA-LS against HC-LS
     at equal CPU (round 3, 1ao and 1ar: better on Air, ties on the other 7 datasets) and FINAL
     against HC-LS (round 8, 1ax: a tie, 0.925).
   * **Question:** with the same scaling and constant settings, does GOMEA's search beat HC?
   * **Sketch:** HC-TLS = `-a hc --knob-probe-baseline reduced --linear-scaling terms
     --const-opt none` (no deme cap, the user's decision of 2026-11-26), against BASE-TLS; 20,000 evaluations; 10 datasets; fresh splits; HC-LM as an
     extra reference arm.
   * **Open design points:**
     * The deme cap: **decided (user, 2026-11-26): HC has no deme cap.** The user: "I don't want
       HC to have a deme cap that was a limitation created because of the other algorithms and HC
       doesn't seem to need it." This replaces the rule of 2026-10-15 (HC with the GOMEA arm's
       per-deme cap).
     * The complexity penalty (`--gomea-accept-complexity-ratio 0.125`) acts only through GOMEA's
       acceptance, so HC's search does not use it (1t, `FINDINGS-LOG.md`). The report gives the
       program size of both arms.
     * A check first: done (2026-11-26, `tests/gomea/test_hc_tls.py`); HC-TLS works with no code
       change. Two earlier tests had run it without a score check.

2. **The round after round 16: HC-LM (and HC-TLS) at 20,000 and 100,000 evaluations.** Origin: the
   user's question (2026-11-24: "Do you think more evaluation can show the difference in the
   BASE-TLS and HC-LM? Because on most of the dataset where HC-LM won, it's accuracy stagnates while
   the BASE-TLS still shows some type of progress?"); the user asked to add it as the next round
   after round 16. The design is agent-written. **Status (2026-11-26): round 17, approved and
   implemented; the full test suite and the pilot wait for free local memory.**
   * **Evidence (rounds 13 and 14, training curves, median per dataset; post hoc, agent analysis):**
     on Boston, HC-LM stalls (gain from 15,000 to 20,000: 0.2 % and 1.9 %) while BASE-TLS still
     gains (14.4 % and 7.8 %), and the gap closes in both rounds (HC-LM / BASE-TLS 0.69 → 0.85 and
     0.67 → 0.76). Concrete: the rounds disagree. Yacht and Airfoil: HC-LM keeps pace and the gap
     stays (about 0.39–0.44 and 0.9). On Dow, Energy and Tower, HC-LM stalls (0–6 %) and BASE-TLS
     gains 20–49 %, so the gaps there grow. Round 16 has no HC-LM arm, so it cannot show this.
   * **Sketch:** HC-LM (the round 14 flags) at 20,000 and 100,000 evaluations; HC-TLS (15.1) at both
     budgets if its check passes; the 7 datasets and splits 81–90 of round 16, so that each run pairs
     with the round 16 BASE-TLS and BASE-TLS-100K run of the same split and seed. The HC code must
     not change between the two rounds (or the pairing is lost).
   * **Questions:** does the HC-LM / BASE-TLS ratio change from 20,000 to 100,000 (the interaction
     contrast of round 16)? Per dataset, descriptive: does BASE-TLS catch up on Boston and Concrete?
   * **Cost (agent estimate, not measured):** HC-LM about 13 CPU-h at 20,000 and about 65 CPU-h at
     100,000, so about 7–8 h on the server. A local pilot first (memory and time), as in round 16.
   * **Decided (user, 2026-11-26):** HC-LM and HC-TLS run with no deme cap (see 15.1).
   * **Decided (user, 2026-11-26):** "normal HC" is HC-LM. Pre-registration draft:
     `SERVER-ROUND17-PREREGISTRATION.md` (round 17, phase 1bl; approved 2026-11-26).
   * HC-TLS joins: its check passed (15.1).

3. **MOSES against state-of-the-art symbolic regression on SRBench 2025.** Origin: the user
   (2026-11-25: "I am thinking to run something like the following to see the relevance of MOSES as
   compared to the state of the art gp algorithms", then "Add it in the backlog for future
   experimentation"). The user's task text is below, unchanged. The notes after it are
   agent-written (2026-11-25) and not approved. Not started; no design, no pre-registration.
   * **The user's task text:**

     > **Backlog Task: MOSES Continuous Domain Benchmarking**
     >
     > Evaluate MOSES against state-of-the-art symbolic regression algorithms using SRBench 2025.
     >
     > Compare the following configurations:
     > - Existing MOSES implementation.
     > - MOSES with GOMEA.
     > - MOSES with GOMEA and continuous constant optimization.
     > - Standalone GP-RV-GOMEA, Operon and PySR.
     >
     > Measure prediction accuracy, exact equation recovery, program complexity, computational
     > effort, runtime and distributed scalability under comparable computational budgets.
     >
     > The primary research objective is to determine whether MOSES's representation building,
     > knob-based search and deme decomposition provide measurable advantages beyond its choice of
     > optimizer.
     >
     > Preserve MOSES's core architecture throughout the experiments. Document performance
     > bottlenecks and recommend improvements based on empirical evidence.
     >
     > **Prerequisite:** Complete MOSES's continuous-domain support and GOMEA integration before
     > running the full comparison.

   * **SRBench 2025** (Aldeia et al., "Call for Action: Towards the Next Generation of Symbolic
     Regression Benchmark", GECCO 2025 SR workshop, arXiv 2505.03977; code: `cavalab/srbench`,
     branch `srbench_2025`). Read on 2026-11-25 from the arXiv HTML. Check it against the PDF
     before a design.
     * 24 data sets in two tracks. Black box: 12 PMLB sets (for example 1028_SWD, 192_vineyard,
       1193_BNG_lowbwt). Phenomenological and first-principles: 12 sets with a known form (for
       example kepler, planck, hubble, ideal_gas; noise of 1–20 % on the generated sets). Feynman
       and Strogatz are not in it. None of our 9 data sets is in it, so it also tests our tuning on
       new data.
     * Protocol: 30 runs per data set; a 75/25 train/test split; 3-fold CV for the hyperparameters.
       The budget is time, not evaluations: 6 h for the hyperparameter search and 1 h for the
       training (the digits in the HTML are not clear); one core and 10 GB RAM per job.
     * Metrics: R² (performance profiles); size = the node count of the SymPy form; the median
       training time; energy (eco2AI, approximate). The text that we read does not define a check
       for exact recovery. SRBench 2021 (La Cava et al., NeurIPS 2021) had one, on Feynman and
       Strogatz.
     * 25 methods, among them GPGomea, Operon and PySR. GP-RV-GOMEA is not in it.
     * The paper says that the scripts and parameters are released. It does not say that the
       per-run results are released.
   * **The arms (agent mapping to the current names):**

     | Task text | Arm | Note |
     |---|---|---|
     | Existing MOSES | **C++ MOSES (user, 2026-11-26).** pyMoses with HC (HC-LM; HC-TLS if 15.1 passes) if the run-time comparison with C++ MOSES is not fair | pyMoses HC has the same code as the GOMEA arms, so only the optimizer changes |
     | MOSES with GOMEA | BASE-TLS (or the reference at that time) | |
     | MOSES with GOMEA and constant optimization | TLS-LMR (next in line), or an RV arm if round 16 shows a gain | |
     | Standalone GP-RV-GOMEA | the authors' code (Koch et al., PPSN 2024; `T3.2-FEASIBILITY.md`) | Not in SRBench 2025: it needs a wrapper of our own |
     | Operon, PySR | the SRBench 2025 wrappers | |
     | Standalone GP-GOMEA (agent proposal; **the user: it joins, 2026-11-26**) | the C++ GP-GOMEA (on the server since Phase 1f) | In SRBench 2025 as GPGomea. The matched control for BASE-TLS |

   * **The main question needs matched contrasts (agent).** "Beyond its choice of optimizer" means
     that the optimizer stays the same and only MOSES's parts change:
     1. The optimizer inside MOSES: BASE-TLS against HC. Rounds 13 and 14 give it at 20,000
        evaluations (a tie: 0.949 and 0.947). 15.2 gives it at 100,000.
     2. MOSES's parts with the same optimizer family: BASE-TLS against GP-GOMEA, and the constant
        arm against GP-RV-GOMEA. Match the function set, the linear scaling, the size limit and the
        unit of the budget. If not, the contrast also measures these differences.
     3. One MOSES part at a time (open): for example one deme only, against the normal deme
        sequence. These ablations need no external code.
     4. The position against the state of the art: all arms against Operon and PySR. This is a
        ranking, not an attribution.
   * **The budget (agent): two views.**
     * SRBench's time budget gives results that compare with the published ones. But it also
       measures the language: pyMoses is Python; GP-GOMEA and Operon are C++; PySR is Julia. In 1ai
       (10,000 evaluations), GP-GOMEA used less than 1 s of CPU per run and pyMoses GOMEA
       592–1,942 s. In round 14, a BASE-TLS run at 20,000 evaluations used about 11 CPU-min (18.7
       CPU-h per 100 runs). A run at 100,000 costs 4.3–9.3 times that (the round 16 pilot). Thus
       1 h is about 60,000–130,000 evaluations for pyMoses on our data sets, and fewer on large sets.
     * An equal-evaluation budget for contrasts 1–3 removes the language effect. All arms must
       count evaluations in the same way: count the LM iterations and the local-search steps
       (Operon, PySR), or report them separately.
   * **Earlier evidence (not on SRBench):** stand-alone GP-GOMEA beat C++ MOSES on all 10
     regression data sets at equal wall time (1f, part B). Integrated GOMEA with plain scaling tied
     GP-GOMEA at 10,000 evaluations on 4 data sets (1ai). No run compares GP-GOMEA with the current
     settings (TLS, since round 13).
   * **Prerequisites (agent; the code facts checked on 2026-11-25):**
     1. Frozen MOSES arms: after round 16, 15.2 and the T3.2 decision. This is the agent's reading
        of the task's prerequisite.
     2. An sklearn-style estimator (`fit`, `predict`, a model string) around the SR runner, with a
        time limit and one core. None exists now (the `predict` functions in `tools/gomea/` are
        not an estimator). C++ MOSES needs one too (the Phase 1f tools parse its output).
     3. A SymPy export of the best program, with the scaling terms written in. None exists now (no
        `sympy` import in `pymoses/` or `tools/`). SRBench's size and any recovery check need it.
        The same for the combo output of C++ MOSES.
     4. A check of the function set against the first-principles track (for example the powers,
        `exp` and `log` that kepler and planck need).
     5. Memory: SRBench 2025 gives 10 GB per job. Our 100,000 arms needed 8,192 MB (round 16).
     6. Distributed runs: pyMoses has none. `run_moses` raises `NotImplementedError` for its `mpi`
        and `distributed` branches (`pymoses/moses/moses/moses_main.py`). SRBench 2025 also allows
        only one core per job. Agent recommendation: distributed scalability is a separate item,
        after the first comparison.
   * **Size and cost (agent estimate, not measured):** the full protocol is up to 7 h per run, and
     24 × 30 = 720 runs. That is up to about 5,000 CPU-h per method, about 20–30 days per method on
     the server. A first stage that fits: no tuning (the frozen settings, reported as a change to
     the protocol), 10 runs per data set (then 10 more if a result is close), 1 h per run. That is
     240 runs and at most 240 CPU-h per MOSES arm, about 1–1.5 days each. For the external methods,
     use the published runs if the `srbench_2025` branch has them. If not, run them with the same
     settings (also up to 240 CPU-h each).
   * **The user's decisions (2026-11-26), in the user's words:**
     * Existing MOSES: "existing MOSES is C++ MOSES but if comparison of run time isn't fair with
       that we can go with pyMoses."
     * GP-GOMEA: "yes gp-gomea should join as an extra arm."
     * The budget: "ideally time and evaluation both but if comparing time isn't fair we can resort
       to evalaution"
     * The data (the answer to the question on the data for exact recovery): "SRBench data is
       better imo."
   * **The agent's reading of these decisions (not confirmed by the user):**
     * Time is not fair between pyMoses (Python) and the compiled methods (C++ MOSES, GP-GOMEA,
       Operon, PySR): see 1ai above. Thus each contrast with a pyMoses arm uses equal evaluations.
       The runs still record the wall time and the CPU time, as a description.
     * Time is fair among the compiled methods. Thus C++ MOSES gets both budgets against GP-GOMEA,
       Operon and PySR.
     * Contrast 1 (HC against GOMEA) stays inside pyMoses, with pyMoses HC. C++ MOSES and pyMoses
       HC differ in more than the language (pyMoses adds linear scaling, TLS and LM).
     * "SRBench data": the SRBench 2025 data sets, both tracks; the first-principles track for
       exact recovery. No Feynman or Strogatz sets.
     * Equal evaluations need an evaluation limit in each method. Check each counter before a
       design: C++ MOSES (`-m`), GP-GOMEA, GP-RV-GOMEA, Operon and PySR.
   * **Still open:** the ablations of contrast 3; distributed scalability now or later (agent
     recommendation: later, as a separate item); the C++ MOSES set-up for SRBench (prerequisites 2
     and 3).

4. **Is the knob format the bottleneck? Diagnostics D1–D3.** Origin: the user's question
   (2026-11-26): "So I wonder if the bottleneck is coming from the way we use knobs instead of the
   optimizations which might be why we are not getting a lot of improvement. Is it possible for us
   to change the knobs to work with a format that is more suitable and leverages the distribution
   like the GP-RV-GOMEA paper says it would?" The user asked to add D1–D3 to the backlog and not to
   start D1 yet: "Don't start D1 yet. Specially if it uses more memory as memory is busy right
   now." D1–D3 are agent-written. D1 ran on 2026-11-26 (the user: "run the full D1 but keep memory
   low"; result below). D2 and D3 are not started.
   * **Closed (the user, 2026-12-10): "close 15.4 and do the mechanism check. I want to know why it
     is failing."** Server round 19 (`SERVER-ROUND19-FINDINGS.md`): new contin values during a deme
     (TLS-STEP, TLS-MUT, and the tolerance arms) tie BASE-TLS on test and training error at 20,000
     and 100,000. With round 18 (HC makes new values and also ties), this item gives no gain. The
     mechanism check of round 19 (amendment A1) still runs, to find the reason. D2, D3 and TLS-POP
     are not planned.
   * **The facts (code):** a contin knob is centered on the exemplar's constant, with step size 1.0,
     expansion 2.0 and depth 5 (`build_knobs.py`, `knobs.py`, `field_set.contin_stepper`). So each
     constant gene has 63 values on an uneven grid: a range of ±31 and a finest step of about 0.06
     near the center, the same for every constant, whatever its size. The grid is rebuilt around
     each new exemplar. A deme lasts a few thousand evaluations and about 5–15 generations. The
     GP-RV-GOMEA paper uses a fixed template, one population for the whole run and about
     10,000,000 evaluations.
   * **Evidence against the constants as the main limit (agent reading):** exact constant tuning
     never gave a clear gain after the per-term least squares came in: LM with a guard (rounds
     5–7), LM during the search (round 12, 0.929), LM inside the terms (rounds 13 and 14, 1.000 and
     0.980), the RV step (round 16, interim: no gain). More evaluations help (round 16, interim:
     0.808 at 5 times the budget). So the structure search may limit more than the constant values.
   * **D1. Grid statistics (no new runs):** for the best program of each deme, the share of active
     constant genes at the edge of the grid (a full path in one direction), how far the constants
     move from deme to deme over a run, and, with the LM records of round 14 (TLS-LMR), how far LM
     moves a constant compared with the grid's finest step. First check that the logs hold the codes
     of the deme bests; if not, D1 needs a log option and a few local runs. Run it only when the
     local memory is free (the user, 2026-11-26).
   * **D2. Scale-aware contin knobs:** an opt-in step size relative to the constant's size (for
     example max(|c| × s, s_min)), or one more depth level. One round against BASE-TLS. HC uses the
     same knobs, so HC changes too. Only if D1 shows that the grid limits the constants.
   * **D3. Carry the constant distribution across demes:** center and spread the next deme's grid
     (or the RV model) from the values of the best programs of the earlier demes. It needs a stable
     identity for a constant across demes; today the knobs are rebuilt by tree position. Medium
     code. Only if D1 or D2 shows an effect.
   * **Option A (T3.2)** stays the large option (discrete structure plus a real value per
     constant). A feasibility note and the user's decision come first, and only with evidence from
     D1–D3.
   * **D1, first result (2026-11-26, post hoc, agent analysis, no new runs; the user asked to run
     D1).** The logs of rounds 13–16 hold neither the gene codes of the deme bests nor the
     constant values before and after LM, so the edge, movement and resolution parts need a log
     option and new runs. A substitute from the LM records at the deme ends (rounds 13 and 14):
     how much LM lowers the training MSE of the deme's best program, with the constants that the
     grid search found as the start.
     * TLS arms (TLS-LM, TLS-LMR, TLSNP-LMR): 13–28 % of the deme bests have no constant that LM can
       tune (the per-term fit absorbs all of them).
     * Where LM ran: median gain 1.7–2.4 %; about a third of the calls gain more than 5 %; a tenth
       gain 19–49 %. The same in the plain-scaling arms (BASE, NP-LMR).
     * By data set (median gain): Yacht 10–19 %, Energy heating up to 9.5 %, Airfoil and Tower up
       to 8 % in some arms; Dow, Wine and Concrete below 2 %.
     * Reading (agent): the grid search often leaves the constants of a deme's best program away
       from their local optimum, but the gain is concentrated in a few data sets. This matches the
       test results: TLS-LMR against BASE-TLS was a tie overall (0.980) with most of its gain on
       Yacht (0.732). LM measures the distance to the local optimum, so it cannot tell the grid's
       limit apart from too few evaluations; the RV step (continuous values, round 16) did not
       close the gap either.
   * **D1, full result (2026-11-26, local runs, agent analysis).** Arm BASE-TLS-D1 (the round 16
     BASE-TLS argv plus `--gomea-trace 1 --gomea-log-best-genes 1`), 20,000 evaluations, 7 data
     sets, old splits 1–3: 21 of 21 runs ok, 58 deme bests, 5,354 constant genes. Run list
     `configs/gomea/d1/sr.json`; analysis `tools/gomea/d1_grid_report.py`; output in
     `pyMoses-d1/.d1work/d1-report/` (not in git). Checks: `reduce_match` 1, `leaves_match` 1,
     max `raw_rel_diff` 5.5e-08 (the logged genes give the logged programs and scores).
     * Live genes (a change moves the training error): 488 (9 %). The others: absorbed by the
       per-term fit 504, zero 4,357, dead 5. Dow has no live gene in its 3 deme bests.
     * **Every gene of every deme best has a path of length 0 or 1.** Live genes: 240 at the center
       (the exemplar's constant c), 248 at c ± 1.0, none at the edge (± 31), none at length 2 or
       more.
     * Cause (code): the default sampler start (`--gomea-init sampler`) steps a contin knob with
       `generate_contin_neighbor(..., 1, ...)` (`neighborhood_sampling.py:874`): one step from
       code 0, so c − 1 or c + 1. `--gomea-contin copy` only copies genes. So a deme holds at most
       3 values per constant: c − 1, c and c + 1. The other 60 values of the 63-value grid (the fine
       steps ± 0.5 … ± 0.06 and the wide steps ± 3 … ± 31) never occur. A constant moves at most
       1.0 per deme.
     * LM probe (offline, training MSE, LM settings of `--const-opt lm`). Gene LM: only the live
       genes, the term weights refit at each pass. Program LM: all constants of the reduced program,
       as in rounds 13 and 14. Median gain per deme best (share above 5 %); the gene LM counts only
       the deme bests with live genes:

       | data set | deme bests (with live genes) | gene LM | program LM | LM value inside ± 31 |
       |---|---|---|---|---|
       | Yacht | 18 (18) | 29.4 % (83 %) | 12.7 % (72 %) | 100 % |
       | Tower | 6 (3) | 2.5 % (33 %) | 1.6 % (33 %) | 78 % |
       | Energy heating | 8 (5) | 0.9 % (0 %) | 1.0 % (38 %) | 82 % |
       | Energy cooling | 9 (6) | 0.0 % (17 %) | 0.1 % (22 %) | 96 % |
       | Concrete | 6 (3) | 0.0 % (33 %) | 0.0 % (17 %) | 66 % |
       | Airfoil | 8 (5) | 0.0 % (0 %) | 0.0 % (0 %) | 96 % |
       | Dow | 3 (0) | – | 0.0 % (0 %) | – |

     * Yacht: the LM value is near c (median 0.5 steps, 90th percentile 3 steps), but only 67 % are
       within 1 step. Its distance to the nearest value of the full grid is a median 0.225 of the
       local spacing (a random position gives 0.25).
     * The LM values outside ± 31 (Concrete, Tower, Energy heating) come with very large moves
       (90th percentile 108–1,860 steps) and small gains: flat directions (agent reading).
     * Reading (agent): **the range is not the limit** (no edge hits; 89 % of the LM values inside
       ± 31). **The limit is narrower than the grid: the start population gives each constant only
       c and c ± 1.** It costs accuracy mainly on Yacht, a little on Tower and Energy heating, and
       not on Airfoil, Concrete, Energy cooling and Dow. This matches the first D1 result and the
       Yacht-only gain of TLS-LMR (0.732 on Yacht, 0.980 overall).
     * Consequence for D2 (agent): a scale-aware step or one more depth level does not help while
       the start population uses only the first step. A direct test is a contin start over more
       paths (for example `FrozenSchema.sample_contin_code`, uniform over the 63 values, which the
       uniform start already uses), with the sampler start for the discrete knobs. Origin: agent,
       from D1; post hoc. Expected gain: mainly Yacht.
     * Limits: 3 splits, 20,000 evaluations, one arm (BASE-TLS); few deme bests outside Yacht (3–6
       with live genes); training MSE only; LM is local (at most 10 iterations); deme bests, not
       the final models.
   * **D1b. Wide contin start, a Yacht check (plan written before the runs, 2026-11-26).** Origin:
     the agent's D1 suggestion; the user: "Okay let's try what you are suggesting for this dataset
     as a validation before moving onto larger scale solutions. If this isn't the way maybe we
     should try a more flexible stepping function that can help generate new samples during the
     optimization or before the optimization so that we can compete with HC like number of
     populations. Or population size comparable to HC."
     * **Design fact (D1 logs):** in these programs the structure is also in contin knobs. 81 % of
       the genes of the deme bests are zero (an absent term `*(0 $x)`); a step 0 → ± 1 adds the
       term. So a start that draws every contin gene over all 63 values also adds almost every
       absent term. The wide start must keep the sampler's choice of which knobs change.
     * **New option** `--gomea-contin-start step|wide` (default `step`: no change). `wide`: when the
       sampler start changes a contin knob, its new code is drawn uniformly over the knob's 62
       non-center legal paths (`FrozenSchema.sample_contin_code` without code 0), not one step.
       Same knobs change; only the new value differs. GOMEA still only copies.
     * **Arms** (20,000 evaluations, Yacht only, fresh splits 91–100, local, under the memory cap):
       BASE-TLS (control, the round 16 argv), TLS-CW (BASE-TLS plus `--gomea-contin-start wide`),
       HC-TLS (reference, the round 17 argv, no deme cap). Both GOMEA arms log the deme-best genes
       (`--gomea-trace 1 --gomea-log-best-genes 1`); first check that the log does not change a
       run.
     * **Data:** the run lists (`configs/gomea/d1b/`) read the Yacht splits 91–100 from
       `.d1work/datasets` (`datasets_dir`; git ignores `.d1work/`). To make them, run this
       command from the repo root (the rows come from `data/gomea-sr/Yac/full.csv`, in git):
       `.venv/bin/python tools/gomea/extra_splits.py .d1work/datasets Yac --seeds 91-100 --from-full data/gomea-sr`.
       The 80 files are the same as the D1b inputs in `pyMoses-d1/.d1work/datasets`.
     * **Primary:** test NMSE, TLS-CW against BASE-TLS, paired over the 10 splits. Pass: median
       ratio ≤ 0.90 and two-sided Wilcoxon p < 0.025 (the project rule). Promising: median ratio
       ≤ 0.95 and lower training NMSE in at least 7 of 10 splits; then 10 more splits (101–110)
       before a decision. Otherwise: no.
     * **Mechanism check** (D1 analysis on both GOMEA arms): TLS-CW must have live genes at path
       length 2 or more, and a gene-LM gain on Yacht well below the control's. If the mechanism
       holds but the test error does not improve, the constants are not the Yacht limit.
     * **Secondary and descriptive:** training NMSE, size, CPU time, demes per run. HC-TLS against
       BASE-TLS (descriptive). Deme statistics: for GOMEA, the population size, generations and
       evaluations per deme; for HC, the evaluations per deme and the instances that the deme
       keeps (code: HC moves its center to each improvement and keeps every evaluated instance).
     * **Next step if TLS-CW fails (the user's idea, not decided):** a step that makes new contin
       values during a deme, as HC does at each center move, or a larger start population. The
       deme statistics of this check come first.
   * **D1b, result (2026-11-28, local runs, agent analysis).** 30 of 30 runs ok (BASE-TLS, TLS-CW
     and HC-TLS, 10 each, Yacht splits 91–100, 20,000 evaluations), at `cc7fd78` in the clone
     `pyMoses-d1`. Output: `pyMoses-d1/.d1work/d1b-report/` and `d1b-grid-BASE-TLS/`,
     `d1b-grid-TLS-CW/` (not in git). The log check (2026-11-26, split 91, BASE-TLS with and without
     the gene log) gives the same final program, score and evaluations.
     * **Primary: no** (the rule above). TLS-CW against BASE-TLS, test NMSE: ratio 0.890, 6 wins and
       4 losses, p 0.92. Not "promising" either: the training NMSE is lower in only 3 of 10 splits
       (ratio 1.159).

       | arm | test NMSE | training NMSE | size | CPU s | demes per run | peak MB |
       |---|---|---|---|---|---|---|
       | BASE-TLS | 1.240 | 1.050 | 43 | 314 | 6 | 789 |
       | TLS-CW | 1.008 | 1.149 | 39 | 220 | 5 | 299 |
       | HC-TLS | 1.050 | 0.878 | 101 | 384 | 24 | 298 |

       Medians over the 10 splits; peak MB is the maximum over the splits.
     * **Mechanism check: the first part holds, the second part fails.** TLS-CW reaches far values:
       199 of its 438 live genes (45 %) are at path length 2 to 5 (BASE-TLS: 0 of 551, only c and
       c ± 1). But the LM probe still finds a large gain: gene LM 34.0 % (BASE-TLS 38.0 %), program
       LM 34.4 % (BASE-TLS 23.8 %). So the wide start gives more different values, but not values
       nearer to the local optimum.
     * Reading (agent): a random wide value is not a better value. GOMEA only copies, so after the
       start it cannot move a constant toward its optimum. The second condition of the mechanism
       check fails, so this check does not show whether the constants are the Yacht limit.
     * HC-TLS against BASE-TLS (descriptive): test 0.948 (6/4, p 0.43), training 0.899 (7/3); median
       size 101 against 43.
     * Side result: TLS-CW is cheaper than BASE-TLS (median CPU 220 s against 314 s; peak memory 299
       MB against 789 MB).
     * **Next step (the user's idea in the plan above, not decided):** a step that makes new contin
       values during a deme, as HC does at each center move, or a larger start population. Deme
       statistics: BASE-TLS 6 demes per run (median 2,670 evaluations per deme, population 100, 7
       generations); HC-TLS 24 demes per run (median 713 evaluations per deme).
     * Limits: one data set, 10 splits, 20,000 evaluations; the LM probe is local and uses the
       training MSE only.

5. **RV16 nits of the round 17 build, for later (the user, 2026-11-26: "Put the Nits for later I
   will tell you when the round 16b finishes and we will go from there").** The full report is in
   `pyMoses-suite-tmp/rv16-r17/REVIEW-2026-11-26.md`. F1–F4 and F9 are done or decided.
   * F5: the smoke ran at clone-B commit `961a5a6`; the last commits had no smoke. Rerun a short
     smoke on the final commit with the pilot. **Smoke at the clone commit `f82ee91`
     (2026-11-27; the tree of `ddace3a` plus `9c87e4e` and `74faa4f` of this branch), not the
     head:** smoke17 and smoke17b in a separate rig (`pyMoses-r17p/.rig17p/`): S0 repro 1 of 1
     match; smoke17-1bk 26 of 26 ok, smoke17-1bl 26 of 26 ok, smoke17b 52 of 52 ok; 26 of 26
     partners found. S0 pytest had 4 failures that already existed at `ddace3a`: the Boolean
     `commit` checks (`test_plan4`, `test_plan6`, `test_plan12` x2), because `30af413` and
     `abb6e45` changed `pymoses` after the manifest commit `e4541b4` (fixed in `80a307a`, R14).
     **Done on the head `815763a` (2026-11-28; RV16 round 4, R3, approved by the user):** smoke17
     and smoke17b in a new rig (`pyMoses-r17f/.rig17f/`), both DONE. S0 pytest 1006 passed, 0
     failed; S0 repro 1 of 1 match; smoke17-1bk 26 of 26 ok, smoke17-1bl 26 of 26 ok, smoke17b 52
     of 52 ok; 26 of 26 partners found; in the 52 HC summaries, the log evaluations equal `n_evals`
     and `anytime_source` is "hc-demes" in 52, `hc_end_evals_match` is true in 26 of 26 HC-LM runs,
     no `hc_progress_error`; the final bundle has 52 `hc_progress.jsonl` files.
   * F6: the plan text says "about 23 h at 11 runs at a time", but the 8,192 MB placeholder gives
     7 runs at a time for the 100,000 arms; after the pilot, update the memory limit, W, the
     estimate and the plan split. **Done (2026-11-28, amendment A3, with the user's decisions):**
     limits 4,096 / 6,553 / 8,192 MB (the draft had 6,144 MB for the 100,000 arms; R1), W 11 / 9 /
     7, about 433 CPU-h and 49 h, two plans; the wall cap of the 100,000 arms 72,000 s (R2). Commits
     `bb61f5a`, `575d8f9`, `152ecdc` and the docs commit of the decision.
   * F7: nothing in the code checks that round 16b has ended before round 17 starts (only step 1 of
     the SERVER-RUN procedure). Idea: a requirement on `server-run16b/DONE`.
   * F8: `tools/gomea/hc_progress.py` has no guard around its file write; an `OSError` kills the
     MOSES run, which then counts as a failure in a primary contrast. Idea: catch it, stop writing
     and mark the file. **Done (2026-11-26, approved by the user, commit `5fb1da1`):** the hook
     catches the `OSError`, writes no more lines, writes one line to stderr and a marker line to
     the file; the runner copies the stderr line into the summary key `hc_progress_error` (only
     on such an error). Tests: `tests/gomea/test_hc_progress.py` (a write that raises, a path
     that cannot be written, a real HC-TLS run through the runner that ends ok).
   * F10: `tests/gomea/test_round17_report.py:201` (`n = 130 if design.HC_TLS else 130`) and an
     unused parameter at line 151.

6. **Dow at 100,000 evaluations runs out of memory.** Origin: round 16 (`SERVER-ROUND16-FINDINGS.md`,
   "Run health"); the user asked to keep it in the backlog (2026-11-26: "yes keep the Dow memory
   item in the backlog"). Not started.
   * **The facts:** all 30 Dow runs at 100,000 failed (BASE-TLS-100K, TLS-RV-100K, TLS-RVL-100K, 10
     each) with the error "lost sys.stderr". Each run finished one deme (34,096–64,538 evaluations)
     and failed when the second deme started (interim analysis: 2,322 genes, population 539; the
     first deme had 118 genes). The limit is the run list's `mem_limit_mb` (8,192 MB, `RLIMIT_AS`).
     The peak resident memory (`ru_maxrss`) was 8,045–8,160 MB, so the memory is really in use, not
     only reserved address space. Dow at 20,000 runs ok (one deme of 118 genes takes the whole
     budget, D1). Round 17 leaves HC on Dow at 100,000 out.
   * **Open questions (agent):** what fills the memory in a large deme (the knob set, the GOMEA
     population, the genotype memo `--gomea-genotype-memo 1`, the scorer caches, the deme store);
     whether it grows during the long first deme (34,000–65,000 evaluations) or jumps when the
     second deme is built; why the error is "lost sys.stderr" and not a clear memory error.
   * **Options (agent, not decided):** (a) a memory probe of one Dow 100,000 run (peak RSS and
     address space per deme); (b) a larger limit for the Dow 100,000 list only (the server has
     64 GB; fewer runs at a time for that list); (c) a clear error record when the limit is hit;
     (d) a fix of the largest memory user, if the probe finds one.

7. **T3.2 continues: RV at the deme end (`--gomea-rv-budget end`).** Origin: the user, 2026-11-26
   ("No we are not giving up on the T3.2 yet. I want us to keep pushing."); the design is agent-written
   from the round 16 data (post hoc). Status (2026-11-27): built and tested in the clone `pyMoses-rve`
   (`9dda2b5..d0eaf43`: `--gomea-rv-budget end`, `--gomea-rv-end-frac`, default 0.10; run list
   `configs/gomea/t32e/`); not on this branch yet, not reviewed (RV16); no run until the user approves
   the plan. Agent note: a deme that ends by GOM convergence (all genotypes equal) gets at most one
   polish generation, because its population has no spread in the constants; the BASE-TLS demes end
   mostly by stagnation (54–86 %), where the polish has a spread to sample from.
   * **Round 16 evidence (agent analysis of the `rv` records, no Dow):** TLS-RV spends 13–26 % of the
     evaluations on RV generations (Tower 5–8 %). About 20–30 % of the RV evaluations improve their
     reference. The RV demes end mostly by structure convergence (48–66 %), the BASE-TLS demes by
     stagnation (54–86 %). An RV deme costs more evaluations: the second deme starts later (Yacht
     6.6K against 2.2K; Concrete 12.3K against 5.5K at 20,000), so TLS-RV-100K has about half the
     demes of BASE-TLS-100K (Yacht 12.5 against 22; Energy heating 3 against 7). Fewer demes means
     less structure search; this fits the lower accuracy and the smaller programs.
   * **The idea:** keep the GOM demes as in BASE-TLS, and run the RV step only as a short polish of
     the final population when a deme ends by convergence or stagnation, with a cap of a fixed share
     of the deme's evaluations (default 10 %). Then the number of demes stays close to BASE-TLS,
     and RV still gives the constants real values, the "new samples during the optimization" that
     the user asked for (2026-11-26).
   * **The local test (plan written before the runs, 2026-11-27; go: the agent's reading of the
     user's "ok", see APPROVALS):** run list `configs/gomea/t32e/sr.json` of `pyMoses-rve`: BASE-TLS
     and TLS-RVE (BASE-TLS plus `--gomea-rv-step rvg --gomea-rv-budget end`, F = 0.10), 20,000
     evaluations, Yacht, Energy heating and Tower (the data sets with room in the constants, D1),
     fresh splits 91–100 (60 runs), one at a time under the memory cap, after D1b.
     * **Primary:** test NMSE, TLS-RVE against BASE-TLS, 30 pairs. Pass: ratio (exp of the median log
       ratio) ≤ 0.90 and two-sided Wilcoxon p < 0.025. Promising: ratio ≤ 0.95 and lower training
       NMSE in at least 20 of 30 pairs; then 10 more splits (101–110) before a decision. Else: no.
     * **Mechanism check:** polishes run and some improve the deme best; the median number of demes
       per run is at least 90 % of BASE-TLS's (the point of the design). If the demes drop more, the
       design did not work as meant, whatever the test error.
     * **Secondary and descriptive:** per data set ratios (Yacht expected to gain most), training
       NMSE, size, CPU, polish evaluations and their share of the budget.

## 16. Library learning across demes and runs (the user, 2026-12-10)

**Status: a promising direction (the user, 2026-12-10: "put this in the backlog. It is a promising
direction to pursue."). Feasibility note written (2026-12-15, `T3.7-FEASIBILITY.md`). The first
steps O1 and the Santa Fe ant are in the backlog (16.1). Not started.**

* **Origin:** the agent listed it as one of several domain-independent candidates that are not from
  our earlier literature searches (2026-12-10). The user selected it ("I only like the library
  learning across runs idea"). The agent named related work from its general knowledge, **not
  checked in this session**: DreamCoder (Ellis et al.), Stitch (Bowers et al.), Run-Transferable
  Libraries (Ryan, Keijzer and Cattolico), module acquisition in GP (Angeline and Pollack), and
  automatically defined functions (Koza). A literature check comes before any design.
* **Why it fits the user's rule:** it works on program structure only. It needs no target per
  case, no inverse and no side-effect-free code, so it can work in the action domain (for example a
  routine such as `and_seq(turn_left, move)`). This is the agent's reasoning, not a result.
* **The mechanism (general form):**
  1. Collect a corpus of good programs (earlier demes, or earlier runs).
  2. Find repeated sub-programs, also patterns with holes that become arguments
     (`if_food_ahead(move, ?)`).
  3. Score each candidate by compression (minimum description length): how much shorter the corpus
     becomes when it is rewritten with the candidate.
  4. Add the best candidates to the vocabulary as new primitives. Knob building can then insert
     them like any other primitive. The body is fixed, the call can go anywhere, and a program that
     uses it is shorter.
* **Relation to linkage learning:** both find building blocks. Linkage learns which knob positions
  to vary together inside one deme and is then gone. A library entry keeps connected nodes together
  as one movable unit and stays across demes, runs or problems. It does not capture interactions
  between distant nodes.
* **Typed operators for representation building (the user, 2026-12-10):** "add the concept of
  defining an operator so they can be used for later representation building in MOSES where we can
  reuse building blocks of a given problem using the type system as a guiding principle". So a
  library entry becomes a new operator with a type signature (its holes give the argument types;
  its root gives the return type). Knob building then offers it where the types fit, as it does
  for the built-in operators. The MOSES type tree (for example boolean, contin, action_result)
  decides where the operator may go and what it may take. Related work to check (agent, not
  checked): strongly typed GP (Montana), grammar-guided GP, typed abstraction learning
  (DreamCoder). The survey of 2026-12-10 covers this part.
* **Open design question (the user decides):** where the library comes from:
  (a) across the demes of one run (closest to MOSES; can help on a single problem), or
  (b) across runs of related problems (stronger transfer; needs a set of related problems, for
  example easy and hard ant trails).
* **Known risks (agent):** library bloat (each primitive adds knobs, so demes grow); no gain when
  the problems share no structure; the MOSES reduct rules do not know the new primitives (expand
  them before reduction); how to count program size (with calls or expanded).
* **Prerequisite for the action domain:** an action problem in pyMoses (the ant problem of classic
  MOSES, `OpenCog/Moses/examples/example-ant`); not in pyMoses yet.
* **Next step when the user starts it:** a literature check, then a feasibility note (what exists in
  pyMoses, what is new, the effort), then the user decides. **Done:** the survey (2026-12-10) and
  the feasibility note (2026-12-15).

### 16.1 First steps (the user, 2026-12-15: "Add it to the backlog")

**How we got here (the chain of reasons, in order):**

1. **SB rejected as a MOSES operator (the user, 2026-12-10).** Semantic backpropagation needs the
   inverse of each operator and a target per case, so it cannot work in the action domain. From
   this came the user's rule: every new MOSES operator must be domain independent.
2. **The search for domain-independent ideas (2026-12-10).** Of the agent's candidates, the user
   chose only library learning ("I only like the library learning across runs idea"), and added
   the typed-operator point (section 16).
3. **The GP survey (2026-12-10, `reports/GP approaches for MOSES survey.md`, not in git).** Its
   shortlist: LISS, RGP, Stitch, GI-GOMEA.
4. **The feasibility note (2026-12-15, `T3.7-FEASIBILITY.md`).** In RGP and LISS, the content of
   the library matters: a random pool, or a library from the method's own search, did not help.
   No source shows that compression alone makes a later search better.
5. **Modular GP-GOMEA read in full (2026-12-15, arXiv 2505.01262, backlog 8 B6).** Reuse helped
   clearly only on synthetic problems built from repeated sub-expressions. On real regression
   data it was "on par", and programs reused only about 0.5–1 sub-expression. The authors say that
   more structure, not reuse, explains part of the gain. So we expect a gain mainly on problems with
   repeated parts (parity, multiplexer, action sequences), and a small one on our regression sets.
   The agent proposed to fold B6 into T3.7 as "modules inside one program"; the user has not
   decided this.

**The steps (in this order; each needs the user's start):**

* **O1. Offline compression report (no search change, no new runs).** A tool under `tools/gomea/`
  exports the final programs of existing rounds (maj5, mux11, parity, BASE-TLS on the regression
  sets), runs Stitch and a closed-subtree count, and reports the top entries with their types and
  the compression. **Gate:** at least one problem has an entry with compression ≥ 1.2× that occurs
  in ≥ 5 of 10 seeds. If no problem passes, O2–O4 have weak support. Effort about 0.5–1 day.
* **The Santa Fe ant in pyMoses (the action-domain prerequisite).** pyMoses has no action vertices,
  and the knob builder and the deme expander refuse action outputs. The port scope decision of
  2026-09-10 left the action domain out, so this step reverses it (the user decides). Effort about
  800–1,500 lines with tests, 3–5 days. Without it, no claim of domain independence can be checked.
* **Then O2 (closed-subtree library inside one run, with a random-pool control), O3a (entries with
  holes), O4 (transfer).** Designs and gates are in `T3.7-FEASIBILITY.md`, section 5.
* **The agent's recommendations in the note (not yet decided by the user):** library source (a)
  across demes first; inline knob choices before real named operators; count the expanded size.

## 17. The constant line: closed (the user, 2026-12-15)

**The user's decision (2026-12-15):** "Stop the constant line but I would like to understand better
as to what each new steping option was doing, what we were testing and why so we don't repeat the
same test in the future."

**The question of the whole line:** BASE (and later BASE-TLS) finds the program structure with
GOMEA, but GOMEA only copies constants between individuals. A deme starts each constant at the
exemplar's value c, and a knob offers only a small grid around c. Are the constants the limit of
the accuracy? Every step below tried a different way to give the constants better values.

| Step | Round (phase) | What the option did | Why we tested it | Result |
|---|---|---|---|---|
| LM-VAL (`--const-opt lm --const-opt-guard val`) | 7–8 (1at, 1aw, 1ax) | Levenberg–Marquardt on all constants of the deme's best program at the end of a deme; keep the new values only if the validation error does not get worse | A direct numeric fit of the constants, with a guard against overfit | Kept in BASE (user, 2026-11-09) |
| LM reserve (`--const-opt-reserve 500`, BASE-R) | 11–12 (1be, 1bf) | Keep 500 evaluations of the budget for LM, so that LM always runs | In round 10, 17 BASE runs (Dow, Tow) got no LM budget | Tie (0.984, 0.979) |
| LM on the top 5 (`--const-opt-top-k 5`, BASE-K5) | 12 (1bf) | LM on the 5 best programs of a deme, not only the best | A second-best structure can win after its constants are fitted | No gain over the reserve (0.998) |
| LM during the search (`--const-opt-during elite`, BASE-LME) | 12 (1bf) | LM on each accepted improvement inside the deme | Fitted constants can guide GOMEA's choices during the deme | Tie (0.929), programs 1.27× |
| Per-term least squares (`--linear-scaling terms --const-opt none`, BASE-TLS) | 12–13 (1bf, 1bh) | Exact least-squares weights for each top-level term in the scorer; no LM | Fit the outer constants exactly at every evaluation, for almost no cost | **"A better" twice (0.879, 0.784): the new reference** |
| TLS-G (validation guard at the final choice) | 13 (1bh) | Choose the final program with the validation error | Guard the per-term fit against overfit | No effect (100 identical pairs) |
| TLS-LM (T3.1) | 13 (1bh) | LM on the inner constants of each term, on top of the per-term fit | The per-term fit cannot reach constants inside a term | Tie (1.000, 80 identical): LM had almost no budget |
| TLS-LMR, TLSNP-LMR, NP-LMR, NP-LMR-PSR | 14 (1bi) | T3.1 with the LM reserve; the same under node-proximity linkage; LM under plain scaling; a relative pole rule | Give T3.1 a real budget; the user's question on LM under NP | All ties (0.950–1.000) |
| RV-GOMEA spikes 1 and 2 (T3.2, option C) | local (2026-11-23) | Real-valued GOMEA on the constants of the deme, next to the discrete GOMEA | Search the constants as real numbers, not on a grid | Failed their gates at 20,000 (training ratio 1.234) |
| TLS-RV, TLS-RVL (`--gomea-rv-step rvg`, budget `balance` / `late`) | 16 (1bk) | An RV generation after each GOM generation (with probability p_RV), or only after a GOM generation with no gain | A weak late gain in the spike; test at 5× the budget | TLS-RV **"worse" at 20,000** (1.267); at 100,000 a tie by the 10 % rule (1.093) but against RV on 5 of 6 data sets; TLS-RVL tie (1.003). RV gave smaller and cheaper programs |
| TLS-STEP (`--const-opt-during step`) | 19 (1bo) | A first-improvement walk on each new deme best: for each active non-zero contin gene, try its classic distance-1 contin neighbours; keep a strictly better move and start again; stop when a pass keeps nothing. At most 10 % of the deme's evaluations | GOMEA only copies constants; HC makes new values (backlog 15.4); the D1b probe found a 34 % LM gain left on Yac | Tie (0.98–1.03) |
| TLS-MUT (`--const-opt-during mutate`) | 19 (1bo) | One Gaussian change c + N(0, σ), σ = max(0.1 |c|, 0.1), to each active constant of each new deme best in turn; keep it if not worse | A move that is not tied to the grid steps | Tie; nearest to "worse" (1.030, Holm p 0.029) |
| TLS-STEP-TOL, TLS-MUT-TOL (`--const-opt-tolerance 1e-4`) | 19 (1bo) | Also keep a move that loses at most 0.01 % of the score (the user's rule); the walk returns its best genotype, so the deme best never gets worse | Let the moves cross flat regions | Ties; MUT-TOL identical to MUT in 14 of 60 runs |
| Mechanism probe (D1 grid report, local) | after 19 (2026-12-15) | An offline LM fit on the live constants of each deme best, 150 local reruns of round 19 at 20,000 (Yac, Tow, EnH) | Find out why the moves tie | See below |

**What the mechanism probe found (agent analysis, 2026-12-15):** the 120 reruns of the round 19
arms are identical to the server runs (same final programs and evaluation counts). No live constant
is at a grid edge (0–2 %); 83–90 % of the LM-optimal values are inside the grid range, about 0.2 of
a grid step from a grid value. The LM gain left on the training MSE (median) is BASE-TLS 11.5 %,
STEP 25.6 %, MUT 23.8 % overall, but it is mixed per data set: the moves removed most of it on Tow
(8.0 % → 1.2–2.7 %) and left more on Yac (24.2 % → 38 %) and EnH. On Tow, better constants did not
lower the test error. Caveat: the arms have different programs, and Yac has 60 of the 101 demes.

**The conclusion (agent; the user stopped the line):** only the per-term least squares (BASE-TLS)
changed the result. After it, no way of improving the inner constants (LM at the end, during the
search, with a reserve, on the top k, real-valued GOMEA, HC steps, Gaussian moves, a tolerance)
lowered the test error. The grid does not block the constants, and where a move closed the gap
(Tow), the test error did not move. So the limit of BASE-TLS is the structure search, not the
constants.

**Do not repeat (unless the base changes in a way that makes the constants matter again):**

* Another constant optimizer or schedule on BASE-TLS (LM, RV-GOMEA, CMA-ES, HC steps, mutation,
  tolerance, a larger budget share) with the same structure search.
* A larger budget only for constants (round 16 tested 5× for every arm).
* A finer contin grid: no constant is at a grid edge.
* **When the line may open again:** a new representation or problem where constants carry the
  structure (for example a new operator set), or a structure-search change that makes programs
  stop at a point where the constants are clearly the limit (check first with the D1 grid report,
  `tools/gomea/d1_grid_report.py`, which needs `--gomea-log-best-genes 1`).
* The code stays (all options are opt-in). T3.2 (RV-GOMEA) is stopped with this line.

### 17.1 Flattened per-term least squares with write-back (regression only, not started)

**Origin:** the user's questions (2026-12-15): "What if we have something like x1(x1+x2)?", "do we
not have a flattening rule in the reduct rules?", and "How difficult would it be to tie the
constants … back into the factorized form?" The user asked to record it as a regression-only idea
(2026-12-15). The analysis below is the agent's.

**Status:** regression-only. Under the domain-independence rule (2026-12-10) it can improve the
regression baseline only; it cannot be a MOSES operator. Not approved for a run.

**The gap it targets.** TLS fits only the weights of the top-level terms of the reduced program.
The knob builder makes terms of the form `t · (c + b1·x1 + b2·x2 + …)` (`rec_canonize`,
`linear_contin = false`), so the inner constants c, b_i stay on the contin grid. The product is
linear in them (`c·t + b1·t·x1 + …`), so a flat expansion would let least squares fit them exactly.
The reduct does not flatten: `reduce_distribute` keeps a distribution only when the tree is not
larger, and `reduce_factorize` folds `x·y + x·z` back to `x·(y + z)`. So TLS sees factored terms.

**The design if it ever runs:**

* Flatten only inside the scorer: expand the polynomial part of each term into least-squares
  columns. Keep the stored program in its reduced, factored form. A reduct rule that flattens
  would fight `reduce_factorize`, grow the programs (and so the complexity penalty and the reported
  size), and swing the form between demes.
* Write back only at the end of a deme, on the deme's best program, through the LM-VAL path (with
  its validation guard). Inside a deme the candidates are points on a fixed knob grid, so a fitted
  value cannot go there. Reduce and score again after the write-back.
* Handle only one level, a factor times a linear combination: each flat column maps to exactly one
  inner constant (c = β1/w, b_i = β_{i+1}/w), and the write-back is exact. Leave a term unchanged
  when it is not of that shape.

**The messy cases (why only one level):** two terms that make the same monomial (one fitted
coefficient, many splits, or aliased columns); nested products (a coefficient like b·d is not
linear, the flat fit has more freedom than the factored form, so the write-back is only an
approximation); `sin`, `exp`, `log` and `/` (not flattenable); blow-up of products of sums;
near-collinear columns (x1², x1·x2) and more overfit risk; more least-squares columns per
evaluation (CPU); more terms in the next template (more knobs and memory, faster degree growth).

**Expected result (agent):** at the end of a deme, the one-level write-back is the optimum that
TLS-LM already computed in rounds 13–14 (LM on a model that is linear in its constants converges to
the least-squares solution), and TLS-LM tied with BASE-TLS. The round 19 probe also found that the
constants are not the limit (section 17). Only flattening at every evaluation is untested: it
changes which structures win the search, at the cost of more columns and overfit risk. So it falls
under the do-not-repeat list of section 17 unless the base changes.

## 8. Future directions from the literature search (2026-11-06)

Source: the literature search of 2026-11-06 (`docs/gomea/LITERATURE-2026-11-06.md`). Start only after rounds 6 to 8 give a
stable conclusion (user). Order: tier 1 first, then tier 2. Citation counts are OpenAlex,
2026-11-06.

**Tier 1: simple experiments**
1. **A1. Node-proximity linkage** (Koch, Alderliesten, Bosman, GECCO 2026, arXiv 2602.02311): the
   FOS from the tree distance between knob positions in the exemplar, not from population data.
   Reported P ≈ 0.80 better than MI, bias-adjusted MI and RT on 5 SR sets, at N 1,024 and 10^7
   evaluations, no runtime cost. Not tested at N 16 or on Boolean. First test: against RT and UNI.
   **Round 12 (1bf, 1bg):** tie against BASE (1.058) with 0.74× the CPU; mux11 ties with RT, UNI
   and LT-B.
   **Round 13 (1bh, TLS-NP):** on top of BASE-TLS a tie (1.023) with 0.84× the CPU and the same
   size.
2. **A2. LM during the search** (Kommenda et al., GPEM 2020, DOI 10.1007/s10710-019-09371-3):
   tune constants on accepted improvements inside the deme, not only at deme end. Test at equal
   CPU against LM-VAL. **Round 12 (1bf):** tie (0.929, lower in 73 of 100 pairs), programs 1.27×.
3. **A4. Case-based exemplar selection** (ε-lexicase with down-sampling: La Cava et al., GECCO
   2016, DOI 10.1145/2908812.2908898; Geiger et al. 2025, arXiv 2407.21632). Arms: classic
   Boltzmann selection; `--diversity-pressure` (classic, no new code, never run in our phases);
   ε-lexicase exemplar selection (a small new rule in `select_exemplar`, `metapopulation.py`,
   from the per-case behavioural scores). Down-sampling can reuse the table weights and the
   subsampling code (`--ss-*`, `--fs-subsampling-ratio`). Boosting (`--boost`) is related, but
   the regression scorer has no `get_error`, so it needs work first. The evidence is for parent
   selection in population GP, not for MOSES exemplar selection. **Round 12 (1bf):**
   `--diversity-pressure` (P = 6 × rows) gave no gain (1.000) at 2.44× the CPU. **Round 13 (1bh):**
   ε-lexicase exemplar selection ties (1.012, 26/55), with about one selection per run.
4. **B4a. Least squares on the top-level terms (user, 2026-11-06).** Many MOSES regression programs
   are a sum of terms. Fit one weight per top-level term with least squares in the scorer, in place
   of the single `a + b·f` of linear scaling. It reuses the representation, the scorer and the
   linear-scaling code. Basis: ITEA (de França and Aldeia, ECJ 2021, DOI 10.1162/evco_a_00285),
   which fits per-term weights by least squares; SRBench (La Cava et al. 2021) puts ITEA in the top
   10 of 21 methods on the real-world sets, "not significantly different from RandomForest or
   AdaBoost" (exact rank not in the text). Related: MRGP (Arnaldo, Krawiec, O'Reilly, GECCO 2014;
   not checked). Risk: overfitting and collinear terms; use the validation guard and, if needed,
   regularization. Also a candidate **alternative to LM if LM does not scale**: one linear solve per
   evaluation (rows × terms²) against up to 10 LM iterations (rows × constants² each). **Round 12
   (1bf):** "A better" without LM and without a guard (0.879; Dow 0.39, EnH 0.40, Tow 0.44, EnC
   0.51; Yac 1.61), programs 1.18× in nodes, same CPU. See section 11. **Round 13 (1bh):** "A
   better" again on fresh splits (0.784, 80/20), size 1.26× with the term weights. See section 12.

**Low priority: only if we run out of options (user, 2026-11-06)**
- **A3. Intron-masked MI** (Koch et al. 2026, arXiv 2602.02311): give inactive knob values (under a
  disabled parent, or contin at 0) a "masked" label before the MI step. Disallowed settings need
  no mask: they are not in the knob's domain (`multiplicity`), so they never enter the population.
  Input: the inactivity check of `--gomea-skip-inactive` (check that it covers contin at 0). Signs
  of a small effect: skip-inactive "skips almost nothing" (`USAGE.md`), and 1q changed the
  disallowed settings with no accuracy change. Not compatible with the LT-B bias correction. Test
  only after A1, and only if A1 shows that a better linkage helps.

**Tier 2: harder, needs new representation or deme code**
5. **B1. GP-RV-GOMEA** (Koch et al., PPSN 2024, DOI 10.1007/978-3-031-70055-2_15): real-valued
   GOMEA on the constants of the whole population, together with the structure. Blocker: our
   contin knobs are discrete steps.
6. **[Rejected as a MOSES operator (the user, 2026-12-10): not domain independent; see below.]**
   **B2. Semantic backpropagation with a subtree library** (Pawlak et al., TEVC 2015; with linear
   scaling, Virgolin et al., GECCO 2019): a new knob type that puts in the library subtree closest
   to the output a node should give.
   * **Rejected (the user, 2026-12-10):** "let's drop SB as a MOSES operator because we don't want an
     optimization target that won't work with general program evolution which is the target of the
     action domain in the future. If it can't be domain independent then we don't need this type of
     implementation." Reason: SB needs a target output for each case and subtrees with no side
     effects, so it does not work in the action domain. Measured support: with 15–63 nodes, GP-RDO was
     worse than GP-GOMEA on almost all datasets (Virgolin et al., Evolutionary Computation, section 8).
     SB stays only as a competitor in server round 20 (GP-RDO, the authors' C++ code).
7. **B4-split. LM on the inner constants of each term, then least squares for the term weights
   (user, 2026-11-06).** Basis: Aldeia and de França, GECCO 2022 Companion, DOI
   10.1145/3520304.3533987, and Aldeia's thesis (arXiv 2512.01682, chapter 3). With two inner
   parameters per IT term, `t(θ0 + θ1·∏ x^k)`, four methods were compared on Airfoil, Concrete,
   Energy cooling and heating, Wine red and Yacht. Per-term LM then least squares ("LM+OLS") had the
   lowest or tied test NMSE; LM on all parameters together was the worst (overparameterization,
   start values); least squares alone was "a compelling choice" for accuracy against cost. LM+OLS
   gave larger expressions and more run time than least squares alone. The column labels of the
   thesis tables do not match its text in our extracted copy, so use only the text claims. For us:
   compare against our current joint LM (LM-VAL), after B4a. **Round 13 (1bh, T3.1, TLS-LM):** tie
   with BASE-TLS (1.000, 80 identical pairs); LM had little budget (section 12, item 4).
8. **B4b. A full IT representation as a deme type.** Knobs: one integer power per (term, feature),
   one transformation per term, one on/off per term; weights by least squares. A fixed-length,
   fully discrete genome, where the powers of a term are a natural group for linkage. Invalid terms
   are dropped after evaluation on the training rows (ITEA, sections 4.2 and 4.5); the power range
   and the maximum number of terms limit the search beforehand. Later step: TIR (de França, GECCO
   2022, arXiv 2205.06807), a rational form; its "state-of-the-art" SRBench claim is the author's
   own and not checked.
9. **B6. Modular GP-GOMEA** (2025, arXiv 2505.01262): several small template trees that call each
   other. Possible hints for multiple demes in GP-GOMEA. **The user reads and validates the paper
   first. No experiment before that.**
10. **B7. Higher-arity GP-GOMEA** (GECCO 2024, arXiv 2402.09854): semantic subtree inheritance and
    greedy child selection. Needs a tree template.

**Control**
11. **hBOA as a deme optimizer (user, 2026-11-06):** a control against GOMEA, as in the original
    MOSES (Looks 2006). Checked 2026-11-06: classic C++ MOSES (`moses/eda/local_structure.h` in
    `OpenCog/asmoses` and `OpenCog/Moses`) has only the BOA scaffolding: the dependency-tree model
    (`dtree`, `split`), sampling, and probability learning. The structure-learning step is a
    commented-out stub (`bde_local_structure_learning`, "XXX implement this"). The only structure
    policy is `univariate`, used by `-a un`. pyMOSES ports exactly this (`pymoses/moses/eda/`,
    `univariate.py`). So neither has BOA dependency learning. A BOA control needs a new
    structure-learning policy (for example greedy decision-tree splits scored by BDe or BIC, as in
    Pelikan's BOA/hBOA and Looks 2006), on top of the existing dtree, split, sampling and
    probability code. `-a un` (univariate EDA, no dependencies) can serve as a no-code control now;
    none of our phases ran it.
