# GOMEA inner optimizer for pyMoses — user guide

`-a gomea` swaps MOSES's inner optimizer (the hill climber, `-a hc`) for a **GP-GOMEA-style
population optimizer**. Everything else MOSES does is unchanged:

* exemplar selection;
* representation (knob) building;
* the metapopulation, merging and termination.

GOMEA only replaces the search *inside* each representation (each "deme").

```text
MOSES picks an exemplar ─► builds one representation (knobs) ─► [inner optimizer] ─► merge
                                                                   │
                        hill climbing (-a hc, default) ───────────┤
                        GOMEA         (-a gomea)       ───────────┤
                        HC, then GOMEA (-a hc-gomea)   ───────────┘
```

Inside one deme, GOMEA works like this:

1. It samples a population of N distinct knob settings around the exemplar, using MOSES's
   own neighbourhood sampler at a mix of distances.
2. It learns which knobs interact. It does this by building a *linkage tree* from the
   population's statistics.
3. It improves every individual by **gene-pool optimal mixing** (GOM). It copies groups of
   linked knob values from other individuals, keeping a change only if the candidate does
   not get worse.

Every candidate it evaluates goes into the deme, exactly as with hill climbing, so MOSES
merges the best of them back into the metapopulation as usual.

> **Status: experimental.** It handles **discrete** (Boolean/logical) knobs natively.
> Numeric constants need the opt-in `--gomea-contin copy`; a real-valued model is Phase 2.
> By default, continuous (regression) problems are rejected with a clear error. The opt-in `--gomea-contin copy` runs them
> with the constants handled as in GP-GOMEA's paper: copied between individuals, never
> mutated (see [Continuous knobs](#continuous-knobs---gomea-contin-copy)). A real-valued
> GOMEA is Phase 2.
>
> **Phase 1 result, 1,140 pre-registered runs (uncapped demes): under equal evaluation
> budgets it did *not* beat the stock hill climber on any tested task.** Later phases
> changed this; see the Phase 1d–1f notes below.
>
> | Task | Stock HC | GOMEA with the default linkage tree | GOMEA with `--gomea-fos uni` |
> |---|---|---|---|
> | maj5 | 20/30 solved | 6/30 | 19/30 |
> | mux6 | 30/30 in about 1.7k evals | 30/30 in about 4.9k evals | 30/30 in about 3.0k evals |
> | pa4 | 2/20 | 0/20 | 0/20 |
>
> If you use it, **cap each deme**. In Phase 1d, `--gomea-max-evals-per-deme 500` alone
> lifted LT-B on maj5 from 6/30 to 20/30 solved, a tie with hill climbing
> ([`PHASE1D-FINDINGS.md`](PHASE1D-FINDINGS.md)). Uncapped, prefer `--gomea-fos uni`
> ([`PHASE1-FINDINGS.md`](PHASE1-FINDINGS.md)).
>
> **Update (2026-11-06):** no per-deme cap is now the base for all problems. At equal CPU it
> solved mux11 2.7× faster than cap 250 and tied on regression
> ([`SERVER-ROUND4-FINDINGS.md`](SERVER-ROUND4-FINDINGS.md)). The text below is the record of
> Phase 1e, which counted evaluations.
>
> **Best setup found (Phase 1e):**
> `-a gomea --gomea-fos lt-b --gomea-max-evals-per-deme 250 --gomea-genotype-memo 1`.
> On mux11 it solved all 20 seeds in a median of 4,633 evaluations against HC's 8,757.
> That is a pre-registered *better* verdict, the first for embedded GOMEA against hill climbing. It tied HC on maj7
> and pa5. It costs about 3–4× HC's CPU time on mux11 and maj7, so prefer it only when scorer calls are
> the expensive part, and give large problems more than 512 MB of memory
> ([`PHASE1E-FINDINGS.md`](PHASE1E-FINDINGS.md)).
>
> **On the GP-GOMEA paper's regression benchmarks (Phase 1f):**
> * Add `--gomea-contin copy` so constants become genes.
> * The same capped setup beat hill climbing on test error on 4 of 6 tested datasets and
>   lost on none, at 2.3–5.4× the CPU time (up to 23× on Tow, descriptive).
> * On very wide data (Dow, 57 features), 2 of 4 linkage-tree runs needed more than 5 GB.
> * The authors' stand-alone C++ GP-GOMEA is far stronger than classic C++ MOSES there
>   ([`PHASE1F-FINDINGS.md`](PHASE1F-FINDINGS.md)).
> A follow-up ([`PHASE1B-FINDINGS.md`](PHASE1B-FINDINGS.md)) ran the authors' own
> stand-alone GP-GOMEA on the same tasks. It also lost to MOSES hill climbing at equal
> evaluations. On larger problems ([`PHASE1C-FINDINGS.md`](PHASE1C-FINDINGS.md)) the
> stand-alone GP-GOMEA scaled better than classic MOSES on majority and worse on
> multiplexer and parity.

## Quick start

```bash
# 3-input parity with GOMEA, population 16, bias-corrected linkage tree (the default FOS)
moses -H pa -k 3 -m 3000 -r 1 -a gomea            # population 16, linkage-tree FOS
moses -H pa -k 3 -m 3000 -r 1 -a gomea --gomea-fos uni   # the best GOMEA variant in Phase 1

# The best setup found in Phase 1e (capped demes, lt-b, genotype memo)
moses -H mux -k 2 -m 20000 -r 1 -a gomea --gomea-fos lt-b \
      --gomea-max-evals-per-deme 250 --gomea-genotype-memo 1

# The same problem, stock hill climber, for comparison
moses -H pa -k 3 -m 3000 -r 1

# A CSV dataset with a Boolean target
moses -i tests/fixtures/table_data/trainingBoolean.dat -u y -m 3000 -a gomea --gomea-pop-size 16

# Record what GOMEA did in every deme (JSON lines)
moses -H mux -k 2 -m 5000 -a gomea --gomea-pop-size 16 --gomea-log gomea-events.jsonl
```

Output looks exactly as it does with `-a hc`: `<score> <program>` lines, best first. All
classic flags (`-m`, `-r`, `-c`, `-x`, `-W`, …) behave as usual.

## Options

Each option only has an effect with `-a gomea` or `-a hc-gomea`. They are validated whatever `-a` is set
to, so an invalid value is always rejected.

| Option | Default | Meaning |
|---|---|---|
| `--gomea-pop-size N` | `16` | Population size per deme. Each generation costs about `N × 2 × (number of knobs)` trial evaluations. The pilot found 16 best of {16, 32, 64} under a 20k-evaluation budget; larger populations run out of budget after very few generations. |
| `--gomea-fos {lt-b,lt-mi,rt,uni,np}` | `lt-b` | How knobs are grouped for mixing. `lt-b` is a linkage tree built from initialization-bias-corrected mutual information (Virgolin et al. 2021, Eq. 2). `lt-mi` uses ordinary mutual information. `rt` is a random hierarchical tree (a control). `uni` mixes one knob at a time (no linkage). `np` (server round 12, not a port) is node-proximity linkage (Koch, Alderliesten and Bosman, GECCO 2026): the `lt-b` linkage tree builder on the similarity −d, where d is the number of edges between the exemplar nodes of two knobs (through their lowest common ancestor). It uses no population statistics, links every knob that varies in the initial population (it ignores `--gomea-contin-stats`), and is built once for each deme. Not with `--gomea-knob-cap`. |
| `--gomea-fi {0,1}` | `0` | Forced improvements: when an individual stagnates, mix it with the best-so-far solution. This is a labelled reconstruction; neither GP-GOMEA nor gpg ships it. |
| `--gomea-radii SPEC` | `1:0.4,2:0.3,4:0.2,max:0.1` | The mixture of neighbourhood distances used for the initial population, as `radius:weight` pairs. `max` means "all knobs". `uniform` (or a `uniform:<weight>` component) makes every distance from 1 to all knobs equally likely. |
| `--gomea-max-evals-per-deme N` | `0` (no cap) | The evaluation cap per deme. With no cap a deme may spend the whole remaining `-m` budget. If it stops, it is because it converged or stagnated. **Recommended: 250 with `--gomea-fos lt-b --gomea-genotype-memo 1`** (the Phase 1e winner); 500 was the Phase 1d fix. |
| `--gomea-stall-gens N` | `5` | Return to MOSES after this many generations without improvement. |
| `--gomea-max-gens N` | `100` | The hard limit on generations per deme. |
| `--gomea-skip-inactive {0,1}` | `0` | Skip evaluating a trial proven to decode to the same program. This is correct, but on MOSES representations it costs about 10 % of time and skips almost nothing, so it is off by default. |
| `--gomea-log PATH` | none | Append JSON-lines telemetry for every deme. See below. |
| `--gomea-init {sampler,uniform}` | `sampler` | The initial population: `sampler` uses MOSES's neighbourhood sampler around the exemplar; `uniform` draws each knob uniformly over its domain (Phase 1d). |
| `--gomea-accept {nonworse,strict}` | `nonworse` | GOM acceptance: `nonworse` keeps equal-score trials; `strict` keeps only strict improvements (Phase 1d). |
| `--gomea-genotype-memo {0,1}` | `0` | `1` answers a genotype already evaluated in this deme from a memo, uncharged (a GOMEA-only mechanism, Phase 1d). **Recommended: 1** with the Phase 1e setup. |
| `--gomea-stall-evals N` | `0` (off) | End a GOMEA deme after N charged evaluations without a strict improvement of its best (Phase 1e). |
| `--gomea-contin {reject,copy}` | `reject` | Contin (numeric constant) knobs. `reject` refuses a representation that has any (the default, unchanged behaviour). `copy` makes each contin knob one gene that GOM only copies between individuals, never mutates. See [Continuous knobs](#continuous-knobs---gomea-contin-copy). |
| `--gomea-contin-stats {bin,all,none}` | `bin` | With `--gomea-contin copy` and a linkage-tree FOS (`lt-b`, `lt-mi`): how constants enter the linkage statistics. `bin` (the paper's bin-const, γ = 100), `all` (all-const) or `none` (no-const). |
| `--gomea-contin-start {step,wide}` | `step` | Backlog 15.4, D1b (not a port; a GOMEA extension; origin: the agent, from the D1 result; the user approved the Yacht check on 2026-11-26). How the sampler start (`--gomea-init sampler`, `population.build_population`) sets the new value of a contin gene that the sampler changed. `step`: the sampler's own move, one step from the exemplar's constant c (code 0), so c − 1 or c + 1 (`generate_contin_neighbor` with distance 1); this is the code before the option, bit for bit. `wide`: each sampler draw, in the fill phase and in the coverage pass, goes through `population.widen_contin_genes` before the coverage test and the duplicate check. Each contin gene that is not at code 0 gets a new code, drawn uniformly over the knob's non-center legal paths (`FrozenSchema.sample_contin_code` with `exclude_center`: 62 paths for depth 5, so the values c ± 1/16 … c ± 31). The sampler still chooses which genes change: a gene at code 0 (for example an absent term `*(0 $x)`) and every discrete gene keep the sampler's value. The extra draws (one for each changed contin gene) come from the init stream of the deme (`rng_init`), so the radii and coverage draws after the first changed gene differ from those of a `step` population with the same seeds; `step` makes no extra draw. GOM still only copies genes. `-a gomea` only; needs `--gomea-init sampler` and `--gomea-contin copy`; the CLI refuses `wide` in the other cases, and `gomea_parameters` and the hybrid refuse it too. On a representation without contin knobs `wide` has no effect. With `wide` the parameters of "invocation_start" get `contin_start` and the "init" event gets `contin_start` (both absent with `step`). |
| `--gomea-pop-fraction F` | `0` (off) | Derive each deme's population from its budget: `N = max(2, floor(F × deme budget))`, where the deme budget is `min(per-deme cap, evaluations left for this deme)`. Overrides `--gomea-pop-size`. The sampler draws the N programs once, at the start of the deme. See [Budget-derived demes](#budget-derived-demes). |
| `--gomea-pop-max M` | `0` (no limit) | With `--gomea-pop-fraction`: clamp N to at most M (M ≥ 2). An error without `--gomea-pop-fraction`. |
| `--gomea-deme-share D` | `0` (off) | Set the per-deme cap to `max(1, floor(-m / D))`, so a run gets about D demes. It is the same cap `--gomea-max-evals-per-deme` sets, and also applies to `-a hc-capped`. Giving both is an error unless they give the same cap. |
| `--gomea-accept-complexity-ratio R` | `0` (off) | Inside a GOMEA deme, rank candidates by `raw score − complexity / R` (the form of `-z`, so one complexity unit costs `1/R` score units) instead of MOSES's penalized score. MOSES's own scoring, merge and exemplar selection are unchanged. See [Deme-local complexity penalty](#deme-local-complexity-penalty). |
| `--gomea-deme-store {all,accepted}` | `all` | Which evaluated GOMEA trials the deme hands back to MOSES: `all` of them (the default), or `accepted`: only the initial population and the trials GOM or forced improvement accepted. Every evaluation is still charged to `-m` and counted. |
| `--simplify-exemplar-numeric TOL` | `0` (off) | Port-only, regression only, any optimizer: before knobs are built, replace exemplar subtrees whose training-output range is below `TOL × sd(target)` by their mean, keeping a replacement only if the training score is not worse. See [Numerical simplification of exemplars](#numerical-simplification-of-exemplars---simplify-exemplar-numeric). |
| `--gomea-fos-topk K` | `0` (off) | Each generation, GOM (and forced improvement) visits only K FOS subsets instead of all of them (about 2 per knob), so a generation costs about `N × K` trials instead of `N × 2 × knobs`. See [Top-K FOS subsets](#top-k-fos-subsets---gomea-fos-topk). |
| `--gomea-fos-topk-mode {linkage,random}` | `linkage` | With `--gomea-fos-topk K`: `linkage` keeps the K linkage-tree merges with the strongest linkage (needs `--gomea-fos lt-b`, `lt-mi` or `np`); `random` draws K subsets uniformly each generation (the control). |
| `--gomea-long-deme-cap C` | `0` (off) | With `-a gomea` and a per-deme cap: a deme chosen by `--gomea-long-deme-rule` runs with cap C instead of `--gomea-max-evals-per-deme`, still bounded by the evaluations left; N is unchanged. See [Long demes](#long-demes-for-promising-exemplars---gomea-long-deme-cap). |
| `--gomea-long-deme-rule {top,random}` | `top` | `top`: a deme is long when its exemplar has the metapopulation's highest penalized score when chosen (ties count) and has not had a long deme before. `random`: each deme is long with probability `--gomea-long-deme-prob p`, drawn from the run's RNG. |
| `--gomea-long-deme-prob p` | `0` | With `--gomea-long-deme-rule random`. p = 0 (and p = 1) draws nothing. |
| `--gomea-knob-cap K` | `0` (off) | Build each generation's FOS (by `--gomea-fos`) over K selected knobs only; GOM never changes the other knobs. See [Knob cap](#knob-cap---gomea-knob-cap). |
| `--gomea-knob-select {explore,static,random}` | `explore` | With `--gomea-knob-cap K`: `explore` (each generation a core of the K − E best knobs plus E random others), `static` (the K best in generation 0, fixed for the deme) or `random` (K random knobs, fixed). |
| `--gomea-knob-explore E` | `-1` (= ⌈K/4⌉) | With `--gomea-knob-select explore`: the random knobs drawn each generation, 0 to K. |
| `--gomea-knob-rank0 {contrast,entropy,random}` | `contrast` | With `--gomea-knob-cap`: the knob score in generation 0 (see below). |
| `--reserve-empty-every K` | `0` (off) | Port-only, any optimizer: every K-th expansion picks its exemplar only among the programs descending from an initial exemplar that is the empty program (`+`/`and`), falling back to the normal choice when none is selectable. See [Reserved expansions for the empty program](#reserved-expansions-for-the-empty-program---reserve-empty-every). |
| `--exemplar-selection {boltzmann,lexicase}` | `boltzmann` | Port-only (server round 13, arm BASE-LEX, backlog A4), regression only (`-H it`, a contin target scored by `contin_bscore`), any optimizer. `boltzmann` is classic MOSES. `lexicase` selects the next exemplar by epsilon-lexicase on the per-row training errors (`-` the behavioural score, after linear scaling): the pool is the candidates that the Boltzmann rule may select (finite penalized score, the revisit rule); the rows in a random order from the run RNG; on each row, epsilon = the median absolute deviation of the whole pool's errors, and the candidates within (lowest error of the remaining ones) + epsilon stay; it stops at one candidate or after the last row, then picks one of the remaining ones at random. It ignores the complexity penalty. The `size() == 1` shortcut and the visit count are as for `boltzmann`. The merge keeps the behavioural scores of the metapopulation (the recompute of `keep_bscore`); these scorer calls are not evaluations. The GOMEA log ends with one "lexicase" event (`n_cases`, `selections`, `cases_used_mean`, `cases_used_max`, `pool_size_mean`, `bscore_recomputes`, `bscore_recompute_cpu_s`); the runner copies it to the summary as `lexicase`. Code: `pymoses/moses/metapopulation/lexicase.py`. |
| `--linear-scaling {0,1,terms}` | `0` (off) | Port-only, regression only (squared error), any optimizer: `1` scores each program `f` on `a + b·f`, the least-squares fit of `f` to the training target. See [Linear scaling](#linear-scaling---linear-scaling). `terms` (server round 12, T2.2; with `--const-opt none`, and since server round 13 also `lm`, see the next rows) splits `f` at a top-level `+` into terms `t_i` (else one term) and scores `w_0 + Σ w_i·t_i`, fitted by least squares on the training rows (`least_squares.fit_terms` in `pymoses/moses/scoring/`). A program with one term, a numeric or constant term, collinear terms (a pivot ≤ 1e-12 on the unit-diagonal Gram matrix of the centred terms; for two terms 1 − r² ≤ 1e-12), a term output that is not finite, or a term that cannot be evaluated gets the `1` score. `tools/gomea/sr_eval.py --terms` refits the weights on the training split by the same rule; the runner does that for an arm with `--linear-scaling terms` and records `terms` (`n_terms`, `fallback`, `reason`, `weights`) in the summary. |
| `--contin-eval {auto,rows,columns}` | `auto` | Port-only (server round 24), any optimizer. How the scorer evaluates a program on the training rows: `rows` walks the program again for each row (classic MOSES), `columns` walks it one time and evaluates each node on all rows (regression only: a contin target scored by `contin_bscore`; any other problem refuses it). `auto` uses `columns` for table regression (`-H it` with a contin target) and `rows` for all other problems, without an error. The scores are bit-identical. `--contin-eval rows` gives the old path. See [Column evaluation](#column-evaluation---contin-eval). |
| `--reduct-memo {off,on}` | `off` | Port-only (server round 26), any optimizer. `on` keeps the results of the inner reduction of `reduce_distribute` (in the continuous reducer) in an exact memo of 2,000 entries. The reduced programs do not change; only the CPU time can change. `off` is classic MOSES. With `on` the GOMEA log ends with one "reduct_memo" event. See [Reduct memo](#reduct-memo---reduct-memo). |
| `--const-opt {none,lm,mutate,polish}` | `none` | Regression with `-a gomea` or `-a hc-gomea` only: tune numeric constants (server round 3). `lm`: Levenberg-Marquardt on each deme's best program; `mutate`: Gaussian coefficient mutation after each GOM step (needs `--gomea-contin copy`); `polish`: LM once on the final best program (needs `--const-opt-val`). Every pass over the training rows counts as one evaluation. See [Constant tuning](#constant-tuning---const-opt). |
| `--const-opt-val FILE` | none | With `--const-opt polish` or `--const-opt-guard val` only: the validation table (the training columns, target `y`). `tools/gomea/moses_sr_runner.py` writes and passes it (`val_scaled.csv`). |
| `--const-opt-guard {none,val}` | `none` | With `--const-opt lm` only (server round 5). `val`: the tuned constants replace the old ones only if the training error is lower and the validation NMSE is not worse. Needs `--const-opt-val`. See [Constant tuning](#constant-tuning---const-opt). |
| `--const-opt-reserve R` | `0` | With `-a gomea --const-opt lm` only (server round 11; not a port). The search of each deme stops at the deme budget minus min(R, deme budget // 2), so that LM on the deme's best program can use the evaluations that are left. `0` = off. See [Constant tuning](#constant-tuning---const-opt). |
| `--const-opt-top-k K` | `0` | With `-a gomea --const-opt lm` only (server round 12, T1.6; not a port). At the end of each deme, LM on up to K programs in place of the best one: the deme's best program (the one that `0` tunes), then the deme entries in MOSES score order whose structure (the reduced program with each constant replaced by one placeholder) is new. Each one gets the LM, guard, charges and write-back of the best one. `0` = off. See [Constant tuning](#constant-tuning---const-opt). |
| `--const-opt-during {none,elite,step,mutate}` | `none` | `elite`: with `-a gomea --const-opt lm --gomea-contin copy` only (server round 12, T2.3; not a port); during the search, each GOM offspring that becomes a new deme best (the best program of the deme under the MOSES score, strictly better than the best before it) gets LM, with the guard, on the non-zero constants of its unreduced program. The tuned constants go back into its genes as free contin codes, and the tuned offspring replaces it if it is not worse under the deme's comparator. These passes obey the deme cap and the stall rule. LM at the end of the deme does not change. Not with `--const-opt-top-k`. See [Constant tuning](#constant-tuning---const-opt). `step` and `mutate`: see the next row. |
| `--const-opt-during {step,mutate}` | `none` | With `-a gomea --const-opt none --gomea-contin copy` only (server round 19, arms TLS-STEP and TLS-MUT; not a port). Each GOM offspring that becomes a new deme best (the trigger of `elite`) gets one contin move (`pymoses/gomea/const_moves.py`). `step`: a first-improvement walk over the distance-1 neighbours of the classic contin move (`generate_contin_neighbor`: flip one step of the path, stop the path, or make it one step longer) of each active contin gene whose decoded value is not 0; a neighbour whose value is 0 is not tried. Code 0 is the exemplar's value, so a present constant at code 0 is moved. The genes and the neighbours of a gene are tried in a random order. A move is kept only if it is strictly better under the deme's comparator (raw − complexity / R with `--gomea-accept-complexity-ratio` R, else the penalized score); after a kept move the walk starts again, and it ends when a full pass keeps no move. It uses legal path codes only and visits no genotype twice. `mutate`: one pass of the Gaussian mutation of `--const-opt mutate` (gene order, free contin values) on the active contin genes whose value is not 0, kept if not worse. In both moves a gene with the value 0 (an absent term, or a zero coefficient that knob building inserted) never changes: a move changes constants, not structure (as LM with `elite`, which tunes only the constants that are not 0). Allowed with `--linear-scaling terms`: the scorer fits the per-term weights again for each trial. The kept genotype replaces the offspring and, with `--gomea-deme-store accepted`, is marked keep. Each deme gets its own move stream, seeded from the run seed `-r`; it does not draw from the global generator. Every move evaluation counts in `-m`, the deme cap and the stall rule. The "end" event has `const_opt_moves` (`mode`, `tolerance`, `share`, `calls`, `attempts`, `kept`, `evals`, `improved`, `capped`, `budget`; `step` also `path_lengths`, the count of kept moves by path length); the SR runner sums them into `const_opt_moves` in `summary.json`. Not with `-a hc`, `-a hc-gomea` or `--const-opt` other than `none`. See `SERVER-ROUND19-PREREGISTRATION.md`. |
| `--const-opt-tolerance TOL` | `0` | With `--const-opt-during step` or `mutate` only (server round 19, arms TLS-STEP-TOL and TLS-MUT-TOL; not a port). A value in [0, 1). With TOL > 0 a move is kept if its deme fitness is at least the current fitness − TOL·|current fitness| (a NaN fitness is never kept), in place of the strict rule (`step`) or the not-worse rule (`mutate`). The move returns the best genotype that it evaluated, so it never returns a genotype worse than the start. `0` = the strict rules. |
| `--const-opt-move-share S` | `0.1` | With `--const-opt-during step` or `mutate` only (server round 19; not a port). A value in (0, 1]. Before each move evaluation, the move runs it only if (move evaluations of the deme + 1) ≤ S × (evaluations of the deme + 1); else the move stops (`capped`) and keeps its best genotype. |
| `--linear-scaling terms --const-opt lm` | off | Server round 13, T3.1 (arm TLS-LM; not a port). LM at the end of each deme (`-a gomea`, `-a hc-gomea` and `-a hc`; also with `--const-opt-guard val` and `--const-opt-reserve`) tunes the constants inside the terms. At each LM pass the term weights are fitted again on the training rows by the scorer's rule (`bscores.fit_program_terms`, shared by the scorer and `const_opt.RegressionRows`). A program with one term, or whose per-term fit falls back, gets the plain `a + b·f` residuals, as the scorer does. A constant that only scales a whole term (`c·t`) is absorbed by the term weight; the inert-column rule of LM holds it fixed. The guard fits the weights on the training rows and applies them to the validation rows (as `sr_eval.evaluate(..., terms=True)`). Not with `--const-opt mutate` or `polish`, `--const-opt-top-k` > 0 or `--const-opt-during elite`. See `T3.1-FEASIBILITY.md`. |
| `--const-opt-pole-check {none,box,box-rel}` | `none` | With `-a gomea --const-opt lm` only (server round 13, BASE-PS; not a port). `box`: after LM at the end of a deme improves a program, the old and the tuned program are predicted on 256 probe points, each with its own `a + b·f` fitted on the training rows. The probes are uniform in the box of the training inputs, each range widened by 10 % on each side. A boolean input (a 0/1 column that the table loader types as boolean, e.g. Bos `x4`) gets true if its draw is below 0.5, else false, with no margin; each input of each probe takes one draw, so the probes of a table with numeric inputs only do not change. Any other input that is not numeric is refused. The probes are drawn once for each run (at its first LM call) from a separate generator seeded by the run seed `-r`, so no other random stream changes. With S(p) = the largest |prediction − mean training target| over the probes (a prediction that is not finite counts as +∞) and R = the range of the training target, the tuned program is rejected (the old one stays, as for a guard rejection) if one of its predictions is not finite while all of the old one are finite, or if S(tuned) > 10·R and S(tuned) > S(old). So when both programs have a prediction that is not finite, the check accepts. `box-rel` (server round 14, NP-LMR-PSR; not a port): the same probes, place, charges, non-finite rule, write-back and telemetry as `box`; only the size rule changes: the tuned program is rejected if S(tuned) > 10·max(S(old), R). So `box-rel` also accepts when both programs have a prediction that is not finite. It rejects only tunings that `box` also rejects, and it accepts a tuning that `box` rejects when max(S(old), 10·R) < S(tuned) ≤ 10·S(old). The parameters of the "invocation_start" event name the value (`const_opt_pole_check`). The check runs before `--const-opt-guard val`; each of its two probe passes counts as one evaluation (the charge and the budget-end rule of the LM passes). The "end" event has `lm_pole_checked` and `lm_pole_rejected` (absent without the option); the record `const_opt.lm` has `pole`, `pole_s_old` and `pole_s_new`; the runner sums the counts. Not with `-a hc`, `-a hc-gomea`, `--const-opt-top-k` > 0, `--const-opt-during elite` or `--linear-scaling terms`. A pole outside the widened box stays unseen. |
| `--gomea-rv-step {off,rvg}` | `off` | Server round 16, T3.2 option C (not a port; arms TLS-RV and TLS-RVL). `rvg`: after each GOM generation, the RV-GOMEA core (`pymoses/gomea/rv_core.py`; Bouter et al. 2017, Algorithms 1–4, with the intron-aware rules of GP-RV-GOMEA) can run a real-valued generation on the non-zero constant genes. A gene is active when it is not 0, a change of its value can change the training error (the structural rule of `rv_inert.py` for the per-term fit), and it is not in the deme's absorbed cache. For each active gene: a univariate Gaussian model from the best 35 % of the individuals in which it is active; one sample for each distinct genotype; AMS; keep a strict improvement, else keep with probability 0.05; SDR-AVS; forced improvements at NIS_MAX = 20; one elitist. A sampled value becomes a free contin code only when it is kept. Every RV evaluation counts in `-m` and in the deme cap. With the option, a deme also ends as `converged` when all individuals have the same structure (the same non-zero constant genes) or when a full generation (GOM and RV) made no new evaluation; this test replaces the test on equal genotypes. Each deme has its own RV stream, seeded from the run seed `-r` and the deme index (`rv_core.rv_stream`); it does not draw from the global generator, so a run with `rvg` is the same as the run with `off` up to its first RV generation. Needs `--gomea-contin copy` and `--const-opt none`. The CLI also refuses it with an algorithm other than `-a gomea` (`hc` and `hc-capped` would ignore it, and in `hc-gomea` the deme index would count the GOMEA phases) and with `--linear-scaling` other than `terms` (the inert rule assumes the per-term fit); the RV16 review, nit 3. The parameters of the "invocation_start" event have `rv_step`, `rv_budget` and `rv_seed` (absent with `off`). Each "generation" event has an `rv` record (`ran`, `why` when skipped, `p_rv`, the trial counts, the model and multiplier statistics); the "end" event has the deme's `rv` totals (`rv_evals`, `generations`, `skipped_p_rv`, `skipped_gom_improved`, `improving`, `kept_p`, `ams1_*`, `ams2_*`, `fi_*`, `skip_*`, `converged_by`, …; `skipped_cap` and `cap_hits` are always 0 and `cap` is null, fields of spike 2). See `T3.2-FEASIBILITY.md` (appendix) and `SERVER-ROUND16-PREREGISTRATION.md`. |
| `--gomea-trace {0,1}` | `0` | Server round 16, the RV16 review (finding 1 and nit 8; not a port): `1` = the GOMEA log (`--gomea-log`) also gets, in the "end" event of each deme, `trace`: the best-so-far trace of the deme's raw score (`get_score`, the training score without the complexity penalty), a list of `[evaluation, raw]` pairs, one for each charged evaluation that gave a new best raw score (strictly higher; NaN and infinity are left out), with `evaluation` the deme-local count of charged evaluations (1 = the first). Every charged evaluation goes through the deme's oracle (the initial population, GOM trials, forced improvements, the RV evaluations), so the trace sees all of them; a memo hit is not charged and does not count. The "init" event gets `genotypes_sha256` (the SHA-256 of the initial genotypes in their order, as the compact JSON list of their codes), and the parameters of "invocation_start" get `trace` (absent with `0`). The search does not change: stdout and the MOSES log are those of the run without the option. `-a gomea` only (with `hc-gomea` the trace would not see the hill climbing evaluations); not with `--const-opt lm` (LM charges its passes without a score). The regression runner builds the `anytime` checkpoints from the trace. |
| `--gomea-log-best-genes {0,1}` | `0` | Backlog 15.4, diagnostic D1 (not a port): `1` = the GOMEA log (`--gomea-log`) also gets, in the "end" event of each deme, `best_genes`: the deme's best individual (the one that `best` describes, `EvaluationOracle.best_genotype`). It holds `program` (the unreduced program, `schema.candidate(g, False)`) and `program_reduced` (the program that the scorer sees), with 17 significant digits for each constant; `leaf_genes` (for each constant leaf of the unreduced program in pre-order, the contin gene that put it there, or null); `linear_scaling` (the fit of the scorer: `terms`, `plain` or `none`); `fit` (the fit mode of `rv_inert.analyse` for the program); and `genes`, one record for each contin gene: `gene`, `code`, `value`, the knob spec (`mean` = the center, `step_size`, `expansion`, `depth`), `free` (a free code: no step path), `path` (the `L`/`R` steps up to the first Stop), `length`, `edge` (a full-depth path in one direction: the value is `mean` ± 31 × `step_size` for depth 5 and expansion 2) and `class` (`zero`, `dead`, `absorbed` or `live` by `rv_inert.analyse` under the run's linear scaling; with `--linear-scaling 0` no gene is `absorbed`; `absent` when the knob is not in the unreduced program); and `exemplar` (the genotype is all zeros: the program is the deme's exemplar). The field is null for a deme without evaluations; an error in the record gives `{"error": ...}` and the run goes on. The record only reads (no random draw, no change of state), and the option is not in the parameters of "invocation_start", so stdout, the MOSES log (without the command line) and the other events are those of the run without the option. `-a gomea` only; needs `--gomea-log`. `tools/gomea/d1_grid_report.py` reads the field (see `pymoses/gomea/best_genes.py`). |
| `--gomea-rv-budget {balance,late}` | `balance` | With `--gomea-rv-step rvg` (server round 16; not a port): when an RV generation runs. `balance`: after each GOM generation, with probability p_RV = 1 − 0.5 · (RV evaluations / GOM evaluations) of the deme (1 before the first GOM evaluation). `late`: only after a GOM generation that did not improve the deme best, then with the same p_RV. With `--gomea-rv-step off` the value has no effect. |

The default population was 64 during development. It became 16 after the pilot
(`docs/gomea/pilot-a/`); the confirmatory runs passed 16 explicitly.

## Budget-derived demes

Two opt-in options size each deme from the evaluation budget instead of fixed numbers:

* `--gomea-deme-share D` sets the per-deme cap `C = max(1, floor(-m / D))`. It is exactly the
  cap `--gomea-max-evals-per-deme C` would set (so `-a hc-capped` uses it too); the two
  options may be given together only if they agree.
* `--gomea-pop-fraction F` sets each deme's population `N = max(2, floor(F × B))` with
  `B = min(C, evaluations MOSES hands this deme)` (`B` is just the evaluations left when
  there is no cap), optionally clamped by `--gomea-pop-max M`. `--gomea-pop-size` is then
  ignored. In `-a hc-gomea` the GOMEA phase uses the budget left after hill climbing.

The population is drawn once by the usual sampler and evolved for the deme's whole life; each
generation's linkage model is learned from the current N programs. For example
`-m 4000 --gomea-deme-share 4 --gomea-pop-fraction 0.04` gives `C = 1000` and `N = 40` for
every deme that has at least 1000 evaluations left. With both options off (the default),
nothing changes. The effective values are logged per deme in `invocation_start` (below).

## Deme-local complexity penalty

MOSES's complexity penalty (`-z`, default 3.5, i.e. 1/3.5 ≈ 0.29 score units per complexity
unit) hardly binds on a problem like mux11 (raw score = minus the wrong rows out of 2,048), so a
capped GOMEA deme, which keeps the first trial that is not worse, lets the exemplar grow quickly
(`docs/gomea/exemplar-growth-2026-10-15/REPORT.md`). `--gomea-accept-complexity-ratio R` adds a
stronger penalty that applies only inside GOMEA:

* Two candidates are compared by `raw − complexity / R`; on equal values the lower complexity
  wins, and NaN is worse than anything except NaN, exactly as MOSES's own comparator. MOSES's
  stored complexity and uniformity penalties are left out. `R = 0.125` means one complexity unit
  must buy 8 raw-score units.
* It is used by every comparison GOMEA makes inside a deme: GOM acceptance, forced
  improvements, the elite, the engine's best and its no-improvement count
  (`--gomea-stall-gens`), the `--gomea-stall-evals` rule, and the `-a hc-gomea` choice of
  seeds from hill climbing's deme.
* It is not used by anything MOSES sees: the scores stored in the deme, `n_best_evals`, the
  `end` event's `best`, and MOSES's merge, exemplar selection and output all keep `-z`.

With the default `--gomea-deme-store all` the deme still holds every evaluated trial, including
the rejected ones, and MOSES ranks them under `-z`; rejected trials that GOMEA judged too large
can then come back as candidates. `--gomea-deme-store accepted` keeps only the initial
population and the accepted trials (the elite and the final population are always among them).
Under `accepted`, a trial that reaches the target score but is rejected by the deme-local
penalty is not stored either, so MOSES does not see it.

## Knob probing baseline (`--knob-probe-baseline`)

`--knob-probe-baseline {classic,reduced}` (default `reduced`) is a knob-building option, so it
applies to every `-a` (hill climbing, `hc-capped`, GOMEA and the hybrid alike). The default
`reduced` is a **divergence from C++ MOSES**, adopted as the default on 2026-10-21 (backlog
item 15; it ran in every arm of Phases 1u–1ab without a loss attributable to it). With
`--knob-probe-baseline classic` knob building is classic MOSES's, unchanged. The ported
`build_knobs` and `representation` constructors still default to `classic` when called
directly from Python.

When it builds a logical knob, MOSES turns the knob to each setting, reduces the whole decorated
exemplar and disallows the setting if the reduction lowers its complexity
(`build_knobs.cc:311`, `disc_probe`). That assumes the exemplar with every knob at 0 (the
baseline) is already a fixpoint of the knob-building reducer. Effort-2 logical reduction is not
confluent, so after knob building has wrapped a literal in a single-child junctor the baseline
itself can become reducible; from then on every setting of every later knob looks reducible and
almost all later knobs are dropped (BACKLOG section 4 item 1: e.g. 135 knobs on a 48-node mux11
exemplar, where a comparable exemplar gets about 830).

`reduced` disallows a setting only when it adds reducibility, i.e. when the setting's tree loses
more complexity under reduction than the baseline does:
`c(T_setting) − c(R(T_setting)) > c(T_0) − c(R(T_0))`. When the baseline is a fixpoint this is
exactly classic's test, so the two options build the same representation on every exemplar
whose baseline is not reducible, and differ only on the demes that would collapse. The extra
cost is one baseline reduction per junctor (about 2 % more reductions).

## Top-K FOS subsets (`--gomea-fos-topk`)

A GOM generation tries every FOS subset on every individual. A linkage tree has about two
subsets per knob, and demes have 100–2,000 knobs, so with `--gomea-max-evals-per-deme 250`
a deme usually never finishes its first generation, and the linkage model is learned only
once, from the unselected initial population. `--gomea-fos-topk K` (K > 0) narrows the FOS
learned at the start of every generation to K subsets, so one generation costs at most
`N × K` GOM trials and a capped deme can finish several generations (and relearn the
linkage from a selected population).

* **`linkage` (default).** The candidates are the linkage tree's merges: every subset of
  two or more knobs the tree builds (the root, the set of all knobs, is already left out of
  the FOS). Each merge's strength is the UPGMA similarity, at the moment of merging, between
  the two clusters it joins: the cardinality-weighted average of the pairwise similarities
  the tree is built from (`lt-b`: initialization-bias-corrected MI; `lt-mi`: MI; `np`: minus
  the number of edges between the knobs, so the strength is minus the mean distance). Higher is
  more strongly linked. The K merges with the highest strength are kept, ties going to the
  earlier merge. Singletons are not candidates: they carry no linkage, and GOM over a
  singleton is univariate mixing. Since UPGMA never inverts, a kept merge's sub-merges are
  kept too (barring ties), so the selection is the bottom of the tree: its tightest
  clusters. If the tree has fewer than K merges (fewer than K + 2 knobs), the remaining
  slots go to singletons in FOS order. Needs `--gomea-fos lt-b`, `lt-mi` or `np`.
  **Caveat (`lt-b`, first generation):** the bias-corrected similarity is measured against
  the initial population, so in a deme's first generation every pair scores 0 (up to
  rounding) and every merge has strength 0. The first generation's K merges are therefore
  just the earliest merges (decided by ties and rounding), close to arbitrary pairs; the
  ranking becomes informative from the second generation. `lt-mi` ranks the first
  generation by plain mutual information.
* **`random`.** K subsets drawn uniformly, without replacement, from the whole FOS
  (singletons included) each generation: the control for "fewer subsets" against "the best
  subsets". Works with every `--gomea-fos`.

Each individual's GOM visits the K subsets in its own shuffled order, as before. With
`K ≥` the FOS size the whole FOS is used. **RNG:** with K = 0 (the default) nothing is
drawn and runs are byte-identical to runs without the option. `linkage` mode draws nothing
extra (the strengths come from the tree already built). `random` mode draws exactly K
`randint_n` values per generation from the deme's linkage stream (a partial Fisher–Yates
shuffle), after the linkage tree is learned and before any GOM, whenever `K <` the FOS
size. In both modes GOM's own per-individual shuffle and donor draws are fewer, because
it visits fewer subsets. Every `generation` event then also logs `fos_topk`,
`fos_topk_mode`, `fos_effective_size`, `fos_effective_mean_subset_size`, `fos_selected`
(the subsets, as knob positions) and `fos_selected_strength` (their strengths, `null` for a
subset without one); `fos_size` stays the full FOS size.

**CPU cost:** every generation relearns the linkage tree (an entropy matrix over all knob
pairs), which takes seconds per generation on a 1,000-knob deme. Without top-K a capped deme
rarely finishes a generation, so it learns the tree about once; with top-K it runs many short
generations, so CPU time per evaluation rises sharply even though each generation costs fewer
evaluations.

## Knob cap (`--gomea-knob-cap`)

Server round 2 (`SERVER-ROUND2-PREREGISTRATION.md`). With `--gomea-knob-cap K` (K > 0) each
generation's FOS is built by the arm's `--gomea-fos` over K selected knobs only: a linkage
or random tree has `2K − 2` subsets, the univariate FOS K. GOM never copies a knob outside
the selection, so every individual keeps its own value there. (Forced improvements, off by
default, use the same FOS, but when they find no improvement they still copy the whole
elite.)

* **Candidates:** the deme's search positions (knobs that vary in the initial population).
* **Generation-0 score** (`--gomea-knob-rank0`): `contrast` = |mean fitness (penalized
  score) of the individuals whose value at the knob differs from the exemplar's − mean
  fitness of the others|, 0 when all or none differ; `entropy` = the knob's entropy in the
  initial population (LT-B's `H0`); `random` = a random order.
* **Later score** (`explore` only): linkage strength, the knob's largest LT-B similarity to
  any other search position in the current population, computed with LT-B whatever
  `--gomea-fos` is.
* **Selection:** `static` keeps the K best of generation 0; `random` keeps K random knobs;
  `explore` takes, each generation, a core of the K − E best plus E random knobs from the
  rest. Ties are broken at random. LT-B over the selection uses the `H0` rows of the
  selected knobs, so a knob that enters later already has its baseline.

**RNG:** the knob cap's draws come from a stream of their own, seeded from the run's RNG
after the deme's other three streams, and only when K > 0; with K = 0 nothing is drawn and
runs are byte-identical to runs without the option (`tests/gomea/test_knob_cap_identity.py`).
Every `generation` event then also logs `knob_cap`, `knob_select`, `knob_rank0`,
`knob_explore_n` (E), `knob_n_candidates`, `knob_selected`, `knob_core`, `knob_explore` and
`knob_core_entered` (core knobs that were not in the previous generation's core); `fos_size`
is the size of the capped FOS. The `end` event adds `knob_cap` and `knob_core_entered_total`.

## Numerical simplification of exemplars (`--simplify-exemplar-numeric`)

Port-only and opt-in: classic MOSES has no counterpart, and with the default `0` nothing
changes. It is not GOMEA-specific: it acts on the exemplar, so it applies to `-a hc`,
`hc-capped`, `gomea` and the others alike. Regression only (`-H it` on a table with a contin
output); any other problem refuses the option.

With `--simplify-exemplar-numeric TOL` (TOL > 0), every time MOSES has picked an exemplar and
before it builds knobs around it (`deme_expander.create_demes`), each non-leaf subtree of the
exemplar is evaluated on the training rows. A subtree whose outputs are all finite numbers and
whose range (max − min) is below `TOL × sd(training target)` is replaced by the mean of its
outputs, and the tree is reduced with the candidate reducer. Candidates are tried one at a time,
largest first; a replacement is kept only if the training composite score (raw score with the
complexity penalty, the score MOSES ranks candidates by) is not worse. A rejected subtree's own
subtrees are still tried. There is no validation split inside MOSES, so this guard uses the
training score. Its extra scorer calls are not charged to `-m`.

The scale is the target's standard deviation, so TOL is relative and in the units NMSE uses: a
training NMSE floor `e` corresponds to residuals of about `sqrt(e) × sd`, and the literature
puts the best threshold between one and five times the noise level. A constant target disables
the pass. Each exemplar logs one INFO line, `Numeric exemplar simplification: candidates=…
accepted=… rejected=… nodes=A->B … | totals: calls=… fired=… … nodes_removed=…`.
See `pymoses/moses/deme/numeric_simplify.py`.

## Linear scaling (`--linear-scaling`)

Port-only and opt-in: classic MOSES has no counterpart, and with the default `0` nothing
changes. It sets the regression scorer (`contin_bscore`), which every optimizer shares, so it
applies to `-a hc`, `hc-capped`, `gomea` and the others alike. Regression only (`-H it` on a
table with a contin output) with squared error; any other problem, and `--it-abs-err`, refuse
it.

With `--linear-scaling 1` a program `f` is scored on `a + b·f`, where `(a, b)` is the
least-squares fit of `f`'s predictions to the training target (Keijzer 2003):
`b = cov(y, f) / var(f)`, `a = mean(y) − b·mean(f)`, and `b = 0`, `a = mean(y)` for a constant
`f`. If a prediction is not finite the program is scored unscaled, as without the option. The
behavioural score keeps its shape, one `−(a + b·f(x) − y)²` per training row, and the
complexity penalty, best possible score and everything else are unchanged. The printed
programs are `f` itself, not `a + b·f`. `tools/gomea/sr_eval.py` reports NMSE with the same
scaling refitted on the training split and applied to the validation and test splits, so its
reported metrics mean the same with and without the option. See `contin_bscore.
set_linear_scaling` and `linear_scaling` in `pymoses/moses/scoring/bscores.py`.

## Column evaluation (`--contin-eval`)

Port-only (server round 24, `SERVER-ROUND24-PREREGISTRATION.md`; code in
`pymoses/moses/scoring/contin_columns.py`). The option changes the CPU time, not the search: each
score is bit-identical. The default is `auto` since 2026-12-22 (it was `rows` before). Server
round 24 found the same events and summary fields with rows and with columns on 12 of 12 pairs,
and a CPU ratio columns / rows of 0.60.

* **`auto`** (the default). Columns where `contin_bscore` scores a table regression problem
  (`-H it` on a table with a contin output), that is, where `columns` applies. Rows for all other
  problems (Boolean tables and the demo problems, `-H sr` included), without an error or a
  warning.
* **`rows`.** The classic path: the row interpreter for each program. Use `--contin-eval rows` to
  get the old path, for example to compare with a run before the new default.
* **`columns`.** Columns, as `auto` on regression. A problem where it does not apply refuses it.

With columns the scorer (`contin_bscore`) evaluates a program one node at a time.
Each node gives one list with a value for each training row. The three ways to score use it: the
plain score, `--linear-scaling 1` and `--linear-scaling terms`. LM (`--const-opt lm`) and
`tools/gomea/sr_eval.py` keep the row interpreter.

* **Scope.** Regression only (`-H it` on a table with a contin output); any other problem refuses
  `columns` and gets rows from `auto`. Columns have an effect only when all inputs are continuous.
  With a Boolean input, each program uses the row interpreter.
* **Fallback.** An unusual case gives the program to the row interpreter, so its result or its
  error is that of `rows`. The cases: a division by zero, a result that is not finite in `/`,
  `log` or `exp`, `sin` of an infinite value, a number that is not finite, `rand`, an operator
  with an unusual number of children, an argument out of range, a program deeper than 100 levels,
  and each vertex that is not `+ * / log exp sin`, a number or an argument.
* **Counters.** With columns (`auto` on regression, or `columns`) and `--gomea-log`, the log ends
  with one "contin_eval" event: the scorer calls (`calls`), the calls with columns only
  (`columns`), the calls with a fallback (`fallback`) and the fallbacks by cause (`causes`).
  `tools/gomea/moses_sr_runner.py` copies it into the run summary as `contin_eval`. With rows
  there is no such event and no such field. So a default regression run has this event and
  field, and a run before 2026-12-22 does not.

## Reduct memo (`--reduct-memo`)

Port-only (server round 26, `SERVER-ROUND26-PREREGISTRATION.md`; no C++ counterpart). The default
is `off`, the code of classic MOSES. The option changes the CPU time, not the search: each reduced
program is the same.

* **The place.** `reduce_distribute` (in `contin_reduction`) makes a standalone copy of a
  subtree and reduces it from its root. That inner reduction depends only on the copy, so a memo
  of it is exact. With `on` this call goes through the memo. No other rule uses the memo.
* **The memo.** `memoized` and `exact_subtree_key` in
  `pymoses/comboreduct/reduct/meta_rules.py`. It applies only at the root of a tree without
  assumptions. The key is exact: for each node in pre-order the vertex class, the value and the
  child count. A number is keyed on its raw bits (so `0.0` and `-0.0` are different), an argument
  on its signed index. A tree with `rand` or with an unknown vertex type gets no key; then the
  rule runs without the memo. A hit copies the stored tree and keeps the root node. The store is
  an LRU of 2,000 entries in the continuous reducer, one for each process.
* **Where the continuous reducer runs.** The memo applies wherever the reducer runs: the
  reduction of candidates and the reduction in knob building (`-H it` with a contin output, and
  `-H sr`), and the contin argument of a `0<` predicate in the logical reduction (Boolean
  problems with contin inputs).
* **Counters.** With `on` and `--gomea-log`, the log ends with one "reduct_memo" event (after the
  "contin_eval" event): `capacity`, `entries` (at the end of the run), `hits`, `misses`, `no_key`
  (calls without a key), `not_root` (calls not at the root, or with assumptions), `not_stored`
  (misses whose rule added assumptions or replaced the root), `evictions` and `key_s` (the
  seconds to make the keys). `tools/gomea/moses_sr_runner.py` copies it into the run summary as
  `reduct_memo`. With `off` there is no such event and no such field.

## Constant tuning (`--const-opt`)

Port-only and opt-in (server round 3, `SERVER-ROUND3-PREREGISTRATION.md`; code in
`pymoses/gomea/const_opt.py`). With the default `none` every output is byte-identical to the
code before it (`tests/gomea/test_const_opt_identity.py`). It needs a regression problem
(`contin_bscore`) and `-a gomea` or `-a hc-gomea`. The tuned error is the training MSE after
linear scaling when `--linear-scaling 1` is on, else the plain training MSE.

* **`lm`.** At the end of each deme, Levenberg-Marquardt (LM) on all the numeric constants of
  the deme's best program, on the training rows: a forward-difference Jacobian (step
  `1.49e-8 × max(|c|, 1)`), Marquardt damping (`J'J + λ diag(J'J)`, λ starts at 1e-3,
  ÷10 after an accepted step, ×10 after a rejected one, at most 10 trial steps per
  iteration), at most 10 iterations, and a stop when an accepted step lowers the MSE by less
  than 1e-6 relative. A constant whose Jacobian column is about zero (norm at most 1e-7 of
  the larger of the largest column and the centred target; for example an additive or
  multiplicative constant that linear scaling absorbs) is held fixed. If the damped
  equations cannot be solved (a pivot below 1e-12 of the largest diagonal entry), no
  constant has an effect, or the program or a Jacobian column is not finite, the old program
  is kept and the call is logged as `singular` or `failed`. LM tunes the constants of the
  program TREE, not the contin-knob codes: a knob holds only the values of its step path, and
  reduction can make constants that no knob gives. If the training MSE is lower, the tuned
  program, scored once more, replaces the best program's entries in the deme (Lamarckian),
  so MOSES merges it and can expand it later. Its evaluations are charged to the run's
  budget (`-m`, and the time limit), not to the deme cap.
* **`mutate`.** After each GOM step on an individual, one Gaussian change `c + N(0, σ)`,
  `σ = max(0.1 |c|, 0.1)`, to each of its active constants in turn (the contin genes whose
  constant is in its program), each kept if the score is not worse under the deme's
  comparator (after Virgolin and Bosman 2022, without their decaying temperature). Each
  change is one evaluation through the deme's oracle (the deme cap applies). A new value is
  a "free" contin code of the frozen schema (`FrozenSchema.register_contin_value`), which GOM
  then copies like any other code. The draws come from a fifth RNG stream, seeded only in
  this mode.
* **`polish`.** At the end of the run, LM as above, once, on the final best program (the
  first one MOSES prints). The tuned program replaces it only if the validation NMSE (linear
  scaling fitted on the training rows, as `sr_eval.py` does) is not worse. To keep the run's
  total within `-m`, the search runs with 5 % of `-m` held back; polish then has what is
  left (the scoring of the tuned program included).
* **`lm` with `--const-opt-guard val`** (server round 5, `SERVER-ROUND5-PREREGISTRATION.md`; not a
  port). LM runs as above. When LM lowers the training MSE, the guard compares the old and the
  tuned program on the `--const-opt-val` table: the NMSE with the linear scaling that the training
  rows give (`sr_eval.py` scores a report the same way). The tuned program replaces the old one
  only if its validation NMSE is not worse. Each of the two validation passes counts as one
  evaluation (`tuning_requests`, the run's budget). The guard does not charge the training pass
  of the linear scaling, because LM already charged that pass at the same constants. If the budget ends
  before the comparison ends, the old program stays and the guard does not count the call as
  checked. With `none`, every output is the same as before the flag existed
  (`tests/gomea/test_const_opt_guard.py`). `--const-opt polish` does not change.
* **`lm` with `--const-opt-reserve R`** (server round 11, `SERVER-ROUND11-PREREGISTRATION.md`;
  not a port; `-a gomea` only). Without it, a deme that uses all of its budget leaves LM no
  evaluations. With R > 0, the search of each deme stops at the deme budget minus
  min(R, deme budget // 2); the deme budget is what is left of `-m`, or the deme cap when it
  is smaller. LM then uses the run's budget as usual. A deme that ends before that point does
  not change. If LM does not use all of the reserve, MOSES starts the next deme. The `end`
  event gets `const_opt_reserve` (the reserve of that deme). With `0` (the default), every
  output is the same as before the flag existed
  (`tests/gomea/test_const_opt_reserve_identity.py`).
* **`lm` with `--const-opt-top-k K`** (server round 12, T1.6, `SERVER-ROUND12-PREREGISTRATION.md`;
  not a port; `-a gomea` only). At the end of each deme, after the deme is finalized, LM runs on
  up to K programs, one after the other. The first is the deme's best program under the MOSES
  score, the one that LM tunes without the option. With `--gomea-accept-complexity-ratio` and
  `--gomea-deme-store accepted`, that program can be missing from the kept deme; it is still the
  first. Then the deme entries, sorted by the MOSES score (ties keep the entry order), are
  walked from the best down, and each entry whose structure is new is taken. The structure is
  the reduced program with each constant replaced by one placeholder
  (`const_opt.structure_key`). Each program gets the LM, guard, charges (the run's budget) and
  Lamarckian write-back of the best one, so `K = 1` gives the same output as `0`. After a call
  that runs out of the budget or the time limit, no more calls are made. It works with
  `--const-opt-reserve R`: the search of each deme then stops R evaluations early (see above),
  and the walk uses what is left of the run's budget; `K = 1` with the reserve gives the same
  output as the reserve alone. `const_opt` in the
  `end` event then also has `lm_topk` (the record of each call, in order), `lm_topk_picked`
  and `lm_topk_best_in_deme`; `lm` is the record of the first call, and `lm_calls`,
  `tuning_evals` and the other counts include every call. With `0` (the default), every output
  is the same as before the flag existed (`tests/gomea/test_const_opt_topk_during_identity.py`).
* **`lm` with `--const-opt-during elite`** (server round 12, T2.3,
  `SERVER-ROUND12-PREREGISTRATION.md`; not a port; `-a gomea` and `--gomea-contin copy` only;
  not with `--const-opt-top-k`). During the search, after GOM (and `mutate`) on an individual,
  the offspring gets LM when it is a new deme best: the deme's best program under the MOSES
  score (the program that LM at the end of the deme tunes; all evaluated trials count)
  strictly improved since the previous offspring (or since the initial population), and the
  offspring is that program. LM then tunes the constants of the offspring's UNREDUCED
  program (`FrozenSchema.candidate_genes`) whose value is not 0; each such constant is the
  value of one contin gene. A constant with value 0 (an inactive coefficient that knob
  building inserts, for example the 0 of an absent linear term) is not an LM parameter: it
  keeps the value 0 and its code (user decision, 2026-11-16). With the guard, the old and the tuned unreduced program are compared on the
  validation rows. Each tuned value that differs from its gene's value becomes a free contin
  code of that gene (as with `mutate`), and the new genotype is scored through the deme's
  oracle (one evaluation). It replaces the offspring in the population only if it is not
  worse under the deme's comparator (with `--gomea-accept-complexity-ratio`, the penalized
  comparison), and with `--gomea-deme-store accepted` its deme entry is kept. Every LM and
  guard pass is one evaluation charged by `EvaluationOracle.charge_search_tuning`: unlike LM
  at the end of a deme, it obeys the deme cap and the stall rule, as well as `-m` and the time
  limit. When one of them stops a pass, the deme ends with the offspring as it was. LM at the
  end of the deme is the usual one, with one difference in the write-back: when the deme's
  best program has free contin codes, the tuned program replaces only the deme entry of that
  program (its entry carries its tree, with the placeholder instance), not the plain entries
  of the placeholder instance, which are another program (`_tune_deme_best`). `const_opt` in
  the `end` event then
  also has `lm_elite_calls`, `lm_elite_evals`, `lm_elite_kept`, `lm_elite_worse`,
  `lm_elite_guard_rejected`, `lm_elite_not_knob` and `lm_elite` (the record of each call:
  the LM record, where `n_constants` counts the LM parameters, `n_constants_unreduced`,
  `n_constants_reduced`, `outcome` and `written_back`); `lm_calls`,
  `lm_<status>`, `tuning_evals` and the guard counts include these calls, while `lm` stays
  the record of LM at the end of the deme. With `none` (the default), every output is the
  same as before the flag existed (`tests/gomea/test_const_opt_topk_during_identity.py`).

Every pass over the training rows (one residual vector, one Jacobian column, one trial step,
one final score, one mutation) is one evaluation: it is in `n_evals`, in the deme's ledger
(`tuning_requests` for LM) and in `deme.n_evals`. Telemetry: the `end` event of each deme
gets `const_opt` (`mode`, `lm_calls`, `lm_improved`, `lm_not_improved`, `lm_singular`,
`lm_failed`, `lm_no_constants`, `lm_budget`, `mutate_attempts`, `mutate_accepted`,
`tuning_evals`, and `lm`, the record of the deme's LM call: status, constants, inert
constants, MSE before and after, evaluations, iterations, `written_back`, and with the guard
`guard`, `val_nmse_old`, `val_nmse_new`); with the guard, `const_opt` also has `guard`,
`lm_guard_checked` and `lm_guard_rejected`; polish writes one
`polish` event. `moses_sr_runner.py` sums them into `const_opt` in `summary.json`
(with `lm_improved_share`, `mutate_accepted_share`, `tuning_share` = tuning evaluations /
`n_evals`, `polish_accepted`, and with the guard `lm_guard_checked`, `lm_guard_rejected` and
`lm_guard_rejected_share` = rejected / checked), and `phase_report.py` reports their medians in
`aggregate.csv`.

## Continuous knobs (`--gomea-contin copy`)

A regression representation has contin knobs: numeric constants that MOSES encodes as a
path of up to `depth` Left/Right steps from the knob's mean. By default GOMEA refuses
them. `--gomea-contin copy` handles them the way GP-GOMEA handles constants
(Virgolin et al. 2021, Sec 6): each constant is a gene that gene-pool optimal mixing
**copies** between individuals, and nothing ever **mutates**. There is no Gaussian model
and no coefficient mutation; that is Phase 2.

* **One knob, one gene.** The gene's code packs all the knob's raw step fields (two bits
  each), so copying a gene copies the donor's whole constant. The gene counts as one knob
  for the initial-population radius, for the FOS and for telemetry (`domains` shows
  `4 ** depth` for it; `invocation_start` also reports `n_contin_genes`).
* **Initial population.** `--gomea-init sampler` (the default) keeps MOSES's own
  neighbourhood sampler, which may step a constant to a neighbouring value.
  With `--gomea-contin-start wide` (backlog 15.4, D1b; not a port) a constant that the
  sampler changes gets a value drawn uniformly over the knob's other 62 legal values, not only
  a neighbour (the 62 values include the two neighbours c ± 1); the sampler still chooses which
  constants change.
  `--gomea-init uniform` draws each constant uniformly over the knob's legal step paths,
  i.e. over the constants it can represent. (Keeping the exemplar's constant would leave
  the gene the same in every individual, and mixing could then never change it.)
* **Only constants already in the population can appear.** Mixing cannot invent a
  constant, just as it cannot invent a discrete value.
* **Linkage statistics** (`--gomea-contin-stats`, linkage-tree FOS only; `uni`/`rt` take
  no statistics):
  * `bin` (default; the paper uses it for all its later experiments): the first 100
    distinct constants met, individual by individual and gene by gene, keep their own
    symbol. Every other constant takes the symbol of the nearest of them. While the
    population holds at most 100 distinct constants this equals `all`.
  * `all`: every distinct constant is its own symbol.
  * `none`: constants carry no linkage information. Each constant gene stays out of the
    linkage tree and is mixed as its own singleton subset.

```bash
moses -i data.csv -u y -m 3000 -r 1 -a gomea --gomea-contin copy \
      --gomea-max-evals-per-deme 250 --gomea-genotype-memo 1
```

The hybrid (`-a hc-gomea`) takes the same options.

## The hybrid (`-a hc-gomea`)

`-a hc-gomea` (Phase 1e) runs MOSES's own hill climber first in every deme, with the full
budget, exactly as `-a hc` does. GOMEA continues the **same** deme only if hill climbing
stopped at a local optimum, not on the budget, the time limit or the target. GOMEA then
starts from the instances hill climbing already evaluated: they are not charged or scored
again, and its initial population is the best distinct ones among them. A deme where GOMEA
does not run is identical to `-a hc`.

It did **not** help in Phase 1e stage 1: the hybrids solved maj5 5/10 times, against HC's
9/10 ([`PHASE1E-FINDINGS.md`](PHASE1E-FINDINGS.md)).

## Telemetry (`--gomea-log`)

The file gets one JSON object per line, and each object has a `"type"`. For every deme
(one GOMEA invocation) it writes:

| type | Key fields |
|---|---|
| `invocation_start` | `schema_id` (a hash of this representation's knob layout), `dim` (number of knobs), `domains`, `max_evals`, `params` (`accept_complexity_ratio`, `deme_store`, `fos_topk` and `fos_topk_mode` appear only when not at their defaults; `knob_cap`, `knob_select`, `knob_explore`, `knob_rank0` only with `--gomea-knob-cap`); with `--gomea-pop-fraction` or `--gomea-deme-share` also `deme_budget`, `deme_cap` (the per-deme cap, `null` for none) and `deme_pop_size` (this deme's N); with `--gomea-long-deme-cap` also `long`, `deme_cap_used`, `long_deme_rule`, `n_demes`, `n_long_demes` |
| `init` | the initial population: `attempts`, `duplicates_rejected`, `coverage_replacements`, `feasible_short`, and `diagnostics` (per-knob entropy and observed values, `constant_fields_before/after_coverage`, `radius_histogram`); with `--gomea-trace 1` also `genotypes_sha256`; with `--gomea-contin-start wide` also `contin_start` |
| `generation` | `generation`, `fos_size` (with `--gomea-fos-topk` also `fos_topk`, `fos_topk_mode`, `fos_effective_size`, `fos_effective_mean_subset_size`, `fos_selected`, `fos_selected_strength`; with `--gomea-knob-cap` the `knob_*` keys of [Knob cap](#knob-cap---gomea-knob-cap)), per-generation GOM `stats` (trials, evaluated, accepted_improving / accepted_neutral / rejected, noop_skips, fi_*), `nis` (the no-improvement stretch), `best_raw`/`best_pen`/`best_cpx` (of the engine's best, under the deme-local comparator when `--gomea-accept-complexity-ratio` is on), a `ledger` snapshot, and diversity: `unique_genotypes`, `mean_entropy_bits`, `n_varying_fields`, `best_raw_count` |
| `end` | `termination_reason`, `generations`, `ledger` (requests = evaluations charged, invalid, duplicate_requests, …; `tuning_requests` with `--const-opt lm`), `timings` (init / eval / linkage / variation seconds), `best`; with `--gomea-long-deme-cap` also the long-deme keys of `invocation_start`; with `--gomea-knob-cap` also `knob_cap`, `knob_core_entered_total`; with `--const-opt` also `const_opt` (see [Constant tuning](#constant-tuning---const-opt)); with `--gomea-rv-step rvg` also `rv`; with `--gomea-trace 1` also `trace` (the best-so-far trace of the raw score); with `--gomea-log-best-genes 1` also `best_genes` (the programs and the contin genes of the deme's best individual) |
| `polish` | `--const-opt polish` only, once at the end of the run: the LM record, `val_nmse_old`, `val_nmse_new`, `accepted`, `evals`, `budget_available` |
| `hybrid` | `-a hc-gomea` only, one per deme: `deme_id`, `max_evals`, `hc_evals`, `hc_stop` (`budget`, `time_limit`, `target` or `local_optimum`), `gomea_ran`, `gomea_evals` (charged), `gomea_termination_reason` |

A deme ends with one of these `termination_reason`s: `target_reached`, `converged`,
`stagnation`, `max_generations`, `global_budget`, `inner_budget`, `time_limit`,
`no_search_fields`, `no_valid_moves`, `interrupted`, or `stall_evals` (the
`--gomea-stall-evals` rule).

## Long demes for promising exemplars (`--gomea-long-deme-cap`)

Opt-in (Phase 1af, backlog item 19). With cap 250 and N = 16 almost every deme learns its
linkage once, from the unselected initial population. `--gomea-long-deme-cap C` gives a few
demes cap C, so GOM can run several generations and relearn the linkage:

* The decision is made in `expand_deme`, after the exemplar is chosen and its deme built,
  and before the deme is optimized (`gomea_optimization.prepare_deme`,
  `pymoses/gomea/long_deme.py`).
* **`top`:** long when the exemplar's penalized score (`get_penalized_score()`, the score
  `select_exemplar` samples by) is finite and no lower than any finite penalized score in the
  metapopulation at that moment, and the exemplar (keyed by its printed combo tree) has not
  had a long deme before in the run.
* **`random`:** long with probability p, from `randGen().randdouble()`, one draw per deme
  (none when p is 0 or 1, so p = 0 gives the same run as the option off).
* A long deme still stops on the engine's own rules (convergence, `--gomea-stall-gens`,
  `--gomea-max-gens`) before C when they fire first.
* Needs `-a gomea` and a normal cap (`--gomea-max-evals-per-deme` or `--gomea-deme-share`).
  `--gomea-pop-fraction` still sizes N from the normal cap.
* **Telemetry** (only when on): `invocation_start` and `end` carry `long` (true/false),
  `deme_cap_used`, `long_deme_rule`, and the run's counts so far, this deme included:
  `n_demes` and `n_long_demes` (the last deme's values are the run's totals).

## Reserved expansions for the empty program (`--reserve-empty-every`)

Port-only and opt-in: classic MOSES has no counterpart, and with the default `0` nothing
changes (no lineage is tracked). It is not GOMEA-specific: it acts on exemplar selection,
so it applies to every `-a`. It is meant for seeded runs (`-e SEED1 ... -e +`): Phase 1r
found that MOSES never expanded the empty program's lineage once seeds were present.

With `--reserve-empty-every K` (K > 0) the metapopulation records which initial exemplar
each program descends from: the k-th `-e` is `exemplar<k>`, and a program merged for the
first time inherits the lineage of the exemplar whose deme produced it. An initial
exemplar counts as the empty program if it was `+` or `and` before reduction (reduction
turns them into `0` and `true`). Expansions K, 2K, 3K, ... then pick their exemplar only
among the empty program's descendants, by MOSES's usual Boltzmann selection (score with
the complexity penalty, `-v`, `--revisit`) restricted to that subset. If none of the
subset is selectable (all visited, or none left after trimming), the expansion makes the
normal choice. `K = 1` expands the empty lineage whenever it can. Without an empty
initial exemplar the option has no effect. It costs no evaluations; on reserved turns
each candidate's printed form is computed once.

In `tools/gomea/moses_sr_runner.py`, a seed block's `"reserve_empty_every": K` passes the
flag. The summary's `reserve_empty` (from `lineage.json`) gives `expansions_by_lineage`,
`empty_lineage_expansions`, `reserved_turns` and `reserved_fallbacks`. See
`pymoses/moses/metapopulation/lineage.py`.

## Re-seeding on stagnation (runner seed block)

Tooling-only and opt-in, for seeded regression runs of `tools/gomea/moses_sr_runner.py`
with pyMoses (backlog item 9, later extension). A seed block's `"reseed_after": S`
installs `tools/gomea/reseed.py` in the MOSES process. Optional keys:
`"reseed_share": f` (default `0.2`), `"max_reseeds": n` (default `1`),
`"reseed_min_budget"` (default: the initial seeding's budget, `share × -m`). The other seed-block keys
(`height`, `k`, `popsize`, `functions`, `gpgomea_argv`, `tol`) are reused.

After every expansion the hook compares the metapopulation's best score with the best so
far. After S consecutive expansions without a strict improvement it runs GP-GOMEA again
with `floor(f × (-m − evaluations so far))` evaluations and a new random seed
(`split + 1000 × r` for the r-th re-seed), verifies the elites with the running MOSES's
own scorer, reduces them and merges them into the metapopulation (lineage `reseed<r>`).
GP-GOMEA's evaluations (its own count, which can exceed the share by up to one
generation) are added to MOSES's evaluation count, so they come out of `-m` and the
run's total budget stays fixed; MOSES's printed `n_evals` includes them. GP-GOMEA checks
its limit only between generations, so it overspends a small share (on Con a share of 128
cost 684 evaluations); a share below the minimum budget therefore skips that re-seed (a
skip does not count towards `max_reseeds`, and is retried after the next S stagnant
expansions), and an overspend larger than what MOSES has left is recorded as
`over_budget`. The verification and merge scorer calls are not
counted, as in the initial seeding.

GP-GOMEA's initial population is not seeded from the metapopulation: GP-GOMEA works on a
fixed tree template of height H with its own function set, so reading MOSES programs
(larger, with `sin`/`exp`/`log` and arbitrary constants) into it would need substantial
C++ changes. Each re-seed is a fresh GP-GOMEA run instead.

The summary adds `n_reseeds`, `reseed_evals`, `reseed_cpu_s` and `moses_own_evals`
(`n_evals − reseed_evals`); `reseed.json` records every re-seed (`at_expansion`, `budget`,
`evaluations_used`, the seeds, the best score before and after). The hook point is
`pymoses.moses.moses.local_moses.expansion_hooks`, a port-only list of callables run after
each expansion, empty by default.

## Using it from Python

The simplest route is the CLI entry point:

```python
from pymoses.moses.main.moses_exec import moses_exec
moses_exec(["moses", "-H", "pa", "-k", "3", "-m", "3000", "-r", "1",
            "-a", "gomea", "--gomea-pop-size", "16"])
```

You can also run the optimizer on a single representation, bypassing the MOSES outer loop:

```python
from pymoses.comboreduct.combo.iostream_combo import str_to_combo_tree
from pymoses.comboreduct.reduct.logical_reduction import logical_reduction
from pymoses.comboreduct.type_checker.type_signature import gen_signature, type_node
from pymoses.moses.representation.representation import representation
from pymoses.moses.representation.instance_set import instance_set
from pymoses.moses.representation.instance_scorer import complexity_based_scorer
from pymoses.moses.scoring.behave_cscore import behave_cscore
from pymoses.moses.moses.optimization.optimization import optim_parameters
from pymoses.moses.main.demo_problems import even_parity, logical_bscore
from pymoses.gomea import gomea_optimization, gomea_parameters
from pymoses.util.rng import randGen

randGen().seed(1)
rule = logical_reduction(frozenset())(2)
rep = representation(rule, rule, str_to_combo_tree("and($1 $2)"),
                     gen_signature(type_node.boolean_type, 3))
scorer = complexity_based_scorer(behave_cscore(logical_bscore(even_parity, 3)), rep, True)
deme = instance_set(rep.fields())
opt = gomea_optimization(optim_parameters(), gomea_parameters(pop_size=16, fos="lt-b"))
opt(deme, scorer, 2000, 60)                 # deme, scorer, max_evals, max_time (s)
print(opt.last_result["termination_reason"], opt.last_result["best"], deme.n_evals)
```

The building blocks are exported from `pymoses.gomea`:

* `FrozenSchema`: the knobs of a representation as categorical fields;
* `EvaluationOracle`: budgeted evaluation into the deme;
* `LinkageModel`: the FOS learners;
* `GomeaEngine`, `EngineParams`: the GOM generation loop, independent of MOSES;
* `build_population`: sampler-based initialization;
* `gomea_optimization`, `gomea_parameters`.

The engine works on any tuple-of-categories problem through a small `Evaluator` protocol.
See `pymoses/gomea/engine.py` and `tests/gomea/diagnostic_objectives.py` for an OneMax /
deceptive-trap example.

## Reproducibility and guarantees

* **Deterministic given `-r`.** GOMEA draws three independent RNG streams from MOSES's
  generator at the start of every deme.
* **Every evaluated candidate is charged to `-m`** and appended to the deme, just as with
  hill climbing. `deme.n_evals == len(deme) ==` the number of scorer calls (with
  `--gomea-deme-store accepted`, `len(deme)` is smaller, but `deme.n_evals` still counts
  every scorer call). GOMEA never exceeds its budget.
* **One representation = one frozen search space.** The population, linkage calibration
  and statistics are rebuilt for every deme and never shared between representations.
* **`-a hc` is byte-identical to classic MOSES as before.** No classic flag changed
  meaning. `--help` only gains the `--gomea-*` lines.

## Limitations

* **Discrete (Boolean) representations by default.** A representation with continuous
  knobs raises `UnsupportedRepresentation`, and the message suggests `-a hc` or
  `--gomea-contin copy`. With `--gomea-contin copy` constants are only recombined, never
  tuned: a constant not in the initial population can never appear in that deme.
* **Pure Python.** Evaluation costs about 6–12 ms per candidate on the small demo
  problems, so keep `-m` modest. On larger representations it costs more: in Phase 1e the
  median CPU per scorer call was 92 ms (HC) vs 525 ms (GOMEA) on mux11, 129 vs 466 ms on
  maj7 and 66 vs 69 ms on pa5. On Phase 1f's regression datasets GOMEA's CPU time was
  2–23× HC's ([`PHASE1E-FINDINGS.md`](PHASE1E-FINDINGS.md),
  [`PHASE1F-FINDINGS.md`](PHASE1F-FINDINGS.md)).
* **Memory.** GOMEA can need far more memory than HC. In Phase 1f it peaked at up to
  1.35 GB on the six tested datasets and 2.9 GB on Tow, and 2 of 4 Dow linkage-tree runs
  exceeded 5 GB; HC stayed under 0.1 GB. Not profiled.
* **Recursion limit.** pyMoses's recursive
  `neighborhood_sampling.count_neighborhood_size_from_index` exceeds Python's default
  recursion limit once a representation has more than about 1,000 knobs. This affects HC
  too. The harnesses work around it: `--recursion-limit` in `benchmarks/gomea/runner.py`,
  and a wrapper that raises the limit in `tools/gomea/moses_sr_runner.py`.
* **Mixing cannot invent knob values.** It can only recombine values present in the
  population. The initial-population coverage pass mitigates this.
* The demo problems (`-H pa|maj|mux|…`) run without a score cache in both optimizers.
  Table problems use `-s/--cache-size` as usual.

## Where things are

| Path | What |
|---|---|
| `pymoses/gomea/` | the implementation (schema, oracle, stats, fos, gom, engine, population, optimizer, hybrid, telemetry) |
| `tests/gomea/` | contract, parity, engine and integration tests (`pytest tests/gomea`) |
| `tools/gomea_golden/` | the g++ harness producing golden fixtures from verbatim GP-GOMEA code |
| `benchmarks/gomea/` | the experiment runner and analysis (`python -m benchmarks.gomea.runner --help`) |
| `tools/gomea/` | per-phase run drivers and report tools, GP-GOMEA build scripts (including the LT-MI patch), and the Phase 1f regression tooling (dataset splits, scoring, runners, run watchdog) |
| `configs/gomea/phase1/` | the pre-registered experiment manifests |
| `docs/gomea/` | audit, provenance, pre-registration, findings, runbook, Phase 2 handoff |
