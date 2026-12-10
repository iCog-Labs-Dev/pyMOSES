# SB comparison: pre-registration DRAFT (2026-12-10)

**Status: SUPERSEDED (2026-12-10).** The user chose one round 20 with the GP-GOMEA and the SB
arms. The merged text is `SERVER-ROUND20-PREREGISTRATION.md`; its decisions replace the choices
below. The manifests of `configs/gomea/sb-comparison/` moved to `configs/gomea/phase1bp/`
(`gp-sb*.json`). This file stays as the record of the first draft.

**Status before the merge:** draft, not approved. The agent wrote it. The user chooses the arms
and the scale.
Facts on the implementation and the papers: `SB-COMPARISON-FEASIBILITY.md`.

**Merge note:** another agent prepares a C++ GP-GOMEA comparison as
`SERVER-ROUND20-PREREGISTRATION.md` (clone `pyMoses-gpg`). Both use the same partners, splits and
rules, and the same GP-GOMEA binary. The user decides if the two become one round.

**Origin of the items:**

| Item | Origin |
|---|---|
| Compare BASE-TLS with an existing SB system; RDO with LS (GECCO 2019) | The user (2026-12-10) |
| Equal evaluations at 20,000 and 100,000; the round 19 rules | The user (2026-12-10) |
| The SB-LS argv (paper Table 1), the binary, the rows, the size rule, the estimate | Agent-written |
| Equal-size and equal-CPU arms | Named by the user as user choices; the details are agent proposals |
| "Do not limit the size of the SB arm as for BASE-TLS unless the user asks" | The coordinator, from Virgolin et al. 2021, Section 8 |

## Questions

1. At equal evaluations (20,000 and 100,000), does SB-LS have a lower or higher test NMSE than
   BASE-TLS on paired splits?
2. What does SB-LS cost in program size and CPU, compared with BASE-TLS?
3. (User choice) At equal CPU, or with a size limit, does the answer change?

## Arms

| Arm | Budget | Setting | Runs | Status |
|---|---|---|---|---|
| **SB-LS** | 20,000 evaluations | RDOxLS+LS, below | 70 (6 data sets + Dow) | proposed |
| **SB-LS-100K** | 100,000 evaluations | the same | 60 (no Dow) | proposed |
| SB-LS-CPU | the CPU seconds of the paired BASE-TLS run (per split, `--time`) | the same, no evaluation limit | 60 or 120 | user choice |
| SB-LS-SIZE | 20,000 | the same with `--maxsize` near the BASE-TLS size (for example 63) | 60 | user choice; EvCo 2021 found that strict size limits "break" GP-RDO |

**SB-LS argv** (`configs/gomea/sb-comparison/*.json`; the runner adds `--prob symbreg --train
--test --seed <split> --parallel 1`):

```
--functions +_-_*_aq --erc --popsize 500 --initmaxtreeheight 6 --maxtreeheight 12 --maxsize 500
--tournament 4 --elitism 1 --subcross 0 --submut 0 --sbrdo 1.0 --unifdepthvar
--sblibtype p_12_9999_l_n --linearscaling --caching --evaluations N --generations -1
```

* This is the paper's Table 1 with RDOxLS+LS. The library is population-based, height ≤ 12,
  size ≤ 9,999 (the authors' example file; the paper gives no cap). `--maxsize 500` is the
  paper's own limit, not a BASE-TLS-like limit.
* Binary: `../gomea-results/phase1bn/gpgomea-build/gpgomea`, GP-GOMEA 750220c with the exact
  evaluation limit of Phase 1bn A1, SHA-256 `96d5c8cc…3d` (the runner checks it). No new build.
* Runner: `tools/gomea/gpgomea_sr_runner.py`, without change. Arm keys: `"train": "train"`
  (the MOSES training rows), `"standardize_target": true` (the target of the MOSES arm; the NMSE
  does not change), `"progress": true` (the end check: the log count is N, stdout N + 1).
* Seed: the GP-GOMEA seed is the split seed.

**User choices on the setting (the agent proposes the first option):**

* Population 500 (paper) or 1000 (the authors' example file).
* `--maxsize 500` (paper) or none.
* Rows: `train` (proposed) or `trainval` with `--validation` (as the Phase 1bn GP-GOMEA arms).
  With one GP run, `--validation` does not change the reported tree (`IMSHandler::
  GetFinalElitist` picks among the elitists of the IMS runs, here one). So `trainval` only adds
  training rows.

## Rules (as round 19, `SERVER-ROUND19-PREREGISTRATION.md`)

* The 7 data sets (Air, Con, Dow, EnC, EnH, Tow, Yac), splits 81–90
  (`../gomea-results/phase1bn/datasets`). Dow at 20,000 only and out of every verdict. Bos, WiR
  and WiW are not in our set.
* **Pairing:** each run pairs with the round 16 BASE-TLS run of the same data set, split and
  budget (`../gomea-results/phase1bk/`: `phase1bk-sr`, `phase1bk-sr-100K`, `phase1bk-sr-Dow`).
  The agent checked locally that all 140 partner summaries have the row count, the target mean
  and the target sd of `train.csv` of the local split (140 of 140 equal).
* **Statistics:** failed runs count as infinitely bad; paired Wilcoxon on log(A / B), two-sided,
  Holm in each family, α = 0.025; "better" or "worse" also needs a median ratio ≤ 0.9 or ≥ 1.111.
* **Metrics:** test NMSE (primary; `test_nmse` for both, the unclipped value of the scaled
  model), training NMSE, size, CPU seconds.

## Contrasts

* **Primary (Holm across 2):** SB-LS against BASE-TLS on test NMSE (20,000); SB-LS-100K against
  BASE-TLS-100K on test NMSE (100,000). 60 pairs each.
* **Secondary (one family):** the same pairs on training NMSE, size and CPU.
* **User-choice family (if run):** SB-LS-CPU and SB-LS-SIZE against BASE-TLS on test NMSE. This
  family cannot change a primary verdict.
* **Descriptive:** per data set; Dow at 20,000; the train–test gap; the best-so-far training NMSE
  against evaluations and against CPU seconds (`progress.csv`); the generations per run.

## Size rule (agent proposal, user choice)

* BASE-TLS (round 19): the node count plus `n_terms`.
* SB-LS: `Number of nodes` of the final tree plus 2 (the outer a and b of `--linearscaling`, which
  are not in the tree). The a + b × T nodes that xLS adds are in the tree and count.
* The two rules count different things (a MOSES combo tree with per-term weights against an
  expression tree). So size stays secondary, and the report also gives the raw counts.

## Mismatches and risks

1. **Equal evaluations are not equal work.** The library build, SB and library search do not count
   as evaluations (`Fitness::evaluations` counts only full-tree fitness). The paper measured RDO
   about 20 to 100 times slower than standard GP per generation. So the 20,000 and 100,000 arms
   compare search per evaluation, not per CPU second. The equal-CPU arm answers the cost question.
2. **CPU noise:** the partners ran in round 16 on the server, at another time. Noise between rounds
   can reach 1.6 times (finding 1t). CPU contrasts are only coarse.
3. **Rows:** BASE-TLS also reads `val.csv` to pick its reported candidate; SB-LS does not.
4. **Budget below the paper:** 20,000 evaluations at popsize 500 is about 39 generations; the
   paper used 100 (about 50,500 evaluations).
5. **ERC:** the code samples U[−5 max|x|, 5 max|x|], the paper says U[min, max] of the features.
   The draft keeps the code as it is.
6. **Memory:** caching keeps node outputs. See the smoke for peaks; the paper warns of "a few GB"
   per run.
7. **Different language and runtime:** C++ GP against Python MOSES. CPU contrasts measure the two
   implementations, not only the two methods.

## Memory and time (agent estimate after a 4-run local smoke; low confidence)

* **Smoke** (`SB-COMPARISON-FEASIBILITY.md`): at 20,000, Yac 53 CPU s and 624 MB; Dow 170 CPU s
  and 2,154 MB; Air stopped at 18,000 (186 CPU s) and Tow at 3,000 (81 CPU s), both at the
  3,500 MB limit (`std::bad_alloc`).
* **Memory (user choice):**
  * A. Keep `--caching` (the paper's setting), with a per-run limit of 16,384 MB (the draft
    manifests) and about 3 runs at a time on the 64 GB pod. Tow at 100,000 is not measured;
    a server probe of 1 Tow run at each budget comes first.
  * B. Drop `--caching`. The agent expects the same search for the same seed (caching only stores
    outputs), but did not verify this, and the CPU cost without caching is not measured.
* **CPU (from the smoke, extrapolated):** 20,000 without Dow about 3–8 CPU-h (Tow is the main
  unknown: 74 s for its first 3,000 evaluations, and the trees grow); Dow about 0.5 CPU-h;
  100,000 about 20–60 CPU-h (the cost per evaluation grows with the tree size, up to 500
  nodes). Total for SB-LS and SB-LS-100K: about 25–70 CPU-h. Round 16 BASE-TLS: 10.5, 1.0 and
  126.3 CPU-h.
* **The equal-CPU arm (user choice)** costs by definition the CPU of the BASE-TLS partners:
  about 11.5 CPU-h (20,000) and 126 CPU-h (100,000).
* **Wall time:** at 3 runs at a time, about 10–25 h for the two proposed arms.

## What the agent proposes after the round (the user decides)

* SB-LS "better" on test NMSE at both budgets, at much larger size and CPU: record it as a
  reference point; the equal-CPU arm decides if SB is worth a MOSES knob type (B2, `ROADMAP` T3.3).
* SB-LS tie or "worse": B2 drops in priority.
* No automatic adoption. Each verdict comes with size, CPU and the train–test gap.

## Implementation status (branch `build/sb-comparison`, clone `pyMoses-sb`)

* Manifests: `configs/gomea/sb-comparison/sb-ls.json` (6 data sets, 20,000),
  `sb-ls-Dow.json`, `sb-ls-100K.json`. No new runner and no new build script: the existing
  `gpgomea_sr_runner.py` and the Phase 1bn binary cover the arm.
* Test: `tests/gomea/test_sb_comparison_manifests.py` (the argv against the paper's Table 1, the
  datasets, splits and budgets, and the command line from `expand`).
* Not done: a server plan (`tools/server/planNN.json`), the `spec.json` of the report and the size
  rule in the report tool. These wait for the user's choice of arms and the merge decision.
