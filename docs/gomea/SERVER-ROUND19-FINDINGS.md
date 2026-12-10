# Server round 19: findings (2026-12-10)

**Pre-registration:** `SERVER-ROUND19-PREREGISTRATION.md` (approved 2026-12-07, amendment A1).
**Results:** two bundles in the MOSES folder, next to the repo. The file names end in `.part` (a
download leftover), but both archives are complete (`gzip -t` gives no error):
`bundle-final-20261209T052626Z.Nj7WT3Re.tar.gz.part` (`round19`: S0, TLS-STEP, TLS-STEP-100K,
TLS-STEP-TOL) and `bundle-final-20261210T023643Z.jNheI9pz.tar.gz.part` (`round19b`: the MUT arms and
the final report of all 400 runs). Unpacked in `pyMoses-suite-tmp/round19/server/b19` and `b19b`.
SHA-256:

* round19: `1f49b35d71f881f5f198214f0531ad0f6b65960d4c4b568df0b084480cd9770b`
* round19b: `8874fae2f3ef522230c3c8069e9d7c2f5532d24cadf3465c47028be81d44d26d`

**Code:** `c5890b3` (both plans, clean tree). **Partners:** the round 16 BASE-TLS runs (same machine,
splits 81–90). **Decisions:** `APPROVALS.md`.

NMSE values are × 100. "Pairs" is the number of (data set, split) pairs where A is lower / where B
is lower / ties. "Ratio" is exp(median log ratio): below 1 means that A has the lower value. A
verdict of "better" or "worse" needs Holm p < 0.025 and a ratio at least 10 % from 1 (≤ 0.9 or
≥ 1.111). **Dow is out of every verdict.** Each family pools Air, Con, EnC, EnH, Tow and Yac (60
pairs).

## Why this round was run

* **The user's request (2026-12-07):** "We test how to make new contin values during a deme, as HC
  does" (backlog 15.4).
* GOMEA only copies constants. At the start of a deme each constant has only c and c ± 1. The D1b
  LM probe (Yacht) found that an LM fit of the inner constants of the final programs still lowers
  the training MSE by 34 %, on top of the per-term fit of `--linear-scaling terms`.
* So the round tests two moves on each new deme best: HC's one-step contin walk (TLS-STEP) and a
  Gaussian change of each constant (TLS-MUT). At 20,000 it also tests the user's tolerance rule
  (a move may lose up to 0.01 % of the score: TLS-STEP-TOL and TLS-MUT-TOL).

## Summary

1. **No arm changes the test error of BASE-TLS.** All 4 primary contrasts and both tolerance
   contrasts are ties. The ratios are 0.98 to 1.03.
2. **TLS-MUT at 20,000 is the nearest to a verdict:** lower on 20 of 60 pairs, Holm p 0.029, ratio
   1.030. It is in the direction of "worse", but the ratio is far from 1.111.
3. **The tolerance rule does not help either move.** TLS-MUT-TOL is identical to TLS-MUT in 14 of
   60 runs (median ratio 1.000).
4. **The moves work as designed but do not move the result.** Every run kept moves. STEP used a
   median 4.5 % (20,000) and 3.8 % (100,000) of the budget, STEP-TOL 7.6 %, MUT about 1 %. The cap
   of 10 % held in each deme (highest share 0.0998).
5. **Training error, size and CPU also tie.** The training NMSE ratios are 0.99 to 1.01. So the new
   constants do not even lower the training error of the final programs.
6. **Cost:** about 306 new CPU-h, 43 h on the server with W 11. The moves add no measurable CPU
   (ratios 0.94 to 1.01, inside the noise between rounds).
7. **With round 18** (HC makes new values and also ties BASE-TLS on test error), this round shows
   that new constant values during a deme do not help BASE-TLS at 20,000 or 100,000.

## Primary contrasts (test NMSE against BASE-TLS, Holm across 4)

| arm | budget | pairs | ratio | p | Holm p | verdict |
|---|---|---|---|---|---|---|
| TLS-STEP | 20,000 | 29/31/0 | 1.014 | 0.319 | 0.956 | tie |
| TLS-STEP-100K | 100,000 | 30/30/0 | 1.000 | 0.459 | 0.956 | tie |
| TLS-MUT | 20,000 | 20/40/0 | 1.030 | 0.0073 | 0.029 | tie |
| TLS-MUT-100K | 100,000 | 32/28/0 | 0.984 | 0.921 | 0.956 | tie |

## Tolerance contrasts (test NMSE against BASE-TLS, 20,000, Holm across 2)

| arm | pairs | ratio | p | Holm p | verdict |
|---|---|---|---|---|---|
| TLS-STEP-TOL | 23/37/0 | 1.019 | 0.044 | 0.088 | tie |
| TLS-MUT-TOL | 24/36/0 | 1.019 | 0.165 | 0.165 | tie |

The server report labels these two rows "secondary", but their Holm p values are those of a family
of 2, as pre-registered.

## Secondary contrasts (all ties)

| contrast | training NMSE | size | CPU |
|---|---|---|---|
| TLS-STEP vs BASE-TLS | 1.000 | 0.961 | 0.985 |
| TLS-STEP-100K vs BASE-TLS-100K | 0.995 | 1.057 | 1.010 |
| TLS-MUT vs BASE-TLS | 1.011 | 0.977 | 0.971 |
| TLS-MUT-100K vs BASE-TLS-100K | 0.996 | 1.079 | 0.947 |
| TLS-STEP-TOL vs BASE-TLS | 1.001 | 0.991 | 0.944 (Holm p 0.037) |
| TLS-MUT-TOL vs BASE-TLS | 1.007 | 0.943 | 0.967 |

| contrast (test NMSE unless named) | ratio |
|---|---|
| TLS-STEP vs TLS-MUT (20,000) | 0.985 |
| TLS-STEP-100K vs TLS-MUT-100K | 0.979 |
| TLS-STEP-TOL vs TLS-STEP: test, size, CPU | 1.016, 1.066, 0.986 |
| TLS-MUT-TOL vs TLS-MUT: test, size, CPU | 1.000, 1.000, 0.997 |

The CPU partners ran in round 16, at another time. CPU noise between rounds can reach 1.6 times, so
the CPU ratios show only that the moves add no large cost.

## The moves (pooled, no Dow; descriptive)

| arm | median move share | highest deme share | calls | kept | kept share | capped calls | mean path length |
|---|---|---|---|---|---|---|---|
| TLS-STEP | 4.5 % | 0.099 | 903 | 3,015 | 5.7 % | 275 | 2.39 |
| TLS-STEP-100K | 3.8 % | 0.098 | 1,959 | 13,897 | 5.3 % | 708 | 2.64 |
| TLS-STEP-TOL | 7.6 % | 0.0998 | 910 | 9,548 | 11.1 % | 696 | 2.91 |
| TLS-MUT | 1.0 % | 0.081 | 1,018 | 2,803 | 21.0 % | 38 | – |
| TLS-MUT-100K | 0.8 % | 0.041 | 2,210 | 11,005 | 23.7 % | 143 | – |
| TLS-MUT-TOL | 1.1 % | 0.063 | 995 | 3,339 | 26.0 % | 32 | – |

"Kept share" is kept moves / attempts. Each of the 400 move runs (Dow included) kept at least one move (checked in each `summary.json`). The share
of calls that improved the deme best is 54 % to 79 %. STEP-TOL reaches the cap in 76 % of its calls,
as the smoke showed. The source is `report-stage1/moves.csv` (also per data set).

## Per data set (test NMSE ratio against BASE-TLS; descriptive; every Holm p is 0.98 or more)

| arm | Air | Con | EnC | EnH | Tow | Yac |
|---|---|---|---|---|---|---|
| TLS-STEP | 0.989 | 0.997 | 1.093 | 1.017 | 1.014 | 0.982 |
| TLS-STEP-100K | 0.996 | 1.058 | 0.947 | 0.856 | 0.954 | 1.049 |
| TLS-MUT | 1.005 | 1.012 | 1.148 | 1.215 | 1.010 | 1.020 |
| TLS-MUT-100K | 1.022 | 0.962 | 0.971 | 0.958 | 0.957 | 1.100 |
| TLS-STEP-TOL | 1.016 | 1.015 | 1.032 | 1.062 | 1.051 | 0.995 |
| TLS-MUT-TOL | 1.019 | 0.990 | 1.195 | 1.188 | 0.979 | 1.043 |

Each cell has 10 pairs. The largest values (TLS-MUT on EnH 1.215, TLS-STEP-100K on EnH 0.856) have
no clear direction across the budgets.

## Train–test gap, size, demes (pooled medians, no Dow; descriptive)

| arm | gap (test − training) | size | terms | demes per run |
|---|---|---|---|---|
| BASE-TLS | 0.36 | 66.0 | 9 | 3 |
| TLS-STEP | 0.29 | 63.0 | 9 | 2 |
| TLS-MUT | 0.36 | 63.5 | 9 | 2 |
| TLS-STEP-TOL | 0.67 | 63.0 | 9 | 2 |
| TLS-MUT-TOL | 0.23 | 61.5 | 9 | 2 |
| BASE-TLS-100K | 0.48 | 117.0 | 12 | 6 |
| TLS-STEP-100K | 0.46 | 113.0 | 11 | 6 |
| TLS-MUT-100K | 0.57 | 126.0 | 11 | 5 |

The gap does not move in one direction. TLS-STEP-TOL has the largest gap at 20,000 (0.67), but its
test ratio against TLS-STEP is a tie.

**Best-so-far training NMSE** (`anytime_ratios.csv`; median ratio against BASE-TLS, pairs
A/B/ties, at 10 %, 50 % and 100 % of the budget):

| arm | 10 % | 50 % | 100 % |
|---|---|---|---|
| TLS-STEP | 1.000 (22/7/31) | 0.999 (31/29/0) | 1.007 (27/33/0) |
| TLS-MUT | 1.000 (27/7/26) | 1.001 (28/32/0) | 1.032 (22/38/0) |
| TLS-STEP-TOL | 1.000 (18/11/31) | 1.003 (28/32/0) | 1.006 (28/32/0) |
| TLS-MUT-TOL | 1.000 (27/7/26) | 1.002 (26/34/0) | 1.017 (25/35/0) |
| TLS-STEP-100K | 0.999 (31/29/0) | 1.012 (28/32/0) | 0.993 (32/28/0) |
| TLS-MUT-100K | 1.001 (28/32/0) | 1.024 (22/38/0) | 0.987 (33/27/0) |

Early in the run (10 % of the budget), the move arms are lower in more pairs than BASE-TLS
(for example 27 against 7 for TLS-MUT), but the median ratio is 1.000. The lead is gone at 50 %.

## Dow (20,000, descriptive)

| arm | ratio against BASE-TLS | pairs |
|---|---|---|
| TLS-STEP | 0.995 | 6/4/0 |
| TLS-MUT | 0.996 | 5/5/0 |
| TLS-STEP-TOL | 0.970 | 7/3/0 |
| TLS-MUT-TOL | 0.982 | 6/4/0 |

## Run health

* 400 of 400 new runs ok, and all 130 partner pairs ok. No run has a test NMSE above 100.
* `round19`: 21.66 h, W 11. `round19b`: 21.17 h, W 11. Pod: cgroup limit 65,536 MB, 12 CPUs.
* New CPU: 10.1 (TLS-STEP), 9.7 (TLS-STEP-TOL), 10.4 (TLS-MUT), 10.2 (TLS-MUT-TOL), 132.5
  (TLS-STEP-100K) and 128.7 (TLS-MUT-100K) CPU-h without Dow, plus about 4 CPU-h on Dow. About
  306 CPU-h in total, inside the estimate of 300–390.
* **S0 failed because the server disk was full.** pytest: 86 failed, 11,035 passed, 15 skipped, 8
  errors. 83 of the 86 failures and all 8 errors say "No space left on device" on
  `/home/jovyan/MOSES`. The other 3: the toolchain-drift test (it also failed in round 18) and two
  round 18 bundle tests (their messages are cut; probably the same full disk). The reproducibility
  check passed (4 of 4). S0 is not a gate. The run logs have no disk error.
* The local re-run of the report (as in round 18) was not done: the partner runs of round 16 are
  not in these bundles. The numbers here come from the server report.

## Deviations from the plan

* Amendment A1 (before the round): the value-0 rule of both moves, and the mechanism check moved to
  local re-runs with `--gomea-log-best-genes 1`.
* The mechanism check is not done yet.

## Observations (agent reading, not tested)

* The moves change the constants of the deme best, but the deme best is only one program of the
  population. GOMEA then copies genes between programs. A better constant on one program may not
  spread before the deme ends (2 to 6 demes per run).
* The training error at the end does not fall. So the gap that the D1b probe found is not closed by
  small moves on the deme best only, or the LM gain is on programs that are not the final ones.
  Only the mechanism check can separate these two.

## Limits

* The partners ran in round 16, at another time; the CPU comparison has the noise of two rounds.
* The cap of 10 % and the trigger (new deme best only) are agent choices, not tuned. A larger share
  or moves on more programs were not tested.
* The tolerance arms ran at 20,000 only.
* The mechanism check (amendment A1) is not done.

## What the agent proposes (the user decides)

The pre-registered rule for "both arms tie" depends on the mechanism check. The agent proposes:

1. **Close backlog 15.4 as "no gain"**, with round 18 as support. Do not run the mechanism check:
   with ties on test and training error, it can only explain why, and it costs about 50 local runs.
2. Or **run the mechanism check** first (about 50 local runs at 20,000), if the reason matters for
   a later idea such as the larger start population (TLS-POP).
3. **TLS-POP** (the user's other idea in 15.4) is now less likely to help, because new values during
   the deme did not help. The agent does not propose it as the next round.

## User decisions

* (none yet)
