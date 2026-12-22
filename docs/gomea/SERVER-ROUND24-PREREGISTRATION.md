# Server round 24: column evaluation of regression programs (phase 1bu)

Status: approved by the user (2026-12-21), with the corrections F1 to F4 of the RV16 review, before any run. The user chose the work: "let's work only on the evaluation fix" (2026-12-21).

## 1. Why

- Round 23 profiled BASE-TLS at 100K (12 runs, 6 datasets). The evaluation of programs on the data rows uses 38 % of the CPU (23-57 %). With the code that makes the term columns it is 41 %.
- The interpreter walks the program tree again for each data row, in Python.
- The other target of round 23 (the reduct rules, 40 %) is not part of this round. The user decided this.

## 2. Origin of the ideas

| Idea | Origin |
|---|---|
| Speed per evaluation is the first next step | agent (2026-12-15), the user agreed |
| Work only on the evaluation fix | user (2026-12-21) |
| Evaluate each node on all rows at once (columns) | known method; the user made it the default scorer in metta-moses for Boolean programs (`5223b3e1`, PR 530, 2026-11-09) |
| Fallback to the row interpreter for each unusual case | agent |
| No cache of columns in this round | agent, after the prototype |

## 3. The change

One new option, `--contin-eval {rows,columns}`. The default is `rows` (the code of today, without a change). NOT A PORT: it has no C++ counterpart.

With `columns`, `contin_bscore` evaluates a program one node at a time. Each node gives one list with a value for each row. The rules are the rules of `contin_interpreter.contin_eval`, in the same order of operations:

| Node | Column rule |
|---|---|
| argument `$i` | the input column i |
| number | the number on each row; not finite: fallback |
| `+` | starts at 0.0, adds the children from left to right |
| `*` | starts at 1.0, multiplies from left to right; a row that is 0.0 keeps its value (the interpreter stops there, and the sign of zero is kept) |
| `/` | a row with x = 0.0 keeps x; else x / y; division by zero or a result that is not finite: fallback |
| `log`, `exp`, `sin` | the `math` function; an exception, or a result for which the interpreter raises: fallback |
| `+` or `*` with no child, `rand`, Boolean operators, conditions, all other vertices | fallback |
| a program deeper than 100 levels | fallback. Without this rule, only the row interpreter would give a recursion error. The deepest final program of round 23 has 10 levels |

**Fallback:** the program is evaluated again with the row interpreter of today. Thus each unusual case gives the result, or the error, of today. The fallback is safe: a column evaluates each child on each row, so it meets each error that the row interpreter meets. It can meet more errors (in a row where the interpreter stops early). Then the fallback gives the correct result.

`rand` must cause the fallback before any random number is drawn.

The option applies to the three paths of `contin_bscore`: the plain score, `_scaled_bscore` and the term columns of `_terms_bscore`. It applies only when all input columns are continuous. The input columns are made one time for each scorer.

### Not in this round

- No cache of columns. In the prototype, the uncached column evaluation removes 93-95 % of the evaluation time. A cache can remove only the last 5-7 %, and it uses memory.
- No change to the least squares (`fit_terms`), the reduct rules, or the search.
- No NumPy. The package has no runtime dependency.

## 4. Evidence before the run (agent, 2026-12-21, local, no search run)

A prototype evaluated the 12 final programs of round 23 on the local split 1 (same number of rows). All values were bit-identical.

| Dataset | Rows | Rows interpreter, ms | Columns, ms | Ratio |
|---|---|---|---|---|
| Air | 753 | 65-67 | 4.0 | 16-17x |
| Con | 516 | 32-34 | 1.9-2.1 | 16-17x |
| EnC | 384 | 19-27 | 1.2-1.7 | 16x |
| EnH | 384 | 21-25 | 1.1-1.5 | 16-18x |
| Tow | 2,501 | 170-225 | 8.4-10.9 | 20-21x |
| Yac | 154 | 2.3-6.5 | 0.1-0.4 | 15-16x |

Limits: these are final programs, not all the candidates of a search. They contain only `+`, `*` and `/`.

The table shows the evaluation only. The complete scoring of a program (`--linear-scaling terms`) also has the least squares, which does not change. The same 12 programs, with the built option (local split 1, best of 3):

| Dataset | Complete scoring, ratio |
|---|---|
| Air | 5.3-5.7x |
| Con | 3.4-3.7x |
| EnC | 3.1-3.8x |
| EnH | 3.8-4.5x |
| Tow | 2.7-2.9x |
| Yac | 8.8-12x |

The estimates of section 7 already include the least squares.

## 5. Arms

Both arms use the BASE-TLS-100K arm of `configs/gomea/phase1bk/sr-100K.json` without a change: argv, 100,000 evaluations, 8,192 MB, 36,000 s, `anytime`, `clip_test_nmse`, `plain_nmse`. Only the option is new.

| Arm | Extra argv | Datasets | Splits | Runs |
|---|---|---|---|---|
| ROWS | `--contin-eval rows` | Air, Con, EnC, EnH, Tow, Yac | 81, 86 | 12 |
| COLS | `--contin-eval columns` | the same | 81, 86 | 12 |

- 24 runs, in one manifest, so that both arms run at the same time on the same machine.
- Datasets: `../gomea-results/phase1f/datasets`, as rounds 16 and 23.

## 6. Checks and decision rule (fixed now)

1. **Identity (primary).** For each of the 12 pairs, COLS and ROWS must have the same evaluation count, final program string, and list of `best_improved` events (without the time fields and paths). One difference is a failure: the option stays off and we find the cause.
2. **CPU (primary).** The ratio COLS / ROWS of `cpu_s` for each pair. The pooled value is the geometric mean over the 12 pairs. No hypothesis test: the check is descriptive with a fixed limit.
3. **Adoption proposal.** If all 12 pairs are identical, the pooled ratio is at most 0.80, and no dataset has a mean ratio above 1.00 (the arithmetic mean of the ratios of its two splits), the agent proposes `columns` as the default for regression. The user decides.
4. **Secondary.** The CPU ratio per dataset; the number of scorer calls with columns and with fallback, and the cause of each fallback; peak memory of both arms.
5. **Free check.** ROWS against the runs of round 23 on the same dataset and split: the same evaluation count and final program.

The report never prints NMSE. If the programs are identical, the errors are identical too.

## 7. Agent estimate (before any run)

The CPU ratio from the round 23 shares and the prototype ratio:

| Dataset | Limit (evaluation costs nothing) | Expected speed-up | Expected CPU ratio |
|---|---|---|---|
| Air | 2.0x | 1.9x | 0.52 |
| Con | 1.7x | 1.6x | 0.62 |
| EnC | 1.6x | 1.5x | 0.66 |
| EnH | 1.6x | 1.5x | 0.65 |
| Tow | 2.5x | 2.3x | 0.43 |
| Yac | 1.3x | 1.3x | 0.78 |

Pooled ratio: about 0.60. Time: about 40 CPU-h (the CPU times of round 23). With 7 workers the phase takes about 9 h; S0 took 1.6 h in round 23. Total: about 10-11 h of wall time.

## 8. Plan

- Plan `round24`, file `tools/server/plan24.json`, state folder `server-run24`, `"requires": ["plan-done:round23"]`.
- Steps: S0 (pytest with `tmp_in_state`, repro), then phase 1bu, then the report `tools/gomea/round24_columns_report.py`.
- Needs: the 6 datasets with splits 81 and 86, and 10 GB free on the results volume. No minimum for `/tmp` (it is 1 GB).
- The user starts it by hand.

## 9. Use in MeTTa later

- **It translates:** the method (evaluate each node on the full column, walk the tree one time). It depends on no Python feature. metta-moses already does it for Boolean programs (`scoring/fitness.metta` at `e86219ca`: `rewriteTree`, `evalSubtree`, `zipWithN`). A continuous version needs the operators of section 3 and the same rules for zero and for errors.
- **It does not translate:** the ratio of 15-21x. That ratio is the cost of the Python tree walk for each row. In PeTTa, `zipWithN` still reduces one clause for each row. We have no speed measurement of the MeTTa scorer.
- **Different choice:** the MeTTa scorer also caches each sub-term (`lib_memo`). Here the cache is not necessary, because the column operation is cheap.

## 10. Result and decision

Server round 24 ran all 24 runs (12 ROWS/COLS pairs, BASE-TLS argv, 100,000 evaluations).

| Check (section 6) | Result |
|---|---|
| Identity | 12 of 12 pairs identical: all events and all summary fields except the times |
| CPU ratio COLS / ROWS, pooled (geometric mean of 12 pairs) | 0.601 |
| CPU ratio by dataset (arithmetic mean of 2 splits) | Air 0.513, Con 0.612, EnC 0.660, EnH 0.649, Tow 0.454, Yac 0.772 |
| Fallback | 0.0-0.8 % of the scorer calls; almost all are division by zero |
| Peak memory | the same in the two arms, within 45 MB |
| Free check | ROWS is the same as round 23 on 12 of 12 runs |

All the conditions of the adoption proposal (section 6, item 3) are true.

**Decision.** The agent proposed `columns` as the default for regression. The user approved it on 2026-12-22. The option now has the values `{auto, rows, columns}` and the default `auto`: columns for table regression (`contin_bscore`), rows for all other problems. `--contin-eval rows` gives the old path. A default regression run with `--gomea-log` now writes the "contin_eval" event, and the runner summary has the `contin_eval` field. See `docs/gomea/USAGE.md`, section "Column evaluation".

**Origin of the idea:** agent (the profile of round 23).
