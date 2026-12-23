# Server round 26: an exact memo of standalone reductions (phase 1bw)

Status: approved by the user (2026-12-23: "yes, approve round 26 and push it"), before any run. The user asked to continue the reduct work on 2026-12-22, and only with a method that the MeTTa version can reuse.

## 1. Why

- Round 23 profiled BASE-TLS at 100K: the reduct rules used 40 % of the CPU (9-68 %). Round 24 made the evaluation faster and did not change the reduct, so the reduct share is now larger (about two thirds, an estimate).
- `reduce_distribute` and the work inside it used about half of the reduct time (round 23).
- A code map (2026-12-22) found that most reduct rules depend on their context (merges into the parent, factoring across siblings, the size check). A memo of "each child first" is not exact.
- One call is exact by construction: `reduce_distribute` makes a standalone copy of a subtree and reduces it from the root (`contin_rules.py:577`). The result depends only on the copy.

## 2. Origin of the ideas

| Idea | Origin |
|---|---|
| Work on the reduct (the second target of round 23) | agent (2026-12-15); the user asked to continue (2026-12-22) |
| Only a method that MeTTa can reuse | user (2026-12-22) |
| A memo of rules applied at the root of a standalone tree | agent (2026-12-22, from the code map) |
| Apply it at the inner call of `reduce_distribute` only | agent, after the prototype |

## 3. The change

One new option, `--reduct-memo {off,on}`. The default is `off` (the code of today). NOT A PORT: it has no C++ counterpart.

- **A generic combinator** `memoized(rule, capacity)` in `meta_rules.py`. It knows nothing about the domain.
  - It applies only when the rule is called at the root of a tree that has no assumptions. A rule that adds assumptions gives no stored entry.
  - Key: an exact pre-order key of the tree: for each node the vertex class, the exact value and the child count. A contin value is keyed on its raw bits (so `0.0` and `-0.0`, and NaN signs, stay apart). An argument is keyed on its signed index. A tree with an unknown payload type, or with `rand`, gives no key, and the call runs without the memo.
  - Value: a copy of the reduced tree. A hit copies the stored tree into the tree and keeps the root node.
  - An LRU store with 2,000 entries (about 5-25 MB). The store lives in the reducer, which is one object per process.
- **One place of use:** the inner `self._reduction(tr_copy)` call of `reduce_distribute`.
- **Counters:** hits, misses, calls without a key, evictions and key time. A run with a GOMEA log ends with one "reduct_memo" event; the runner summary copies it as `reduct_memo`.
- No change to the rules, their order, the search or the scorer.

## 4. Evidence before the run (prototype `48b69a4`, local, no search run)

Candidates: the real BASE-TLS representation of the 12 final programs of round 24 (6 datasets): 300 candidates near the exemplar (1-3 genes changed), 300 from the GOMEA initial sampler, 10-40 random ones.

- **Exact:** about 99,000 comparisons of the reduced program (string and exact key), memo on against memo off: 0 differences. A second check with a new seed (Con, 524 candidates): 0 differences.
- **Time of the continuous reducer, memo on / off** (paired, in one process):

| Dataset | Fresh memo | Full memo | Hit rate (fresh) |
|---|---|---|---|
| Air | 0.656 | 0.475 | 0.88 |
| Con | 0.676 | 0.458 | 0.82 |
| EnC | 0.677 | 0.503 | 0.83 |
| EnH | 0.724 | 0.509 | 0.78 |
| Tow | 0.597 | 0.565 | 0.84 |
| Yac | 0.707 | 0.525 | 0.78 |

- Even inside one reduction, 55-66 % of the inner calls hit, because the fixed-point loop repeats the same tries.
- The inner call is 42-58 % of the reducer time (light timers, memo off).
- 500-2,000 entries keep almost all of the gain.
- Limits: these candidates stay near the final programs. A real search drifts. Only the reducer was timed, not a whole run.

## 5. Arms

Both arms use the BASE-TLS-100K arm of `configs/gomea/phase1bk/sr-100K.json`, with `--contin-eval columns`: argv, 100,000 evaluations, 8,192 MB, 36,000 s, `anytime`, `clip_test_nmse`, `plain_nmse`.

| Arm | Extra argv | Datasets | Splits | Runs |
|---|---|---|---|---|
| MEMO-OFF | `--reduct-memo off` | Air, Con, EnC, EnH, Tow, Yac | 81, 86 | 12 |
| MEMO-ON | `--reduct-memo on` | the same | 81, 86 | 12 |

24 runs in one manifest, so that both arms run at the same time on the same machine. The manifest has `"order": "split-major"` (as round 25 after review finding R25-1), so the two runs of a pair start next to each other.

Code: the branch `build/round26`, on top of round 25 (`3333971`).

## 6. Checks and decision rule (fixed now)

1. **Identity (primary).** For each of the 12 pairs: the same evaluation count, final program string, and every log event and summary field except the times, paths and the "reduct_memo" counters. One difference is a failure: the option stays off and we find the cause.
2. **CPU (primary).** The ratio ON / OFF of `cpu_s` for each pair; the pooled value is the geometric mean over the 12 pairs. Descriptive, with fixed limits.
3. **Adoption proposal.** If all 12 pairs are identical, the pooled ratio is at most 0.90, and no dataset has a mean ratio above 1.00 (arithmetic mean of its two splits), the agent proposes `on` as the default. The user decides.
4. **Secondary.** The CPU ratio per dataset; the memo counters (hit rate, calls without a key, evictions); peak memory of both arms. A peak of ON more than 200 MB above OFF is reported as a finding.
5. **Free checks.** MEMO-OFF against round 24 COLS (`../gomea-results/phase1bu/phase1bu-sr`) and against round 25 LTB-COLS (`../gomea-results/phase1bv/phase1bv-sr`, splits 81 and 86) on the same dataset and split: the same evaluation count and final program. A check without the old runs gives "not available".

The report never prints NMSE. If the programs are identical, the errors are identical too.

## 7. Agent estimate (before any run)

- If the reduct is about two thirds of the CPU after columns and the reducer ratio is 0.5-0.7, the whole-run ratio is about 0.67-0.80. This is an estimate; the round measures it.
- Time: MEMO-OFF about 13 CPU-h (round 24 COLS), MEMO-ON about 10 CPU-h; total about 23 CPU-h. With 7 workers the phase takes about 3-4 h (the longest run is Tow, about 2.7 h); with S0 about 5-6 h.

## 8. Plan

- Plan `round26`, file `tools/server/plan26.json`, state folder `server-run26`, `"requires": ["plan-done:round25"]`.
- Steps: S0 (pytest with `tmp_in_state`, repro), then phase 1bw, then the report.
- Needs: the 6 datasets with splits 81 and 86, and 10 GB free on the results volume. No minimum for `/tmp` (it is 1 GB).
- The user starts it by hand after round 25.

## 9. Use in MeTTa later

- **It translates:** the combinator needs only an exact key of a tree and a store. In MeTTa a ground, quoted S-expression is the key, and a space is the store (metta-moses already keeps `&subtreeCache` this way for scores).
- **The place of the large gain does not exist in MeTTa yet:** metta-moses has no continuous reduct rules. When `reduce_distribute` is ported, the same memo fits at the same call.
- **Boolean and action rules in metta-moses:** the Boolean rules depend on the context (dominant and command sets), so only calls on a whole standalone tree qualify. The whole-candidate reduction is such a call: metta-moses keys it today by deme and instance (`&treeSpace`), and it could key it by the tree. Nobody has measured the reduct time in metta-moses, so the gain there is unknown.
