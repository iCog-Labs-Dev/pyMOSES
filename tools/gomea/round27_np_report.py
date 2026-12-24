"""Server round 27 (phase 1bx): the round report of NP-COLS (`--gomea-fos np`) against RT-COLS
(`--gomea-fos rt`), both with `--contin-eval columns` (SERVER-ROUND27-PREREGISTRATION.md,
sections 5 and 6).

    .venv/bin/python tools/gomea/round27_np_report.py --results ../gomea-results --out OUT

The standard phase report (`phase_report.py`, run by `phase_run.sh` with
`configs/gomea/phase1bx/spec.json`) gives the contrasts P (CPU), S (test NMSE, training NMSE,
program size) and D (these four metrics per dataset). This script gives the rest of sections 5
and 6. It reads:

* the runs of RESULTS/phase1bx/phase1bx-sr: from each summary.json the keys in `SUMMARY_KEYS`,
  and from each events.jsonl the "end" events of the last attempt (round 25, `end_events`: the
  log appends, so a run that started again after a stop has the events of each attempt) and
  the number of attempts (`attempts`);
* the verdicts of P and S from the standard report, RESULTS/phase1bx/report-stage1
  (verdict.json and contrasts.csv);
* for the free checks, the runs of round 25 (RESULTS/phase1bv/phase1bv-sr).

A pair is NP-COLS (A) and RT-COLS (B) on the same dataset and split (60 pairs). A run "fails"
when it is missing or its status is not "ok".

1. The deme family M (section 5; `evals_per_deme`, `deme_contrast`). It has no part in the
   decision.
   * Deme i of a run is the i-th "end" event with evaluations (`ledger.requests` > 0) of the
     last attempt. Its evaluations are `ledger.requests` of that "end" event. The CPU and the
     final program also come from the last attempt.
   * The attempts of a run are the "invocation_start" events of deme 1 in its log
     (`attempts`). With one attempt, `summary.demes` counts the same demes, and the code checks
     that `summary.demes.requests[i]` equals the evaluations of deme i. A run with a mismatch
     (another value, or another number of demes) gets no value. The report lists each mismatch.
   * With more than one attempt (the server started the run again), `summary.demes` counts the
     demes of all attempts, so there is no check. The run gets its value from the last attempt.
     Its record says `attempts` > 1. The report counts and lists these runs ("restarted"). They
     are not mismatches.
   * A deme ends on its own when the `termination_reason` of its "end" event is not
     "global_budget". The evaluations per deme of a run are the arithmetic mean of the
     evaluations of the demes that end on their own.
   * When no deme of a run ends on its own, the value is the mean of the evaluations of all its
     demes: with one deme, the evaluations of that deme (a lower bound). The report counts these
     runs ("fallback").
   * A pair with a failed run is left out of M, and so is a pair with a run without a value (no
     `demes` record, no log, a mismatch, or a last attempt without a deme). The report counts
     both.
   * The test: the paired Wilcoxon signed-rank test on log(A / B), two-sided, with a Holm family
     of its own (this one contrast). The p value and the rule are those of the pooled contrasts
     of the standard report (`phase_report.wilcoxon_signed_rank`, `phase_report._decide_pooled`,
     ALPHA = 0.025). The ratio is exp(median log(A / B)). "A larger": Holm p < ALPHA and a ratio
     >= 1 / 0.9 (1.111). "A smaller": Holm p < ALPHA and a ratio <= 0.9. Else "tie". Without
     pairs the verdict is "not available".
2. The CPU ratio A / B of `cpu_s` for each pair with two "ok" runs. The geometric mean, pooled
   and per dataset, with a 95 % percentile bootstrap interval: `N_BOOT` resamples of the pairs
   (with replacement), the seed `SEED` (round 25, `geo_mean_ci`).
3. Descriptive D (no verdict):
   * for each dataset and pooled, the five metrics `METRICS` (CPU, test NMSE, training NMSE,
     program size, evaluations per deme): the median of each arm and the ratio exp(median
     log(A / B)) over the pairs with two values. The program size is the node count plus
     `n_terms`, as the standard report with the spec key "size_terms" (`phase_report._size`);
   * for each arm, pooled and per dataset: demes per run (the "end" events with
     `ledger.requests` > 0), generations per deme, the linkage time (the sum of
     `timings.linkage_s` over the "end" events of a run) and its share of `cpu_s`, the peak
     memory (`ru_maxrss_kb`), the train-test gap (test NMSE minus training NMSE,
     `phase_report._gap`), the median evaluations per deme, the fallback runs and the end
     reasons of the demes.
4. The free checks of section 6 (no verdict). A run is "not available" when the old or the new
   run is missing or not "ok":
     r25-rt   RT-COLS against RT-COLS of round 25, the 60 runs: "same" or "different" by
              `n_evals` and `final_program`; the geometric mean of the CPU ratio new / old.
     r25-ltb  NP-COLS against LTB-COLS of round 25, the 60 pairs: the ratios new / old of the
              CPU, the test NMSE, the program size and the evaluations per deme, each with its
              geometric mean. These pairs come from two rounds.
5. The outcome (`outcome`): the row of the table in section 5 that the verdicts of P and of the
   S test NMSE contrast select. Without these verdicts the outcome is "not available".

Outputs in OUT: pairs.csv, cpu_ratio.csv, metrics.csv, arms.csv, demes.csv (M), free_check.csv,
report.md and verdict.json (the plan's record).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_report  # noqa: E402  (the statistics of the standard report)
from round24_columns_report import _parse_line  # noqa: E402  (a line that a stop cut)
from round25_rt_report import (  # noqa: E402  (the helpers of round 25)
    _f,
    _float,
    _int,
    _med,
    _num,
    _table,
    _write_csv,
    cpu_ratio,
    end_events,
    geo_mean_ci,
    is_ok,
)

PHASE = "1bx"
RUNS = Path("phase1bx") / "phase1bx-sr" / "runs"
STANDARD = Path("phase1bx") / "report-stage1"
DATASETS = ("Air", "Con", "EnC", "EnH", "Tow", "Yac")
SPLITS = tuple(range(81, 91))
ARM_A, ARM_B = "NP-COLS", "RT-COLS"
ARMS = (ARM_A, ARM_B)
# the contrast names of configs/gomea/phase1bx/spec.json
P_NAME = "np-vs-rt-cpu"
S_NAMES = ("np-vs-rt-test", "np-vs-rt-train", "np-vs-rt-size")
M_NAME = "np-vs-rt-evals-per-deme"
# the words of M for the verdicts of phase_report._decide_pooled (lower is "A better")
M_WORDS = {"A better": "A smaller", "A worse": "A larger", "tie": "tie"}
GLOBAL_BUDGET = "global_budget"
# the free checks of section 6: name, new arm, old runs, old arm
OLD_RUNS = Path("phase1bv") / "phase1bv-sr" / "runs"
FREE_CHECKS = (("r25-rt", ARM_B, OLD_RUNS, "RT-COLS"), ("r25-ltb", ARM_A, OLD_RUNS, "LTB-COLS"))
SUMMARY_KEYS = ("run_id", "task", "arm", "seed", "status", "n_evals", "cpu_s", "wall_s",
                "ru_maxrss_kb", "final_program", "test_nmse", "train_nmse", "terms", "demes")
# the five metrics of D (section 5): name -> the key of `run_facts`
METRICS = {"cpu_s": "cpu_s", "test_nmse": "test_nmse", "train_nmse": "train_nmse",
           "program_size": "size", "evals_per_deme": "evals_per_deme"}
# the ratios new / old of the free check r25-ltb
FREE_RATIOS = ("cpu_s", "test_nmse", "program_size", "evals_per_deme")
N_BOOT = 10_000
SEED = 27
# section 5: (P verdict, S test NMSE verdicts or None for "any") -> (row, proposal)
OUTCOMES = (
    ("A better", ("tie", "A better"), 1, "NP as the FOS of BASE-TLS. The user decides."),
    ("A better", ("A worse",), 2,
     "RT as the FOS of BASE-TLS: NP uses less CPU, but its test NMSE is worse. The user decides."),
    ("tie", ("A better",), 3,
     "NP as the FOS of BASE-TLS: the same CPU and a better test NMSE. The user decides."),
    ("tie", ("tie", "A worse"), 4, "RT as the FOS of BASE-TLS: a tie gives RT. The user decides."),
    ("A worse", None, 5, "RT as the FOS of BASE-TLS: NP uses more CPU. The user decides."),
)


# ---- the runs


def load_summary(run_dir: Path) -> dict | None:
    """The summary of a run with only `SUMMARY_KEYS`, or None when it is missing or unreadable."""
    try:
        raw = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    return {k: raw[k] for k in SUMMARY_KEYS if k in raw} if isinstance(raw, dict) else None


def _requests(e: dict) -> int:
    v = (e.get("ledger") or {}).get("requests")
    return v if isinstance(v, int) and not isinstance(v, bool) else 0


def attempts(log: Path) -> int | None:
    """The number of attempts in a GOMEA log: its "invocation_start" events of deme 1, read as
    `end_events` reads them (`_parse_line`, so the same attempts). None without a log."""
    try:
        text = log.read_text()
    except OSError:
        return None
    n = 0
    for line in text.splitlines():
        if '"invocation_start"' not in line:
            continue
        ev, _clean = _parse_line(line)
        if isinstance(ev, dict) and ev.get("type") == "invocation_start" \
                and str(ev.get("deme_id")) == "1":
            n += 1
    return n


def evals_per_deme(summary: dict, ends: list[dict] | None, n_attempts: int | None = None) -> dict:
    """The evaluations per deme of one run (section 5; see the module docstring, item 1).

    `ends` are the "end" events of the last attempt and `n_attempts` the attempts of the log
    (None: not known, the code then checks as for one attempt).
    {"value": float or None, "fallback": bool, "own": n, "demes": n, "mismatch": bool,
    "why": str or None}: `own` counts the demes that end on their own; `mismatch` is true when
    demes.requests and the log of a run with one attempt do not agree; `why` says why there is
    no value."""
    out = {"value": None, "fallback": False, "own": None, "demes": None, "mismatch": False,
           "why": None}
    req = (summary.get("demes") or {}).get("requests")
    if not isinstance(req, list) or not req or not all(
            isinstance(x, int) and not isinstance(x, bool) for x in req):
        return {**out, "why": "no demes.requests in the summary"}
    if ends is None:
        return {**out, "why": "no events.jsonl"}
    real = [e for e in ends if _requests(e) > 0]
    if n_attempts is not None and n_attempts > 1:
        # summary.demes counts the demes of all attempts: no check against the last attempt
        if not real:
            return {**out, "why": f"the last of {n_attempts} attempts has no end events with "
                                  "evaluations"}
    elif len(real) != len(req):
        return {**out, "mismatch": True,
                "why": f"demes.requests has {len(req)} demes, the log has {len(real)} end "
                       "events with evaluations"}
    else:
        bad = [f"deme {i + 1}: {r} in demes.requests, {_requests(e)} in the log"
               for i, (r, e) in enumerate(zip(req, real, strict=True)) if r != _requests(e)]
        if bad:
            return {**out, "mismatch": True, "why": "; ".join(bad)}
    req = [_requests(e) for e in real]  # the evaluations of the demes of the last attempt
    own = [r for r, e in zip(req, real, strict=True)
           if e.get("termination_reason") != GLOBAL_BUDGET]
    use = own or req
    return {**out, "value": math.fsum(use) / len(use), "fallback": not own, "own": len(own),
            "demes": len(req)}


def run_facts(run_dir: Path) -> dict | None:
    """The summary keys of one run, plus `attempts` (the attempts of its log, None without a
    log), `size`, `gap`, `evals_per_deme` (with `epd`, the record of `evals_per_deme`), `demes`,
    `generations` (one per deme), `reasons` (the end reasons of the demes), `linkage_s`,
    `linkage_share` and `peak_mb`; None without a summary."""
    s = load_summary(run_dir)
    if s is None:
        return None
    ends = end_events(run_dir / "events.jsonl")
    n_attempts = attempts(run_dir / "events.jsonl")
    ok = is_ok(s)
    epd = evals_per_deme(s, ends, n_attempts)
    out = {**s, "attempts": n_attempts,
           "size": phase_report._size({**s, "_size_terms": True}) if ok else None,
           "gap": phase_report._gap(s) if ok else None, "epd": epd,
           "evals_per_deme": epd["value"] if ok else None,
           "demes": None, "generations": [], "reasons": Counter(), "linkage_s": None,
           "linkage_share": None,
           "peak_mb": None if _num(s.get("ru_maxrss_kb")) is None else s["ru_maxrss_kb"] / 1024}
    if ends is not None:
        real = [e for e in ends if _requests(e) > 0]
        out["demes"] = len(real)
        out["generations"] = [g for g in (_num(e.get("generations")) for e in real)
                              if g is not None]
        out["reasons"] = Counter(str(e.get("termination_reason")) for e in real)
        out["linkage_s"] = math.fsum(_num((e.get("timings") or {}).get("linkage_s")) or 0.0
                                     for e in ends)
        cpu = _num(s.get("cpu_s"))
        out["linkage_share"] = out["linkage_s"] / cpu if cpu else None
    return out


# ---- the numbers


def ci(ratios: list[float]) -> dict:
    """The geometric mean and its 95 % bootstrap interval with `N_BOOT` and `SEED`."""
    return geo_mean_ci(ratios, N_BOOT, SEED)


def _pos(x) -> float | None:
    x = _num(x)
    return x if x is not None and x > 0 else None


def ratio(a: dict | None, b: dict | None, key: str) -> float | None:
    """A / B of `key` of `run_facts`, for two "ok" runs with positive values."""
    if not is_ok(a) or not is_ok(b):
        return None
    x, y = _pos(a.get(key)), _pos(b.get(key))
    return x / y if x and y else None


def deme_contrast(log_ratios: list[float]) -> dict:
    """The M contrast on the log ratios log(A / B) of its pairs: the p value and the verdict rule
    of the pooled contrasts of the standard report (`phase_report`), with the words of M."""
    r = list(log_ratios)
    row = {"contrast": M_NAME, "pairs": len(r), "a_larger": sum(x > 0 for x in r),
           "ties": sum(x == 0 for x in r), "a_smaller": sum(x < 0 for x in r),
           "median_log_ratio": None, "ratio": None, "p": None, "p_holm": None,
           "verdict": "not available"}
    if not r:
        return row
    med = statistics.median(r)
    row.update(median_log_ratio=med, ratio=math.exp(med),
               p=phase_report.wilcoxon_signed_rank(r)[1] if any(r) else 1.0)
    phase_report._decide_pooled([row])  # sets p_holm (Holm over this one contrast) and verdict
    row["verdict"] = M_WORDS[row["verdict"]]
    return row


def deme_family(runs: dict) -> tuple[dict, list[dict]]:
    """The M row (with the counts of the pairs left out and of the fallback runs) and one row
    per pair."""
    rows, logs = [], []
    failed = no_value = 0
    for ds in DATASETS:
        for s in SPLITS:
            a, b = runs[ARM_A, ds, s], runs[ARM_B, ds, s]
            row = {"dataset": ds, "split": s, "a": None, "b": None, "log_ratio": None,
                   "state": "in"}
            if not is_ok(a) or not is_ok(b):
                row["state"] = "left out: a failed run"
                failed += 1
            elif a["evals_per_deme"] is None or b["evals_per_deme"] is None:
                row["state"] = "left out: no value"
                no_value += 1
            else:
                row.update(a=a["evals_per_deme"], b=b["evals_per_deme"])
                row["log_ratio"] = math.log(row["a"] / row["b"])
                logs.append(row["log_ratio"])
            rows.append(row)
    m = deme_contrast(logs)
    m.update(left_out_failed=failed, left_out_no_value=no_value,
             median_a=_med(r["a"] for r in rows), median_b=_med(r["b"] for r in rows),
             fallback_runs={arm: sum(1 for (x, _d, _s), r in runs.items()
                                     if x == arm and is_ok(r) and r["epd"]["fallback"])
                            for arm in ARMS},
             restarted_runs={arm: sum(1 for (x, _d, _s), r in runs.items()
                                      if x == arm and restarted(r))
                             for arm in ARMS})
    return m, rows


def restarted(r: dict | None) -> bool:
    """True for a run whose log has more than one attempt (the server started it again)."""
    return r is not None and (r["attempts"] or 0) > 1


def metric_rows(runs: dict) -> list[dict]:
    """D: for each dataset and pooled, and each of the five metrics, the medians of A and B and
    the ratio exp(median log(A / B)) over the pairs with two values."""
    out = []
    for label, dss in (("pooled", DATASETS), *((d, (d,)) for d in DATASETS)):
        for metric, key in METRICS.items():
            pairs = [(runs[ARM_A, d, s], runs[ARM_B, d, s]) for d in dss for s in SPLITS]
            r = [math.log(x) for x in (ratio(a, b, key) for a, b in pairs) if x is not None]
            have = [(a, b) for a, b in pairs if ratio(a, b, key) is not None]
            med = statistics.median(r) if r else None
            out.append({"dataset": label, "metric": metric, "pairs": len(r),
                        "median_a": _med(a[key] for a, _b in have),
                        "median_b": _med(b[key] for _a, b in have),
                        "ratio": None if med is None else math.exp(med),
                        "a_lower": sum(x < 0 for x in r), "ties": sum(x == 0 for x in r),
                        "b_lower": sum(x > 0 for x in r)})
    return out


def arm_row(label: str, arm: str, runs: list[dict | None]) -> dict:
    """One row of arms.csv: the runs of one arm on one dataset (or pooled)."""
    have = [r for r in runs if r is not None]
    ok = [r for r in have if is_ok(r)]
    cpu = [_num(r.get("cpu_s")) for r in ok]
    link = [r["linkage_s"] for r in ok if r["linkage_s"] is not None]
    cpu_l = [_num(r.get("cpu_s")) or 0.0 for r in ok if r["linkage_s"] is not None]
    gens = [g for r in ok for g in r["generations"]]
    peaks = [r["peak_mb"] for r in have if r["peak_mb"] is not None]
    reasons = sum((r["reasons"] for r in ok), Counter())
    n_demes = sum(reasons.values())
    return {"dataset": label, "arm": arm, "runs": len(have), "ok": len(ok),
            "cpu_h": math.fsum(c for c in cpu if c is not None) / 3600 if ok else None,
            "median_cpu_s": _med(cpu),
            "median_demes": _med(r["demes"] for r in ok),
            "median_evals_per_deme": _med(r["evals_per_deme"] for r in ok),
            "fallback_runs": sum(r["epd"]["fallback"] for r in ok),
            "median_generations_per_deme": _med(gens),
            "mean_generations_per_deme": math.fsum(gens) / len(gens) if gens else None,
            "median_linkage_s": _med(link),
            "linkage_share": math.fsum(link) / math.fsum(cpu_l) if link and math.fsum(cpu_l)
            else None,
            "max_linkage_share": max((r["linkage_share"] for r in ok
                                      if r["linkage_share"] is not None), default=None),
            "median_peak_mb": _med(peaks), "max_peak_mb": max(peaks, default=None),
            "median_train_test_gap": _med(r["gap"] for r in ok),
            "deme_end_reasons": " ".join(f"{k}={v}" for k, v in sorted(reasons.items())),
            "global_budget_share": reasons[GLOBAL_BUDGET] / n_demes if n_demes else None}


def free_check(results: Path, runs: dict, check: tuple) -> tuple[list[dict], dict]:
    """One free check: its rows and its summary (counts, and the geometric means of the ratios
    new / old)."""
    name, arm, old_runs, old_arm = check
    keys = ("cpu_s",) if name == "r25-rt" else FREE_RATIOS
    rows = []
    for ds in DATASETS:
        for split in SPLITS:
            new = runs.get((arm, ds, split))
            old = run_facts(results / old_runs / f"{ds}__{old_arm}__s{split}")
            row = {"check": name, "dataset": ds, "split": split,
                   "new_status": (new or {}).get("status"), "old_status": (old or {}).get("status"),
                   "state": "not available", "differs": "",
                   **{f"{k}_ratio_new_old": None for k in FREE_RATIOS}}
            if is_ok(new) and is_ok(old):
                row.update({f"{k}_ratio_new_old": ratio(new, old, METRICS[k]) for k in keys})
                if name == "r25-rt":
                    d = [k for k in ("n_evals", "final_program")
                         if json.dumps(new.get(k)) != json.dumps(old.get(k))]
                    row.update(state="different" if d else "same", differs=" ".join(d))
                else:
                    row["state"] = "compared"
            rows.append(row)
    states = ("same", "different", "not available") if name == "r25-rt" else (
        "compared", "not available")
    counts = {s: sum(r["state"] == s for r in rows) for s in states}
    summary = {"runs": len(rows), **counts, "new_arm": arm, "old_runs": str(old_runs),
               "old_arm": old_arm, "folder_found": (results / old_runs).is_dir(),
               "ratio_new_old": {k: ci([r[f"{k}_ratio_new_old"] for r in rows
                                        if r[f"{k}_ratio_new_old"] is not None])
                                 for k in keys},
               "text": ", ".join(f"{v} {k}" for k, v in counts.items())}
    return rows, summary


# ---- the standard report and the outcome


def standard_verdicts(results: Path) -> dict:
    """{contrast name: {"verdict", "ratio", "p_holm", "pairs"}} of the pooled P and S rows of the
    standard report; an empty dict when it is missing."""
    d = results / STANDARD
    try:
        verdict = json.loads((d / "verdict.json").read_text())
    except (OSError, ValueError):
        return {}
    rows = {}
    try:
        with (d / "contrasts.csv").open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("problem") == "pooled" and r.get("family") in ("primary", "secondary"):
                    rows[r.get("contrast")] = r
    except OSError:
        pass
    out = {}
    for name in (P_NAME, *S_NAMES):
        v = verdict.get(f"pooled:{name}")
        if v is None:
            continue
        r = rows.get(name, {})
        out[name] = {"verdict": v, "ratio": _float(r.get("ratio")),
                     "p_holm": _float(r.get("p_holm")), "pairs": _int(r.get("pairs"))}
    return out


def outcome(p: str | None, s_test: str | None) -> dict:
    """The row of the table in section 5 for the verdict of P and the S test NMSE verdict."""
    for pv, sv, row, text in OUTCOMES:
        if p == pv and (sv is None or s_test in sv):
            return {"row": row, "p": p, "s_test": s_test, "proposal": text}
    why = ("the standard report has no verdict for P" if p is None else
           "the standard report has no verdict for the S test NMSE contrast" if s_test is None
           else f"unknown verdicts P {p!r}, S test {s_test!r}")
    return {"row": None, "p": p, "s_test": s_test, "proposal": f"not available: {why}"}


# ---- the output


PAIR_FIELDS = ["dataset", "split", "np_status", "rt_status", "np_cpu_s", "rt_cpu_s",
               "cpu_ratio", "np_evals_per_deme", "rt_evals_per_deme", "evals_per_deme_ratio",
               "m_state", "np_demes", "rt_demes", "np_linkage_s", "rt_linkage_s", "np_peak_mb",
               "rt_peak_mb"]
RATIO_FIELDS = ["dataset", "pairs", "geo_mean", "ci_low", "ci_high"]
METRIC_FIELDS = ["dataset", "metric", "pairs", "median_a", "median_b", "ratio", "a_lower",
                 "ties", "b_lower"]
M_FIELDS = ["contrast", "pairs", "left_out_failed", "left_out_no_value", "median_a",
            "median_b", "median_log_ratio", "ratio", "a_larger", "ties", "a_smaller", "p",
            "p_holm", "verdict"]
ARM_FIELDS = ["dataset", "arm", "runs", "ok", "cpu_h", "median_cpu_s", "median_demes",
              "median_evals_per_deme", "fallback_runs", "median_generations_per_deme",
              "mean_generations_per_deme", "median_linkage_s", "linkage_share",
              "max_linkage_share", "median_peak_mb", "max_peak_mb", "median_train_test_gap",
              "global_budget_share", "deme_end_reasons"]
FREE_FIELDS = ["check", "dataset", "split", "new_status", "old_status", "state", "differs",
               *(f"{k}_ratio_new_old" for k in FREE_RATIOS)]


def _p(x) -> str:
    return "-" if x is None else f"{x:.3g}"


def _free_text(name: str, v: dict) -> str:
    means = "; ".join(f"{k} {_f(c['geo_mean'])} over {c['pairs']} pairs"
                      for k, c in v["ratio_new_old"].items())
    return (f"- {name} ({v['new_arm']} against {v['old_arm']} in {v['old_runs']}): {v['text']}. "
            f"Ratio new / old (geometric mean): {means}.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 27 report: NP-COLS against RT-COLS.")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    runs = {(arm, ds, s): run_facts(results / RUNS / f"{ds}__{arm}__s{s}")
            for arm in ARMS for ds in DATASETS for s in SPLITS}
    if all(r is None for r in runs.values()):
        print(f"no {ARM_A} and no {ARM_B} runs under {results / RUNS}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    m_row, m_pairs = deme_family(runs)
    m_state = {(r["dataset"], r["split"]): r["state"] for r in m_pairs}
    mismatches = [f"{ds} s{s} {arm}: {r['epd']['why']}" for (arm, ds, s), r in runs.items()
                  if r is not None and r["epd"]["mismatch"]]
    restarts = [f"{ds} s{s} {arm}: {r['attempts']} attempts, status {r.get('status')}"
                for (arm, ds, s), r in runs.items() if restarted(r)]
    pair_rows, notes = [], []
    for ds in DATASETS:
        for s in SPLITS:
            x, y = runs[ARM_A, ds, s], runs[ARM_B, ds, s]
            r = cpu_ratio(x, y)
            pair_rows.append({
                "dataset": ds, "split": s,
                "np_status": (x or {}).get("status", "missing"),
                "rt_status": (y or {}).get("status", "missing"),
                "np_cpu_s": (x or {}).get("cpu_s"), "rt_cpu_s": (y or {}).get("cpu_s"),
                "cpu_ratio": r,
                "np_evals_per_deme": (x or {}).get("evals_per_deme"),
                "rt_evals_per_deme": (y or {}).get("evals_per_deme"),
                "evals_per_deme_ratio": ratio(x, y, "evals_per_deme"),
                "m_state": m_state[ds, s],
                "np_demes": (x or {}).get("demes"), "rt_demes": (y or {}).get("demes"),
                "np_linkage_s": (x or {}).get("linkage_s"),
                "rt_linkage_s": (y or {}).get("linkage_s"),
                "np_peak_mb": (x or {}).get("peak_mb"), "rt_peak_mb": (y or {}).get("peak_mb")})
            if r is None:
                notes.append(f"{ds} s{s}: no CPU ratio ({ARM_A} "
                             f"{(x or {}).get('status', 'missing')}, {ARM_B} "
                             f"{(y or {}).get('status', 'missing')})")
            for arm, z in ((ARM_A, x), (ARM_B, y)):
                if z is None:
                    continue
                if z["demes"] is None:
                    notes.append(f"{ds} s{s}: {arm} has no events.jsonl")
                if is_ok(z) and z["epd"]["why"]:
                    notes.append(f"{ds} s{s}: {arm} has no evaluations per deme "
                                 f"({z['epd']['why']})")
                elif is_ok(z) and z["epd"]["fallback"]:
                    notes.append(f"{ds} s{s}: {arm}: no deme ends on its own; the value is the "
                                 f"mean of its {z['epd']['demes']} deme(s), a lower bound")

    ratio_rows = [{"dataset": "pooled",
                   **ci([r["cpu_ratio"] for r in pair_rows if r["cpu_ratio"] is not None])}]
    ratio_rows += [{"dataset": ds,
                    **ci([r["cpu_ratio"] for r in pair_rows
                          if r["dataset"] == ds and r["cpu_ratio"] is not None])}
                   for ds in DATASETS]
    metrics = metric_rows(runs)
    arm_rows = [arm_row(label, arm, [runs[arm, d, s] for d in dss for s in SPLITS])
                for label, dss in (("pooled", DATASETS), *((d, (d,)) for d in DATASETS))
                for arm in ARMS]
    free_rows, free = [], {}
    for check in FREE_CHECKS:
        rows, summary = free_check(results, runs, check)
        free_rows += rows
        free[check[0]] = summary
        if not summary["folder_found"]:
            notes.append(f"free check {check[0]}: {check[2]} is not in the results folder")

    std = standard_verdicts(results)
    if not std:
        notes.append(f"no standard report verdicts in {STANDARD}")
    res = outcome((std.get(P_NAME) or {}).get("verdict"),
                  (std.get(S_NAMES[0]) or {}).get("verdict"))

    for name, rows, fields in (("pairs", pair_rows, PAIR_FIELDS),
                               ("cpu_ratio", ratio_rows, RATIO_FIELDS),
                               ("metrics", metrics, METRIC_FIELDS),
                               ("demes", [m_row], M_FIELDS),
                               ("arms", arm_rows, ARM_FIELDS),
                               ("free_check", free_rows, FREE_FIELDS)):
        _write_csv(out / f"{name}.csv", rows, fields)

    pooled = ratio_rows[0]
    record = {"phase": PHASE, "a": ARM_A, "b": ARM_B,
              "runs": {arm: sum(runs[arm, d, s] is not None for d in DATASETS for s in SPLITS)
                       for arm in ARMS},
              "pairs": len(pair_rows), "pairs_with_cpu_ratio": pooled["pairs"],
              "outcome": res, "standard_report": std,
              "deme_family": {k: m_row[k] for k in (*M_FIELDS, "fallback_runs",
                                                    "restarted_runs")},
              "alpha": phase_report.ALPHA, "ledger_mismatches": mismatches,
              "restarted_runs": restarts,
              "cpu_ratio": {r["dataset"]: {k: r[k] for k in RATIO_FIELDS[1:]}
                            for r in ratio_rows},
              "bootstrap": {"resamples": N_BOOT, "seed": SEED, "level": 0.95},
              "free_check": free, "notes": notes}
    (out / "verdict.json").write_text(json.dumps(record, indent=2) + "\n")

    std_rows = [{"contrast": n, **std[n]} for n in (P_NAME, *S_NAMES) if n in std]
    fb, rs = m_row["fallback_runs"], m_row["restarted_runs"]
    checked = " with one attempt" if restarts else ""
    md = ["# Round 27: NP-COLS against RT-COLS (phase 1bx)", "",
          f"**Outcome: row {_f(res['row'])} of section 5.** P (CPU): {_f(res['p'])}; "
          f"S test NMSE: {_f(res['s_test'])}. {res['proposal']}", "",
          "The proposal replaces LT-B in BASE-TLS for the next rounds (a change of the configs "
          "only). The CLI default does not change.", "",
          f"**Deme family M (evaluations per deme, no part in the decision): "
          f"{m_row['verdict']}.** Ratio {ARM_A} / {ARM_B} (exp of the median log ratio): "
          f"{_f(m_row['ratio'])}, Holm p {_p(m_row['p_holm'])}, over {m_row['pairs']} pairs "
          f"({m_row['left_out_failed']} left out for a failed run, "
          f"{m_row['left_out_no_value']} for a run without a value).", "",
          f"CPU ratio {ARM_A} / {ARM_B} (geometric mean, pooled): {_f(pooled['geo_mean'])} "
          f"(95 % bootstrap interval {_f(pooled['ci_low'])}-{_f(pooled['ci_high'])}) over "
          f"{pooled['pairs']} pairs.", "",
          "## Standard report (P and S)", "",
          *(_table(std_rows, ["contrast", "verdict", "ratio", "p_holm", "pairs"]) if std_rows
            else [f"Not available: no verdicts in {STANDARD}.", ""]),
          "## Deme family M: evaluations per deme", "",
          "The mean of the evaluations of the demes that end on their own (not "
          f"\"{GLOBAL_BUDGET}\"). Its own Holm family, alpha {phase_report.ALPHA}.", "",
          *_table([m_row], M_FIELDS),
          f"Runs without a deme that ends on its own (fallback): {ARM_A} {fb[ARM_A]}, "
          f"{ARM_B} {fb[ARM_B]}.", "",
          "Restarted runs (the server started the run again; the log has more than one "
          "attempt; the values come from the last attempt, without a check against "
          f"demes.requests): {ARM_A} {rs[ARM_A]}, {ARM_B} {rs[ARM_B]}.", "",
          *([*(f"- {x}." for x in restarts), ""] if restarts else []),
          *([f"Mismatches between demes.requests and the log ({len(mismatches)}):", "",
             *(f"- {x}." for x in mismatches), ""] if mismatches
            else [f"demes.requests equals the ledger of the end events in every run{checked}.",
                  ""]),
          "## CPU ratio", "", *_table(ratio_rows, RATIO_FIELDS),
          f"Bootstrap: {N_BOOT} resamples of the pairs, seed {SEED}.", "",
          "## Five metrics per dataset (D, no verdict)", "",
          f"A = {ARM_A}, B = {ARM_B}. The ratio is exp(median log(A / B)) over the pairs with "
          "two values.", "", *_table(metrics, METRIC_FIELDS),
          "## Arms", "", *_table(arm_rows, ARM_FIELDS),
          "## Free checks (no verdict)", "",
          *(_free_text(k, v) for k, v in free.items()), "",
          *_table([r for r in free_rows if r["state"] not in ("same", "compared")], FREE_FIELDS),
          "## Pairs", "", *_table(pair_rows, PAIR_FIELDS),
          *(["## Notes", "", *(f"- {n}." for n in notes), ""] if notes else [])]
    text = "\n".join(md)
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
