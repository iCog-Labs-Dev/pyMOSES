"""Server round 24 (phase 1bu): the report of the column evaluator, `--contin-eval columns`
(COLS) against `--contin-eval rows` (ROWS) (SERVER-ROUND24-PREREGISTRATION.md, section 6).

    .venv/bin/python tools/gomea/round24_columns_report.py --results ../gomea-results --out OUT

It reads the runs of RESULTS/phase1bu/phase1bu-sr: from each summary.json only the keys in
`SUMMARY_KEYS` (never an NMSE), and from each events.jsonl the "generation" events with
`best_improved` true. A pair is ROWS and COLS on the same dataset and split (12 pairs).

1. Identity (primary). Both runs of a pair must have the same `n_evals`, the same
   `final_program` and the same list of best_improved events, in order. `IGNORED_EVENT_FIELDS`
   lists the event fields that the check ignores: they hold clock times. No other field holds a
   time or a path. The log appends, so a run that started again after a stop has the events of
   each attempt: only the last attempt counts. A pair is:
     identical   both runs have status "ok" and the three checks agree;
     different   one check differs, or the two runs do not have the same status;
     incomplete  a run or its log is missing, or both runs have the same status but not "ok".
2. CPU (primary). The ratio COLS / ROWS of `cpu_s` for each pair; the pooled value is the
   geometric mean over the 12 pairs. A dataset's mean ratio is the arithmetic mean over its
   splits. No hypothesis test.
3. Decision (`decide`). Propose `columns` as the default for regression only when all 12 pairs
   are identical, the pooled ratio is at most `POOLED_MAX` and no dataset has a mean ratio above
   `DATASET_MAX`. The user decides.
4. Secondary: the CPU ratio per dataset, the scorer calls with columns and with fallback, the
   cause of each fallback (the `contin_eval` record of the COLS runs), the peak memory
   (`ru_maxrss_kb`) of both arms.
5. Free check: ROWS against PROF-SPY of round 23 (RESULTS/phase1bt/phase1bt-sr) on the same
   dataset and split: the same `n_evals` and `final_program`. It is skipped with a note when
   that folder is missing. It does not change the decision.

Outputs in OUT: pairs.csv, per_dataset.csv, counters.csv, causes.csv, free_check.csv, report.md
and verdict.json (the plan's record). They name the fields that differ, never the scores.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

RUNS = Path("phase1bu") / "phase1bu-sr" / "runs"
RUNS_R23 = Path("phase1bt") / "phase1bt-sr" / "runs"
ARM_R23 = "PROF-SPY"
DATASETS = ("Air", "Con", "EnC", "EnH", "Tow", "Yac")
SPLITS = (81, 86)
# The only summary keys that the report reads (never an NMSE).
SUMMARY_KEYS = ("run_id", "task", "arm", "seed", "status", "error", "exit_code", "n_evals",
                "cpu_s", "wall_s", "ru_maxrss_kb", "final_program", "contin_eval")
# The clock times of a "generation" event. The identity check ignores them and nothing else.
IGNORED_EVENT_FIELDS = ("linkage_s", "variation_s")
POOLED_MAX = 0.80  # section 6, rule 3
DATASET_MAX = 1.00  # section 6, rule 3


# ---- the runs


def load_summary(run_dir: Path) -> dict | None:
    """The summary of a run with only `SUMMARY_KEYS`, or None when it is missing or unreadable."""
    try:
        raw = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    return {k: raw[k] for k in SUMMARY_KEYS if k in raw}


def _parse_line(line: str) -> tuple[dict | None, bool]:
    """(event, clean). A stop can cut the last line of an attempt; the next attempt then writes
    its first event on the same line. That event is recovered, and `clean` is False."""
    try:
        return json.loads(line), True
    except ValueError:
        pass
    i = line.find("{", 1)
    while i != -1:
        try:
            ev = json.loads(line[i:])
        except ValueError:
            i = line.find("{", i + 1)
            continue
        return (ev, False) if "type" in ev else (None, False)
    return None, False


def improved_events(log: Path) -> dict | None:
    """The best_improved events of the last attempt in a GOMEA log, or None without a log.

    {"events": [event without IGNORED_EVENT_FIELDS, ...], "attempts": n, "cut": n}: `attempts`
    counts the "invocation_start" events of deme 1 (one per attempt); `cut` counts the unreadable
    lines after the start of the last attempt."""
    try:
        text = log.read_text()
    except OSError:
        return None
    events: list[dict] = []
    attempts = cut = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        ev, clean = _parse_line(line)
        cut += not clean
        if ev is None:
            continue
        if ev.get("type") == "invocation_start" and str(ev.get("deme_id")) == "1":
            events, cut = [], 0
            attempts += 1
        elif ev.get("type") == "generation" and ev.get("best_improved") is True:
            events.append({k: v for k, v in ev.items() if k not in IGNORED_EVENT_FIELDS})
    return {"events": events, "attempts": attempts, "cut": cut}


def _text(x) -> str:
    """One text per value: NaN equals NaN, and -0.0 is not 0.0."""
    return json.dumps(x, sort_keys=True)


def compare_events(a: list[dict], b: list[dict]) -> str | None:
    """None when the lists are equal, else where they differ (names of fields, no values)."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if _text(x) != _text(y):
            names = [k for k in sorted({*x, *y})
                     if (k in x) != (k in y) or _text(x.get(k)) != _text(y.get(k))]
            return f"best_improved event {i + 1}: {', '.join(names)}"
    if len(a) != len(b):
        return f"number of best_improved events ({len(a)} and {len(b)})"
    return None


def compare_pair(rows_dir: Path, cols_dir: Path) -> dict:
    """The state of one pair, the reasons, and the two summaries."""
    r, c = load_summary(rows_dir), load_summary(cols_dir)
    out = {"rows": r, "cols": c, "state": "incomplete", "why": [], "notes": [], "n_events": None}
    missing = [n for n, s in (("ROWS", r), ("COLS", c)) if s is None]
    if missing:
        out["why"] = [f"no summary of {' and '.join(missing)}"]
        return out
    if r.get("status") != c.get("status"):
        out["state"] = "different"
        out["why"] = [f"status (ROWS {r.get('status')}, COLS {c.get('status')})"]
        return out
    if r.get("status") != "ok":
        out["why"] = [f"both runs have status {r.get('status')}"]
        return out
    diff = [k for k in ("n_evals", "final_program") if _text(r.get(k)) != _text(c.get(k))]
    logs = [improved_events(d / "events.jsonl") for d in (rows_dir, cols_dir)]
    unusable = []
    for name, log in zip(("ROWS", "COLS"), logs, strict=True):
        if log is None or not log["events"] or log["cut"]:
            unusable.append(f"{name}: no complete event log")
        elif log["attempts"] > 1:
            out["notes"].append(f"{name} started {log['attempts']} times; the last one counts")
    if not unusable:
        out["n_events"] = len(logs[0]["events"])
        d = compare_events(logs[0]["events"], logs[1]["events"])
        diff += [d] if d else []
    if any(s.get(k) is None for s in (r, c) for k in ("n_evals", "final_program")):
        unusable.append("no n_evals or no final_program")
    out["why"] = diff + unusable
    out["state"] = "different" if diff else "incomplete" if unusable else "identical"
    return out


# ---- the numbers


def cpu_ratio(pair: dict) -> float | None:
    """COLS / ROWS of cpu_s, for a pair of two "ok" runs."""
    r, c = pair["rows"], pair["cols"]
    if not r or not c or r.get("status") != "ok" or c.get("status") != "ok":
        return None
    a, b = r.get("cpu_s"), c.get("cpu_s")
    return b / a if a and b else None


def geometric_mean(xs: list[float]) -> float | None:
    return math.exp(math.fsum(map(math.log, xs)) / len(xs)) if xs else None


def mean(xs: list[float]) -> float | None:
    return math.fsum(xs) / len(xs) if xs else None


def decide(states: list[str], ratios: dict[tuple, float | None]) -> dict:
    """The rule of section 6. `states`: one per pair; `ratios`: {(dataset, split): ratio}."""
    have = {k: v for k, v in ratios.items() if v is not None}
    pooled = geometric_mean(list(have.values()))
    per_ds = {ds: mean([v for (d, _s), v in have.items() if d == ds])
              for ds in dict.fromkeys(d for d, _s in ratios)}
    above = [ds for ds, m in per_ds.items() if m is not None and m > DATASET_MAX]
    out = {"pooled_cpu_ratio": pooled, "dataset_cpu_ratio": per_ds, "datasets_above": above,
           "propose_columns": False}
    n_diff, n = states.count("different"), len(states)
    if n_diff:
        return {**out, "decision": "identity failure",
                "text": f"{n_diff} of {n} pairs differ. The option stays off, and we find the "
                        "cause."}
    if states.count("identical") != n or len(have) != n:
        return {**out, "decision": "incomplete",
                "text": f"{states.count('identical')} of {n} pairs are identical, "
                        f"{len(have)} of {n} have a CPU ratio, and no pair differs. The rule "
                        "needs all the pairs. No proposal."}
    if pooled <= POOLED_MAX and not above:
        return {**out, "decision": "propose columns", "propose_columns": True,
                "text": f"All {n} pairs are identical, the pooled CPU ratio is at most "
                        f"{POOLED_MAX:.2f} and no dataset is above {DATASET_MAX:.2f}. The agent "
                        "proposes columns as the default for regression. The user decides."}
    why = [f"the pooled CPU ratio is above {POOLED_MAX:.2f}"] if pooled > POOLED_MAX else []
    why += [f"the mean ratio is above {DATASET_MAX:.2f} on {', '.join(above)}"] if above else []
    return {**out, "decision": "CPU limit not met",
            "text": f"All {n} pairs are identical, but {' and '.join(why)}. No proposal."}


def counters(pairs: dict) -> tuple[list[dict], list[dict], list[str]]:
    """(the scorer calls per dataset, the fallback causes per dataset, notes) of COLS."""
    rows, causes, notes = [], [], []
    for ds in DATASETS:
        tot = {"calls": 0, "columns": 0, "fallback": 0}
        by: dict[str, int] = {}
        n = 0
        for (d, split), p in pairs.items():
            if d != ds or p["cols"] is None:
                continue
            ce = p["cols"].get("contin_eval")
            if ce is None:
                notes.append(f"{ds} s{split}: COLS has no contin_eval counters")
                continue
            if not ce.get("inputs_continuous"):
                notes.append(f"{ds} s{split}: not all inputs are continuous, so COLS used rows")
            n += 1
            for k in tot:
                tot[k] += ce[k]
            for k, v in ce["causes"].items():
                by[k] = by.get(k, 0) + v
        rows.append({"dataset": ds, "runs": n, **tot,
                     "fallback_share": tot["fallback"] / tot["calls"] if tot["calls"] else None})
        causes += [{"dataset": ds, "cause": k, "fallbacks": v} for k, v in by.items() if v]
    for (ds, split), p in pairs.items():
        if p["rows"] is not None and p["rows"].get("contin_eval") is not None:
            notes.append(f"{ds} s{split}: ROWS has contin_eval counters (the option was on)")
    return rows, causes, notes


def free_check(results: Path, pairs: dict) -> tuple[list[dict], str]:
    """ROWS against round 23 (PROF-SPY): the rows of the table and one line of text."""
    if not (results / RUNS_R23).is_dir():
        return [], f"skipped: {RUNS_R23} is not in the results folder"
    rows = []
    for (ds, split), p in pairs.items():
        old = load_summary(results / RUNS_R23 / f"{ds}__{ARM_R23}__s{split}")
        new = p["rows"]
        row = {"dataset": ds, "split": split, "state": "not available", "differs": ""}
        if old and new and old.get("status") == new.get("status") == "ok":
            d = [k for k in ("n_evals", "final_program") if _text(old.get(k)) != _text(new.get(k))]
            row.update(state="different" if d else "same", differs=" ".join(d))
        rows.append(row)
    n = {s: sum(r["state"] == s for r in rows) for s in ("same", "different", "not available")}
    return rows, ", ".join(f"{v} {k}" for k, v in n.items())


# ---- the output


def _f(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def _table(rows: list[dict], fields: list[str]) -> list[str]:
    return ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields),
            *("| " + " | ".join(_f(r.get(k)) for k in fields) + " |" for r in rows), ""]


def _of(summary: dict | None, key: str, scale: float = 1.0):
    v = (summary or {}).get(key)
    return None if v is None else v / scale


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 24 column evaluator report (no NMSE).")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    runs = results / RUNS
    pairs = {(ds, s): compare_pair(runs / f"{ds}__ROWS__s{s}", runs / f"{ds}__COLS__s{s}")
             for ds in DATASETS for s in SPLITS}
    if all(p["rows"] is None and p["cols"] is None for p in pairs.values()):
        print(f"no ROWS and no COLS runs under {runs}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    ratios = {k: cpu_ratio(p) for k, p in pairs.items()}
    states = [p["state"] for p in pairs.values()]
    verdict = decide(states, ratios)

    pair_rows = [{"dataset": ds, "split": s, "state": p["state"], "differs": "; ".join(p["why"]),
                  "best_improved_events": p["n_events"],
                  "rows_cpu_s": _of(p["rows"], "cpu_s"), "cols_cpu_s": _of(p["cols"], "cpu_s"),
                  "cpu_ratio": ratios[ds, s],
                  "rows_peak_mb": _of(p["rows"], "ru_maxrss_kb", 1024),
                  "cols_peak_mb": _of(p["cols"], "ru_maxrss_kb", 1024)}
                 for (ds, s), p in pairs.items()]
    ds_rows = []
    for ds in DATASETS:
        mine = [r for r in pair_rows if r["dataset"] == ds]
        peaks = {arm: [r[f"{arm}_peak_mb"] for r in mine if r[f"{arm}_peak_mb"] is not None]
                 for arm in ("rows", "cols")}
        ds_rows.append({"dataset": ds, "pairs": sum(r["cpu_ratio"] is not None for r in mine),
                        "mean_cpu_ratio": verdict["dataset_cpu_ratio"][ds],
                        "rows_max_peak_mb": max(peaks["rows"], default=None),
                        "cols_max_peak_mb": max(peaks["cols"], default=None)})
    count_rows, cause_rows, notes = counters(pairs)
    free_rows, free_text = free_check(results, pairs)
    notes += [f"{ds} s{s}: {n}" for (ds, s), p in pairs.items() for n in p["notes"]]

    tables = {"pairs": pair_rows, "per_dataset": ds_rows, "counters": count_rows,
              "causes": cause_rows, "free_check": free_rows}
    fields = {"pairs": list(pair_rows[0]), "per_dataset": list(ds_rows[0]),
              "counters": list(count_rows[0]), "causes": ["dataset", "cause", "fallbacks"],
              "free_check": ["dataset", "split", "state", "differs"]}
    for name, rows in tables.items():
        _write_csv(out / f"{name}.csv", rows, fields[name])

    record = {"phase": "1bu", "pairs": len(pairs),
              **{s: states.count(s) for s in ("identical", "different", "incomplete")},
              **verdict, "pooled_max": POOLED_MAX, "dataset_max": DATASET_MAX,
              "pairs_not_identical": [f"{r['dataset']} s{r['split']}: {r['state']}: "
                                      f"{r['differs']}" for r in pair_rows
                                      if r["state"] != "identical"],
              "ignored_event_fields": list(IGNORED_EVENT_FIELDS), "free_check": free_text,
              "notes": notes}
    (out / "verdict.json").write_text(json.dumps(record, indent=2) + "\n")

    md = ["# Round 24: column evaluation (phase 1bu)", "",
          f"**Decision: {verdict['decision']}.** {verdict['text']}", "",
          f"Pooled CPU ratio COLS / ROWS (geometric mean): {_f(verdict['pooled_cpu_ratio'])} "
          f"over {sum(v is not None for v in ratios.values())} pairs.", "",
          "## Pairs", "", *_table(pair_rows, fields["pairs"]),
          "The identity check ignores these event fields: "
          + ", ".join(f"`{f}`" for f in IGNORED_EVENT_FIELDS) + ".", "",
          "## Per dataset", "", *_table(ds_rows, fields["per_dataset"]),
          "## Scorer calls of COLS", "", *_table(count_rows, fields["counters"]),
          "## Fallback causes of COLS", "",
          *(_table(cause_rows, fields["causes"]) if cause_rows else
            ["No fallback." if any(r["calls"] for r in count_rows) else "No counters.", ""]),
          "## Free check: ROWS against round 23", "", f"{free_text}.", "",
          *(_table(free_rows, fields["free_check"]) if free_rows else []),
          *(["## Notes", "", *(f"- {n}." for n in notes), ""] if notes else [])]
    text = "\n".join(md)
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
