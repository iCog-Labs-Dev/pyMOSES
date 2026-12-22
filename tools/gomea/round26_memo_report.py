"""Server round 26 (phase 1bw): the report of the memo of standalone reductions,
`--reduct-memo on` (MEMO-ON) against `--reduct-memo off` (MEMO-OFF)
(SERVER-ROUND26-PREREGISTRATION.md, section 6).

    .venv/bin/python tools/gomea/round26_memo_report.py --results ../gomea-results --out OUT

It reads the runs of RESULTS/phase1bw/phase1bw-sr: each summary.json and each events.jsonl. A
pair is MEMO-OFF and MEMO-ON on the same dataset and split (12 pairs).

1. Identity (primary). Both runs of a pair must have the same summary fields and the same list
   of log events, in order. The check leaves out only these (see the constants below):
     summary fields  `IGNORED_SUMMARY_FIELDS`: the times (`cpu_s`, `wall_s`), the paths and the
                     option of the arm (`argv`), the names of the arm (`run_id`, `arm`), the
                     peak memory (`ru_maxrss_kb`: item 4 compares it) and the memo counters
                     (`reduct_memo`);
     log events      the "reduct_memo" event (`IGNORED_EVENT_TYPES`);
     event fields    `IGNORED_EVENT_FIELDS`, at any depth: the clock times (`linkage_s`,
                     `variation_s`, `timings`), the time that remains (`max_time`) and the path
                     of the log (`telemetry_path`). tests/moses/main/test_reduct_memo_cli.py
                     leaves out the same fields.
   The summary fields include `n_evals` and `final_program`. The log appends, so a run that
   started again after a stop has the events of each attempt: only the last attempt counts. A
   pair is:
     identical   both runs have status "ok" and all the checks agree;
     different   a field or an event differs, or the two runs do not have the same status;
     incomplete  a run or its log is missing, or both runs have the same status but not "ok".
2. CPU (primary). The ratio MEMO-ON / MEMO-OFF of `cpu_s` for each pair; the pooled value is
   the geometric mean over the 12 pairs. A dataset's mean ratio is the arithmetic mean over its
   splits. No hypothesis test.
3. Decision (`decide`). Propose `on` as the default only when all 12 pairs are identical, the
   pooled ratio is at most `POOLED_MAX` and no dataset has a mean ratio above `DATASET_MAX`.
   The user decides.
4. Secondary: the CPU ratio per dataset; the memo counters of MEMO-ON (the `reduct_memo` field
   of the summary: the hit rate, `no_key`, `not_root`, `not_stored`, `evictions`, `key_s`); the
   peak memory (`ru_maxrss_kb`) of both arms. A pair whose MEMO-ON peak is more than
   `PEAK_FINDING_MB` above its MEMO-OFF peak is a finding.
5. Free checks (`FREE_CHECKS`): MEMO-OFF against COLS of round 24 (RESULTS/phase1bu/phase1bu-sr)
   and against LTB-COLS of round 25 (RESULTS/phase1bv/phase1bv-sr, splits 81 and 86) on the
   same dataset and split: the same `n_evals` and `final_program`. A run is "same",
   "different", or "not available" (an old or a new run is missing, or one of the two is not
   "ok"). They do not change the decision.

Outputs in OUT: pairs.csv, per_dataset.csv, counters.csv, free_check.csv, report.md and
verdict.json (the plan's record). They name the fields that differ, never their values. No
output has an NMSE value.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round24_columns_report import (  # noqa: E402  (the helpers of round 24)
    _f,
    _parse_line,
    _table,
    _text,
    _write_csv,
    geometric_mean,
    mean,
)

PHASE = "1bw"
RUNS = Path("phase1bw") / "phase1bw-sr" / "runs"
ARM_OFF, ARM_ON = "MEMO-OFF", "MEMO-ON"
DATASETS = ("Air", "Con", "EnC", "EnH", "Tow", "Yac")
SPLITS = (81, 86)
# The summary fields that the identity check leaves out, and why (section 6, item 1).
IGNORED_SUMMARY_FIELDS = {
    "cpu_s": "a time",
    "wall_s": "a time",
    "argv": "paths (the run folder) and the option --reduct-memo of the arm",
    "run_id": "the name of the arm",
    "arm": "the name of the arm",
    "ru_maxrss_kb": "the peak memory (item 4 compares it)",
    "reduct_memo": "the memo counters",
}
# The log events that the identity check leaves out: the memo counters (only MEMO-ON has it).
IGNORED_EVENT_TYPES = ("reduct_memo",)
# The event fields that the identity check leaves out, at any depth. "generation": linkage_s and
# variation_s (clock times); "end": timings (clock times); "invocation_start": max_time (the time
# that remains, it falls with the clock) and params.telemetry_path (the path of the log).
IGNORED_EVENT_FIELDS = ("linkage_s", "variation_s", "timings", "max_time", "telemetry_path")
# The counters of the "reduct_memo" record (meta_rules.memo_state.report). The calls are
# hits + misses + no_key + not_root; not_stored counts misses whose result was not stored.
MEMO_CALLS = ("hits", "misses", "no_key", "not_root")
MEMO_COUNTERS = (*MEMO_CALLS, "not_stored", "evictions", "key_s")
POOLED_MAX = 0.90  # section 6, item 3
DATASET_MAX = 1.00  # section 6, item 3
PEAK_FINDING_MB = 200  # section 6, item 4
# The free checks of section 6, item 5: name, old runs, old arm.
FREE_CHECKS = (
    ("r24-cols", Path("phase1bu") / "phase1bu-sr" / "runs", "COLS"),
    ("r25-ltb-cols", Path("phase1bv") / "phase1bv-sr" / "runs", "LTB-COLS"),
)


# ---- the runs


def load_summary(run_dir: Path) -> dict | None:
    """The whole summary of a run, or None when it is missing or unreadable. Only the identity
    check reads all of its fields; the outputs show only CPU, memory and memo counters."""
    try:
        raw = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def strip(x):
    """`x` without the fields in `IGNORED_EVENT_FIELDS`, at any depth."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in IGNORED_EVENT_FIELDS}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def log_events(log: Path) -> dict | None:
    """The events of the last attempt in a GOMEA log, or None without a log.

    {"events": [event without the ignored fields, ...], "attempts": n, "cut": n}: the events
    leave out `IGNORED_EVENT_TYPES`; `attempts` counts the "invocation_start" events of deme 1
    (one per attempt); `cut` counts the unreadable lines after the start of the last attempt."""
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
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "invocation_start" and str(ev.get("deme_id")) == "1":
            events, cut = [], 0
            attempts += 1
        if ev.get("type") not in IGNORED_EVENT_TYPES:
            events.append(strip(ev))
    return {"events": events, "attempts": attempts, "cut": cut}


def compare_events(a: list[dict], b: list[dict]) -> str | None:
    """None when the lists are equal, else where they differ (names of fields, no values)."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if _text(x) != _text(y):
            names = [k for k in sorted({*x, *y})
                     if (k in x) != (k in y) or _text(x.get(k)) != _text(y.get(k))]
            return f"event {i + 1} ({x.get('type')}): {', '.join(names)}"
    if len(a) != len(b):
        return f"number of events ({len(a)} and {len(b)})"
    return None


def compare_summaries(a: dict, b: dict) -> list[str]:
    """The names of the summary fields that differ, without `IGNORED_SUMMARY_FIELDS`."""
    keys = sorted({*a, *b} - set(IGNORED_SUMMARY_FIELDS))
    return [k for k in keys if (k in a) != (k in b) or _text(a.get(k)) != _text(b.get(k))]


def compare_pair(off_dir: Path, on_dir: Path) -> dict:
    """The state of one pair, the reasons, and the two summaries."""
    a, b = load_summary(off_dir), load_summary(on_dir)
    out = {"off": a, "on": b, "state": "incomplete", "why": [], "notes": [], "n_events": None}
    missing = [n for n, s in ((ARM_OFF, a), (ARM_ON, b)) if s is None]
    if missing:
        out["why"] = [f"no summary of {' and '.join(missing)}"]
        return out
    if a.get("status") != b.get("status"):
        out["state"] = "different"
        out["why"] = [f"status ({ARM_OFF} {a.get('status')}, {ARM_ON} {b.get('status')})"]
        return out
    if a.get("status") != "ok":
        out["why"] = [f"both runs have status {a.get('status')}"]
        return out
    names = compare_summaries(a, b)
    diff = [f"summary: {', '.join(names)}"] if names else []
    logs = [log_events(d / "events.jsonl") for d in (off_dir, on_dir)]
    unusable = []
    for name, log in zip((ARM_OFF, ARM_ON), logs, strict=True):
        if log is None or not log["events"] or log["cut"]:
            unusable.append(f"{name}: no complete event log")
        elif log["attempts"] > 1:
            out["notes"].append(f"{name} started {log['attempts']} times; the last one counts")
    if not unusable:
        out["n_events"] = len(logs[0]["events"])
        d = compare_events(logs[0]["events"], logs[1]["events"])
        diff += [d] if d else []
    if any(s.get(k) is None for s in (a, b) for k in ("n_evals", "final_program")):
        unusable.append("no n_evals or no final_program")
    out["why"] = diff + unusable
    out["state"] = "different" if diff else "incomplete" if unusable else "identical"
    return out


# ---- the numbers


def is_ok(s: dict | None) -> bool:
    return bool(s) and s.get("status") == "ok"


def cpu_ratio(pair: dict) -> float | None:
    """MEMO-ON / MEMO-OFF of cpu_s, for a pair of two "ok" runs."""
    a, b = pair["off"], pair["on"]
    if not is_ok(a) or not is_ok(b):
        return None
    x, y = a.get("cpu_s"), b.get("cpu_s")
    return y / x if x and y else None


def decide(states: list[str], ratios: dict[tuple, float | None]) -> dict:
    """The rule of section 6. `states`: one per pair; `ratios`: {(dataset, split): ratio}."""
    have = {k: v for k, v in ratios.items() if v is not None}
    pooled = geometric_mean(list(have.values()))
    per_ds = {ds: mean([v for (d, _s), v in have.items() if d == ds])
              for ds in dict.fromkeys(d for d, _s in ratios)}
    above = [ds for ds, m in per_ds.items() if m is not None and m > DATASET_MAX]
    out = {"pooled_cpu_ratio": pooled, "dataset_cpu_ratio": per_ds, "datasets_above": above,
           "propose_on": False}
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
        return {**out, "decision": "propose on", "propose_on": True,
                "text": f"All {n} pairs are identical, the pooled CPU ratio is at most "
                        f"{POOLED_MAX:.2f} and no dataset is above {DATASET_MAX:.2f}. The agent "
                        "proposes on as the default of --reduct-memo. The user decides."}
    why = [f"the pooled CPU ratio is above {POOLED_MAX:.2f}"] if pooled > POOLED_MAX else []
    why += [f"the mean ratio is above {DATASET_MAX:.2f} on {', '.join(above)}"] if above else []
    return {**out, "decision": "CPU limit not met",
            "text": f"All {n} pairs are identical, but {' and '.join(why)}. No proposal."}


def memo_calls(rm: dict) -> int:
    return sum(rm.get(k) or 0 for k in MEMO_CALLS)


def hit_rate(rm: dict | None) -> float | None:
    """hits / calls of one "reduct_memo" record, or None without calls."""
    n = memo_calls(rm) if rm else 0
    return (rm.get("hits") or 0) / n if n else None


def counters(pairs: dict) -> tuple[list[dict], list[str]]:
    """(the memo counters of MEMO-ON per dataset, notes)."""
    rows, notes = [], []
    for ds in DATASETS:
        tot = dict.fromkeys(MEMO_COUNTERS, 0)
        n = 0
        for (d, split), p in pairs.items():
            if d != ds or p["on"] is None:
                continue
            rm = p["on"].get("reduct_memo")
            if not isinstance(rm, dict):
                notes.append(f"{ds} s{split}: {ARM_ON} has no reduct_memo counters")
                continue
            n += 1
            for k in MEMO_COUNTERS:
                tot[k] += rm.get(k) or 0
        calls = sum(tot[k] for k in MEMO_CALLS)
        rows.append({"dataset": ds, "runs": n, "calls": calls, **tot,
                     "hit_rate": tot["hits"] / calls if calls else None})
    for (ds, split), p in pairs.items():
        if p["off"] is not None and p["off"].get("reduct_memo") is not None:
            notes.append(f"{ds} s{split}: {ARM_OFF} has reduct_memo counters (the memo was on)")
    return rows, notes


def peak_mb(s: dict | None) -> float | None:
    v = (s or {}).get("ru_maxrss_kb")
    return None if not isinstance(v, (int, float)) or isinstance(v, bool) else v / 1024


def memory_findings(pair_rows: list[dict]) -> list[str]:
    """The pairs whose MEMO-ON peak is more than PEAK_FINDING_MB above the MEMO-OFF peak."""
    return [f"{r['dataset']} s{r['split']}: the {ARM_ON} peak ({r['on_peak_mb']:.0f} MB) is "
            f"{r['peak_diff_mb']:.0f} MB above the {ARM_OFF} peak ({r['off_peak_mb']:.0f} MB)"
            for r in pair_rows
            if r["peak_diff_mb"] is not None and r["peak_diff_mb"] > PEAK_FINDING_MB]


def free_check(results: Path, pairs: dict, check: tuple) -> tuple[list[dict], dict]:
    """MEMO-OFF against the old runs of one free check: the rows and a summary."""
    name, old_runs, old_arm = check
    rows = []
    for (ds, split), p in pairs.items():
        old = load_summary(results / old_runs / f"{ds}__{old_arm}__s{split}")
        new = p["off"]
        row = {"check": name, "dataset": ds, "split": split, "state": "not available",
               "differs": ""}
        if is_ok(old) and is_ok(new):
            d = [k for k in ("n_evals", "final_program") if _text(old.get(k)) != _text(new.get(k))]
            row.update(state="different" if d else "same", differs=" ".join(d))
        rows.append(row)
    counts = {s: sum(r["state"] == s for r in rows) for s in ("same", "different",
                                                              "not available")}
    summary = {**counts, "old_runs": str(old_runs), "old_arm": old_arm,
               "folder_found": (results / old_runs).is_dir(),
               "text": ", ".join(f"{v} {k}" for k, v in counts.items())}
    return rows, summary


# ---- the output


PAIR_FIELDS = ["dataset", "split", "state", "differs", "events", "off_cpu_s", "on_cpu_s",
               "cpu_ratio", "off_peak_mb", "on_peak_mb", "peak_diff_mb", "on_hit_rate"]
DATASET_FIELDS = ["dataset", "pairs", "mean_cpu_ratio", "off_max_peak_mb", "on_max_peak_mb",
                  "max_peak_diff_mb"]
COUNTER_FIELDS = ["dataset", "runs", "calls", *MEMO_COUNTERS, "hit_rate"]
FREE_FIELDS = ["check", "dataset", "split", "state", "differs"]


def _cpu(s: dict | None):
    return (s or {}).get("cpu_s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 26 reduct memo report (no NMSE).")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    runs = results / RUNS
    pairs = {(ds, s): compare_pair(runs / f"{ds}__{ARM_OFF}__s{s}",
                                   runs / f"{ds}__{ARM_ON}__s{s}")
             for ds in DATASETS for s in SPLITS}
    if all(p["off"] is None and p["on"] is None for p in pairs.values()):
        print(f"no {ARM_OFF} and no {ARM_ON} runs under {runs}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    ratios = {k: cpu_ratio(p) for k, p in pairs.items()}
    states = [p["state"] for p in pairs.values()]
    verdict = decide(states, ratios)

    pair_rows = []
    for (ds, s), p in pairs.items():
        off, on = peak_mb(p["off"]), peak_mb(p["on"])
        pair_rows.append({
            "dataset": ds, "split": s, "state": p["state"], "differs": "; ".join(p["why"]),
            "events": p["n_events"], "off_cpu_s": _cpu(p["off"]), "on_cpu_s": _cpu(p["on"]),
            "cpu_ratio": ratios[ds, s], "off_peak_mb": off, "on_peak_mb": on,
            "peak_diff_mb": None if off is None or on is None else on - off,
            "on_hit_rate": hit_rate((p["on"] or {}).get("reduct_memo"))})
    ds_rows = []
    for ds in DATASETS:
        mine = [r for r in pair_rows if r["dataset"] == ds]
        ds_rows.append({
            "dataset": ds, "pairs": sum(r["cpu_ratio"] is not None for r in mine),
            "mean_cpu_ratio": verdict["dataset_cpu_ratio"][ds],
            **{f"{arm}_max_peak_mb": max((r[f"{arm}_peak_mb"] for r in mine
                                          if r[f"{arm}_peak_mb"] is not None), default=None)
               for arm in ("off", "on")},
            "max_peak_diff_mb": max((r["peak_diff_mb"] for r in mine
                                     if r["peak_diff_mb"] is not None), default=None)})
    count_rows, notes = counters(pairs)
    findings = memory_findings(pair_rows)
    free_rows, free = [], {}
    for check in FREE_CHECKS:
        rows, summary = free_check(results, pairs, check)
        free_rows += rows
        free[check[0]] = summary
        if not summary["folder_found"]:
            notes.append(f"free check {check[0]}: {check[1]} is not in the results folder")
    notes += [f"{ds} s{s}: {n}" for (ds, s), p in pairs.items() for n in p["notes"]]

    for name, rows, fields in (("pairs", pair_rows, PAIR_FIELDS),
                               ("per_dataset", ds_rows, DATASET_FIELDS),
                               ("counters", count_rows, COUNTER_FIELDS),
                               ("free_check", free_rows, FREE_FIELDS)):
        _write_csv(out / f"{name}.csv", rows, fields)

    record = {"phase": PHASE, "off": ARM_OFF, "on": ARM_ON, "pairs": len(pairs),
              **{s: states.count(s) for s in ("identical", "different", "incomplete")},
              **verdict, "pooled_max": POOLED_MAX, "dataset_max": DATASET_MAX,
              "pairs_not_identical": [f"{r['dataset']} s{r['split']}: {r['state']}: "
                                      f"{r['differs']}" for r in pair_rows
                                      if r["state"] != "identical"],
              "ignored_summary_fields": list(IGNORED_SUMMARY_FIELDS),
              "ignored_event_types": list(IGNORED_EVENT_TYPES),
              "ignored_event_fields": list(IGNORED_EVENT_FIELDS),
              "peak_finding_mb": PEAK_FINDING_MB, "memory_findings": findings,
              "free_checks": free, "notes": notes}
    (out / "verdict.json").write_text(json.dumps(record, indent=2) + "\n")

    md = ["# Round 26: the memo of standalone reductions (phase 1bw)", "",
          f"**Decision: {verdict['decision']}.** {verdict['text']}", "",
          f"Pooled CPU ratio {ARM_ON} / {ARM_OFF} (geometric mean): "
          f"{_f(verdict['pooled_cpu_ratio'])} over {sum(v is not None for v in ratios.values())}"
          " pairs.", "",
          "## Pairs", "", *_table(pair_rows, PAIR_FIELDS),
          "The identity check leaves out these summary fields: "
          + "; ".join(f"`{k}` ({v})" for k, v in IGNORED_SUMMARY_FIELDS.items())
          + ". It leaves out the events "
          + ", ".join(f'"{t}"' for t in IGNORED_EVENT_TYPES)
          + " and these event fields, at any depth: "
          + ", ".join(f"`{k}`" for k in IGNORED_EVENT_FIELDS) + ".", "",
          "## Per dataset", "", *_table(ds_rows, DATASET_FIELDS),
          f"## Memo counters of {ARM_ON}", "", *_table(count_rows, COUNTER_FIELDS),
          "## Peak memory", "",
          *([f"- {x}." for x in findings] + [""] if findings else
            [f"No pair has a {ARM_ON} peak more than {PEAK_FINDING_MB} MB above its {ARM_OFF} "
             "peak.", ""]),
          f"## Free checks: {ARM_OFF} against rounds 24 and 25", "",
          *(f"- {k} ({v['old_arm']} in {v['old_runs']}): {v['text']}." for k, v in free.items()),
          "", *_table([r for r in free_rows if r["state"] != "same"], FREE_FIELDS),
          *(["## Notes", "", *(f"- {n}." for n in notes), ""] if notes else [])]
    text = "\n".join(md)
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
