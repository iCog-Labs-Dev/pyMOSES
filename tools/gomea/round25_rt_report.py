"""Server round 25 (phase 1bv): the round report of RT-COLS (`--gomea-fos rt`) against LTB-COLS
(`--gomea-fos lt-b`), both with `--contin-eval columns` (SERVER-ROUND25-PREREGISTRATION.md).

    .venv/bin/python tools/gomea/round25_rt_report.py --results ../gomea-results --out OUT

The standard phase report (`phase_report.py`, run by `phase_run.sh` with
`configs/gomea/phase1bv/spec.json`) gives the contrasts P (CPU), S (test NMSE, training NMSE,
program size) and D (the four metrics per dataset), the aggregate table and the train-test gap.
This script gives only what that report does not give. It reads:

* the runs of RESULTS/phase1bv/phase1bv-sr: from each summary.json the keys in `SUMMARY_KEYS`,
  and from each events.jsonl the "end" events of the last attempt (the log appends: a run that
  started again after a stop has the events of each attempt);
* the verdicts of P and S from the standard report, RESULTS/phase1bv/report-stage1
  (verdict.json and contrasts.csv).

A pair is RT-COLS (A) and LTB-COLS (B) on the same dataset and split (60 pairs).

1. The CPU ratio A / B of `cpu_s` for each pair with two "ok" runs. The geometric mean, pooled
   and per dataset, with a 95 % percentile bootstrap interval: `N_BOOT` resamples of the pairs
   (with replacement), the seed `SEED`, the quantile rule of `benchmarks.gomea.stats`.
2. For each arm, pooled and per dataset: demes per run (the "end" events with
   `ledger.requests` > 0), generations per deme (`generations` of those events), the linkage
   time (the sum of `timings.linkage_s` over the "end" events of a run) and its share of
   `cpu_s`, and the peak memory (`ru_maxrss_kb`).
3. The free checks of section 6 (no verdict). Each one compares `n_evals` and `final_program`
   of two "ok" runs: "same", "different", or "not available" (an old or a new run is missing,
   or one of the two is not "ok"):
     r22-rt   RT-COLS against round 22 (RESULTS/phase1br/phase1br-sr-100K, arm
              BASE-TLS-RT-100K, rows), the 60 runs;
     r24-ltb  LTB-COLS against round 24 (RESULTS/phase1bu/phase1bu-sr, arm COLS), splits 81
              and 86. The geometric mean of the CPU ratio new / old of these runs shows the CPU
              noise between rounds.
4. The outcome (`outcome`): the row of the table in section 5 that the verdicts of P and of the
   S test NMSE contrast select. Without these verdicts the outcome is "not available".

Outputs in OUT: pairs.csv, cpu_ratio.csv, arms.csv, free_check.csv, report.md and verdict.json
(the plan's record).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.gomea.stats import _quantile_sorted  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round24_columns_report import _parse_line  # noqa: E402  (a line that a stop cut)

PHASE = "1bv"
RUNS = Path("phase1bv") / "phase1bv-sr" / "runs"
STANDARD = Path("phase1bv") / "report-stage1"
DATASETS = ("Air", "Con", "EnC", "EnH", "Tow", "Yac")
SPLITS = tuple(range(81, 91))
ARM_A, ARM_B = "RT-COLS", "LTB-COLS"
ARMS = (ARM_B, ARM_A)
# the contrast names of configs/gomea/phase1bv/spec.json
P_NAME = "rt-vs-ltb-cpu"
S_NAMES = ("rt-vs-ltb-test", "rt-vs-ltb-train", "rt-vs-ltb-size")
# the free checks: name, new arm, old runs, old arm, splits
FREE_CHECKS = (
    ("r22-rt", ARM_A, Path("phase1br") / "phase1br-sr-100K" / "runs", "BASE-TLS-RT-100K",
     SPLITS),
    ("r24-ltb", ARM_B, Path("phase1bu") / "phase1bu-sr" / "runs", "COLS", (81, 86)),
)
SUMMARY_KEYS = ("run_id", "task", "arm", "seed", "status", "n_evals", "cpu_s", "wall_s",
                "ru_maxrss_kb", "final_program")
N_BOOT = 10_000
SEED = 25
# section 5: (P verdict, S test NMSE verdict or None for "any") -> (row, proposal)
OUTCOMES = (
    ("A better", ("tie", "A better"), 1, "RT as the FOS of BASE-TLS. The user decides."),
    ("A better", ("A worse",), 2, "Keep LT-B."),
    ("tie", None, 3, "Keep LT-B: no clear CPU gain."),
    ("A worse", None, 4, "Keep LT-B."),
)


# ---- the runs


def load_summary(run_dir: Path) -> dict | None:
    """The summary of a run with only `SUMMARY_KEYS`, or None when it is missing or unreadable."""
    try:
        raw = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    return {k: raw[k] for k in SUMMARY_KEYS if k in raw} if isinstance(raw, dict) else None


def end_events(log: Path) -> list[dict] | None:
    """The "end" events of the last attempt in a GOMEA log, or None without a log. An attempt
    starts with the "invocation_start" event of deme 1. A stop can cut the last line of an
    attempt; the event that the next attempt wrote on the same line is recovered (round 24,
    `_parse_line`). Other lines that are not a JSON object are left out."""
    try:
        text = log.read_text()
    except OSError:
        return None
    out: list[dict] = []
    for line in text.splitlines():
        if '"invocation_start"' not in line and '"end"' not in line:
            continue
        ev, _clean = _parse_line(line)
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "invocation_start" and str(ev.get("deme_id")) == "1":
            out = []
        elif ev.get("type") == "end":
            out.append(ev)
    return out


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) \
        and math.isfinite(x) else None


def run_facts(run_dir: Path) -> dict | None:
    """The summary keys of one run, plus `demes`, `generations` (one per deme), `linkage_s`,
    `linkage_share` and `peak_mb`; None without a summary."""
    s = load_summary(run_dir)
    if s is None:
        return None
    ends = end_events(run_dir / "events.jsonl")
    out = {**s, "demes": None, "generations": [], "linkage_s": None, "linkage_share": None,
           "peak_mb": None if _num(s.get("ru_maxrss_kb")) is None else s["ru_maxrss_kb"] / 1024}
    if ends is not None:
        real = [e for e in ends if ((e.get("ledger") or {}).get("requests") or 0) > 0]
        out["demes"] = len(real)
        out["generations"] = [g for g in (_num(e.get("generations")) for e in real)
                              if g is not None]
        out["linkage_s"] = math.fsum(_num((e.get("timings") or {}).get("linkage_s")) or 0.0
                                     for e in ends)
        cpu = _num(s.get("cpu_s"))
        out["linkage_share"] = out["linkage_s"] / cpu if cpu else None
    return out


def is_ok(r: dict | None) -> bool:
    return bool(r) and r.get("status") == "ok"


# ---- the numbers


def cpu_ratio(a: dict | None, b: dict | None) -> float | None:
    """A / B of cpu_s, for two "ok" runs with a positive cpu_s."""
    if not is_ok(a) or not is_ok(b):
        return None
    x, y = _num(a.get("cpu_s")), _num(b.get("cpu_s"))
    return x / y if x and y and x > 0 and y > 0 else None


def geo_mean_ci(ratios: list[float], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """The geometric mean of `ratios` and its 95 % percentile bootstrap interval (resamples of
    the pairs with replacement, `random.Random(seed)`)."""
    logs = [math.log(r) for r in ratios]
    n = len(logs)
    if n == 0:
        return {"pairs": 0, "geo_mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    means = sorted(math.fsum(logs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    return {"pairs": n, "geo_mean": math.exp(math.fsum(logs) / n),
            "ci_low": math.exp(_quantile_sorted(means, 0.025)),
            "ci_high": math.exp(_quantile_sorted(means, 0.975))}


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def arm_row(label: str, arm: str, runs: list[dict | None]) -> dict:
    """One row of arms.csv: the runs of one arm on one dataset (or pooled)."""
    have = [r for r in runs if r is not None]
    ok = [r for r in have if is_ok(r)]
    cpu = [_num(r.get("cpu_s")) for r in ok]
    link = [r["linkage_s"] for r in ok if r["linkage_s"] is not None]
    cpu_l = [_num(r.get("cpu_s")) or 0.0 for r in ok if r["linkage_s"] is not None]
    gens = [g for r in ok for g in r["generations"]]
    peaks = [r["peak_mb"] for r in have if r["peak_mb"] is not None]
    return {"dataset": label, "arm": arm, "runs": len(have), "ok": len(ok),
            "cpu_h": math.fsum(c for c in cpu if c is not None) / 3600 if ok else None,
            "median_cpu_s": _med(cpu),
            "median_demes": _med(r["demes"] for r in ok),
            "median_generations_per_deme": _med(gens),
            "mean_generations_per_deme": math.fsum(gens) / len(gens) if gens else None,
            "median_linkage_s": _med(link),
            "linkage_share": math.fsum(link) / math.fsum(cpu_l) if link and math.fsum(cpu_l)
            else None,
            "max_linkage_share": max((r["linkage_share"] for r in ok
                                      if r["linkage_share"] is not None), default=None),
            "median_peak_mb": _med(peaks), "max_peak_mb": max(peaks, default=None)}


def free_check(results: Path, runs: dict, check: tuple) -> tuple[list[dict], dict]:
    """One free check: its rows and its summary (counts and the CPU ratio new / old)."""
    name, arm, old_runs, old_arm, splits = check
    rows = []
    for ds in DATASETS:
        for split in splits:
            new = runs.get((arm, ds, split))
            old = load_summary(results / old_runs / f"{ds}__{old_arm}__s{split}")
            row = {"check": name, "dataset": ds, "split": split,
                   "new_status": (new or {}).get("status"), "old_status": (old or {}).get("status"),
                   "state": "not available", "differs": "", "cpu_ratio_new_old": None}
            if is_ok(new) and is_ok(old):
                d = [k for k in ("n_evals", "final_program")
                     if json.dumps(new.get(k)) != json.dumps(old.get(k))]
                row.update(state="different" if d else "same", differs=" ".join(d),
                           cpu_ratio_new_old=cpu_ratio(new, old))
            rows.append(row)
    counts = {s: sum(r["state"] == s for r in rows) for s in ("same", "different",
                                                              "not available")}
    cpu = geo_mean_ci([r["cpu_ratio_new_old"] for r in rows
                       if r["cpu_ratio_new_old"] is not None])
    summary = {"runs": len(rows), **counts, "old_runs": str(old_runs), "old_arm": old_arm,
               "folder_found": (results / old_runs).is_dir(),
               "cpu_ratio_new_old": cpu,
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


def _float(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _int(x) -> int | None:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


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


PAIR_FIELDS = ["dataset", "split", "ltb_status", "rt_status", "ltb_cpu_s", "rt_cpu_s",
               "cpu_ratio", "ltb_demes", "rt_demes", "ltb_linkage_s", "rt_linkage_s",
               "ltb_peak_mb", "rt_peak_mb"]
RATIO_FIELDS = ["dataset", "pairs", "geo_mean", "ci_low", "ci_high"]
ARM_FIELDS = ["dataset", "arm", "runs", "ok", "cpu_h", "median_cpu_s", "median_demes",
              "median_generations_per_deme", "mean_generations_per_deme", "median_linkage_s",
              "linkage_share", "max_linkage_share", "median_peak_mb", "max_peak_mb"]
FREE_FIELDS = ["check", "dataset", "split", "new_status", "old_status", "state", "differs",
               "cpu_ratio_new_old"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 25 report: RT-COLS against LTB-COLS.")
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    runs = {(arm, ds, s): run_facts(results / RUNS / f"{ds}__{arm}__s{s}")
            for arm in ARMS for ds in DATASETS for s in SPLITS}
    if all(r is None for r in runs.values()):
        print(f"no {ARM_B} and no {ARM_A} runs under {results / RUNS}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)

    pair_rows, notes = [], []
    for ds in DATASETS:
        for s in SPLITS:
            b, a_ = runs[ARM_B, ds, s], runs[ARM_A, ds, s]
            r = cpu_ratio(a_, b)
            pair_rows.append({
                "dataset": ds, "split": s,
                "ltb_status": (b or {}).get("status", "missing"),
                "rt_status": (a_ or {}).get("status", "missing"),
                "ltb_cpu_s": (b or {}).get("cpu_s"), "rt_cpu_s": (a_ or {}).get("cpu_s"),
                "cpu_ratio": r,
                "ltb_demes": (b or {}).get("demes"), "rt_demes": (a_ or {}).get("demes"),
                "ltb_linkage_s": (b or {}).get("linkage_s"),
                "rt_linkage_s": (a_ or {}).get("linkage_s"),
                "ltb_peak_mb": (b or {}).get("peak_mb"), "rt_peak_mb": (a_ or {}).get("peak_mb")})
            if r is None:
                notes.append(f"{ds} s{s}: no CPU ratio (LTB-COLS "
                             f"{(b or {}).get('status', 'missing')}, RT-COLS "
                             f"{(a_ or {}).get('status', 'missing')})")
            for arm, x in ((ARM_B, b), (ARM_A, a_)):
                if x is not None and x["demes"] is None:
                    notes.append(f"{ds} s{s}: {arm} has no events.jsonl")

    ratio_rows = [{"dataset": "pooled",
                   **geo_mean_ci([r["cpu_ratio"] for r in pair_rows
                                  if r["cpu_ratio"] is not None])}]
    ratio_rows += [{"dataset": ds,
                    **geo_mean_ci([r["cpu_ratio"] for r in pair_rows
                                   if r["dataset"] == ds and r["cpu_ratio"] is not None])}
                   for ds in DATASETS]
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
                               ("arms", arm_rows, ARM_FIELDS),
                               ("free_check", free_rows, FREE_FIELDS)):
        _write_csv(out / f"{name}.csv", rows, fields)

    pooled = ratio_rows[0]
    record = {"phase": PHASE, "a": ARM_A, "b": ARM_B,
              "runs": {arm: sum(runs[arm, d, s] is not None for d in DATASETS for s in SPLITS)
                       for arm in ARMS},
              "pairs": len(pair_rows), "pairs_with_cpu_ratio": pooled["pairs"],
              "outcome": res, "standard_report": std,
              "cpu_ratio": {r["dataset"]: {k: r[k] for k in RATIO_FIELDS[1:]}
                            for r in ratio_rows},
              "bootstrap": {"resamples": N_BOOT, "seed": SEED, "level": 0.95},
              "free_check": free, "notes": notes}
    (out / "verdict.json").write_text(json.dumps(record, indent=2) + "\n")

    std_rows = [{"contrast": n, **std[n]} for n in (P_NAME, *S_NAMES) if n in std]
    md = ["# Round 25: RT-COLS against LTB-COLS (phase 1bv)", "",
          f"**Outcome: row {_f(res['row'])} of section 5.** P (CPU): {_f(res['p'])}; "
          f"S test NMSE: {_f(res['s_test'])}. {res['proposal']}", "",
          f"CPU ratio RT-COLS / LTB-COLS (geometric mean, pooled): {_f(pooled['geo_mean'])} "
          f"(95 % bootstrap interval {_f(pooled['ci_low'])}-{_f(pooled['ci_high'])}) over "
          f"{pooled['pairs']} pairs.", "",
          "## Standard report (P and S)", "",
          *(_table(std_rows, ["contrast", "verdict", "ratio", "p_holm", "pairs"]) if std_rows
            else [f"Not available: no verdicts in {STANDARD}.", ""]),
          "## CPU ratio", "", *_table(ratio_rows, RATIO_FIELDS),
          f"Bootstrap: {N_BOOT} resamples of the pairs, seed {SEED}.", "",
          "## Arms", "", *_table(arm_rows, ARM_FIELDS),
          "## Free checks (no verdict)", "",
          *(f"- {k}: {v['text']}; CPU ratio new / old (geometric mean): "
            f"{_f(v['cpu_ratio_new_old']['geo_mean'])} over {v['cpu_ratio_new_old']['pairs']} "
            "runs." for k, v in free.items()), "",
          *_table([r for r in free_rows if r["state"] != "same"], FREE_FIELDS),
          "## Pairs", "", *_table(pair_rows, PAIR_FIELDS),
          *(["## Notes", "", *(f"- {n}." for n in notes), ""] if notes else [])]
    text = "\n".join(md)
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
