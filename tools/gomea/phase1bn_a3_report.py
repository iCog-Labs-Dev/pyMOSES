"""Phase 1bn, amendment A3 report: BASE-TLS-1000S against the 1,000 s GP-GOMEA arms
(`docs/gomea/PHASE1BN-PREREGISTRATION.md`, "Amendment A3"): the families F7 and F8 and the
descriptive tables, with the loader and the curve code of `phase1bn_report.py` and
`phase1bn_a2_report.py`, and the Wilcoxon, Holm and verdict code of `phase_report.py`.

Usage (from the repository root)::

    .venv/bin/python tools/gomea/phase1bn_a3_report.py OUT_DIR --base-1000s DIR \
        --partb-gpgomea DIR --partb-datasets DIR --gpgomea-1000s DIR --moses-1000s DIR \
        --base-tls DIR[,DIR]

The arms and their run folders (each has `runs/<run id>/summary.json`):

| Arm | Folder | Splits |
|---|---|---|
| BASE-TLS-1000S | `--base-1000s` (A3, `phase1bn-base-1000s.json`) | 1-10 |
| GPG-LS-1000S | `--partb-gpgomea` (part B, arm GPG-IMS4) | 1-10 |
| GPG-NOLS-1000S | `--gpgomea-1000s` (A2) | 1-10 |
| MOSES-1000S | `--moses-1000s` (A2, `rescore_moses_raw.py`) | 1-10 |
| BASE-TLS (20K, context only) | `--base-tls` (round 16) | 81-90 |

The datasets are Air, Con, EnC, EnH, Tow and Dow. Yacht is out (the user's rule of
2026-12-02): the loader drops every run of Yac, so no output has a Yac row. `pooled5` is Air, Con,
EnC, EnH and Tow; `pooled6` is all six. The summaries are untrusted data (the rules of
`phase1bn_report.py`: JSON only, a size limit, checked types).

**A failed run is a loss for its arm** (the phase's rule). A run that is not ok has the value inf
in `phase_report._value`, so in a pair with an ok run it counts as the larger NMSE; two failed runs
are a tie. A run of BASE-TLS-1000S, GPG-LS-1000S or GPG-NOLS-1000S on the six datasets and splits
1-10 that has no `summary.json` gets the status "missing" and counts as a failed run (the
pre-registration has 60 runs of each arm; `run_health.csv` lists each missing run of
BASE-TLS-1000S). `contrasts.csv` gives the failed runs of each side (`a_not_ok`, `b_not_ok`).

Outputs in OUT_DIR:

* `contrasts.csv`: test NMSE, paired by split, the log-ratio Wilcoxon test, Holm and the verdict
  rule of `phase_report.py` (`_pooled_contrast`, `_decide_pooled`). F7 (pooled5, 50 pairs, Holm
  over 2): BASE-TLS-1000S vs GPG-LS-1000S, BASE-TLS-1000S vs GPG-NOLS-1000S. F8 (per dataset, 6
  rows, Holm over 6): BASE-TLS-1000S vs GPG-LS-1000S. The columns of the A2 report plus
  `a_not_ok` and `b_not_ok`.
* `medians.csv`: per arm and dataset (and `pooled5`, `pooled6`), the medians over the runs that
  are ok of `MEASURES` (those of the A1 report, plus wall seconds, demes and generations of
  BASE-TLS-1000S), with `n` and `n_not_ok`. Evaluations: `actual_evals` (`n_evals` for the
  20K BASE-TLS).
* `run_health.csv`: one row per run of BASE-TLS-1000S (60 rows when no run is missing): status,
  error, wall, CPU, peak MB, evaluations, demes (with evaluations, and without), generations,
  the count of each deme end reason (`end_<reason>` for the reasons of
  `pymoses.gomea.optimizer.TERMINATION_REASONS`, `end_no_end_event`, `end_other`), the progress
  points, `progress_pass`, `progress_source`, `progress_last_s`, `moses_start_s` and size.
* `curves_by_dataset.json` and `curves_pooled.json`: the median best training NMSE so far
  against the evaluations and against the wall seconds, for the three 1,000 s arms with
  progress data (BASE-TLS-1000S: its `progress.csv`; GPG-NOLS-1000S: its `progress.csv`;
  GPG-LS-1000S: `stats_generations.txt` of part B). The grids of the A2 report: evaluations
  10^(2 + 3k/72) up to the largest final evaluation count of the arm, plus that count; seconds
  `SECONDS_GRID` (10^(3k/72), 1 to 1,000 s) up to the largest final time, plus that time. Before
  a run's first point it has no value (it counts as +inf); after its last point its final value
  counts (`n_reached` counts the runs that reached the point). Only runs that are ok count.
  Pooled (`pooled5`, `pooled6`): each run's value divided by the final best training NMSE of
  GPG-LS-1000S on the same dataset and split (the F7 and F8 partner), as the A1 report divides by
  MOSES-CPP-20K. MOSES-1000S has no progress data (part B ran MOSES at the log level WARN).

The training NMSE of the curves is in % of the variance of the training target of each tool:
BASE-TLS-1000S on `train.csv` with its per-term fit; GPG-LS-1000S on `trainval.dat` with its
a + b*f fit; GPG-NOLS-1000S on its standardized train file without a fit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1bn_a2_report as a2  # noqa: E402
import phase1bn_report as a1  # noqa: E402
import phase_report  # noqa: E402

BASE1000 = "BASE-TLS-1000S"
LS1000, NOLS1000, MOSES1000 = a2.LS1000, a2.NOLS1000, a2.MOSES1000
BASE20 = a1.BASE  # the round 16 runs at 20,000 evaluations (context only)
ARMS = (BASE1000, LS1000, NOLS1000, MOSES1000, BASE20)
PAIRED = (BASE1000, LS1000, NOLS1000)  # the arms of F7 and F8
CURVE_ARMS = (BASE1000, LS1000, NOLS1000)
BUDGET = {**dict.fromkeys((BASE1000, LS1000, NOLS1000, MOSES1000), "1000s"), BASE20: "20K"}
DATASETS = ("Air", "Con", "EnC", "EnH", "Tow", "Dow")
POOLED5 = ("Air", "Con", "EnC", "EnH", "Tow")
GROUPS = [(ds, (ds,)) for ds in DATASETS] + [("pooled5", POOLED5), ("pooled6", DATASETS)]
SPLITS1000 = a2.SPLITS1000
METRIC = a1.METRIC
SECONDS_GRID = a2.SECONDS_GRID
# pymoses.gomea.optimizer.TERMINATION_REASONS (a copy, so the report does not import pyMoses)
END_REASONS = ("target_reached", "no_search_fields", "no_valid_moves", "converged", "stagnation",
               "max_generations", "global_budget", "inner_budget", "time_limit", "interrupted",
               "stall_evals", "no_end_event")
PROGRESS_SOURCES = ("trace", "mixed", "generations")


# ---- loading (untrusted JSON)


def _extras(s: dict) -> dict:
    """The A3 keys of a BASE-TLS-1000S summary, each with a checked type (else None)."""
    demes = s.get("demes") if isinstance(s.get("demes"), dict) else {}
    reasons = s.get("deme_end_reasons") if isinstance(s.get("deme_end_reasons"), dict) else {}
    err = a1._str(s.get("error"))
    werr = a1._str(s.get("wall_progress_error"))
    src = s.get("progress_source")
    return {
        "error": None if err is None else err[:300],
        "demes": a1._int(demes.get("count")),
        "deme_end_reasons": {str(k)[:64]: v for k, v in reasons.items()
                             if a1._int(v) is not None},
        "generations": a1._int(s.get("generations")),
        "demes_without_evals": a1._int(s.get("demes_without_evals")),
        "progress_source": src if src in PROGRESS_SOURCES else None,
        "progress_last_s": a1._num(s.get("progress_last_s")),
        "moses_start_s": a1._num(s.get("moses_start_s")),
        "wall_progress_error": None if werr is None else werr[:300],
    }


def _load_base1000(d: Path, into: dict, rows: list) -> None:
    """The runs of BASE-TLS-1000S in `d/runs/*/summary.json`: `phase1bn_report.clean` plus
    `_extras`, in the layout of `phase1bn_report._load_dir`."""
    for f in sorted(d.glob("runs/*/summary.json")):
        if f.stat().st_size > a1.MAX_JSON_BYTES:
            continue
        try:
            raw = json.loads(f.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        s = a1.clean(raw)
        if s["arm"] != BASE1000 or s["task"] not in DATASETS or s["seed"] not in SPLITS1000:
            continue
        s.update(_extras(raw))
        s["_run_dir"], s["_source"] = str(f.parent), d.name
        into.setdefault(s["task"], {}).setdefault(s["arm"], {})[s["seed"]] = s
        rows.append(s)


def _missing(ds: str, arm: str, seed: int) -> dict:
    """The record of a run without a summary: status "missing" (a failed run)."""
    s = a1.clean({})
    s.update(_extras({}), task=ds, arm=arm, seed=seed, run_id=f"{ds}__{arm}__s{seed}",
             status="missing", _run_dir=None, _source=None)
    return s


def load(a) -> tuple[dict, list[dict]]:
    runs: dict = {}
    rows: list = []
    _load_base1000(Path(a.base_1000s), runs, rows)
    a1._load_dir(Path(a.partb_gpgomea), "GPG-IMS4", runs, rows, Path(a.partb_gpgomea).name,
                 splits=SPLITS1000, as_arm=LS1000)
    a1._load_dir(Path(a.gpgomea_1000s), NOLS1000, runs, rows, Path(a.gpgomea_1000s).name,
                 splits=SPLITS1000)
    a1._load_dir(Path(a.moses_1000s), MOSES1000, runs, rows, Path(a.moses_1000s).name,
                 splits=SPLITS1000)
    for b in a.base_tls.split(","):
        if b:
            a1._load_dir(Path(b), BASE20, runs, rows, Path(b).name)
    # Yacht is out (the user's rule of 2026-12-02)
    runs = {ds: v for ds, v in runs.items() if ds in DATASETS}
    rows = [s for s in rows if s["task"] in DATASETS]
    for s in rows:
        if s["arm"] == LS1000:
            a2._partb_progress(s, Path(a.partb_datasets))
    for arm in PAIRED:
        for ds in DATASETS:
            have = runs.setdefault(ds, {}).setdefault(arm, {})
            for k in SPLITS1000:
                if k not in have:
                    have[k] = _missing(ds, arm, k)
                    rows.append(have[k])
    return runs, rows


# ---- contrasts


def _not_ok(runs: dict, a: str, b: str, problems) -> tuple[int, int]:
    """The failed runs of A and of B in the pairs of `_pooled_contrast`."""
    na = nb = 0
    for p in problems:
        ra, rb = runs.get(p, {}).get(a, {}), runs.get(p, {}).get(b, {})
        for k in set(ra) & set(rb):
            na += ra[k].get("status") != "ok"
            nb += rb[k].get("status") != "ok"
    return na, nb


def _contrast(runs: dict, a: str, b: str, problems, label: str) -> dict:
    r = phase_report._pooled_contrast(f"{a} vs {b}", a, b, runs, list(problems), METRIC)
    r["problem"] = label
    r["a_not_ok"], r["b_not_ok"] = _not_ok(runs, a, b, problems)
    return r


def contrasts(runs: dict) -> list[dict]:
    f7 = [_contrast(runs, BASE1000, b, POOLED5, "pooled5 (Air, Con, EnC, EnH, Tow)")
          for b in (LS1000, NOLS1000)]
    f8 = [_contrast(runs, BASE1000, LS1000, (ds,), ds) for ds in DATASETS]
    return a2._family("F7", "1000s", f7) + a2._family("F8", "1000s", f8)


CONTRAST_FIELDS = a2.CONTRAST_FIELDS + ["a_not_ok", "b_not_ok"]


# ---- medians and run health


MEASURES = {
    **a1.MEASURES,
    "wall_s": lambda s: s["wall_s"],
    "demes": lambda s: s.get("demes"),
    "generations": lambda s: s.get("generations"),
}
MEDIAN_FIELDS = ["budget", "arm", "dataset", "n", "n_not_ok"] + [f"median_{k}" for k in MEASURES]


def medians(runs: dict) -> list[dict]:
    out = []
    for arm in ARMS:
        for name, dss in GROUPS:
            v = [s for ds in dss for s in runs.get(ds, {}).get(arm, {}).values()]
            ok = [s for s in v if s.get("status") == "ok"]
            row = {"budget": BUDGET[arm], "arm": arm, "dataset": name, "n": len(v),
                   "n_not_ok": len(v) - len(ok)}
            for k, fn in MEASURES.items():
                row[f"median_{k}"] = a1._med([fn(s) for s in ok])
            out.append(row)
    return out


HEALTH_FIELDS = (["arm", "dataset", "split", "run_id", "source", "status", "error", "exit_code",
                  "wall_s", "cpu_s", "peak_mb", "actual_evals", "demes", "demes_without_evals",
                  "generations"]
                 + [f"end_{r}" for r in END_REASONS]
                 + ["end_other", "progress_points", "progress_pass", "progress_source",
                    "progress_last_s", "moses_start_s", "size", "wall_progress_error"])


def run_health(rows: list[dict]) -> list[dict]:
    out = []
    base = [s for s in rows if s["arm"] == BASE1000]
    for s in sorted(base, key=lambda s: (DATASETS.index(s["task"]), s["seed"])):
        reasons = s.get("deme_end_reasons") or {}
        row = {
            "arm": s["arm"], "dataset": s["task"], "split": s["seed"], "run_id": s["run_id"],
            "source": s["_source"], "status": s["status"], "error": s.get("error"),
            "exit_code": s["exit_code"], "wall_s": s["wall_s"], "cpu_s": s["cpu_s"],
            "peak_mb": a1.peak_mb(s), "actual_evals": a1.actual_evals(s),
            "demes": s.get("demes"), "demes_without_evals": s.get("demes_without_evals"),
            "generations": s.get("generations"),
            "progress_points": s["progress_points"], "progress_pass": s["progress_check"]["pass"],
            "progress_source": s.get("progress_source"),
            "progress_last_s": s.get("progress_last_s"), "moses_start_s": s.get("moses_start_s"),
            "size": a1.size(s), "wall_progress_error": s.get("wall_progress_error"),
        }
        known = 0
        for r in END_REASONS:
            row[f"end_{r}"] = reasons.get(r, 0) if s["status"] != "missing" else None
            known += reasons.get(r, 0)
        row["end_other"] = (sum(reasons.values()) - known if s["status"] != "missing"
                            else None)
        out.append(row)
    return out


# ---- curves


def _ok_runs(runs: dict, dss, arm: str) -> list[dict]:
    return [s for ds in dss for s in a2._ok_runs(runs, ds, arm)]


def _arm_curves(p3: list[list[tuple]], scale: list[float] | None = None) -> dict:
    """The curves of one arm from the (evaluations, seconds, value) points of its runs: against
    the evaluations (the A2 grid up to the largest final count) and, in `seconds`, against the
    seconds (`SECONDS_GRID` up to the largest final time). `scale`: each run's value is divided
    by its entry."""
    top = max((p[-1][0] for p in p3 if p), default=None)
    xs = a2._evals_grid(top)
    c = a1._curve([[(e, v) for e, _t, v in p] for p in p3], xs, scale)
    c["n_reached"] = a2._reached(p3, xs, 0)
    tp = [sorted((t, v) for _e, t, v in p if t is not None) for p in p3]
    ttop = max((p[-1][0] for p in tp if p), default=None)
    txs = [x for x in SECONDS_GRID if ttop is not None and x <= ttop]
    if ttop is not None and (not txs or txs[-1] < ttop):
        txs.append(round(ttop, 3))
    ct = a1._curve(tp, txs, scale)
    c["seconds"] = {"seconds": txs, "median_best_train_nmse": ct["median_best_train_nmse"],
                    "n_finite": ct["n_finite"], "n_reached": a2._reached(tp, txs, 0),
                    "end": {"median_seconds": ct["end"]["median_evals"],
                            "max_seconds": ct["end"]["max_evals"]}}
    return c


def curves(runs: dict) -> tuple[dict, dict]:
    excluded = sorted(s["run_id"] or f"{ds}__{arm}__s{seed}"
                      for ds in DATASETS for arm in CURVE_ARMS
                      for seed, s in runs.get(ds, {}).get(arm, {}).items()
                      if s.get("status") != "ok")
    meta = {"arms": list(CURVE_ARMS), "datasets": list(DATASETS),
            "grid_evals": "10^(2 + 3k/72) up to the largest final evaluation count of the arm, "
                          "plus that count",
            "grid_seconds": SECONDS_GRID,
            "value": "best training NMSE so far; none yet counts as +inf; after a run's last "
                     "point its final value counts (n_reached: the runs that reached the point)",
            "moses_1000s": "no curve: part B ran MOSES at the log level WARN (no Stats rows)",
            "excluded_not_ok": excluded}
    by_ds: dict = {"meta": meta}
    for ds in DATASETS:
        by_ds[ds] = {arm: _arm_curves([a2.points(s) for s in _ok_runs(runs, (ds,), arm)])
                     for arm in CURVE_ARMS}
    pooled: dict = {"meta": {**meta, "reference": f"the final best training NMSE of {LS1000} "
                                                  "on the same dataset and split"}}
    for name, dss in (("pooled5", POOLED5), ("pooled6", DATASETS)):
        pooled[name] = {}
        for arm in CURVE_ARMS:
            p3, scale, missing = [], [], []
            for ds in dss:
                refs = {s["seed"]: s for s in a2._ok_runs(runs, ds, LS1000)}
                for s in a2._ok_runs(runs, ds, arm):
                    ref = (a1.final_value([(e, v) for e, _t, v in a2.points(refs[s["seed"]])])
                           if s["seed"] in refs else None)
                    if ref is None or ref <= 0 or not math.isfinite(ref):
                        missing.append(f"{ds}__s{s['seed']}")
                        continue
                    p3.append(a2.points(s))
                    scale.append(ref)
            pooled[name][arm] = {**_arm_curves(p3, scale), "no_reference": missing}
    return by_ds, pooled


# ---- output


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    for k in ("--base-1000s", "--partb-gpgomea", "--partb-datasets", "--gpgomea-1000s",
              "--moses-1000s", "--base-tls"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs, rows = load(a)
    a1._write_csv(out / "contrasts.csv", contrasts(runs), CONTRAST_FIELDS)
    a1._write_csv(out / "medians.csv", medians(runs), MEDIAN_FIELDS)
    a1._write_csv(out / "run_health.csv", run_health(rows), HEALTH_FIELDS)
    by_ds, pooled = curves(runs)
    (out / "curves_by_dataset.json").write_text(json.dumps(by_ds, indent=1) + "\n")
    (out / "curves_pooled.json").write_text(json.dumps(pooled, indent=1) + "\n")
    counts = {arm: sum(1 for s in rows if s["arm"] == arm and s["status"] != "missing")
              for arm in ARMS}
    missing = sum(1 for s in rows if s["status"] == "missing")
    print(f"phase1bn A3 report: {counts} runs, {missing} missing -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
