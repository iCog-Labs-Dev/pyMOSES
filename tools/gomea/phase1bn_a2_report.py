"""Phase 1bn, amendment A2 report: families F3-F6 (`docs/gomea/PHASE1BN-PREREGISTRATION.md`,
"Amendment A2"), with the loader, the cleaning of untrusted JSON, the medians and the curve code
of `phase1bn_report.py`, and the Wilcoxon, Holm and verdict code of `phase_report.py`.

Usage (from the repository root)::

    .venv/bin/python tools/gomea/phase1bn_a2_report.py OUT_DIR \
        --gpgomea DIR --gpgomea-ls DIR --moses DIR --base-tls DIR[,DIR] \
        --gpgomea-1000s DIR --partb-gpgomea DIR --partb-datasets DIR --moses-1000s DIR

The arms and their run folders (each has `runs/<run id>/summary.json`):

| Budget | Arm | Folder | Splits |
|---|---|---|---|
| 20K | GPG-NOLS-20K | `--gpgomea` (A1) | 81-90 |
| 20K | GPG-LS-20K | `--gpgomea-ls` (A2) | 81-90 |
| 20K | MOSES-CPP-20K | `--moses` (A1) | 81-90 |
| 20K | BASE-TLS | `--base-tls` (round 16) | 81-90 |
| 1000s | GPG-NOLS-1000S | `--gpgomea-1000s` (A2) | 1-10 |
| 1000s | GPG-LS-1000S | `--partb-gpgomea` (part B, arm GPG-IMS4) | 1-10 |
| 1000s | MOSES-1000S | `--moses-1000s` (`rescore_moses_raw.py`) | 1-10 |

Outputs in OUT_DIR:

* `contrasts.csv`: F3 (20K, pooled over the 6 datasets without Dow, Holm over 3: GPG-LS-20K vs
  GPG-NOLS-20K, GPG-LS-20K vs MOSES-CPP-20K, BASE-TLS vs GPG-LS-20K), F4 (20K, per dataset, Holm
  over 7: GPG-LS-20K vs MOSES-CPP-20K), F5 (1000s, pooled over 6, Holm over 2: GPG-NOLS-1000S
  vs MOSES-1000S, GPG-NOLS-1000S vs GPG-LS-1000S) and F6 (1000s, per dataset, Holm over 7:
  GPG-NOLS-1000S vs MOSES-1000S). Test NMSE, paired by split; the columns of
  `phase1bn_report.py` plus `budget`.
* `medians.csv`: per budget, arm and dataset (and `pooled6`, `pooled7`), the medians of
  `phase1bn_report.MEASURES` (test and train NMSE, actual evaluations, CPU s, peak MB, size, and
  the descriptive fitted MOSES values) with `n` and `n_not_ok`.
* `run_health.csv`: one row per run of all 7 arms: the columns of `phase1bn_report.py` plus
  `budget`.
* `curves_by_dataset.json` and `curves_pooled.json`: the 20K arms as in the A1 report (grid cut at
  20,000; BASE-TLS at its checkpoints; pooled relative to the final MOSES-CPP-20K value of the same
  split). The 1000s GP-GOMEA arms per dataset against evaluations (the same log grid up to the
  largest final evaluation count of the arm on the dataset, plus that count) and against seconds
  (the log grid 10^(3k/72), 1 to 1,000 s, up to the largest final time, plus that time). After
  a run's last progress point its final value counts (`n_reached` counts the runs that reached
  the point). MOSES-1000S has no curve:
  part B ran MOSES at the log level WARN, so it has no "Stats:" rows; its `end` gives the medians
  of its evaluations. There is no pooled 1000s curve (no MOSES reference value).

Progress of GPG-LS-1000S (part B ran before `progress.csv`): the rows of its
`stats_generations.txt` (`gpgomea_sr_runner.read_stats_generations`), with the rule of
`train_nmse`: 100 * `best_fit` / var(y) of its `--train` file, which is
`PARTB_DATASETS/<ds>/splits/s<k>/trainval.dat` (a path built here, not read from the run). Its
`actual_evals` is the last row (the stdout count has one more, the "Train fit" line).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpgomea_sr_runner as gpg  # noqa: E402
import phase1bn_report as a1  # noqa: E402
import phase_report  # noqa: E402

NOLS20, LS20, MOSES20, BASE = a1.GPG, "GPG-LS-20K", a1.MOSES, a1.BASE
NOLS1000, LS1000, MOSES1000 = "GPG-NOLS-1000S", "GPG-LS-1000S", "MOSES-1000S"
ARMS20 = (NOLS20, LS20, MOSES20, BASE)
ARMS1000 = (NOLS1000, LS1000, MOSES1000)
BUDGET = {**dict.fromkeys(ARMS20, "20K"), **dict.fromkeys(ARMS1000, "1000s")}
SPLITS1000 = tuple(range(1, 11))
DATASETS, NO_DOW = a1.DATASETS, a1.NO_DOW
METRIC = a1.METRIC
SECONDS_GRID = sorted({round(10 ** (3 * k / 72), 3) for k in range(73)})


def load(a) -> tuple[dict, list[dict]]:
    runs: dict = {}
    rows: list = []
    a1._load_dir(Path(a.gpgomea), NOLS20, runs, rows, Path(a.gpgomea).name)
    a1._load_dir(Path(a.gpgomea_ls), LS20, runs, rows, Path(a.gpgomea_ls).name)
    a1._load_dir(Path(a.moses), MOSES20, runs, rows, Path(a.moses).name)
    for b in a.base_tls.split(","):
        if b:
            a1._load_dir(Path(b), BASE, runs, rows, Path(b).name)
    a1._load_dir(Path(a.gpgomea_1000s), NOLS1000, runs, rows, Path(a.gpgomea_1000s).name,
                 splits=SPLITS1000)
    a1._load_dir(Path(a.partb_gpgomea), "GPG-IMS4", runs, rows, Path(a.partb_gpgomea).name,
                 splits=SPLITS1000, as_arm=LS1000)
    a1._load_dir(Path(a.moses_1000s), MOSES1000, runs, rows, Path(a.moses_1000s).name,
                 splits=SPLITS1000)
    for s in rows:
        if s["arm"] == LS1000:
            _partb_progress(s, Path(a.partb_datasets))
    return runs, rows


def _partb_progress(s: dict, ddir: Path) -> None:
    """GPG-LS-1000S: `_points` (evals, seconds, best training NMSE) from stats_generations.txt
    and `actual_evals` from its last row (see the module docstring)."""
    rows = gpg.read_stats_generations(Path(s["_run_dir"]) / "stats_generations.txt")
    train = ddir / s["task"] / "splits" / f"s{s['seed']}" / "trainval.dat"
    var = gpg._var(train) if train.exists() else None
    s["_points"] = sorted(
        (r["evals"], r["seconds"], 100.0 * r["best_mse"] / var) for r in rows
        if var and r["best_mse"] is not None and math.isfinite(r["best_mse"]))
    s["actual_evals"] = float(rows[-1]["evals"]) if rows else None


def points(s: dict) -> list[tuple[float, float | None, float]]:
    """(evaluations, seconds, best training NMSE) of a run: `progress.csv` of the C++ arms of
    this phase, `_partb_progress` for GPG-LS-1000S, the reached `anytime` records of BASE-TLS
    (no seconds), none for MOSES-1000S."""
    if "_points" in s:
        return s["_points"]
    if s["arm"] == MOSES1000:
        return []
    if s["arm"] == BASE:
        return [(e, None, v) for e, v in a1.progress_points(s)]
    p = Path(s["_run_dir"]) / "progress.csv"
    out = []
    if p.exists():
        with p.open(newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    e, v = float(r["evals"]), float(r["best_train_nmse"])
                except (KeyError, TypeError, ValueError):
                    continue
                try:
                    t = float(r.get("seconds"))
                except (TypeError, ValueError):
                    t = None
                if math.isfinite(e) and math.isfinite(v):
                    out.append((e, t if t is not None and math.isfinite(t) else None, v))
    return sorted(out, key=lambda x: x[0])


# ---- contrasts


def _family(name: str, budget: str, rows: list[dict]) -> list[dict]:
    phase_report._decide_pooled(rows)
    for r in rows:
        r["family"], r["budget"] = name, budget
    return rows


def contrasts(runs: dict) -> list[dict]:
    def pooled(a, b):
        r = phase_report._pooled_contrast(f"{a} vs {b}", a, b, runs, list(NO_DOW), METRIC)
        r["problem"] = "pooled6 (no Dow)"
        return r

    def per_dataset(a, b):
        out = []
        for ds in DATASETS:
            r = phase_report._pooled_contrast(f"{a} vs {b}", a, b, runs, [ds], METRIC)
            r["problem"] = ds
            out.append(r)
        return out

    return (_family("F3", "20K", [pooled(LS20, NOLS20), pooled(LS20, MOSES20), pooled(BASE, LS20)])
            + _family("F4", "20K", per_dataset(LS20, MOSES20))
            + _family("F5", "1000s", [pooled(NOLS1000, MOSES1000), pooled(NOLS1000, LS1000)])
            + _family("F6", "1000s", per_dataset(NOLS1000, MOSES1000)))


CONTRAST_FIELDS = ["family", "budget"] + [f for f in a1.CONTRAST_FIELDS if f != "family"]


# ---- medians and run health


def medians(runs: dict) -> list[dict]:
    out = []
    groups = [(ds, (ds,)) for ds in DATASETS] + [("pooled6", NO_DOW), ("pooled7", DATASETS)]
    for arm in ARMS20 + ARMS1000:
        for name, dss in groups:
            v = [s for ds in dss for s in runs.get(ds, {}).get(arm, {}).values()]
            ok = [s for s in v if s.get("status") == "ok"]
            row = {"budget": BUDGET[arm], "arm": arm, "dataset": name, "n": len(v),
                   "n_not_ok": len(v) - len(ok)}
            for k, fn in a1.MEASURES.items():
                row[f"median_{k}"] = a1._med([fn(s) for s in ok])
            out.append(row)
    return out


MEDIAN_FIELDS = ["budget"] + a1.MEDIAN_FIELDS
HEALTH_FIELDS = ["budget"] + a1.HEALTH_FIELDS


def run_health(rows: list[dict]) -> list[dict]:
    order = ARMS20 + ARMS1000
    out = []
    for s in sorted(rows, key=lambda s: (order.index(s["arm"]), DATASETS.index(s["task"]),
                                         s["seed"])):
        chk = s["progress_check"]
        best = chk["end_is_cand_best"] if s["arm"] == MOSES20 else chk["end_equals_summary"]
        out.append({
            "budget": BUDGET[s["arm"]], "arm": s["arm"], "dataset": s["task"], "split": s["seed"],
            "run_id": s["run_id"], "source": s["_source"], "status": s["status"],
            "exit_code": s["exit_code"], "wall_s": s["wall_s"], "cpu_s": s["cpu_s"],
            "peak_mb": a1.peak_mb(s), "actual_evals": a1.actual_evals(s),
            "progress_points": s["progress_points"], "progress_pass": chk["pass"],
            "end_is_best": best, "selection": s["selection"],
            "binary_sha256": s["binary_sha256"],
        })
    return out


# ---- curves


def _ok_runs(runs: dict, ds: str, arm: str) -> list[dict]:
    return [runs[ds][arm][k] for k in sorted(runs.get(ds, {}).get(arm, {}))
            if runs[ds][arm][k].get("status") == "ok"]


def _evals_grid(top: float | None) -> list[int]:
    """The log grid of the A1 report from 100 up to `top`, plus `top` itself (the largest final
    evaluation count of the arm on the dataset)."""
    if top is None:
        return []
    out, k = [], 0
    while (g := int(round(10 ** (2 + 3 * k / 72)))) <= top:
        out.append(g)
        k += 1
    if not out or out[-1] < top:
        out.append(int(top))
    return out


def _reached(pts_by_run: list[list], xs: list[float], col: int) -> list[int]:
    return [sum(1 for p in pts_by_run if p and p[-1][col] is not None and p[-1][col] >= x)
            for x in xs]


def curves(runs: dict) -> tuple[dict, dict]:
    excluded = sorted(s["run_id"] or f"{ds}__{arm}__s{seed}"
                      for ds in DATASETS for arm in ARMS20 + ARMS1000
                      for seed, s in runs.get(ds, {}).get(arm, {}).items()
                      if s.get("status") != "ok")
    meta = {"grid_20k": a1.CURVE_GRID, "cut_20k": a1.BUDGET, "base_tls_evals": a1._xs(BASE),
            "grid_1000s_evals": "the A1 grid extended to the largest final evaluation count of "
                                "the arm on the dataset",
            "grid_1000s_seconds": SECONDS_GRID,
            "value": "best training NMSE so far; none yet counts as +inf; after a run's last "
                     "point its final value counts (n_reached: the runs that reached the point)",
            "moses_1000s": "no curve: part B ran MOSES at the log level WARN (no Stats rows)",
            "excluded_not_ok": excluded}
    by_ds: dict = {"meta": meta}
    for ds in DATASETS:
        by_ds[ds] = {}
        for arm in ARMS20:
            pts = [[(e, v) for e, _t, v in points(s)] for s in _ok_runs(runs, ds, arm)]
            by_ds[ds][arm] = a1._curve(pts, a1._xs(arm))
        for arm in (NOLS1000, LS1000):
            p3 = [points(s) for s in _ok_runs(runs, ds, arm)]
            top = max((p[-1][0] for p in p3 if p), default=None)
            xs = _evals_grid(top)
            c = a1._curve([[(e, v) for e, _t, v in p] for p in p3], xs)
            c["n_reached"] = _reached(p3, xs, 0)
            tp = [sorted(((t, v) for _e, t, v in p if t is not None)) for p in p3]
            ttop = max((p[-1][0] for p in tp if p), default=None)
            txs = [x for x in SECONDS_GRID if ttop is not None and x <= ttop]
            if ttop is not None and (not txs or txs[-1] < ttop):
                txs.append(round(ttop, 3))
            ct = a1._curve(tp, txs)
            secs = {"seconds": txs, "median_best_train_nmse": ct["median_best_train_nmse"],
                    "n_finite": ct["n_finite"], "n_reached": _reached(tp, txs, 0)}
            by_ds[ds][arm] = {**c, "seconds": secs}
        m = _ok_runs(runs, ds, MOSES1000)
        by_ds[ds][MOSES1000] = {"n_runs": len(m), "end": {
            "median_evals": a1._med([a1.actual_evals(s) for s in m]),
            "max_evals": max((a1.actual_evals(s) for s in m
                              if a1.actual_evals(s) is not None), default=None)}}
    pooled: dict = {"meta": {**meta, "reference": f"the final best training NMSE of {MOSES20} on "
                                                  "the same dataset and split; 20K arms only"}}
    for name, dss in (("all", DATASETS), ("no_Dow", NO_DOW)):
        pooled[name] = {}
        for arm in ARMS20:
            pts_runs, scale, missing = [], [], []
            for ds in dss:
                ref_runs = {s["seed"]: s for s in _ok_runs(runs, ds, MOSES20)}
                for s in _ok_runs(runs, ds, arm):
                    ref = a1.final_value([(e, v) for e, _t, v in points(ref_runs[s["seed"]])]
                                         ) if s["seed"] in ref_runs else None
                    if ref is None or ref <= 0:
                        missing.append(f"{ds}__s{s['seed']}")
                        continue
                    pts_runs.append([(e, v) for e, _t, v in points(s)])
                    scale.append(ref)
            pooled[name][arm] = {**a1._curve(pts_runs, a1._xs(arm), scale),
                                 "no_reference": missing}
    return by_ds, pooled


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    for k in ("--gpgomea", "--gpgomea-ls", "--moses", "--base-tls", "--gpgomea-1000s",
              "--partb-gpgomea", "--partb-datasets", "--moses-1000s"):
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
    counts = {arm: sum(1 for s in rows if s["arm"] == arm) for arm in ARMS20 + ARMS1000}
    print(f"phase1bn A2 report: {counts} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
