"""Phase 1bn report: C++ GP-GOMEA (GPG-NOLS-20K) vs C++ MOSES (MOSES-CPP-20K) at 20,000
evaluations, with BASE-TLS of round 16 as a reference (`docs/gomea/PHASE1BN-PREREGISTRATION.md`).

Usage (from the repository root)::

    .venv/bin/python tools/gomea/phase1bn_report.py OUT_DIR --gpgomea DIR --moses DIR \
        --base-tls DIR[,DIR]

* `--gpgomea`: the output folder of `configs/gomea/phase1bn/phase1bn-gpgomea.json`
  (`gpgomea_sr_runner.py`), arm GPG-NOLS-20K.
* `--moses`: the output folder of `configs/gomea/phase1bn/phase1bn-moses.json`
  (`moses_sr_runner.py`), arm MOSES-CPP-20K.
* `--base-tls`: the round 16 folders `phase1bk-sr` and `phase1bk-sr-Dow`, arm BASE-TLS (other
  arms in them are ignored).

Each folder has `runs/<run id>/summary.json`. The report reads them as untrusted data: JSON only
(`json.loads`), a file larger than `MAX_JSON_BYTES` is left out, a value that is not a finite
number is None, and only the 7 datasets and splits 81-90 count. It reads no other path from
them. For the two C++ arms it also reads `progress.csv` of the same run folder.

Outputs in OUT_DIR:

* `contrasts.csv`: the families of the pre-registration. Paired by split; the Wilcoxon
  signed-rank test on the log ratio of test NMSE; ratio = exp(median log ratio). The test, the
  Holm adjustment and the verdict rule are those of `phase_report.py` (`_pooled_contrast`,
  `_decide_pooled`: "A better" / "A worse" need Holm p < 0.025 and a ratio <= 0.9 / >= 1/0.9,
  else "tie"). A run that is not ok has the value inf (a pair with one such run counts as a
  large difference, as in `phase_report.py`).
  * F1: GPG-NOLS-20K vs MOSES-CPP-20K, per dataset (7 rows), Holm over the 7.
  * F2: pooled over the 6 datasets without Dow: GPG-NOLS-20K vs MOSES-CPP-20K, BASE-TLS vs
    MOSES-CPP-20K, BASE-TLS vs GPG-NOLS-20K (3 rows), Holm over the 3.
* `medians.csv`: per arm and dataset (and the rows `pooled6`, without Dow, and `pooled7`), the
  medians over the runs that are ok of test NMSE, train NMSE, actual evaluations, CPU s, peak
  memory (MB) and size (`phase_report._nodes`: each tool's own node count), with `n` (runs
  found) and `n_not_ok`. Actual evaluations: `actual_evals` of the C++ arms, `n_evals` of
  BASE-TLS. Descriptive only (amendment A1), for MOSES-CPP-20K with `select_raw`:
  `median_fit_test_nmse` (the test NMSE of the reported program with the a + b*f fit on train)
  and `median_fit_sel_test_nmse` (the test NMSE of the part B rule: the candidate selected and
  scored with that fit, `fit_selection`); empty for the other arms.
* `curves_by_dataset.json` and `curves_pooled.json`: the best training NMSE so far against the
  evaluations (see `curve_value`). The C++ arms use the grid `GRID` (the grid of the round 17
  dashboard) cut at the budget, 20,000; each arm also gets `end`, the medians of the final
  value and of the actual evaluations of its runs (both tools can go past 20,000, GP-GOMEA by up
  to one generation). BASE-TLS has only its own `anytime` checkpoints (200, 400, 1,000, 2,000,
  4,000, 10,000 and 20,000 evaluations), so its curve uses them and not the grid. Per dataset:
  the median over the splits. Pooled: the median over all runs of the value divided by the final
  best training NMSE of MOSES-CPP-20K on the same dataset and split (the last row of its
  `progress.csv`; so MOSES-CPP-20K ends at 1), over all 7 datasets (`all`) and without Dow
  (`no_Dow`). A run that has no value yet at a point (before its first progress row) counts as
  +inf, so a median is null when half of the runs or more have no value; `n_finite` counts the
  runs with a value. Only runs that are ok count; the others are listed in `excluded`.
* `run_health.csv`: one row per run: status, exit code, wall s, CPU s, peak MB, actual
  evaluations, and for the C++ arms the progress points and the end check (`progress_pass`;
  `end_is_best`: MOSES `end_is_cand_best`, GP-GOMEA `end_equals_summary`), the selection rule
  of MOSES (`selection`: "raw" with `select_raw`) and the SHA-256 of the GP-GOMEA binary
  (`binary_sha256`).

The training NMSE of the curves is in % of the variance of the training target. For the C++
arms it is the NMSE of the program's own output (no a + b*f fit); for BASE-TLS it is that of its
per-term least-squares fit. The test NMSE of each arm is the summary's `test_nmse` (the primary
measure). With amendment A1 (`select_raw`), that of MOSES-CPP-20K is the program's own output,
selected on the validation NMSE of the program's own output, as for GPG-NOLS-20K.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_report  # noqa: E402

GPG, MOSES, BASE = "GPG-NOLS-20K", "MOSES-CPP-20K", "BASE-TLS"
ARMS = (GPG, MOSES, BASE)
DATASETS = ("Air", "Con", "EnC", "EnH", "Tow", "Yac", "Dow")
NO_DOW = tuple(d for d in DATASETS if d != "Dow")
SPLITS = tuple(range(81, 91))
BUDGET = 20_000
GRID = sorted({int(round(10 ** (2 + 3 * k / 72))) for k in range(73)} | {BUDGET})
CURVE_GRID = [g for g in GRID if g <= BUDGET]
MAX_JSON_BYTES = 50 * 2**20
METRIC = "test_nmse"


# ---- loading (untrusted JSON)


def _num(v) -> float | None:
    """A finite number, else None (a bool is not a number)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _str(v) -> str | None:
    return v if isinstance(v, str) else None


def _bool(v) -> bool | None:
    return v if isinstance(v, bool) else None


def clean(s: dict) -> dict:
    """The keys that the report uses, each with a checked type (else None). The other keys of
    an untrusted summary are dropped."""
    chk = s.get("progress_check") if isinstance(s.get("progress_check"), dict) else {}
    anytime = []
    for r in s.get("anytime") if isinstance(s.get("anytime"), list) else []:
        if isinstance(r, dict):
            anytime.append({"evals": _num(r.get("evals")),
                            "best_train_nmse": _num(r.get("best_train_nmse")),
                            "reached": _bool(r.get("reached"))})
    out = {k: _num(s.get(k)) for k in ("test_nmse", "train_nmse", "actual_evals", "n_evals",
                                        "cpu_s", "wall_s", "ru_maxrss_kb",
                                        "final_program_nodes", "fit_test_nmse",
                                        "evaluations")}
    fsel = s.get("fit_selection") if isinstance(s.get("fit_selection"), dict) else {}
    out["fit_sel_test_nmse"] = _num(fsel.get("test_nmse"))
    sha = s.get("binary_sha256")
    out["binary_sha256"] = sha if isinstance(sha, str) and len(sha) == 64 and all(
        c in "0123456789abcdef" for c in sha) else None
    out.update({
        "task": _str(s.get("task")), "arm": _str(s.get("arm")), "seed": _int(s.get("seed")),
        "run_id": _str(s.get("run_id")), "status": _str(s.get("status")),
        "selection": s.get("selection") if s.get("selection") in ("raw",) else None,
        "exit_code": _int(s.get("exit_code")), "final_program": _str(s.get("final_program")),
        "progress_points": _int(s.get("progress_points")),
        "progress_check": {k: _bool(chk.get(k))
                           for k in ("pass", "end_is_cand_best", "end_equals_summary")},
        "anytime": anytime,
    })
    return out


def _load_dir(d: Path, arm: str, into: dict, rows: list, source: str,
              splits: tuple = SPLITS, as_arm: str | None = None) -> None:
    """The runs of `arm` in `d/runs/*/summary.json` into `into[task][arm][seed]` (the layout of
    `phase_report._load`), and one record per run into `rows`. Amendment A2: `splits` (default
    81-90) and `as_arm` (store the runs under this arm name; default `arm`)."""
    for f in sorted(d.glob("runs/*/summary.json")):
        if f.stat().st_size > MAX_JSON_BYTES:
            continue
        try:
            s = json.loads(f.read_text())
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(s, dict):
            continue
        s = clean(s)
        if s["arm"] != arm or s["task"] not in DATASETS or s["seed"] not in splits:
            continue
        s["_run_dir"] = str(f.parent)
        s["_source"] = source
        if as_arm is not None:
            s["arm"] = as_arm
        into.setdefault(s["task"], {}).setdefault(s["arm"], {})[s["seed"]] = s
        rows.append(s)


def load(gpgomea: Path, moses: Path, base_tls: list[Path]) -> tuple[dict, list[dict]]:
    runs: dict = {}
    rows: list = []
    _load_dir(gpgomea, GPG, runs, rows, gpgomea.name)
    _load_dir(moses, MOSES, runs, rows, moses.name)
    for b in base_tls:
        _load_dir(b, BASE, runs, rows, b.name)
    return runs, rows


def actual_evals(s: dict) -> float | None:
    return s["actual_evals"] if s["arm"] != BASE else s["n_evals"]


def peak_mb(s: dict) -> float | None:
    return None if s["ru_maxrss_kb"] is None else s["ru_maxrss_kb"] / 1024.0


def size(s: dict) -> int | None:
    """`phase_report._nodes`: GP-GOMEA's own node count, or the node count of a MOSES combo
    program."""
    if s["final_program_nodes"] is None and s["final_program"] is None:
        return None
    return phase_report._nodes(s)


def progress_points(s: dict) -> list[tuple[float, float]]:
    """(evaluations, best training NMSE) of a run: the rows of `progress.csv` (C++ arms) or the
    `anytime` records that were reached (BASE-TLS). A point without a finite value is left
    out."""
    out = []
    if s.get("arm") == BASE:
        for r in s["anytime"]:
            e, v = r["evals"], r["best_train_nmse"]
            if r["reached"] is True and e is not None and v is not None:
                out.append((e, v))
        return sorted(out)
    p = Path(s["_run_dir"]) / "progress.csv"
    if not p.exists():
        return []
    with p.open(newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                e, v = float(r["evals"]), float(r["best_train_nmse"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(e) and math.isfinite(v):
                out.append((e, v))
    return sorted(out)


def curve_value(points: list[tuple[float, float]], at: float) -> float | None:
    """The best training NMSE so far at `at` evaluations: the lowest value of the points at or
    before `at`, or None before the first point."""
    vals = [v for e, v in points if e <= at]
    return min(vals) if vals else None


def final_value(points: list[tuple[float, float]]) -> float | None:
    return min(v for _, v in points) if points else None


# ---- contrasts (the code of phase_report.py)


def contrasts(runs: dict) -> list[dict]:
    out = []
    f1 = []
    for ds in DATASETS:
        r = phase_report._pooled_contrast(f"{GPG} vs {MOSES}", GPG, MOSES, runs, [ds], METRIC)
        r["problem"] = ds
        f1.append(r)
    phase_report._decide_pooled(f1)
    for r in f1:
        r["family"] = "F1"
    out += f1
    f2 = [phase_report._pooled_contrast(f"{a} vs {b}", a, b, runs, list(NO_DOW), METRIC)
          for a, b in ((GPG, MOSES), (BASE, MOSES), (BASE, GPG))]
    phase_report._decide_pooled(f2)
    for r in f2:
        r["family"] = "F2"
        r["problem"] = "pooled6 (no Dow)"
    return out + f2


CONTRAST_FIELDS = ["family", "contrast", "problem", "a", "b", "metric", "pairs", "a_lower",
                   "b_lower", "ties", "median_a", "median_b", "median_log_ratio", "ratio", "p",
                   "p_holm", "verdict"]


# ---- medians and run health


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


MEASURES = {
    "test_nmse": lambda s: s["test_nmse"],
    "train_nmse": lambda s: s["train_nmse"],
    "actual_evals": actual_evals,
    "cpu_s": lambda s: s["cpu_s"],
    "peak_mb": peak_mb,
    "size": size,
    "fit_test_nmse": lambda s: s["fit_test_nmse"],  # descriptive only (amendment A1)
    "fit_sel_test_nmse": lambda s: s["fit_sel_test_nmse"],  # descriptive only (amendment A1)
}
MEDIAN_FIELDS = ["arm", "dataset", "n", "n_not_ok"] + [f"median_{k}" for k in MEASURES]


def medians(runs: dict) -> list[dict]:
    out = []
    groups = [(ds, (ds,)) for ds in DATASETS] + [("pooled6", NO_DOW), ("pooled7", DATASETS)]
    for arm in ARMS:
        for name, dss in groups:
            v = [s for ds in dss for s in runs.get(ds, {}).get(arm, {}).values()]
            ok = [s for s in v if s.get("status") == "ok"]
            row = {"arm": arm, "dataset": name, "n": len(v), "n_not_ok": len(v) - len(ok)}
            for k, fn in MEASURES.items():
                row[f"median_{k}"] = _med([fn(s) for s in ok])
            out.append(row)
    return out


HEALTH_FIELDS = ["arm", "dataset", "split", "run_id", "source", "status", "exit_code", "wall_s",
                 "cpu_s", "peak_mb", "actual_evals", "progress_points", "progress_pass",
                 "end_is_best", "selection", "binary_sha256"]


def run_health(rows: list[dict]) -> list[dict]:
    out = []
    for s in sorted(rows, key=lambda s: (ARMS.index(s["arm"]), DATASETS.index(s["task"]),
                                         s["seed"])):
        chk = s["progress_check"]
        best = chk["end_is_cand_best"] if s["arm"] == MOSES else chk["end_equals_summary"]
        out.append({
            "arm": s["arm"], "dataset": s["task"], "split": s["seed"], "run_id": s["run_id"],
            "source": s["_source"], "status": s["status"], "exit_code": s["exit_code"],
            "wall_s": s["wall_s"], "cpu_s": s["cpu_s"], "peak_mb": peak_mb(s),
            "actual_evals": actual_evals(s), "progress_points": s["progress_points"],
            "progress_pass": chk["pass"], "end_is_best": best,
            "selection": s["selection"], "binary_sha256": s["binary_sha256"],
        })
    return out


# ---- curves


def _median_inf(values: list[float | None]) -> tuple[float | None, int]:
    """The median with None as +inf (no value yet), as None when it is inf; and the number of
    finite values."""
    if not values:
        return None, 0
    m = statistics.median([math.inf if v is None else v for v in values])
    return (m if math.isfinite(m) else None), sum(v is not None for v in values)


def _curve(points_by_run: list[list[tuple[float, float]]], xs: list[float],
           scale: list[float] | None = None) -> dict:
    scale = scale or [1.0] * len(points_by_run)
    med, nf = [], []
    for x in xs:
        vals = []
        for pts, c in zip(points_by_run, scale, strict=True):
            v = curve_value(pts, x)
            vals.append(None if v is None else v / c)
        m, n = _median_inf(vals)
        med.append(m)
        nf.append(n)
    ends = [final_value(p) for p in points_by_run]
    ends = [None if v is None else v / c for v, c in zip(ends, scale, strict=True)]
    last = [p[-1][0] if p else None for p in points_by_run]
    return {"evals": xs, "median_best_train_nmse": med, "n_finite": nf,
            "n_runs": len(points_by_run),
            "end": {"median_best_train_nmse": _median_inf(ends)[0],
                    "median_evals": _med(last),
                    "max_evals": max((e for e in last if e is not None), default=None)}}


def _xs(arm: str) -> list[float]:
    return [200, 400, 1000, 2000, 4000, 10000, 20000] if arm == BASE else CURVE_GRID


def curves(runs: dict) -> tuple[dict, dict]:
    excluded = sorted(s["run_id"] or f"{ds}__{arm}__s{seed}"
                      for ds in DATASETS for arm in ARMS
                      for seed, s in runs.get(ds, {}).get(arm, {}).items()
                      if s.get("status") != "ok")
    meta = {
        "grid": CURVE_GRID, "cut": BUDGET,
        "grid_rule": "sorted({round(10 ** (2 + 3 * k / 72)) for k in range(73)} | {20000}), "
                     "cut at 20000",
        "base_tls_evals": _xs(BASE),
        "value": "best training NMSE so far (lowest value of the progress points at or before "
                 "the evaluations); none yet counts as +inf",
        "excluded_not_ok": excluded,
    }
    by_ds = {"meta": meta}
    pts = {ds: {arm: {seed: progress_points(s)
                      for seed, s in runs.get(ds, {}).get(arm, {}).items()
                      if s.get("status") == "ok"}
                for arm in ARMS} for ds in DATASETS}
    for ds in DATASETS:
        by_ds[ds] = {arm: _curve([pts[ds][arm][k] for k in sorted(pts[ds][arm])], _xs(arm))
                     for arm in ARMS}
    pooled = {"meta": {**meta, "reference": f"the final best training NMSE of {MOSES} on the "
                                            "same dataset and split (last row of its "
                                            "progress.csv)"}}
    for name, dss in (("all", DATASETS), ("no_Dow", NO_DOW)):
        pooled[name] = {}
        for arm in ARMS:
            runs_pts, scale, missing = [], [], []
            for ds in dss:
                ref_runs = pts[ds][MOSES]
                for seed in sorted(pts[ds][arm]):
                    ref = final_value(ref_runs.get(seed, []))
                    if ref is None or ref <= 0:
                        missing.append(f"{ds}__s{seed}")
                        continue
                    runs_pts.append(pts[ds][arm][seed])
                    scale.append(ref)
            pooled[name][arm] = {**_curve(runs_pts, _xs(arm), scale),
                                 "no_reference": missing}
    return by_ds, pooled


# ---- output


def _fmt(v):
    if isinstance(v, float):
        return repr(v)
    return "" if v is None else v


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fields})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--gpgomea", required=True)
    ap.add_argument("--moses", required=True)
    ap.add_argument("--base-tls", required=True, help="comma-separated folders")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = [Path(x) for x in a.base_tls.split(",") if x]
    runs, rows = load(Path(a.gpgomea), Path(a.moses), base)
    _write_csv(out / "contrasts.csv", contrasts(runs), CONTRAST_FIELDS)
    _write_csv(out / "medians.csv", medians(runs), MEDIAN_FIELDS)
    _write_csv(out / "run_health.csv", run_health(rows), HEALTH_FIELDS)
    by_ds, pooled = curves(runs)
    (out / "curves_by_dataset.json").write_text(json.dumps(by_ds, indent=1) + "\n")
    (out / "curves_pooled.json").write_text(json.dumps(pooled, indent=1) + "\n")
    counts = {arm: sum(1 for s in rows if s["arm"] == arm) for arm in ARMS}
    print(f"phase1bn report: {counts} runs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
