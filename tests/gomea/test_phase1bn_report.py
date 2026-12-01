"""Phase 1bn: ``tools/gomea/phase1bn_report.py`` on small fake run folders (no data rows).

* The families F1 and F2 with the Wilcoxon, Holm and verdict code of ``phase_report.py``.
* ``medians.csv``, ``run_health.csv`` and the two curve files.
* Untrusted input: a summary that is not JSON, a value that is not a number, other arms and
  other splits are left out.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import phase1bn_report as rep  # noqa: E402

SPLITS = list(range(81, 91))
P1 = 1.0 / 512.0  # the exact two-sided Wilcoxon p of 10 pairs with the same sign


def _moses_test(k: int) -> float:
    return 10.0 + k


def _write_run(root: Path, ds: str, arm: str, seed: int, summary: dict,
               progress: list[tuple] | None = None) -> Path:
    d = root / "runs" / f"{ds}__{arm}__s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    s = {"run_id": d.name, "task": ds, "arm": arm, "seed": seed, "status": "ok",
         "exit_code": 0, "wall_s": 10.0, "cpu_s": 9.0, "ru_maxrss_kb": 2048, **summary}
    (d / "summary.json").write_text(json.dumps(s))
    if progress is not None:
        lines = ["evals,seconds,best_train_nmse,x"]
        lines += [f"{e},{0.5},{v},0" for e, v in progress]
        (d / "progress.csv").write_text("\n".join(lines) + "\n")
    return d


MOSES_PROGRESS = [(511, 50.0), (3000, 20.0), (20000, 10.0)]
GPG_PROGRESS = [(2072, 30.0), (9000, 8.0), (21771, 5.0)]
BASE_ANYTIME = [{"evals": e, "frac": e / 20000, "best_train_nmse": v, "reached": True,
                 "log_evals": e} for e, v in ((200, 90.0), (400, 80.0), (1000, 40.0),
                                              (2000, 30.0), (4000, 20.0), (10000, 12.0),
                                              (20000, 6.0))]


def fake_runs(tmp_path: Path) -> dict:
    """Air and Dow, 10 splits each. GP-GOMEA has 0.5x the test NMSE of MOSES on Air and 2x on
    Dow; BASE-TLS has 0.8x on both."""
    g, m = tmp_path / "phase1bn-gpgomea", tmp_path / "phase1bn-moses"
    b1, b2 = tmp_path / "phase1bk-sr", tmp_path / "phase1bk-sr-Dow"
    for ds, gf in (("Air", 0.5), ("Dow", 2.0)):
        base = b2 if ds == "Dow" else b1
        for i, seed in enumerate(SPLITS):
            t = _moses_test(i)
            _write_run(m, ds, rep.MOSES, seed,
                       {"test_nmse": t, "train_nmse": t - 1, "n_evals": 20000,
                        "actual_evals": 20000, "final_program": "+($1 *(2 $2))",
                        "selection": "raw", "fit_test_nmse": 0.9 * t,
                        "fit_selection": {"index": 1, "test_nmse": 0.7 * t},
                        "progress_points": 3,
                        "progress_check": {"pass": True, "end_is_cand_best": True}},
                       MOSES_PROGRESS)
            _write_run(g, ds, rep.GPG, seed,
                       {"test_nmse": gf * t, "train_nmse": gf * t - 1, "evaluations": 21772.0,
                        "actual_evals": 21771, "final_program_nodes": 31.0,
                        "final_program": "(x0*x1)", "progress_points": 3,
                        "binary_sha256": "ab" * 32,
                        "progress_check": {"pass": True, "end_equals_summary": False}},
                       GPG_PROGRESS)
            _write_run(base, ds, rep.BASE, seed,
                       {"test_nmse": 0.8 * t, "train_nmse": 0.8 * t - 1, "n_evals": 20000,
                        "final_program": "+($1 $2)", "anytime": BASE_ANYTIME})
            # other arms and splits in the round 16 folders are left out
            _write_run(base, ds, "TLS-RV", seed, {"test_nmse": 1e-9})
        _write_run(base, ds, rep.BASE, 5, {"test_nmse": 1e-9})
    return {"gpgomea": g, "moses": m, "base": [b1, b2]}


def _load(tmp_path):
    d = fake_runs(tmp_path)
    return d, rep.load(d["gpgomea"], d["moses"], d["base"])


def test_the_grid():
    assert rep.CURVE_GRID[0] == 100 and rep.CURVE_GRID[-1] == 20000
    assert 21544 in rep.GRID and 21544 not in rep.CURVE_GRID
    assert len(rep.CURVE_GRID) == 57  # k = 0..55 (10^4.27 < 20,000) plus 20,000


def test_load_keeps_only_the_three_arms_and_splits_81_to_90(tmp_path):
    _d, (runs, rows) = _load(tmp_path)
    assert len(rows) == 60
    assert sorted(runs) == ["Air", "Dow"]
    assert all(sorted(runs[ds]) == sorted(rep.ARMS) for ds in runs)
    assert all(sorted(runs[ds][a]) == SPLITS for ds in runs for a in rep.ARMS)


def test_untrusted_input(tmp_path):
    d, _ = _load(tmp_path)
    bad = d["gpgomea"] / "runs" / "Air__GPG-NOLS-20K__s81" / "summary.json"
    s = json.loads(bad.read_text())
    s.update(test_nmse="1e-9", cpu_s=True, final_program_nodes="31", anytime="x",
             progress_check={"pass": "yes"}, extra={"__class__": "x"},
             binary_sha256="../../etc/passwd", selection="fitted", fit_selection=[1])
    bad.write_text(json.dumps(s))
    (d["moses"] / "runs" / "Air__MOSES-CPP-20K__s82" / "summary.json").write_text("{not json")
    runs, rows = rep.load(d["gpgomea"], d["moses"], d["base"])
    g = runs["Air"][rep.GPG][81]
    assert g["test_nmse"] is None and g["cpu_s"] is None and g["final_program_nodes"] is None
    assert g["progress_check"]["pass"] is None and "extra" not in g
    assert g["binary_sha256"] is None and g["selection"] is None
    assert g["fit_sel_test_nmse"] is None
    assert 82 not in runs["Air"][rep.MOSES] and len(rows) == 59


def test_contrasts_f1_and_f2(tmp_path):
    _d, (runs, _rows) = _load(tmp_path)
    rows = rep.contrasts(runs)
    f1 = [r for r in rows if r["family"] == "F1"]
    f2 = [r for r in rows if r["family"] == "F2"]
    assert [r["problem"] for r in f1] == list(rep.DATASETS) and len(f2) == 3
    air, dow = f1[0], f1[-1]
    assert (air["pairs"], air["a_lower"], air["b_lower"], air["ties"]) == (10, 10, 0, 0)
    assert air["ratio"] == pytest.approx(0.5) and air["p"] == pytest.approx(P1)
    assert air["p_holm"] == pytest.approx(7 * P1) and air["verdict"] == "A better"
    assert dow["ratio"] == pytest.approx(2.0) and dow["verdict"] == "A worse"
    assert dow["p_holm"] == pytest.approx(7 * P1)  # the step-down keeps the running maximum
    for r in f1[1:-1]:
        assert r["pairs"] == 0 and r["p"] == 1.0 and r["verdict"] == "tie"
    # F2: pooled without Dow (only Air has runs here), Holm over the 3
    assert [(r["a"], r["b"]) for r in f2] == [(rep.GPG, rep.MOSES), (rep.BASE, rep.MOSES),
                                              (rep.BASE, rep.GPG)]
    assert all(r["pairs"] == 10 and r["p_holm"] == pytest.approx(3 * P1) for r in f2)
    assert [r["verdict"] for r in f2] == ["A better", "A better", "A worse"]
    assert f2[2]["ratio"] == pytest.approx(1.6)


def test_a_run_that_is_not_ok_counts_as_inf(tmp_path):
    d, _ = _load(tmp_path)
    p = d["gpgomea"] / "runs" / "Air__GPG-NOLS-20K__s81" / "summary.json"
    s = json.loads(p.read_text())
    p.write_text(json.dumps({**s, "status": "timeout"}))
    runs, _rows = rep.load(d["gpgomea"], d["moses"], d["base"])
    air = rep.contrasts(runs)[0]
    assert (air["a_lower"], air["b_lower"]) == (9, 1)
    med = {(r["arm"], r["dataset"]): r for r in rep.medians(runs)}
    assert med[(rep.GPG, "Air")]["n"] == 10 and med[(rep.GPG, "Air")]["n_not_ok"] == 1
    by_ds, _pooled = rep.curves(runs)
    assert by_ds["Air"][rep.GPG]["n_runs"] == 9
    assert "Air__GPG-NOLS-20K__s81" in by_ds["meta"]["excluded_not_ok"]


def test_medians(tmp_path):
    _d, (runs, _rows) = _load(tmp_path)
    med = {(r["arm"], r["dataset"]): r for r in rep.medians(runs)}
    m = med[(rep.MOSES, "Air")]
    assert m["n"] == 10 and m["n_not_ok"] == 0
    assert m["median_test_nmse"] == pytest.approx(14.5)
    assert med[(rep.GPG, "Air")]["median_test_nmse"] == pytest.approx(7.25)
    assert med[(rep.GPG, "Dow")]["median_actual_evals"] == 21771
    assert med[(rep.BASE, "Dow")]["median_actual_evals"] == 20000
    assert m["median_peak_mb"] == 2.0 and m["median_cpu_s"] == 9.0
    assert med[(rep.GPG, "Air")]["median_size"] == 31  # GP-GOMEA's own node count
    assert m["median_size"] == 7  # +($1 *(2 $2)): "(" twice plus 5 atoms (phase_report._nodes)
    assert med[(rep.MOSES, "pooled6")]["n"] == 10 and med[(rep.MOSES, "pooled7")]["n"] == 20
    assert med[(rep.MOSES, "Con")]["n"] == 0 and med[(rep.MOSES, "Con")]["median_test_nmse"] is None
    # amendment A1: the fitted MOSES values are descriptive columns
    assert m["median_fit_test_nmse"] == pytest.approx(0.9 * 14.5)
    assert m["median_fit_sel_test_nmse"] == pytest.approx(0.7 * 14.5)
    assert med[(rep.GPG, "Air")]["median_fit_test_nmse"] is None


def test_run_health(tmp_path):
    _d, (_runs, rows) = _load(tmp_path)
    h = rep.run_health(rows)
    assert len(h) == 60 and [r["arm"] for r in h[:1]] == [rep.GPG]
    g = next(r for r in h if r["arm"] == rep.GPG)
    assert g["actual_evals"] == 21771 and g["progress_pass"] is True
    assert g["end_is_best"] is False and g["peak_mb"] == 2.0 and g["status"] == "ok"
    assert g["binary_sha256"] == "ab" * 32 and g["selection"] is None
    m = next(r for r in h if r["arm"] == rep.MOSES)
    assert m["end_is_best"] is True and m["progress_points"] == 3 and m["selection"] == "raw"
    b = next(r for r in h if r["arm"] == rep.BASE)
    assert b["actual_evals"] == 20000 and b["progress_pass"] is None


def test_curve_value():
    pts = [(511, 50.0), (3000, 20.0), (20000, 10.0)]
    assert rep.curve_value(pts, 510) is None
    assert rep.curve_value(pts, 511) == 50.0 and rep.curve_value(pts, 19999) == 20.0
    assert rep.final_value(pts) == 10.0 and rep.final_value([]) is None


def test_curves(tmp_path):
    _d, (runs, _rows) = _load(tmp_path)
    by_ds, pooled = rep.curves(runs)
    m, g, b = (by_ds["Air"][a] for a in (rep.MOSES, rep.GPG, rep.BASE))
    grid = m["evals"]
    assert grid == rep.CURVE_GRID and b["evals"] == [200, 400, 1000, 2000, 4000, 10000, 20000]

    def at(curve, x):
        return curve["median_best_train_nmse"][curve["evals"].index(x)]

    assert at(m, 100) is None and m["n_finite"][0] == 0
    first_after_511 = next(x for x in grid if x >= 511)
    assert at(m, first_after_511) == 50.0 and at(m, 20000) == 10.0
    # GP-GOMEA passes 20,000 (21,771): its value at 20,000 is the row at 9,000; `end` has the
    # last row
    assert at(g, 20000) == 8.0
    assert g["end"] == {"median_best_train_nmse": 5.0, "median_evals": 21771,
                        "max_evals": 21771}
    assert b["median_best_train_nmse"] == [90.0, 80.0, 40.0, 30.0, 20.0, 12.0, 6.0]
    # pooled: relative to the final MOSES value of the same split (10)
    pm, pg, pb = (pooled["all"][a] for a in (rep.MOSES, rep.GPG, rep.BASE))
    assert at(pm, 20000) == 1.0 and pm["end"]["median_best_train_nmse"] == 1.0
    assert at(pg, 20000) == pytest.approx(0.8)
    assert pg["end"]["median_best_train_nmse"] == pytest.approx(0.5)
    assert pb["median_best_train_nmse"][-1] == pytest.approx(0.6)
    assert pm["n_runs"] == 20 and pooled["no_Dow"][rep.MOSES]["n_runs"] == 10
    assert pg["no_reference"] == []
    assert "reference" in pooled["meta"] and pooled["meta"]["cut"] == 20000


def test_a_run_without_a_moses_reference_is_left_out_of_the_pooled_curve(tmp_path):
    d, _ = _load(tmp_path)
    (d["moses"] / "runs" / "Air__MOSES-CPP-20K__s83" / "progress.csv").unlink()
    runs, _rows = rep.load(d["gpgomea"], d["moses"], d["base"])
    _by_ds, pooled = rep.curves(runs)
    assert pooled["all"][rep.GPG]["no_reference"] == ["Air__s83"]
    assert pooled["all"][rep.GPG]["n_runs"] == 19


def test_main_writes_the_five_files(tmp_path):
    d = fake_runs(tmp_path / "in")
    out = tmp_path / "out"
    assert rep.main([str(out), "--gpgomea", str(d["gpgomea"]), "--moses", str(d["moses"]),
                     "--base-tls", ",".join(map(str, d["base"]))]) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == ["contrasts.csv", "curves_by_dataset.json", "curves_pooled.json",
                     "medians.csv", "run_health.csv"]
    with (out / "contrasts.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == rep.CONTRAST_FIELDS and len(rows) == 10
    assert rows[0]["verdict"] == "A better" and float(rows[0]["ratio"]) == pytest.approx(0.5)
    with (out / "medians.csv").open() as fh:
        assert list(csv.DictReader(fh))[0].keys() == set(rep.MEDIAN_FIELDS)
    with (out / "run_health.csv").open() as fh:
        assert len(list(csv.DictReader(fh))) == 60
    j = json.loads((out / "curves_pooled.json").read_text())
    assert not any(isinstance(v, float) and not math.isfinite(v)
                   for v in j["all"][rep.GPG]["median_best_train_nmse"] if v is not None)
