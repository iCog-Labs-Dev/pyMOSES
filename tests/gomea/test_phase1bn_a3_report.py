"""Phase 1bn, amendment A3: ``tools/gomea/phase1bn_a3_report.py`` on small fake run folders (no
data rows): the families F7 and F8 with the code of ``phase_report.py`` (their sizes and Holm
sizes), a failed or missing run as a loss, no Yacht in any output, the medians, the run health
and the progress curves against the evaluations and the seconds.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1bn_a3_report as rep  # noqa: E402
from test_phase1bn_report import P1, _moses_test, _write_run  # noqa: E402

DATASETS = ["Air", "Con", "EnC", "EnH", "Tow", "Dow"]
SPLITS1000 = list(range(1, 11))
SPLITS20 = list(range(81, 91))
# the test NMSE of BASE-TLS-1000S as a share of that of GPG-LS-1000S: better on 4 datasets, worse
# on Tow, the same on Dow
SHARE = {"Air": 0.5, "Con": 0.5, "EnC": 0.5, "EnH": 0.5, "Tow": 2.0, "Dow": 1.0, "Yac": 0.01}
BASE_T = [(500, 2.0, 80.0), (5000, 100.0, 40.0), (30000, 1000.2, 20.0)]
NOLS_T = [(5000, 1.0, 60.0), (900000, 300.0, 30.0), (2000000, 1000.5, 15.0)]
STATS_HEAD = "gen\ttime\tevals\tbest_fit\tbest_size\tpop_size\n"
# part B GP-GOMEA: best_fit is an MSE on the original target; var(trainval y) = 25 below, so the
# training NMSE is 40, 20 and 10
LS_STATS = [(1, 0.7, 19515, 10.0), (2, 1.6, 40377, 5.0), (3, 998.0, 3000000, 2.5)]


def _progress(d: Path, pts) -> None:
    (d / "progress.csv").write_text("evals,seconds,best_train_nmse,point\n"
                                    + "".join(f"{e},{s},{v},x\n" for e, s, v in pts))


def fake_a3(root: Path):
    b1000, ls = root / "phase1bn-base-1000s", root / "phase1f-B-gpgomea"
    nols, mos = root / "phase1bn-gpgomea-1000s", root / "partB-moses-raw"
    pdata = root / "datasets"
    b20, b20d = root / "phase1bk-sr", root / "phase1bk-sr-Dow"
    for ds in [*DATASETS, "Yac"]:
        for i, k in enumerate(SPLITS1000):
            t = _moses_test(i)
            d = _write_run(b1000, ds, rep.BASE1000, k, {
                "test_nmse": SHARE[ds] * t, "train_nmse": 0.5 * t, "n_evals": 30000,
                "actual_evals": 30000, "final_program": "+($1 $2)", "demes": {"count": 3},
                "deme_end_reasons": {"converged": 2, "time_limit": 1}, "generations": 12,
                "demes_without_evals": 1, "progress_points": 3, "progress_source": "trace",
                "progress_check": {"pass": True}, "progress_last_s": 1000.2,
                "moses_start_s": 0.3, "wall_s": 1003.0})
            _progress(d, BASE_T)
            d = _write_run(ls, ds, "GPG-IMS4", k, {"test_nmse": t, "train_nmse": t - 1,
                                                   "evaluations": 3000001.0,
                                                   "final_program_nodes": 29.0})
            (d / "stats_generations.txt").write_text(
                STATS_HEAD + "".join(f"{g}\t{s}\t{e}\t{v:f}\t31\t500\n"
                                     for g, s, e, v in LS_STATS))
            sd = pdata / ds / "splits" / f"s{k}"
            sd.mkdir(parents=True)
            (sd / "trainval.dat").write_text("1 0\n2 10\n3 0\n4 10\n")  # var(y) = 25
            d = _write_run(nols, ds, rep.NOLS1000, k, {
                "test_nmse": 2.0 * t, "train_nmse": t, "actual_evals": 2000000,
                "final_program_nodes": 31.0, "progress_points": 3,
                "progress_check": {"pass": True, "end_equals_summary": True}})
            _progress(d, NOLS_T)
            _write_run(mos, ds, rep.MOSES1000, k, {
                "test_nmse": 3.0 * t, "train_nmse": t, "n_evals": 61406, "actual_evals": 61406,
                "final_program": "+($1 $2)", "selection": "raw"})
        for i, k in enumerate(SPLITS20):
            _write_run(b20d if ds == "Dow" else b20, ds, rep.BASE20, k, {
                "test_nmse": 0.7 * _moses_test(i), "train_nmse": 1.0, "n_evals": 20000,
                "final_program": "+($1 $2)"})
    return type("A", (), {"base_1000s": str(b1000), "partb_gpgomea": str(ls),
                          "partb_datasets": str(pdata), "gpgomea_1000s": str(nols),
                          "moses_1000s": str(mos), "base_tls": f"{b20},{b20d}"})



def _args(a) -> list[str]:
    return ["--base-1000s", a.base_1000s, "--partb-gpgomea", a.partb_gpgomea,
            "--partb-datasets", a.partb_datasets, "--gpgomea-1000s", a.gpgomea_1000s,
            "--moses-1000s", a.moses_1000s, "--base-tls", a.base_tls]


def test_load_has_the_five_arms_without_yacht(tmp_path):
    runs, rows = rep.load(fake_a3(tmp_path))
    assert sorted(runs) == sorted(DATASETS)
    for ds in DATASETS:
        for arm in (rep.BASE1000, rep.LS1000, rep.NOLS1000, rep.MOSES1000):
            assert sorted(runs[ds][arm]) == SPLITS1000
        assert sorted(runs[ds][rep.BASE20]) == SPLITS20
    assert len(rows) == 6 * 50 and not any(s["task"] == "Yac" for s in rows)
    s = runs["Air"][rep.BASE1000][1]
    assert s["demes"] == 3 and s["generations"] == 12 and s["progress_source"] == "trace"
    assert s["deme_end_reasons"] == {"converged": 2, "time_limit": 1}
    assert runs["Air"][rep.LS1000][1]["_points"][-1] == (3000000, 998.0, 10.0)


def test_the_families_and_their_holm_sizes(tmp_path):
    runs, _rows = rep.load(fake_a3(tmp_path))
    rows = rep.contrasts(runs)
    f7 = [r for r in rows if r["family"] == "F7"]
    f8 = [r for r in rows if r["family"] == "F8"]
    assert len(rows) == 8 and len(f7) == 2 and len(f8) == 6
    assert [(r["a"], r["b"]) for r in f7] == [(rep.BASE1000, rep.LS1000),
                                              (rep.BASE1000, rep.NOLS1000)]
    assert all(r["pairs"] == 50 and r["problem"].startswith("pooled5") for r in f7)
    assert [r["ratio"] for r in f7] == pytest.approx([0.5, 0.25])
    # Holm over 2: the larger p is not changed, the smaller is doubled (and is not larger)
    ps = sorted(r["p"] for r in f7)
    assert sorted(r["p_holm"] for r in f7) == pytest.approx([2 * ps[0], max(2 * ps[0], ps[1])])
    assert [r["verdict"] for r in f7] == ["A better", "A better"]
    assert [r["problem"] for r in f8] == DATASETS and all(r["pairs"] == 10 for r in f8)
    assert all((r["a"], r["b"]) == (rep.BASE1000, rep.LS1000) for r in f8)
    # five datasets with 10 pairs of one sign (p = 1/512 each) and Dow with 10 ties (p = 1):
    # Holm over 6
    assert [r["p_holm"] for r in f8] == pytest.approx([6 * P1] * 5 + [1.0])
    assert [r["verdict"] for r in f8] == ["A better"] * 4 + ["A worse", "tie"]
    assert all(r["budget"] == "1000s" and r["a_not_ok"] == r["b_not_ok"] == 0 for r in rows)


def _summary(a, ds: str, k: int) -> Path:
    return Path(a.base_1000s) / "runs" / f"{ds}__{rep.BASE1000}__s{k}" / "summary.json"


def test_a_failed_or_missing_run_is_a_loss(tmp_path):
    a = fake_a3(tmp_path)
    p = _summary(a, "Air", 1)
    s = json.loads(p.read_text())
    p.write_text(json.dumps({**s, "status": "timeout", "test_nmse": None}))
    _summary(a, "Con", 2).unlink()  # a run without a summary
    runs, rows = rep.load(a)
    f8 = {r["problem"]: r for r in rep.contrasts(runs) if r["family"] == "F8"}
    for ds in ("Air", "Con"):
        r = f8[ds]
        assert r["pairs"] == 10 and r["a_lower"] == 9 and r["b_lower"] == 1, ds
        assert r["a_not_ok"] == 1 and r["b_not_ok"] == 0
    f7 = [r for r in rep.contrasts(runs) if r["family"] == "F7"]
    assert all(r["a_not_ok"] == 2 and r["pairs"] == 50 for r in f7)
    h = {(r["dataset"], r["split"]): r for r in rep.run_health(rows)}
    assert len(h) == 60
    assert h[("Air", 1)]["status"] == "timeout" and h[("Con", 2)]["status"] == "missing"
    assert h[("Con", 2)]["end_converged"] is None and h[("Air", 2)]["end_converged"] == 2
    med = {(r["arm"], r["dataset"]): r for r in rep.medians(runs)}
    assert med[(rep.BASE1000, "Con")]["n"] == 10 and med[(rep.BASE1000, "Con")]["n_not_ok"] == 1
    assert med[(rep.BASE1000, "pooled5")]["n_not_ok"] == 2
    # the failed runs are not in the curves
    by_ds, _pooled = rep.curves(runs)
    assert by_ds["Air"][rep.BASE1000]["n_runs"] == 9
    assert {"Air__BASE-TLS-1000S__s1", "Con__BASE-TLS-1000S__s2"} <= set(
        by_ds["meta"]["excluded_not_ok"])


def test_a_missing_partner_run_is_a_loss_of_the_partner(tmp_path):
    a = fake_a3(tmp_path)
    (Path(a.partb_gpgomea) / "runs" / "Tow__GPG-IMS4__s3" / "summary.json").unlink()
    runs, _rows = rep.load(a)
    assert runs["Tow"][rep.LS1000][3]["status"] == "missing"
    f8 = {r["problem"]: r for r in rep.contrasts(runs) if r["family"] == "F8"}
    # on Tow BASE-TLS-1000S is worse in 9 pairs; the missing partner run gives it the 10th
    assert f8["Tow"]["a_lower"] == 1 and f8["Tow"]["b_not_ok"] == 1


def test_medians_and_run_health(tmp_path):
    runs, rows = rep.load(fake_a3(tmp_path))
    med = {(r["arm"], r["dataset"]): r for r in rep.medians(runs)}
    assert len(med) == 5 * 8
    assert {d for _a, d in med} == {*DATASETS, "pooled5", "pooled6"}
    b = med[(rep.BASE1000, "pooled6")]
    assert b["n"] == 60 and b["median_actual_evals"] == 30000 and b["median_demes"] == 3
    assert b["median_generations"] == 12 and b["median_wall_s"] == 1003.0
    assert b["median_size"] == 4 and b["budget"] == "1000s"
    assert med[(rep.BASE20, "Dow")]["budget"] == "20K" and med[(rep.BASE20, "Dow")]["n"] == 10
    assert med[(rep.BASE20, "pooled5")]["median_actual_evals"] == 20000
    assert med[(rep.LS1000, "pooled5")]["median_actual_evals"] == 3000000
    h = rep.run_health(rows)
    assert len(h) == 60 and {r["arm"] for r in h} == {rep.BASE1000}
    assert [r["dataset"] for r in h[::10]] == DATASETS
    r = h[0]
    assert r["end_converged"] == 2 and r["end_time_limit"] == 1 and r["end_other"] == 0
    assert r["demes"] == 3 and r["demes_without_evals"] == 1 and r["progress_points"] == 3
    assert r["progress_pass"] is True and r["actual_evals"] == 30000 and r["peak_mb"] == 2.0
    assert set(rep.HEALTH_FIELDS) >= {"status", "wall_s", "cpu_s", "peak_mb", "actual_evals",
                                      "demes", "generations", "progress_points"}


def test_curves_against_evaluations_and_seconds(tmp_path):
    runs, _rows = rep.load(fake_a3(tmp_path))
    by_ds, pooled = rep.curves(runs)
    assert set(by_ds) == {"meta", *DATASETS}
    assert set(by_ds["Air"]) == set(rep.CURVE_ARMS) and rep.MOSES1000 not in by_ds["Air"]
    c = by_ds["Air"][rep.BASE1000]
    at = dict(zip(c["evals"], c["median_best_train_nmse"], strict=True))
    assert c["evals"][0] == 100 and c["evals"][-1] == 30000
    assert at[100] is None and at[30000] == 20.0 and c["n_reached"][-1] == 10
    sec = c["seconds"]
    st = dict(zip(sec["seconds"], sec["median_best_train_nmse"], strict=True))
    assert sec["seconds"][0] == 1.0 and sec["seconds"][-1] == 1000.2
    assert st[1.0] is None and st[1000.0] == 40.0 and st[1000.2] == 20.0
    assert sec["end"] == {"median_seconds": 1000.2, "max_seconds": 1000.2}
    ls = by_ds["Dow"][rep.LS1000]
    assert ls["evals"][-1] == 3000000 and ls["seconds"]["seconds"][-1] == 998.0
    assert by_ds["Tow"][rep.NOLS1000]["end"]["median_best_train_nmse"] == 15.0
    # pooled: relative to the final GPG-LS-1000S value of the same split (10)
    assert set(pooled) == {"meta", "pooled5", "pooled6"}
    p5 = pooled["pooled5"][rep.BASE1000]
    assert p5["n_runs"] == 50 and p5["end"]["median_best_train_nmse"] == pytest.approx(2.0)
    assert pooled["pooled6"][rep.LS1000]["end"]["median_best_train_nmse"] == pytest.approx(1.0)
    assert pooled["pooled6"][rep.NOLS1000]["n_runs"] == 60
    assert p5["seconds"]["median_best_train_nmse"][-1] == pytest.approx(2.0)


def test_main_writes_the_five_files_without_yacht(tmp_path, capsys):
    a = fake_a3(tmp_path / "in")
    out = tmp_path / "out"
    assert rep.main([str(out), *_args(a)]) == 0
    assert "0 missing" in capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == [
        "contrasts.csv", "curves_by_dataset.json", "curves_pooled.json", "medians.csv",
        "run_health.csv"]
    for p in out.iterdir():
        assert "Yac" not in p.read_text(), p.name
    with (out / "contrasts.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == rep.CONTRAST_FIELDS and len(rows) == 8
    assert [r["family"] for r in rows] == ["F7"] * 2 + ["F8"] * 6
    with (out / "run_health.csv").open() as fh:
        h = list(csv.DictReader(fh))
    assert list(h[0]) == rep.HEALTH_FIELDS and len(h) == 60
    with (out / "medians.csv").open() as fh:
        assert list(csv.DictReader(fh))[0].keys() == set(rep.MEDIAN_FIELDS)
    c = json.loads((out / "curves_by_dataset.json").read_text())
    assert all(math.isfinite(v) for v in c["meta"]["grid_seconds"])
