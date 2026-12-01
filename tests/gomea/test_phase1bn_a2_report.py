"""Phase 1bn, amendment A2: ``tools/gomea/phase1bn_a2_report.py`` on small fake run folders (no
data rows): the families F3-F6 with the code of ``phase_report.py``, the medians of both budgets,
the run health, the curves against evaluations and seconds, and the progress of the part B
GP-GOMEA runs from ``stats_generations.txt``.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1bn_a2_report as rep  # noqa: E402
from test_phase1bn_report import (  # noqa: E402
    GPG_PROGRESS,
    P1,
    SPLITS,
    _moses_test,
    _write_run,
    fake_runs,
)

SPLITS1000 = list(range(1, 11))
NOLS_T = [(5000, 1.0, 40.0), (60000, 10.0, 20.0), (900000, 300.0, 12.0), (2000000, 1000.5, 9.0)]
STATS_HEAD = "gen\ttime\tevals\tbest_fit\tbest_size\tpop_size\n"
# part B GP-GOMEA: best_fit is an MSE on the original target; var(trainval y) = 25 below
LS_STATS = [(1, 0.7, 19515, 10.0), (2, 1.6, 40377, 5.0), (3, 998.0, 3000000, 2.5)]


def fake_a2(tmp_path: Path):
    d = fake_runs(tmp_path / "a1")
    ls = tmp_path / "phase1bn-gpgomea-ls"
    t = tmp_path / "phase1bn-gpgomea-1000s"
    pg = tmp_path / "phase1f-B-gpgomea"
    m1000 = tmp_path / "partB-moses-raw"
    pdata = tmp_path / "datasets"
    for ds in ("Air", "Dow"):
        for i, seed in enumerate(SPLITS):
            m = _moses_test(i)
            _write_run(ls, ds, rep.LS20, seed,
                       {"test_nmse": 0.25 * m, "train_nmse": 0.2 * m, "actual_evals": 20000,
                        "final_program_nodes": 31.0, "progress_points": 3,
                        "progress_check": {"pass": True, "end_equals_summary": True}},
                       GPG_PROGRESS)
        for i, seed in enumerate(SPLITS1000):
            m = _moses_test(i)
            _write_run(m1000, ds, rep.MOSES1000, seed,
                       {"test_nmse": m, "train_nmse": m - 1, "n_evals": 61406,
                        "actual_evals": 61406, "final_program": "+($1 $2)", "selection": "raw",
                        "fit_test_nmse": 0.9 * m, "fit_selection": {"test_nmse": 0.8 * m}})
            r = _write_run(t, ds, rep.NOLS1000, seed,
                           {"test_nmse": 0.5 * m, "train_nmse": 0.5 * m - 1,
                            "actual_evals": 2000000, "final_program_nodes": 31.0,
                            "progress_points": 4,
                            "progress_check": {"pass": True, "end_equals_summary": True}})
            (r / "progress.csv").write_text(
                "evals,seconds,best_train_nmse,gen\n"
                + "".join(f"{e},{s},{v},1\n" for e, s, v in NOLS_T))
            r = _write_run(pg, ds, "GPG-IMS4", seed,
                           {"test_nmse": 0.4 * m, "train_nmse": 0.4 * m - 1,
                            "evaluations": 3000001.0, "final_program_nodes": 29.0})
            (r / "stats_generations.txt").write_text(
                STATS_HEAD + "".join(f"{g}\t{s}\t{e}\t{v:f}\t31\t500\n" for g, s, e, v in LS_STATS))
            sd = pdata / ds / "splits" / f"s{seed}"
            sd.mkdir(parents=True)
            (sd / "trainval.dat").write_text("1 0\n2 10\n3 0\n4 10\n")  # var(y) = 25
    return type("A", (), {
        "gpgomea": str(d["gpgomea"]), "gpgomea_ls": str(ls), "moses": str(d["moses"]),
        "base_tls": ",".join(map(str, d["base"])), "gpgomea_1000s": str(t),
        "partb_gpgomea": str(pg), "partb_datasets": str(pdata), "moses_1000s": str(m1000)})


def _args(a) -> list[str]:
    return ["--gpgomea", a.gpgomea, "--gpgomea-ls", a.gpgomea_ls, "--moses", a.moses,
            "--base-tls", a.base_tls, "--gpgomea-1000s", a.gpgomea_1000s,
            "--partb-gpgomea", a.partb_gpgomea, "--partb-datasets", a.partb_datasets,
            "--moses-1000s", a.moses_1000s]


def test_load_has_the_seven_arms_with_their_splits(tmp_path):
    runs, rows = rep.load(fake_a2(tmp_path))
    assert len(rows) == 140
    for ds in ("Air", "Dow"):
        for arm in rep.ARMS20:
            assert sorted(runs[ds][arm]) == SPLITS
        for arm in rep.ARMS1000:
            assert sorted(runs[ds][arm]) == SPLITS1000
    s = runs["Air"][rep.LS1000][1]
    assert s["arm"] == rep.LS1000 and s["actual_evals"] == 3000000  # the last stats row
    assert s["_points"] == [(19515, 0.7, 40.0), (40377, 1.6, 20.0), (3000000, 998.0, 10.0)]


def test_the_families(tmp_path):
    runs, _rows = rep.load(fake_a2(tmp_path))
    rows = rep.contrasts(runs)
    fam = {f: [r for r in rows if r["family"] == f] for f in ("F3", "F4", "F5", "F6")}
    assert [len(fam[f]) for f in fam] == [3, 7, 2, 7]
    f3 = fam["F3"]
    assert [(r["a"], r["b"]) for r in f3] == [(rep.LS20, rep.NOLS20), (rep.LS20, rep.MOSES20),
                                              (rep.BASE, rep.LS20)]
    assert [r["ratio"] for r in f3] == pytest.approx([0.5, 0.25, 3.2])
    assert [r["verdict"] for r in f3] == ["A better", "A better", "A worse"]
    assert all(r["p_holm"] == pytest.approx(3 * P1) and r["budget"] == "20K" for r in f3)
    f4 = fam["F4"]
    assert [r["problem"] for r in f4] == list(rep.DATASETS)
    assert f4[0]["verdict"] == f4[-1]["verdict"] == "A better"
    assert f4[0]["p_holm"] == pytest.approx(7 * P1) and f4[1]["pairs"] == 0
    f5 = fam["F5"]
    assert [(r["a"], r["b"]) for r in f5] == [(rep.NOLS1000, rep.MOSES1000),
                                              (rep.NOLS1000, rep.LS1000)]
    assert [r["ratio"] for r in f5] == pytest.approx([0.5, 1.25])
    assert [r["verdict"] for r in f5] == ["A better", "A worse"]
    assert all(r["p_holm"] == pytest.approx(2 * P1) and r["budget"] == "1000s" for r in f5)
    assert all(r["pairs"] == 10 for r in f5)  # pooled without Dow: Air only here
    f6 = fam["F6"]
    assert f6[0]["ratio"] == pytest.approx(0.5) and f6[0]["verdict"] == "A better"
    assert f6[-1]["problem"] == "Dow" and f6[-1]["pairs"] == 10


def test_medians_and_run_health(tmp_path):
    runs, rows = rep.load(fake_a2(tmp_path))
    med = {(r["arm"], r["dataset"]): r for r in rep.medians(runs)}
    assert len(med) == 7 * 9
    assert med[(rep.LS1000, "Air")]["median_actual_evals"] == 3000000
    assert med[(rep.LS1000, "Air")]["budget"] == "1000s"
    assert med[(rep.MOSES1000, "Air")]["median_fit_test_nmse"] == pytest.approx(0.9 * 14.5)
    assert med[(rep.MOSES1000, "Air")]["median_fit_sel_test_nmse"] == pytest.approx(0.8 * 14.5)
    assert med[(rep.NOLS1000, "pooled7")]["n"] == 20
    assert med[(rep.LS20, "Air")]["median_test_nmse"] == pytest.approx(0.25 * 14.5)
    h = rep.run_health(rows)
    assert len(h) == 140 and h[0]["arm"] == rep.NOLS20 and h[-1]["arm"] == rep.MOSES1000
    assert {r["budget"] for r in h if r["arm"] in rep.ARMS1000} == {"1000s"}
    assert next(r for r in h if r["arm"] == rep.MOSES1000)["selection"] == "raw"


def test_curves(tmp_path):
    runs, _rows = rep.load(fake_a2(tmp_path))
    by_ds, pooled = rep.curves(runs)
    c = by_ds["Air"][rep.NOLS1000]
    assert c["evals"][0] == 100 and c["evals"][-1] == 2000000
    assert c["n_reached"][-1] == 10 and c["end"]["median_best_train_nmse"] == 9.0
    at = dict(zip(c["evals"], c["median_best_train_nmse"], strict=True))
    assert at[100] is None and at[2000000] == 9.0
    sec = c["seconds"]
    assert sec["seconds"][0] == 1.0 and sec["seconds"][-1] == 1000.5
    st = dict(zip(sec["seconds"], sec["median_best_train_nmse"], strict=True))
    assert st[1.0] == 40.0 and st[1000.0] == 12.0 and st[1000.5] == 9.0
    ls = by_ds["Air"][rep.LS1000]
    assert ls["evals"][-1] == 3000000 and ls["end"]["median_best_train_nmse"] == 10.0
    assert by_ds["Air"][rep.MOSES1000] == {"n_runs": 10, "end": {"median_evals": 61406,
                                                                 "max_evals": 61406}}
    # the 20K arms as in the A1 report, with GPG-LS-20K
    assert by_ds["Air"][rep.LS20]["evals"] == rep.a1.CURVE_GRID
    assert pooled["all"][rep.LS20]["n_runs"] == 20 and rep.LS1000 not in pooled["all"]


def test_main_writes_the_five_files(tmp_path):
    a = fake_a2(tmp_path / "in")
    out = tmp_path / "out"
    assert rep.main([str(out), *_args(a)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "contrasts.csv", "curves_by_dataset.json", "curves_pooled.json", "medians.csv",
        "run_health.csv"]
    with (out / "contrasts.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == rep.CONTRAST_FIELDS and len(rows) == 19
    with (out / "medians.csv").open() as fh:
        assert list(csv.DictReader(fh))[0].keys() == set(rep.MEDIAN_FIELDS)
    json.loads((out / "curves_by_dataset.json").read_text())


OLD = "86c9e88"  # the commit before the A2 changes of phase1bn_report.py


def test_the_a1_report_is_byte_identical_to_86c9e88(tmp_path):
    """The loader changes of A2 are opt-in: on the same inputs, phase1bn_report.py of this
    commit and of 86c9e88 (from git; its other modules are those of this commit, which A2 does
    not change) write the same five files."""
    a = fake_a2(tmp_path / "in")
    old = tmp_path / "old"
    old.mkdir()
    r = subprocess.run(["git", "show", f"{OLD}:tools/gomea/phase1bn_report.py"], cwd=REPO,
                       capture_output=True)
    if r.returncode != 0:
        pytest.fail(f"git show {OLD}:tools/gomea/phase1bn_report.py failed; use a clone with "
                    f"the full history")
    (old / "phase1bn_report.py").write_bytes(r.stdout)
    args = ["--gpgomea", a.gpgomea, "--moses", a.moses, "--base-tls", a.base_tls]
    code = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import phase1bn_report as r; "
            "sys.exit(r.main(sys.argv[3:]))")
    outs = []
    for d in (old, REPO / "tools" / "gomea"):
        out = tmp_path / f"out-{d.name}"
        subprocess.run([sys.executable, "-c", code, str(d), str(REPO / "tools" / "gomea"),
                        str(out), *args], check=True, capture_output=True,
                       env={**os.environ, "PYTHONPATH": str(REPO)})
        outs.append({p.name: p.read_bytes() for p in out.iterdir()})
    assert outs[0] == outs[1] and len(outs[0]) == 5
