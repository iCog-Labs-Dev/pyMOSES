"""Server round 20 (``SERVER-ROUND20-PREREGISTRATION.md``): the additions for C++ GP-GOMEA
against BASE-TLS.

* ``gpgomea_sr_runner.py``: the arm keys ``"argv_by_dataset"`` (the time limit of GPG-CPU, the
  height of GPG-SIZE) and ``"moses_size"`` (the MOSES-style size of the program).
* ``phase_report.py``: the spec key ``"gpgomea_moses_size"``.
* ``tools/server/gpgomea_evallimit_smoke.py``: the setting and the parse of its check.
* The real patched binary (when it is on this machine): the round 20 argv runs, stops exactly
  at its limit, and its programs parse.

The other binaries are fakes (``test_phase1bn_runner.py``). No data rows of a real dataset.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(REPO / "tools" / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpgomea_evallimit_smoke as smoke  # noqa: E402
import gpgomea_sr_runner as gpg  # noqa: E402
import phase_report  # noqa: E402
import round20_design as design  # noqa: E402
from test_phase1bn_runner import _gpg_job, gpg_manifest  # noqa: E402

LOCAL_PATCHED = REPO.parent / "gomea-results" / "phase1bn" / "gpgomea-build" / "gpgomea"
LOCAL_PATCHED_SHA = "96d5c8cc572e0d235c0444c80352c11f477117bfe03d2759c15daf9015eb323d"


# ---- the MOSES-style size


@pytest.mark.parametrize("program, n", [
    ("x0", 1),
    ("3.500000", 1),
    ("(x0+x1)", 4),                       # (+ x0 x1)
    ("((x0+x1)+(x2+3.000000))", 6),       # one n-ary +: (+ x0 x1 x2 3)
    ("((x0*x1)+x2)", 7),                  # (+ (* x0 x1) x2)
    ("(x0-x1)", 7),                       # (+ x0 (* -1 x1))
    ("(x0-(x1*x2))", 8),                  # (+ x0 (* -1 x1 x2))
    ("(x0-2.000000)", 4),                 # (+ x0 -2)
    ("(1.000000+(2.000000*-3.000000))", 1),  # no variable: one constant
    ("(x0p/x1)", 4),                      # (/ x0 x1)
    ("(x0aq(x1*-41638.943000))", 7),      # aq counts as one binary node
    ("((64110.700000-71799.469000)*x1)", 4),
])
def test_moses_style_nodes(program, n):
    assert gpg.moses_style_nodes(program) == n


def test_moses_style_nodes_of_a_long_program():
    """A program of phase 1bn (GP-GOMEA's node count 29): (+ (* (+ (* x4 x0) x1) (+ (* x1 x2)
    c)) (aq (* x2 c (+ x4 (* -1 x0))) (+ (aq c x0) x3 x3)))."""
    p = ("((((x4*x0)+x1)*((x1*x2)-(64110.700000-71799.469000)))+(((x2*-41638.943000)*(x4-x0))"
         "aq((-3758.931000aqx0)+(x3+x3))))")
    assert gpg.moses_style_nodes(p) == 39


@pytest.mark.parametrize("bad", ["", "(x0+x1", "(x0 % x1)", "x0)", "(x0+x1)x2", "exp(x0)"])
def test_a_program_that_does_not_parse(bad):
    with pytest.raises(ValueError):
        gpg.moses_style_nodes(bad)
    f = gpg.moses_size_fields(bad, ["--linearscaling"])
    assert f["moses_style_nodes"] is None and f["moses_style_size"] is None
    assert f["moses_style_error"]


def test_the_size_fields_count_the_scaling_terms():
    assert gpg.moses_size_fields("(x0+x1)", ["--linearscaling"]) == {
        "moses_style_nodes": 4, "scaling_params": 2, "moses_style_size": 6}
    assert gpg.moses_size_fields("(x0+x1)", []) == {
        "moses_style_nodes": 4, "scaling_params": 0, "moses_style_size": 4}
    f = gpg.moses_size_fields(None, ["--linearscaling"])
    assert f["moses_style_size"] is None and f["moses_style_error"] == "no program"


# ---- the arm keys


def test_argv_by_dataset_goes_after_the_arm_argv(tmp_path):
    j = _gpg_job(tmp_path, argv_by_dataset={"D": ["--time", "7"]})
    a = j["argv"]
    assert a[a.index("--popsize"):] == ["--popsize", "64", "--time", "7"]
    j2 = _gpg_job(tmp_path / "b")
    assert j2["argv"][-2:] == ["--popsize", "64"]


@pytest.mark.parametrize("bad, match", [
    ({"E": ["--time", "7"]}, "no entry for"),
    ({"D": "--time 7"}, "lists of strings"),
    ({"D": ["--time", 7]}, "lists of strings"),
    (["--time", "7"], "lists of strings"),
])
def test_argv_by_dataset_is_refused_when_malformed(tmp_path, bad, match):
    with pytest.raises(ValueError, match=match):
        _gpg_job(tmp_path, argv_by_dataset=bad)


def test_moses_size_must_be_a_bool(tmp_path):
    with pytest.raises(ValueError, match="must be true or false"):
        _gpg_job(tmp_path, moses_size="yes")


def test_run_one_with_moses_size(tmp_path):
    j = _gpg_job(tmp_path, moses_size=True, argv=["--linearscaling"])
    assert j["moses_size"] is True
    s = gpg._run_one(j)
    assert s["status"] == "ok"
    # the fake prints (x0*<b>): (* x0 b) is 4, plus a and b
    assert (s["moses_style_nodes"], s["scaling_params"], s["moses_style_size"]) == (4, 2, 6)
    assert s["final_program_nodes"] == 3  # GP-GOMEA's own count stays


def test_run_one_without_the_keys_has_no_new_fields(tmp_path):
    j = _gpg_job(tmp_path)
    assert "moses_size" not in j
    s = gpg._run_one(j)
    assert not {"moses_style_nodes", "scaling_params", "moses_style_size"} & set(s)


# ---- the report


def _summary(arm, seed, **kw):
    return {"task": "D", "arm": arm, "seed": seed, "status": "ok", "test_nmse": 1.0, **kw}


def test_the_report_uses_the_moses_style_size_with_the_spec_key():
    g = _summary("G", 1, final_program="(x0+x1)", final_program_nodes=3, moses_style_size=6)
    g_old = _summary("G", 2, final_program="(x0+x1)", final_program_nodes=3)
    b = _summary("B", 1, final_program="+($1 $2)",
                 terms={"n_terms": 2, "fallback": False})
    for s in (g, g_old, b):
        s["_size_terms"] = True
    assert phase_report._size(g) == 3  # without the key: GP-GOMEA's own count
    g["_gpg_moses_size"] = True
    assert phase_report._size(g) == 6
    assert phase_report._size(g_old) == 3
    assert phase_report._size(b) == 4 + 2  # BASE-TLS: the node count plus n_terms, unchanged
    assert phase_report._value("program_size", g) == 6.0


def _write_run(root: Path, s: dict) -> None:
    d = root / "runs" / f"{s['task']}__{s['arm']}__s{s['seed']}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(s))


@pytest.mark.parametrize("key", [None, True])
def test_the_spec_key_in_the_report(tmp_path, key):
    rng = random.Random(3)
    res = tmp_path / "res"
    for k in range(1, 9):
        _write_run(res, _summary("G", k, final_program="(x0+x1)", final_program_nodes=3,
                                 moses_style_size=6, test_nmse=rng.uniform(1, 2)))
        _write_run(res, _summary("B", k, final_program="+($1 $2 $3)",
                                 test_nmse=rng.uniform(1, 2)))
    spec = {"phase": "t", "metrics": {"D": "test_nmse"}, "primary": [], "extend": False,
            "run_table": True,
            "contrast_families": [{"name": "S", "role": "secondary", "contrasts": [
                ["g-vs-b-size", "G", "B", "program_size"]]}]}
    if key is not None:
        spec["gpgomea_moses_size"] = key
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "out"
    assert phase_report.main(["--stage", "1", str(tmp_path / "spec.json"), str(out),
                              str(res)]) == 0
    import csv
    rows = {r["arm"]: r for r in csv.DictReader((out / "runs.csv").open())}
    assert rows["B"]["size"] == "5"  # (+ $1 $2 $3)
    assert rows["G"]["size"] == ("6" if key else "3")


def test_the_spec_key_must_be_a_bool(tmp_path, capsys):
    spec = {"phase": "t", "metrics": {"D": "test_nmse"}, "primary": [],
            "gpgomea_moses_size": "yes"}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert phase_report.main(["--stage", "1", str(tmp_path / "spec.json"),
                              str(tmp_path / "o"), str(tmp_path)]) == 2
    assert "gpgomea_moses_size" in capsys.readouterr().err


# ---- the server smoke of the patched build


def test_the_evallimit_smoke_uses_the_round_20_setting():
    a = smoke.ARGS
    assert a[a.index("--functions") + 1] == design.FUNCTIONS
    assert a[a.index("--popsize") + 1] == "64" and "--linearscaling" in a
    assert a[a.index("--evaluations") + 1] == str(smoke.LIMIT)
    exp = json.loads(smoke.EXPECTED.read_text())
    assert exp["args"] == a
    assert (exp["search_evals"], exp["stdout_evals"]) == (smoke.LIMIT, smoke.LIMIT + 1)
    assert exp["binary_sha256"] == LOCAL_PATCHED_SHA
    # the expected file keeps no fitness value of the run
    assert set(exp) == {"note", "args", "sha256", "search_evals", "stdout_evals",
                        "binary_sha256"}


def test_the_stats_rows_drop_the_time_column():
    text = ("gen\ttime\tevals\tbest_fit\tbest_size\tpop_size\n1\t0.1\t64\t2.0\t7\t64\n"
            "gen\ttime\tevals\tbest_fit\tbest_size\tpop_size\n1\t0.2\t64\t2.0\t7\t64\n"
            "2\t0.3\t5000\t1.0\t9\t64\n2\t0.4\n")
    assert smoke._stats_rows(text) == [["1", "64", "2.0", "7", "64"],
                                       ["2", "5000", "1.0", "9", "64"]]


# ---- the real patched binary (skipped when it is not on this machine)


def _tiny_data(root: Path) -> Path:
    """A made-up split: y = 3 + 2 x1 / (1 + x2) plus noise, 60 rows."""
    rng = random.Random(11)
    rows = []
    for _ in range(60):
        x1, x2 = rng.uniform(-2, 2), rng.uniform(0, 3)
        rows.append([x1, x2, 3 + 2 * x1 / (1 + x2) + rng.gauss(0, 0.1)])
    sd = root / "T" / "splits" / "s1"
    sd.mkdir(parents=True)
    parts = {"train": rows[:30], "val": rows[30:45], "test": rows[45:],
             "trainval": rows[:45]}  # the round 20 arms read trainval (decision 3)
    for name, rs in parts.items():
        (sd / f"{name}.csv").write_text("x1,x2,y\n" + "".join(
            ",".join(map(repr, r)) + "\n" for r in rs))
        (sd / f"{name}.dat").write_text("".join(" ".join(map(repr, r)) + "\n" for r in rs))
    (root / "T" / "splits" / "splits.json").write_text(json.dumps(
        {"gpgomea_validation_fraction": 0.5}))
    return root


@pytest.mark.skipif(not LOCAL_PATCHED.exists(), reason="no local patched GP-GOMEA build")
@pytest.mark.parametrize("arm", ["GPG-20K", "GPG-SIZE"])
def test_the_round_20_argv_on_the_real_patched_binary(tmp_path, arm):
    """The round 20 argv of the arm (with 500 evaluations) runs on the patched binary, stops
    exactly at its limit (the progress check of the runner) and its program parses."""
    if gpg.file_sha256(LOCAL_PATCHED) != LOCAL_PATCHED_SHA:
        pytest.skip("the local build is not the phase 1bn binary")
    argv, by_ds = design.ARMS[arm]
    argv = list(argv)
    argv[argv.index("--evaluations") + 1] = "500"
    m = {"name": "t", "datasets_dir": str(_tiny_data(tmp_path / "data")), "datasets": ["T"],
         "splits": [1], "wall_cap_s": 120, "mem_limit_mb": 2048,
         "arms": {arm: {"binary": str(LOCAL_PATCHED), **design.ARM_KEYS, "argv": argv,
                        **({"argv_by_dataset": {"T": by_ds["Tow"]}} if by_ds else {})}}}
    (job,) = gpg.expand(m, tmp_path / "out", REPO)
    s = gpg._run_one(job)
    assert s["status"] == "ok"
    assert s["actual_evals"] == 500 and s["progress_check"]["pass"]
    assert s["moses_style_nodes"] is not None and "moses_style_error" not in s
    assert s["moses_style_size"] == s["moses_style_nodes"] + 2
    if arm == "GPG-SIZE":
        assert "--initmaxtreeheight" in s["argv"] and s["argv"][-1] == "6"
    out = (Path(job["run_dir"]) / "stdout.txt").read_text()
    assert "p/" in out or "*" in out


def test_the_smoke_script_has_a_help_text():
    """setup.sh calls the smoke script with the venv python; its options are in the help."""
    r = subprocess.run([sys.executable, str(REPO / "tools" / "server" /
                                            "gpgomea_evallimit_smoke.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "--write-expected" in r.stdout


# ---- RV16 F2: one failed run does not stop the other runs of a manifest


def test_a_missing_binary_gives_an_error_summary(tmp_path):
    j = _gpg_job(tmp_path)
    Path(j["argv"][0]).unlink()
    s = gpg._run_one(j)
    assert s["status"] == "error" and s["error"].startswith("FileNotFoundError")
    assert json.loads((Path(j["run_dir"]) / "summary.json").read_text()) == s
    assert s["test_nmse"] is None


def test_a_malformed_d1_line_does_not_raise():
    out = "Test fit:\t2.0\nRDO diagnostics:\trdo_calls=1\tjunk\n"
    p = gpg.parse_stdout(out)
    assert p["rdo_diag"] is None and p["rdo_diag_error"].startswith("RDO diagnostics:")
    p = gpg.parse_stdout("RDO diagnostics:\trdo_calls=x\n")
    assert p["rdo_diag"] is None


def test_the_pool_runs_every_job_when_one_binary_is_missing(tmp_path):
    """gp-sb-diag.json when setup.sh step 6c failed: the D1 arm has no binary. Its runs get an
    error summary; the reference runs of the same manifest run and the runner exits 0."""
    m = gpg_manifest(tmp_path)
    m["datasets"] = ["D"]
    m["arms"]["B"] = dict(m["arms"]["A"], binary=str(tmp_path / "no-such-build" / "gpgomea"))
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(m))
    r = subprocess.run([sys.executable, str(TOOLS / "gpgomea_sr_runner.py"), str(mp),
                        str(tmp_path / "out"), "--workers", "2"], capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    got = {s["arm"]: s for s in (json.loads(f.read_text())
                                 for f in (tmp_path / "out" / "g").glob("runs/*/summary.json"))}
    assert got["A"]["status"] == "ok"
    assert got["B"]["status"] == "error" and "FileNotFoundError" in got["B"]["error"]


def test_the_child_dies_with_its_worker(tmp_path):
    """No orphan: a run's child gets SIGKILL when its worker process dies (the pool terminates
    its workers when the runner stops)."""
    import os
    import signal
    import time
    code = ("import subprocess, sys, time\n"
            f"sys.path.insert(0, {str(TOOLS)!r})\n"
            "import gpgomea_sr_runner as g\n"
            "p = subprocess.Popen(['sleep', '60'], preexec_fn=g._preexec(None))\n"
            "print(p.pid, flush=True)\n"
            "time.sleep(60)\n")
    w = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = int(w.stdout.readline())
    try:
        os.kill(w.pid, signal.SIGKILL)
        w.wait(timeout=10)
        for _ in range(50):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            # a zombie of init still answers signal 0; read its state
            st = Path(f"/proc/{child}/stat")
            try:
                if st.exists() and st.read_text().split()[2] == "Z":
                    break
            except (FileNotFoundError, ProcessLookupError):  # reaped after exists(): gone
                break
            time.sleep(0.1)
        else:
            pytest.fail("the child of the killed worker still runs")
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_the_memory_limit_stays_with_the_parent_death_signal(tmp_path):
    j = _gpg_job(tmp_path, manifest_kw={"mem_limit_mb": 1500})
    s = gpg._run_one(j)
    assert s["status"] == "ok"
    assert int((Path(j["run_dir"]) / "rlimit.txt").read_text()) == 1500 * 2**20
