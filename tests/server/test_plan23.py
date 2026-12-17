"""Server round 23 (phase 1bt): the plan plan23.json, the manifests of 1bt and the py-spy
self-check with its fallback, as SERVER-ROUND23-PREREGISTRATION.md registers them.

Phase 1bt: the round 16 BASE-TLS-100K arm (configs/gomea/phase1bk/sr-100K.json) without a
change, under a profiler: PROF-SPY (py-spy; Air, Con, EnC, EnH, Tow, Yac; splits 81 and 86),
PROF-CPROF (cProfile; Air, Tow; split 81) and REF-PLAIN (no profiler; Air, Tow; split 81):
16 runs. The plan is S0 (pytest, repro, the py-spy self-check), the phase, then the report.
round22b chains to round23; the guard "plan-done:round22b" stops a start while round 22b is
not DONE. Fake runners and made-up files only: no MOSES run."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "gomea"
SERVER = REPO / "tools" / "server"
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "server"))
sys.path.insert(0, str(SERVER))
import moses_sr_runner as runner  # noqa: E402
from test_plan19 import cli  # noqa: E402  (the real pymoses CLI with every check)

Q, R16 = CONFIGS / "phase1bt", CONFIGS / "phase1bk"
PLAN = json.loads((SERVER / "plan23.json").read_text())
DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]
# manifest: (arm, profiler, datasets, splits)
ARMS = {"sr.json": ("PROF-SPY", "py-spy", DS6, [81, 86]),
        "sr-cprof.json": ("PROF-CPROF", "cprofile", ["Air", "Tow"], [81]),
        "sr-plain.json": ("REF-PLAIN", None, ["Air", "Tow"], [81])}
N_TRAIN = {d: json.loads((REPO / "data" / "gomea-sr" / d / "splits.json").read_text())["n_train"]
           for d in DS6}
PY = Path(sys.executable)
PYSPY = PY.with_name("py-spy")


def load(p):
    return json.loads(Path(p).read_text())


def stage1(q):
    return [q / "sr.json"] + sorted(f for f in q.glob("sr-*.json")
                                    if not f.name.startswith("sr-ext-"))


# ---- the manifests


def test_the_files_of_1bt():
    assert sorted(f.name for f in Q.iterdir()) == ["spec.json", "sr-cprof.json",
                                                   "sr-plain.json", "sr.json"]
    assert [f.name for f in stage1(Q)] == ["sr.json", "sr-cprof.json", "sr-plain.json"]


@pytest.mark.parametrize("name", list(ARMS))
def test_each_arm_is_base_tls_100k_of_round_16_with_only_the_profiler(name):
    m, p = load(Q / name), load(R16 / "sr-100K.json")
    arm, prof, ds, splits = ARMS[name]
    assert m["name"] == f"phase1bt-{Path(name).stem}"
    assert m["datasets"] == ds and m["splits"] == splits and list(m["arms"]) == [arm]
    # every manifest key but the name, the datasets, the splits and the arms is round 16's
    assert {k: v for k, v in m.items() if k not in ("name", "datasets", "splits", "arms")} \
        == {k: v for k, v in p.items() if k not in ("name", "datasets", "splits", "arms")}
    assert m["mem_limit_mb"] == 8192 and m["wall_cap_s"] == 36000
    assert m["anytime"] is m["clip_test_nmse"] is m["plain_nmse"] is True
    a = dict(m["arms"][arm])
    assert a.pop("profiler", None) == prof
    assert a == p["arms"]["BASE-TLS-100K"]
    assert set(ds) <= set(p["datasets"]) and set(splits) <= set(p["splits"])


def test_the_16_jobs_equal_the_round_16_jobs_but_the_profiler(monkeypatch):
    monkeypatch.delenv("PROFILER_FALLBACK", raising=False)
    r16 = {(j["task"], j["seed"]): j
           for j in runner.expand(load(R16 / "sr-100K.json"), Path("/o"), REPO)
           if j["arm"] == "BASE-TLS-100K"}
    jobs = [j for f in stage1(Q) for j in runner.expand(load(f), Path("/o"), REPO)]
    assert len(jobs) == 16 and len({j["run_dir"] for j in jobs}) == 16
    same = {"run_id", "arm", "run_dir", "profiler"}
    for j in jobs:
        p = r16[(j["task"], j["seed"])]
        assert {k: v for k, v in j.items() if k not in same} == \
            {k: v for k, v in p.items() if k not in same}, j["run_id"]
        want = {"PROF-SPY": "py-spy", "PROF-CPROF": "cprofile"}.get(j["arm"])
        assert j.get("profiler") == want
        # the MOSES command line is the same (the run directory aside)
        assert runner.moses_argv(j, Path("/r"), N_TRAIN[j["task"]]) == \
            runner.moses_argv(p, Path("/r"), N_TRAIN[j["task"]])
    assert sorted((j["arm"], j["task"], j["seed"]) for j in jobs) == sorted(
        [("PROF-SPY", d, s) for d in DS6 for s in (81, 86)]
        + [(a, d, 81) for a in ("PROF-CPROF", "REF-PLAIN") for d in ("Air", "Tow")])


def test_with_the_fallback_prof_spy_runs_with_cprofile(monkeypatch):
    monkeypatch.setenv("PROFILER_FALLBACK", "cprofile")
    jobs = runner.expand(load(Q / "sr.json"), Path("/o"), REPO)
    assert {(j["profiler"], j["profiler_requested"]) for j in jobs} == {("cprofile", "py-spy")}


@pytest.mark.parametrize("ds", DS6)
def test_every_command_line_parses_with_the_real_cli(ds, tmp_path):
    argv = load(Q / "sr.json")["arms"]["PROF-SPY"]["argv"]
    job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": 100000}, "argv": argv}
    out = runner.moses_argv(job, tmp_path, N_TRAIN[ds])
    pp, ns = cli(out[1:])
    gp = pp.gomea_params
    assert ns.max_evals == 100000 and pp.linear_scaling == "terms"
    assert ns.opt_algo == "gomea" and gp.fos == "lt-b" and gp.dynamic()
    assert gp.trace is True and gp.const_opt == "none"


def test_the_spec_is_descriptive_without_nmse():
    s = load(Q / "spec.json")
    assert s == {"phase": "1bt", "metrics": dict.fromkeys(DS6, "cpu_s"), "primary": [],
                 "extend": False}


# ---- the plan


def test_the_plan_is_s0_the_phase_and_the_report():
    assert PLAN["name"] == "server-round23-2026-12" and PLAN["state_dir"] == "server-run23"
    assert PLAN["requires"] == ["plan-done:round22b"] and "then" not in PLAN
    s0, ph, r = PLAN["steps"]
    assert s0 == {"id": "S0", "type": "check", "pytest": {"tmp_in_state": True}, "repro": {},
                  "pyspy": {"mem_limit_mb": 8192}}
    assert (ph["id"], ph["type"], ph["phase"]) == ("phase1bt", "phase", "phase1bt")
    assert ph["requires"] == ["datasets:Air,Con,EnC,EnH,Tow,Yac:81-81",
                              "datasets:Air,Con,EnC,EnH,Tow,Yac:86-86",
                              "disk-free:results=20"]  # amendment R2: no /tmp minimum
    assert "5 GB free in /tmp" not in PLAN["description"]
    assert "{state}/pytest-tmp" in PLAN["description"]
    assert "approved, amendments R1 and R2" in PLAN["description"]
    assert ph["per_run_mb"] == 8192 and "manifest_per_run_mb" not in ph
    assert all(load(f)["mem_limit_mb"] == ph["per_run_mb"] for f in stage1(Q))
    assert ph["profiler_from"] == "{state}/profiler.json" and "config_dir" not in ph
    assert (r["id"], r["type"]) == ("report", "choice")
    assert r["argv"] == [".venv/bin/python", "tools/gomea/round23_profile_report.py",
                         "--results", "{results}", "--state", "{state}", "--out",
                         "{state}/round23-report"]
    assert r["record"] == "{state}/round23-report/verdict.json" and "timeout_s" not in r
    assert (REPO / r["argv"][1]).is_file() and (REPO / "tools/gomea/round23_buckets.json").is_file()
    d = PLAN["description"]
    assert "16 MOSES runs" in d and "about 25 CPU-h" in d and "profiler_fallback cprofile" in d


def test_round22b_chains_to_round23_and_nothing_else_changed():
    import chain

    old = json.loads(subprocess.run(["git", "show", "6d32d74:tools/server/plan22b.json"],
                                    cwd=REPO, capture_output=True, text=True,
                                    check=True).stdout)
    new = load(SERVER / "plan22b.json")
    assert new == {**old, "then": "round23"}
    assert chain.PLAN_FILES["round23"] == "plan23.json"
    assert [f.name for f in chain.forward(SERVER / "plan22.json")] == [
        "plan22.json", "plan22b.json", "plan23.json"]
    for f in SERVER.glob("plan*.json"):
        if f.name != "plan22b.json":
            assert load(f).get("then") != "round23", f
    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round23; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan23.json")
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        assert "--plan round23 (CPU profile of BASE-TLS at 100K: round22b chains to it" in \
            (SERVER / script).read_text(), script


def test_setup_installs_py_spy_apart_from_pytest():
    t = (SERVER / "setup.sh").read_text()
    assert "pip install -q --disable-pip-version-check -e . pytest==9.1.1 \\\n" in t
    assert "pip install -q --disable-pip-version-check py-spy==0.4.4 \\\n" in t
    assert 'record py-spy WARN' in t


def test_the_disk_requirement():
    import orchestrate

    f = orchestrate.Round.disk_free_requirement
    assert f("disk-free:/tmp=0,results=0") is None
    why = f("disk-free:/tmp=1e9")
    assert why.startswith("not enough free disk: /tmp has ") and "want >= 1e+09 GB" in why
    assert f("disk-free:/tmp=x").startswith("bad requirement")


# ---- amendment R2: the S0 pytest temporary files on the results volume


def _round(tmp_path, monkeypatch, s0):
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path / "res")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"name": "r2", "state_dir": "server-run23", "steps": [s0]}))
    return orchestrate, orchestrate.Round(plan)


def test_without_the_key_the_pytest_command_does_not_change(tmp_path, monkeypatch):
    orch, r = _round(tmp_path, monkeypatch, {"id": "S0", "type": "check"})
    argv, env = r.pytest_command({"args": ["tests/server"]}, None)
    assert argv == [str(orch.PY), "-m", "pytest", "-p", "no:cacheprovider",
                    f"--junitxml={r.sd / 'pytest.xml'}", "tests/server"]
    assert env is None  # Popen gets env=None: the orchestrator's own environment
    src = (SERVER / "orchestrate.py").read_text()
    assert 'ptmp = self.sd / PYTEST_TMP if pcfg.get("tmp_in_state") else None' in src


def test_with_the_key_pytest_uses_the_state_folder(tmp_path, monkeypatch):
    orch, r = _round(tmp_path, monkeypatch, {"id": "S0", "type": "check"})
    ptmp = r.sd / "pytest-tmp"
    argv, env = r.pytest_command({}, ptmp)
    assert argv[-1] == f"--basetemp={ptmp / 'base'}" and argv[:-1] == r.pytest_command({}, None)[0]
    assert env["TMPDIR"] == str(ptmp / "tmp")
    assert {k: v for k, v in env.items() if k != "TMPDIR"} == \
        {k: v for k, v in os.environ.items() if k != "TMPDIR"}


FAKE_PYTEST = """#!/bin/sh
# a fake "python -m pytest": record the argv, TMPDIR and the folders, write a temporary file;
# as the fake self-check ("python tools/server/pyspy_selfcheck.py"), record its TMPDIR only
if [ "$1" != "-m" ]; then echo "${TMPDIR:-unset}" > "$TRACE/selfcheck_tmpdir"; exit 1; fi
echo "$@" > "$TRACE/argv"
echo "${TMPDIR:-unset}" > "$TRACE/tmpdir"
[ -d "$TMPDIR" ] && echo yes > "$TRACE/tmpdir_exists"
echo x > "$TMPDIR/a-temporary-file"
echo "1 passed in 0.01s"
exit $RC
"""


@pytest.mark.parametrize("rc", [0, 1])
def test_s0_makes_the_folder_and_deletes_it_after(tmp_path, monkeypatch, rc):
    orch, r = _round(tmp_path, monkeypatch, {})
    fake = tmp_path / "fake-python"
    fake.write_text(FAKE_PYTEST)
    fake.chmod(0o755)
    trace = tmp_path / "trace"
    trace.mkdir()
    monkeypatch.setattr(orch, "PY", fake)
    monkeypatch.setenv("TRACE", str(trace))
    monkeypatch.setenv("RC", str(rc))
    ptmp = r.sd / "pytest-tmp"
    (ptmp / "base" / "old").mkdir(parents=True)  # left by a stopped S0
    step = {"id": "S0", "type": "check", "pytest": {"tmp_in_state": True},
            "repro": {"skip": True}, "pyspy": {"mem_limit_mb": 2048}}
    st = r.step_state("S0")
    r.do_check(step, st)
    assert (trace / "tmpdir").read_text().strip() == str(ptmp / "tmp")
    assert (trace / "selfcheck_tmpdir").read_text().strip() == str(ptmp / "tmp")
    assert (trace / "tmpdir_exists").read_text().strip() == "yes"
    assert (trace / "argv").read_text().split()[-1] == f"--basetemp={ptmp / 'base'}"
    assert not ptmp.exists()  # deleted after S0, also when pytest failed
    assert st["status"] == "done" and st["pytest"]["ok"] is (rc == 0)
    assert st["pytest"]["args"] == []
    assert f"S0: removed {ptmp}" in (r.sd / "run.log").read_text()


def test_s0_deletes_the_folder_when_the_wait_fails(tmp_path, monkeypatch):
    orch, r = _round(tmp_path, monkeypatch, {})
    seen = {}

    def boom(self, step, st, procs):
        seen["existed"] = (self.sd / "pytest-tmp" / "tmp").is_dir()
        raise RuntimeError("stop")

    monkeypatch.setattr(orch.Round, "_wait_checks", boom)
    step = {"id": "S0", "type": "check", "pytest": {"tmp_in_state": True, "skip": True},
            "repro": {"skip": True}}
    with pytest.raises(RuntimeError):
        r.do_check(step, r.step_state("S0"))
    assert seen["existed"] is True and not (r.sd / "pytest-tmp").exists()


def test_without_the_key_s0_makes_no_folder(tmp_path, monkeypatch):
    orch, r = _round(tmp_path, monkeypatch, {})
    step = {"id": "S0", "type": "check", "pytest": {"skip": True}, "repro": {"skip": True}}
    st = r.step_state("S0")
    r.do_check(step, st)
    assert st["status"] == "done" and not (r.sd / "pytest-tmp").exists()
    assert "pytest-tmp" not in (r.sd / "run.log").read_text()


def test_the_pytest_folder_is_never_in_a_bundle(tmp_path, monkeypatch):
    import tarfile

    orch, r = _round(tmp_path, monkeypatch, {"id": "S0", "type": "check"})
    (r.sd / "pytest-tmp" / "base").mkdir(parents=True)
    (r.sd / "pytest-tmp" / "base" / "x.txt").write_text("x")
    (r.sd / "notes.txt").write_text("n")
    for final in (False, True):
        with tarfile.open(orch.make_bundle(r, final=final)) as tf:
            names = tf.getnames()
        assert not any("pytest-tmp" in n for n in names)
        assert "gomea-results/server-run23/notes.txt" in names


def test_the_profile_files_go_into_the_final_bundle_only(tmp_path, monkeypatch):
    """Amendment R1, I1: *.speedscope.json.gz, *.pstats.gz and py-spy.log of a run go into the
    final bundle (finish), not into the hourly one; moses.log never does."""
    import tarfile

    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    r = orchestrate.Round(SERVER / "plan23.json")
    spy = tmp_path / "phase1bt" / "phase1bt-sr" / "runs" / "Air__PROF-SPY__s81"
    cpr = tmp_path / "phase1bt" / "phase1bt-sr-cprof" / "runs" / "Air__PROF-CPROF__s81"
    for d, files in ((spy, ("summary.json", "Air__PROF-SPY__s81.speedscope.json.gz",
                            "py-spy.log", "moses.log", "candidates.json")),
                     (cpr, ("summary.json", "Air__PROF-CPROF__s81.pstats.gz", "stderr.txt"))):
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_text("{}\n")

    def names(final):
        with tarfile.open(orchestrate.make_bundle(r, final=final)) as tf:
            return sorted(n.split("/runs/")[1] for n in tf.getnames() if "/runs/" in n)

    assert names(False) == ["Air__PROF-CPROF__s81/summary.json",
                            "Air__PROF-SPY__s81/summary.json"]
    assert names(True) == ["Air__PROF-CPROF__s81/Air__PROF-CPROF__s81.pstats.gz",
                           "Air__PROF-CPROF__s81/summary.json",
                           "Air__PROF-SPY__s81/Air__PROF-SPY__s81.speedscope.json.gz",
                           "Air__PROF-SPY__s81/py-spy.log",
                           "Air__PROF-SPY__s81/summary.json"]
    src = (SERVER / "orchestrate.py").read_text()
    assert "b = make_bundle(self, final=True)" in src  # finish() writes the final bundle
    assert "        make_bundle(r)\n" in src  # --bundle (by hand) stays small


# ---- the self-check and the fallback (a rig with fake phases)


FAKE_PHASE = r"""#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
R=../gomea-results
echo "begin $1 PROFILER_FALLBACK=${PROFILER_FALLBACK:-unset}" >> "$R/trace.log"
exit 0
"""


@pytest.fixture
def srig(tmp_path):
    from test_chain import Rig

    r = Rig(tmp_path)
    (r.repo / "tools" / "gomea" / "phase_run.sh").write_text(FAKE_PHASE)
    shutil.copy(REPO / "tools" / "gomea" / "sr_profiler.py", r.repo / "tools" / "gomea")
    r.write_plan("plan23.json", {
        "name": "server-run23", "state_dir": "server-run23",
        "steps": [{"id": "S0", "type": "check", "pytest": {"skip": True},
                   "repro": {"skip": True}, "pyspy": {"mem_limit_mb": 2048}},
                  {"id": "p23", "type": "phase", "phase": "p23",
                   "profiler_from": "{state}/profiler.json"}]})
    d = r.repo / "configs" / "gomea" / "p23"
    d.mkdir(parents=True)
    (d / "spec.json").write_text("{}")
    r.sd23 = r.res / "server-run23"
    yield r
    dd = r.pid(r.sd23)
    if dd is not None and dd["pgid"] != os.getpgrp():
        try:
            os.killpg(dd["pgid"], 9)
        except OSError:
            pass
    r.cleanup()


def _run23(r, **env):
    p = subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan23.json"], cwd=r.repo, env=r.env(**env),
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    return r.state(r.sd23)


def _pyspy_works() -> bool:
    if not os.access(PYSPY, os.X_OK):
        return False
    import pyspy_selfcheck

    return pyspy_selfcheck.check(str(PY), str(PYSPY), None, 1.5)["ok"]


@pytest.mark.skipif(not _pyspy_works(), reason="no py-spy that can trace a child here")
def test_a_passing_self_check_keeps_py_spy(srig):
    (srig.repo / ".venv" / "bin" / "py-spy").symlink_to(PYSPY)
    st = _run23(srig, PROFILER_FALLBACK="cprofile")  # an inherited value never reaches the phase
    s0 = st["steps"]["S0"]
    assert s0["pyspy"]["ok"] is True and s0["pyspy"]["samples"] >= 20
    assert s0["pyspy"]["errors"] == 0 and s0["pyspy"]["profiler_fallback"] is None
    assert not any("py-spy" in f for f in s0["flags"])
    assert load(srig.sd23 / "profiler.json")["profiler_fallback"] is None
    assert "begin p23 PROFILER_FALLBACK=unset" in srig.trace()
    assert st["steps"]["p23"]["profiler_fallback"] is None
    assert "pyspy_selfcheck" in srig.names(srig.sd23)


def test_a_failing_self_check_records_the_cprofile_fallback(srig):
    st = _run23(srig)  # no py-spy in the rig's venv
    s0 = st["steps"]["S0"]
    assert s0["status"] == "done" and s0["pyspy"]["ok"] is False
    assert s0["pyspy"]["profiler_fallback"] == "cprofile"
    assert any("py-spy self-check failed" in f and "profiler_fallback cprofile" in f
               for f in s0["flags"])
    assert load(srig.sd23 / "profiler.json")["profiler_fallback"] == "cprofile"
    assert "begin p23 PROFILER_FALLBACK=cprofile" in srig.trace()
    assert st["steps"]["p23"]["status"] == "done"
    assert st["steps"]["p23"]["profiler_fallback"] == "cprofile"
    assert "py-spy self-check" in (srig.sd23 / "round-summary.md").read_text()


def test_a_missing_profiler_file_means_the_fallback(srig):
    srig.write_plan("plan23.json", {
        "name": "server-run23", "state_dir": "server-run23",
        "steps": [{"id": "p23", "type": "phase", "phase": "p23",
                   "profiler_from": "{state}/profiler.json"}]})
    st = _run23(srig)
    assert "begin p23 PROFILER_FALLBACK=cprofile" in srig.trace()
    assert st["steps"]["p23"]["profiler_fallback"] == "cprofile"


# ---- the guard and the chain 22 -> 22b -> 23 (fake runners)


@pytest.fixture
def grig(tmp_path):
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan22.json", _plan("server-run22", ["p22"], "round22b"))
    r.write_plan("plan22b.json", {**_plan("server-run22b", ["p22b"], "round23"),
                                  "requires": ["plan-done:round22"]})
    r.write_plan("plan23.json", {**_plan("server-run23", ["p23"]),
                                 "requires": ["plan-done:round22b"]})
    for ph in ("p22", "p22b", "p23"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd22, r.sd22b, r.sd23 = (r.res / "server-run22", r.res / "server-run22b",
                               r.res / "server-run23")
    yield r
    for ph in ("p22", "p22b", "p23"):
        r.release(ph)
    for sd in (r.sd22, r.sd22b, r.sd23):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def test_round23_refuses_when_round22b_is_not_done(grig):
    p = subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan23.json"], cwd=grig.repo, env=grig.env(),
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 4, p.stderr
    assert "requirement 'plan-done:round22b' is not met" in p.stderr
    assert grig.begun("p23") == 0 and not (grig.sd23 / "state.json").exists()


def _pod_restart(r, sd):
    """The orchestrator of `sd` dies with its group, as in a pod restart (never this test's)."""
    d = r.pid(sd)
    assert d is not None and r.live(sd) and d["pgid"] != os.getpgrp()
    os.killpg(d["pgid"], 9)
    r.wait("the kill", lambda: not r.live(sd))


def test_autostart_of_round22_covers_round22b_and_round23_and_ends_after_all(grig):
    """install_autostart.sh --plan round22: after a pod restart it resumes the first plan of the
    chain that is not DONE (round22, round22b, then round23); with all DONE it starts nothing."""
    r = grig
    i = r.sh("install_autostart.sh", "--plan", "round22")
    assert i.returncode == 0, i.stderr
    text = (r.jupyter / "jupyter_server_config.py").read_text()
    assert "server-run22" in text and "server-run22b" in text and "server-run23" in text
    assert r.start("round22").returncode == 0
    r.wait_begun("p22")
    _pod_restart(r, r.sd22)  # during round22
    r.autostart_block()
    r.wait_begun("p22", 2)
    r.release("p22")
    r.wait_begun("p22b")
    r.release("p22b")
    r.wait_begun("p23")
    assert (r.sd22b / "DONE").exists()
    _pod_restart(r, r.sd23)  # during round23
    r.autostart_block()
    r.wait_begun("p23", 2)
    assert r.begun("p22") == 2 and r.begun("p22b") == 1
    r.release("p23")
    r.wait_done(r.sd23)
    start = next(e for e in r.events(r.sd23) if e["event"] == "round_start")
    assert start["chained"] is True
    r.wait("all gone", lambda: not any(r.live(sd) for sd in (r.sd22, r.sd22b, r.sd23)))
    n = len(r.trace())
    r.autostart_block()  # all three plans are DONE: nothing starts
    time.sleep(2)
    assert len(r.trace()) == n
    assert not any(r.live(sd) for sd in (r.sd22, r.sd22b, r.sd23))
