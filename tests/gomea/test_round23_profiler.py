"""Server round 23 (phase 1bt): the profiler wrapper of moses_sr_runner.py (`sr_profiler.py`).

A fake pyMoses (`bin/python` runs a small Python script, never MOSES) checks that, under
py-spy:

* the summary's argv is the normal command, and the stdout, the evaluation count, the final
  program and the mem limit (RLIMIT_AS) of the run are those of a run without a profiler;
* the run's exit status, a timeout at the wall cap (no process is left), the gzip'ed
  speedscope file and the profiler record (version, argv, exit status, samples, errors).

And without py-spy: the cProfile boot string (a fake `pymoses` package), the arm key checks of
`expand` and the fallback (PROFILER_FALLBACK=cprofile)."""

from __future__ import annotations

import gzip
import json
import marshal
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "gomea"))
import moses_sr_runner as runner  # noqa: E402
import sr_profiler  # noqa: E402
from round16_data import PROGRAMS, TLS, splits  # noqa: E402

PYSPY = Path(sys.executable).with_name("py-spy")


def _pyspy_works() -> bool:
    """py-spy is next to the test's Python and can trace a child here (a server container may
    block ptrace: then the S0 self-check records the cProfile fallback, and these tests skip)."""
    if not os.access(PYSPY, os.X_OK):
        return False
    sys.path.insert(0, str(REPO / "tools" / "server"))
    import pyspy_selfcheck

    return pyspy_selfcheck.check(sys.executable, str(PYSPY), None, 1.5)["ok"]


needs_pyspy = pytest.mark.skipif(not _pyspy_works(),
                                 reason="no py-spy that can trace a child here")

FAKE = '''import os, resource, sys, time
print("RLIMIT_AS", resource.getrlimit(resource.RLIMIT_AS), file=sys.stderr)
def fake_eval(n):
    s = 0
    for i in range(n):
        s += i * i
    return s
t = time.monotonic()
while time.monotonic() - t < float(os.environ.get("FAKE_S", "1.0")):
    fake_eval(20000)
''' + "".join(f"print({f'-{i + 10} {p} '!r})\n" for i, p in enumerate(PROGRAMS)) + '''
print("n_evals: 1000")
sys.stdout.flush()
sys.exit(int(os.environ.get("FAKE_RC", "0")))
'''


def fake(work: Path, with_pyspy=True) -> Path:
    b = work / "venv" / "bin"
    b.mkdir(parents=True)
    (b / "moses").write_text("#!/bin/sh\nexit 1\n")
    (b / "moses").chmod(0o755)
    (work / "fake_moses.py").write_text(FAKE)
    # a child, not exec: the run is a Python process below the shell of bin/python
    (b / "python").write_text(f"#!/bin/sh\n'{sys.executable}' '{work / 'fake_moses.py'}' "
                              '"$@"\nexit $?\n')
    (b / "python").chmod(0o755)
    if with_pyspy:
        (b / "py-spy").symlink_to(PYSPY)
    return b / "moses"


def job(work: Path, **kw) -> dict:
    return {
        "run_id": "T__ARM__s1", "task": "T", "arm": "ARM", "seed": 1,
        "binary": str(fake(work, kw.pop("with_pyspy", True))), "argv": TLS,
        "budget": {"evals": 1000}, "seed_spec": None,
        "split_dir": str(splits(work / "splits" / "s1")), "wall_cap_s": 60,
        "mem_limit_mb": 1024, "run_dir": str(work / "run"), **kw,
    }  # fmt: skip


def stderr(s_dir: Path) -> str:
    return (s_dir / "stderr.txt").read_text()


@needs_pyspy
def test_pyspy_keeps_the_command_the_limits_and_the_output(tmp_path):
    plain = runner._run_one(job(tmp_path / "plain"))
    s = runner._run_one(job(tmp_path / "spy", profiler="py-spy"))
    rd = tmp_path / "spy" / "run"
    assert s["status"] == plain["status"] == "ok" and s["exit_code"] == 0
    # the same normal command (only the paths of the two work directories differ)
    norm = [str(x).replace(str(tmp_path / "spy"), "W") for x in s["argv"]]
    assert norm == [str(x).replace(str(tmp_path / "plain"), "W") for x in plain["argv"]]
    assert s["argv"][1] == "-c" and "moses_exec" in s["argv"][2]
    assert s["n_evals"] == plain["n_evals"] == 1000
    assert s["final_program"] == plain["final_program"] is not None
    assert s["n_candidates"] == plain["n_candidates"] == len(PROGRAMS)
    lim = "RLIMIT_AS (1073741824, 1073741824)"
    assert lim in stderr(rd) and lim in stderr(tmp_path / "plain" / "run")
    assert "py-spy>" not in (rd / "stdout.txt").read_text()
    p = s["profiler"]
    assert p["tool"] == "py-spy" and p["version"] == "py-spy 0.4.4" and p["exit_code"] == 0
    assert p["argv"][:8] == [str(Path(s["argv"][0]).with_name("py-spy")), "record", "--rate",
                             "50", "--subprocesses", "--format", "speedscope", "-o"]
    i = p["argv"].index("--")
    assert p["argv"][-len(s["argv"]):] == s["argv"] and p["argv"][i + 1] == "/bin/sh"
    assert p["samples"] >= 20 and p["errors"] == 0 and 0.5 < p["run_cpu_s"] < s["cpu_s"] + 1
    assert p["file"] == "T__ARM__s1.speedscope.json.gz"
    assert not (rd / "T__ARM__s1.speedscope.json").exists()
    with gzip.open(rd / p["file"], "rt") as fh:
        d = json.load(fh)
    names = {f["name"] for f in d["shared"]["frames"]}
    assert "fake_eval" in names
    assert sum(len(x["samples"]) for x in d["profiles"]) == p["samples"]
    assert "profiler" not in plain
    assert not list(rd.glob(".profiled.*"))


@needs_pyspy
def test_pyspy_reports_the_exit_status_of_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_RC", "3")
    monkeypatch.setenv("FAKE_S", "0.2")
    s = runner._run_one(job(tmp_path, profiler="py-spy"))
    assert s["status"] == "error" and s["exit_code"] == 3
    assert s["profiler"]["exit_code"] == 0  # py-spy's own status is 0 also then


def _alive(marker: str) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if marker in (d / "cmdline").read_bytes().decode(errors="replace"):
                    out.append(int(d.name))
            except OSError:
                pass
    return out


@needs_pyspy
def test_pyspy_at_the_wall_cap_kills_the_run_and_keeps_the_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_S", "60")
    t0 = time.monotonic()
    s = runner._run_one(job(tmp_path, profiler="py-spy", wall_cap_s=3))
    assert time.monotonic() - t0 < 40
    assert s["status"] == "timeout"
    time.sleep(0.5)
    assert _alive(str(tmp_path / "fake_moses.py")) == []
    assert s["profiler"]["file"] is not None and s["profiler"]["samples"] >= 20


def test_without_py_spy_the_run_is_an_error_not_a_hang(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_S", "0.1")
    s = runner._run_one(job(tmp_path, profiler="py-spy", with_pyspy=False))
    assert s["status"] == "error" and s["exit_code"] is None
    assert "FileNotFoundError" in s["profiler"]["start_error"]


# ---- cProfile


def test_the_cprofile_boot_dumps_the_stats_and_keeps_the_exit_status(tmp_path):
    pkg = tmp_path / "lib" / "pymoses" / "moses" / "main"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "lib" / "pymoses", tmp_path / "lib" / "pymoses" / "moses", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "moses_exec.py").write_text(
        "def work(n):\n    return sum(i * i for i in range(n))\n"
        "def moses_exec(argv):\n    work(10000)\n    print('ARGS', argv)\n    return 3\n")
    prefix = "import sys; sys.setrecursionlimit(100000); "
    tail = ("from pymoses.moses.main.moses_exec import moses_exec; "
            "sys.exit(moses_exec(['moses', *sys.argv[1:]]))")
    boot = sr_profiler.cprofile_boot(prefix, tail, tmp_path / "x.pstats")
    r = subprocess.run([sys.executable, "-c", boot, "-m", "5", "-a", "gomea"],
                       capture_output=True, text=True, cwd=tmp_path,
                       env={**os.environ, "PYTHONPATH": str(tmp_path / "lib")}, timeout=60)
    assert r.returncode == 3 and "ARGS ['moses', '-m', '5', '-a', 'gomea']" in r.stdout
    stats = marshal.loads((tmp_path / "x.pstats").read_bytes())
    names = {k[2] for k in stats}
    assert {"moses_exec", "work"} <= names
    rec = sr_profiler.finish_cprofile(tmp_path, "x", ["argv"])
    assert rec["file"] == "x.pstats.gz" and rec["tool"] == "cprofile"
    assert rec["version"].startswith("cProfile (Python 3.")
    with gzip.open(tmp_path / "x.pstats.gz", "rb") as fh:
        assert marshal.loads(fh.read()) == stats


def test_the_runner_records_cprofile_and_the_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_S", "0.1")
    s = runner._run_one(job(tmp_path, profiler="cprofile", profiler_requested="py-spy",
                            with_pyspy=False))
    assert s["status"] == "ok"
    cfg = json.loads((tmp_path / "run" / "config.json").read_text())
    assert cfg["resolved_argv"] == s["argv"]
    pa = cfg["profiled_argv"]
    assert pa[0] == s["argv"][0] and pa[3:] == s["argv"][3:] and "cProfile" in pa[2]
    p = s["profiler"]
    assert p["tool"] == "cprofile" and p["argv"] == pa and p["exit_code"] == 0
    assert p["requested"] == "py-spy" and p["fallback"] == "cprofile"
    assert p["file"] is None  # the fake ignores the boot string, so no pstats file


# ---- expand


def _manifest(**arm) -> dict:
    return {"name": "m", "datasets_dir": "d", "datasets": ["T"], "splits": [1],
            "wall_cap_s": 10, "mem_limit_mb": 100,
            "arms": {"A": {"binary": ".venv/bin/moses", "budget": {"evals": 10},
                           "argv": TLS, **arm}}}


def test_expand_checks_the_profiler_key(tmp_path, monkeypatch):
    monkeypatch.delenv("PROFILER_FALLBACK", raising=False)
    [j] = runner.expand(_manifest(profiler="py-spy"), tmp_path, REPO)
    assert j["profiler"] == "py-spy" and "profiler_requested" not in j
    [j] = runner.expand(_manifest(), tmp_path, REPO)
    assert "profiler" not in j
    for bad in ({"profiler": "perf"}, {"profiler": "py-spy", "binary": "/opt/moses-cpp/moses-cli"},
                {"profiler": "cprofile", "seed": {"binary": "x", "share": 0.1}}):
        with pytest.raises(ValueError):
            runner.expand(_manifest(**bad), tmp_path, REPO)


def test_the_fallback_turns_py_spy_into_cprofile(tmp_path, monkeypatch):
    monkeypatch.setenv("PROFILER_FALLBACK", "cprofile")
    [j] = runner.expand(_manifest(profiler="py-spy"), tmp_path, REPO)
    assert j["profiler"] == "cprofile" and j["profiler_requested"] == "py-spy"
    [j] = runner.expand(_manifest(profiler="cprofile"), tmp_path, REPO)
    assert j["profiler"] == "cprofile" and "profiler_requested" not in j
    [j] = runner.expand(_manifest(), tmp_path, REPO)
    assert "profiler" not in j


def test_the_parsers():
    assert sr_profiler.parse_pyspy_log("py-spy> Wrote x. Samples: 41 Errors: 0\n") == (41, 0)
    assert sr_profiler.parse_pyspy_log("") == (None, None)
    assert sr_profiler.parse_times("0m0.00s 0m0.01s\n1m2.50s 0m0.50s\n") == pytest.approx(63.0)
    assert sr_profiler.parse_times("0m0.000000s 0m0.000000s\n0m1.000000s 0m0.250000s\n") \
        == pytest.approx(1.25)
    assert sr_profiler.parse_times("") is None


# ---- amendment R1


def _pids_with(marker: str) -> list[int]:
    return _alive(marker)


@needs_pyspy
def test_when_py_spy_dies_no_run_or_shell_is_left(tmp_path):
    """I2: py-spy gets SIGKILL during a run (a tiny busy script, no MOSES). run_pyspy then kills
    the run and the wrapper shell by their PIDs; no process is left."""
    import threading

    script = tmp_path / "busy_i2.py"
    script.write_text("import time\nt = time.monotonic()\n"
                      "while time.monotonic() - t < 120:\n    sum(range(1000))\n")
    out: dict = {}
    th = threading.Thread(target=lambda: out.update(sr_profiler.run_pyspy(
        [sys.executable, str(script)], tmp_path, "i2", pyspy=str(PYSPY), env=None,
        timeout=300, preexec_fn=None)))
    t0 = time.monotonic()
    th.start()
    pids = tmp_path / ".profiled.pids"
    while not pids.exists() or len(pids.read_text().split()) < 2:
        assert time.monotonic() - t0 < 30
        time.sleep(0.05)
    time.sleep(0.5)
    spy = [p for p in _alive(str(tmp_path / "i2.speedscope.json")) if p != os.getpid()]
    assert len(spy) == 1
    os.kill(spy[0], 9)
    th.join(timeout=60)
    assert not th.is_alive() and time.monotonic() - t0 < 60
    shell, run = (int(x) for x in pids.read_text().split()) if pids.exists() else (None, None)
    rec = out["record"]
    assert len(rec["orphans_killed"]) >= 1
    assert out["exit_code"] == -9  # the run got SIGKILL; the shell wrote 137
    time.sleep(0.3)
    assert _alive(str(script)) == [] and _alive(".profiled.pids") == []
    assert shell is None or not Path(f"/proc/{shell}").exists() or \
        Path(f"/proc/{shell}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"


def test_the_cprofile_run_at_the_wall_cap_writes_its_stats(tmp_path):
    """N3: at the cap a cProfile run gets SIGTERM; the boot string's handler ends it through
    the `finally`, so the pstats file exists; then the run has ended."""
    pkg = tmp_path / "lib" / "pymoses" / "moses" / "main"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "lib" / "pymoses", tmp_path / "lib" / "pymoses" / "moses", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "moses_exec.py").write_text(
        "def spin():\n    return sum(i * i for i in range(10000))\n"
        "def moses_exec(argv):\n    while True:\n        spin()\n")
    prefix = "import sys; sys.setrecursionlimit(100000); "
    tail = ("from pymoses.moses.main.moses_exec import moses_exec; "
            "sys.exit(moses_exec(['moses', *sys.argv[1:]]))")
    boot = sr_profiler.cprofile_boot(prefix, tail, tmp_path / "n3.pstats")
    t0 = time.monotonic()
    r = sr_profiler.run_cprofile([sys.executable, "-c", boot, "-m", "5"], cwd=tmp_path,
                                 env={**os.environ, "PYTHONPATH": str(tmp_path / "lib")},
                                 timeout=2, preexec_fn=None)
    assert r["timed_out"] is True and r["exit_code"] == 143
    assert time.monotonic() - t0 < 60
    # the calls that ended are in the file; a frame that the SIGTERM unwinds (moses_exec
    # here) may be missing, as cProfile can count a call only when it ends
    names = {k[2] for k in marshal.loads((tmp_path / "n3.pstats").read_bytes())}
    assert "spin" in names


def test_a_run_without_a_profiler_keeps_the_old_boot_string(tmp_path, monkeypatch):
    """N3: the boot string and the argv of a run without "profiler" are those of 6d32d74."""
    monkeypatch.setenv("FAKE_S", "0.1")
    s = runner._run_one(job(tmp_path, with_pyspy=False))
    assert s["argv"][1:3] == ["-c", "import sys; sys.setrecursionlimit(100000); from "
                              "pymoses.moses.main.moses_exec import moses_exec; "
                              "sys.exit(moses_exec(['moses', *sys.argv[1:]]))"]
    cfg = json.loads((tmp_path / "run" / "config.json").read_text())
    assert "profiled_argv" not in cfg and "profiler" not in s
