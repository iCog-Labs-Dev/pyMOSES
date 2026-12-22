"""Phase 1bn, amendment A3 (``PHASE1BN-PREREGISTRATION.md``, "Amendment A3"): BASE-TLS-1000S.

* The manifest ``configs/gomea/phase1bn/phase1bn-base-1000s.json``: the round 16 BASE-TLS
  binary and argv, the time budget of 1,000 s, the datasets (no Yacht), the splits and the
  limits.
* The hook ``tools/gomea/wall_progress.py`` on real pyMoses runs: the stdout and the GOMEA log
  are the same with and without the hook (the same split and seed, an evaluation budget).
* The runner key ``"wall_progress"`` (``moses_sr_runner.py``): ``progress.csv`` with the wall
  seconds, the evaluations and the best training NMSE; the deme facts; the check; a time budget;
  without the key the output is that of 852bc3c (the commit before A3, from git).
* The run script ``tools/gomea/run_phase1bn_a3.sh``: the worker rule, the run id regexes and
  the refusals, in a fake repository with fake inputs and a fake runner.

The real runs use ``tests/gomea/data/const_opt_none/train.csv`` (40 rows). No NMSE value of a
real dataset is read.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import moses_sr_runner as runner  # noqa: E402
import wall_progress  # noqa: E402
from round16_data import TRAIN, gomea_log, splits  # noqa: E402

MANIFEST = REPO / "configs" / "gomea" / "phase1bn" / "phase1bn-base-1000s.json"
R16 = REPO / "configs" / "gomea" / "phase1bk" / "sr.json"
SCRIPT = TOOLS / "run_phase1bn_a3.sh"
OLD = "852bc3c"  # the commit before the A3 changes
BASE_ARGV = json.loads(R16.read_text())["arms"]["BASE-TLS"]["argv"]
EVALS = 2000  # two demes on the test data
NEW = {"actual_evals", "progress_points", "progress_source", "progress_zero", "moses_start_s",
       "progress_last_s", "progress_check", "demes", "deme_end_reasons", "generations",
       "generations_per_deme", "demes_without_evals"}
VOLATILE = ("wall_s", "cpu_s", "ru_maxrss_kb")


# ---- the manifest


def test_the_manifest_is_base_tls_with_a_time_budget():
    m = json.loads(MANIFEST.read_text())
    r16 = json.loads(R16.read_text())
    assert m["name"] == "phase1bn-base-1000s" and list(m["arms"]) == ["BASE-TLS-1000S"]
    a, b = m["arms"]["BASE-TLS-1000S"], r16["arms"]["BASE-TLS"]
    assert a["argv"] == b["argv"] and a["binary"] == b["binary"] == ".venv/bin/moses"
    assert a["budget"] == {"time_s": 1000} and set(a) == {"binary", "budget", "argv"}
    assert m["datasets"] == ["Air", "Con", "EnC", "EnH", "Tow", "Dow"]
    assert m["splits"] == list(range(1, 11))
    assert m["mem_limit_mb"] == 6144 and m["wall_cap_s"] == 2400
    assert m["datasets_dir"] == r16["datasets_dir"] == "../gomea-results/phase1f/datasets"
    assert m["clip_test_nmse"] is r16["clip_test_nmse"] is True
    assert m["plain_nmse"] is r16["plain_nmse"] is True
    # "anytime" needs an evaluation budget (it would give no field), so A3 has wall_progress
    assert "anytime" not in m and m["wall_progress"] is True
    assert "Yac" not in MANIFEST.read_text()


def test_expand_gives_60_runs_with_the_time_stop_of_part_b(tmp_path):
    m = json.loads(MANIFEST.read_text())
    jobs = runner.expand(m, tmp_path / "out", REPO)
    assert len(jobs) == 60 and len({j["run_id"] for j in jobs}) == 60
    assert {j["task"] for j in jobs} == set(m["datasets"])
    j = jobs[0]
    assert j["run_id"] == "Air__BASE-TLS-1000S__s1" and j["wall_progress"] is True
    assert j["mem_limit_mb"] == 6144 and j["wall_cap_s"] == 2400
    assert runner._wants_wall_progress(j) and not runner._wants_anytime({**j, "anytime": True})
    argv = runner.moses_argv(j, tmp_path / "r", 100)
    i = argv.index("--max-time")
    assert argv[i:i + 4] == ["--max-time", "1000", "-m", "1000000000"]
    assert argv[i + 4:i + 4 + len(BASE_ARGV)] == BASE_ARGV
    assert argv[-2:] == ["--gomea-log", str(tmp_path / "r" / "events.jsonl")]
    assert "-l" in argv and argv[argv.index("-l") + 1] == "WARN"


def _arm(**kw) -> dict:
    return {"binary": ".venv/bin/moses", "budget": {"time_s": 10}, "argv": list(BASE_ARGV), **kw}


@pytest.mark.parametrize("arm, why", [
    (_arm(argv=["-a", "hc", "--linear-scaling", "terms"]), "pyMoses -a gomea"),
    (_arm(argv=["-a", "hc-gomea"]), "pyMoses -a gomea"),
    (_arm(binary="/opt/moses-cpp/bin/moses-cpp"), "pyMoses -a gomea"),
    (_arm(events=False), "GOMEA log"),
    (_arm(argv=[*BASE_ARGV, "--gomea-log", "x.jsonl"]), "GOMEA log"),
    (_arm(seed={"share": 0.2}), "seed block"),
])
def test_expand_refuses_wall_progress_for_another_arm(arm, why, tmp_path):
    m = {"name": "x", "datasets_dir": ".", "datasets": ["T"], "splits": [1], "wall_cap_s": 10,
         "wall_progress": True, "arms": {"A": arm}}
    with pytest.raises(ValueError, match=why):
        runner.expand(m, tmp_path, REPO)


def test_expand_refuses_a_wall_progress_value_that_is_not_a_bool(tmp_path):
    m = {"name": "x", "datasets_dir": ".", "datasets": ["T"], "splits": [1], "wall_cap_s": 10,
         "wall_progress": "yes", "arms": {"A": _arm()}}
    with pytest.raises(ValueError, match="true or false"):
        runner.expand(m, tmp_path, REPO)
    m["wall_progress"] = False
    (job,) = runner.expand(m, tmp_path, REPO)
    assert "wall_progress" not in job


# ---- the hook on real pyMoses runs (no runner)


# the clock fields of a GOMEA log: durations, and the time left (MOSES's max_time minus the
# seconds spent, in whole seconds)
TIMES = {"generation": ("linkage_s", "variation_s"), "end": ("timings",),
         "invocation_start": ("max_time",)}


def _events(path: Path) -> list[dict]:
    """The events of a GOMEA log without their clock fields (`TIMES`), which differ from run to
    run, and with the file name of the log in place of its path (each run has its own
    folder)."""
    out = []
    for line in path.read_text().splitlines():
        e = json.loads(line)
        for k in TIMES.get(e["type"], ()):
            assert k in e
            del e[k]
        if isinstance((e.get("params") or {}).get("telemetry_path"), str):
            e["params"]["telemetry_path"] = Path(e["params"]["telemetry_path"]).name
        out.append(e)
    assert out
    return out


REG = ["-i", str(TRAIN), "-u", "y", "-r", "1", "-n", "sin", "-n", "exp", "-n", "log",
       "-v", "2400", "-c", "10", "-V1", "-l", "WARN"]


def _boot(progress: Path | None) -> str:
    hook = "" if progress is None else (
        f"sys.path.insert(0, {str(TOOLS)!r}); import wall_progress; "
        f"wall_progress.install({str(progress)!r}); ")
    return ("import sys; sys.setrecursionlimit(100000); " + hook
            + "from pymoses.moses.main.moses_exec import moses_exec; "
            "sys.exit(moses_exec(['moses', *sys.argv[1:]]))")


def _direct(work: Path, progress: Path | None) -> subprocess.CompletedProcess:
    work.mkdir(parents=True, exist_ok=True)
    argv = [*REG, "-m", str(EVALS), *BASE_ARGV, "--gomea-log", "events.jsonl", "-f", "moses.log"]
    r = subprocess.run([sys.executable, "-c", _boot(progress), *argv], cwd=work,
                       capture_output=True, text=True, timeout=600,
                       env={**os.environ, "PYTHONPATH": str(REPO), "PYTHONHASHSEED": "0"})
    assert r.returncode == 0, r.stderr[-2000:]
    return r


@pytest.fixture(scope="module")
def direct(tmp_path_factory):
    w = tmp_path_factory.mktemp("direct")
    return {"plain": (_direct(w / "plain", None), w / "plain"),
            "hook": (_direct(w / "hook", w / "hook" / "wall.jsonl"), w / "hook")}


def test_the_hook_does_not_change_the_search(direct):
    (rp, wp), (rh, wh) = direct["plain"], direct["hook"]
    assert re.search(rf"^n_evals: {EVALS}$", rp.stdout, re.M)
    assert rh.stdout == rp.stdout  # the printed candidates and scores
    assert _events(wh / "events.jsonl") == _events(wp / "events.jsonl")
    lines = [json.loads(x) for x in (wh / "wall.jsonl").read_text().splitlines()]
    kinds = [x["kind"] for x in lines]
    # after the last expansion, the "contin_eval" event: the default --contin-eval auto
    # (2026-12-22) evaluates this regression by columns, and MOSES writes it after the search
    assert kinds[:2] == ["boot", "moses_start"] and kinds[-2:] == ["expansion", "event"]
    assert lines[-1]["type"] == "contin_eval"
    events = [json.loads(x) for x in (wh / "events.jsonl").read_text().splitlines()]
    # one line for each GOMEA event, in the same order, with its requests
    stamped = [x for x in lines if x["kind"] == "event"]
    assert [x["type"] for x in stamped] == [e["type"] for e in events]
    for x, e in zip(stamped, events, strict=True):
        if "ledger" in e:
            assert x["requests"] == e["ledger"]["requests"]
    ts = [x["t"] for x in lines]
    assert ts == sorted(ts)
    exp = [x for x in lines if x["kind"] == "expansion"]
    assert [x["expansion"] for x in exp] == list(range(1, len(exp) + 1))
    assert exp[-1]["n_evals"] == EVALS
    # one trace line for each trace pair of each deme, in the same order, before its "end"
    pairs = [p for e in events if e["type"] == "end" for p in e["trace"]]
    traced = [[x["requests"], x["raw"]] for x in lines if x["kind"] == "trace"]
    assert len(pairs) >= 2 and traced == pairs
    k = 0
    for x in lines:
        if x["kind"] == "event" and x["type"] == "end":
            k += 1
        if x["kind"] == "trace":
            assert k < len([e for e in events if e["type"] == "end"])


def test_a_write_error_does_not_stop_the_run(direct, tmp_path):
    (rp, _wp) = direct["plain"]
    bad = tmp_path / "w" / "wall.jsonl"
    bad.mkdir(parents=True)  # a folder: open(..., "a") raises an OSError
    r = _direct(tmp_path / "w", bad)
    assert r.stdout == rp.stdout
    err = runner.wall_progress_error(r.stderr)
    assert err is not None and err.startswith(wall_progress.ERROR_PREFIX)
    assert runner.wall_progress_error("other\nlines\n") is None
    rows, f = runner.wall_progress_records(bad / "x", tmp_path / "w" / "events.jsonl", 24, 100.0,
                                           n_evals=EVALS)
    assert rows == [] and f["progress_check"]["pass"] is False and f["progress_points"] == 0


# ---- the runner key (real pyMoses runs)


def _job(work: Path, budget: dict, **kw) -> dict:
    """A runner job with a real pyMoses: `bin/python` is this Python, `bin/moses` only names
    the binary (the runner runs `bin/python -c BOOT`)."""
    b = work / "bin"
    b.mkdir(parents=True, exist_ok=True)
    (b / "moses").write_text("#!/bin/sh\nexit 1\n")
    if not (b / "python").exists():
        (b / "python").symlink_to(sys.executable)
    return {"run_id": "T__BASE-TLS-1000S__s1", "task": "T", "arm": "BASE-TLS-1000S", "seed": 1,
            "binary": str(b / "moses"), "argv": list(BASE_ARGV), "budget": budget,
            "seed_spec": None, "split_dir": str(splits(work / "splits" / "s1")),
            "wall_cap_s": 600, "mem_limit_mb": None, "run_dir": str(work / "run"),
            "clip_test_nmse": True, "plain_nmse": True, **kw}


def _git_show(path: str) -> bytes:
    r = subprocess.run(["git", "show", f"{OLD}:{path}"], cwd=REPO, capture_output=True)
    if r.returncode != 0:
        pytest.fail(f"git show {OLD}:{path} failed; use a clone with the full history")
    return r.stdout


def _run_old(work: Path, job: dict) -> dict:
    """`_run_one` of the runner of 852bc3c (with its REPO set to this repository, for the
    PYTHONPATH of pyMoses) in a new process."""
    old = work / f"old-{OLD}"
    old.mkdir(parents=True)
    for n in ("moses_sr_runner.py", "sr_eval.py", "sr_linear.py", "hc_progress.py"):
        (old / n).write_bytes(_git_show(f"tools/gomea/{n}"))
    code = ("import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "import moses_sr_runner as r; r.REPO = Path(sys.argv[3]); "
            "r._run_one(json.loads(sys.argv[2]))")
    subprocess.run([sys.executable, "-c", code, str(old), json.dumps(job), str(REPO)],
                   check=True, env={**os.environ, "PYTHONPATH": str(REPO)}, timeout=600)
    return json.loads((Path(job["run_dir"]) / "summary.json").read_text())


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    w = tmp_path_factory.mktemp("runs")
    out = {}
    for name, kw in (("old", {}), ("new", {}), ("key", {"wall_progress": True})):
        job = _job(w / name, {"evals": EVALS}, **kw)
        s = _run_old(w / name, job) if name == "old" else runner._run_one(job)
        out[name] = (s, Path(job["run_dir"]), w / name)
    return out


def _text(s: dict, work: Path) -> str:
    s = {k: v for k, v in s.items() if k not in VOLATILE}
    return json.dumps(s, indent=2, sort_keys=True).replace(str(work), "W")


def test_without_the_key_the_runner_output_is_that_of_852bc3c(runs):
    (so, ro, wo), (sn, rn, wn) = runs["old"], runs["new"]
    assert so["status"] == sn["status"] == "ok"
    # The runner of 852bc3c has no `contin_eval` field (server round 24). The run has the
    # "contin_eval" event: the default --contin-eval auto (2026-12-22) uses columns here.
    assert set(sn) - set(so) == {"contin_eval"} and sn["contin_eval"]["columns"] > 0
    assert _text({k: v for k, v in sn.items() if k != "contin_eval"}, wn) == _text(so, wo)
    for f in ("candidates.json", "stdout.txt"):
        assert (rn / f).read_bytes() == (ro / f).read_bytes(), f
    assert _events(rn / "events.jsonl") == _events(ro / "events.jsonl")
    assert sorted(p.name for p in rn.iterdir()) == sorted(p.name for p in ro.iterdir())
    assert not (rn / "progress.csv").exists() and not (rn / "wall_progress.jsonl").exists()


def test_the_key_adds_only_the_new_fields_and_files(runs):
    (sn, rn, _wn), (sk, rk, _wk) = runs["new"], runs["key"]
    assert sk["status"] == "ok"
    for f in ("candidates.json", "stdout.txt"):
        assert (rk / f).read_bytes() == (rn / f).read_bytes(), f
    assert _events(rk / "events.jsonl") == _events(rn / "events.jsonl")
    assert set(sk) - set(sn) == NEW
    assert ({k: v for k, v in sk.items() if k not in NEW | {"argv", *VOLATILE}}
            == {k: v for k, v in sn.items() if k not in {"argv", *VOLATILE}})
    assert "wall_progress.install" in sk["argv"][2] and "wall_progress" not in sn["argv"][2]
    assert {p.name for p in rk.iterdir()} - {p.name for p in rn.iterdir()} == {
        "progress.csv", "wall_progress.jsonl"}


def _rows(run_dir: Path) -> list[dict]:
    with (run_dir / "progress.csv").open(newline="") as fh:
        return list(csv.DictReader(fh))


def test_the_progress_has_seconds_evaluations_and_the_training_nmse(runs):
    s, rd, _w = runs["key"]
    chk = s["progress_check"]
    assert chk["pass"] is True and s["progress_source"] == "trace" == chk["source"]
    assert s["progress_zero"] == "moses_start" and s["moses_start_s"] > 0
    rows = _rows(rd)
    assert list(rows[0]) == list(runner.WALL_PROGRESS_FIELDS)
    assert len(rows) == s["progress_points"] >= 4
    secs = [float(r["seconds"]) for r in rows]
    evals = [int(r["evals"]) for r in rows]
    vals = [float(r["best_train_nmse"]) for r in rows if r["best_train_nmse"]]
    assert secs == sorted(secs) and 0 < secs[-1] == s["progress_last_s"] < s["wall_s"]
    assert evals == sorted(evals) and evals[-1] == EVALS == s["actual_evals"] == s["n_evals"]
    assert vals == sorted(vals, reverse=True) and len(vals) == len(rows)
    assert {r["point"] for r in rows} == {"trace", "generation", "end", "expansion"}
    pairs = [p for d in runner._deme_walk(runner._read_events(rd / "events.jsonl"))
             for p in d["trace"]]
    assert chk["trace_lines"] == len(pairs) == sum(r["point"] == "trace" for r in rows) >= 2
    assert chk["trace_lines_match"] is True
    # the last value is the best raw score of the trace, with the round 16 conversion; that
    # conversion gives sr_eval's training NMSE of the first printed program
    tr = runner.anytime_records(rd / "events.jsonl", EVALS, s["n_train"],
                                runner._scaled_target_var(rd / "train_scaled.csv"))[1]
    assert vals[-1] == pytest.approx(tr["trace_best_train_nmse"], rel=1e-12)
    assert chk["conversion_rel_diff"] is not None and chk["conversion_rel_diff"] < 1e-5
    # the deme facts
    d = s["demes"]
    assert d["count"] == 2 and sum(d["requests"]) == EVALS
    assert sum(s["deme_end_reasons"].values()) == d["count"]
    assert s["generations"] == sum(s["generations_per_deme"]) >= 2
    assert len(s["generations_per_deme"]) == d["count"] and s["demes_without_evals"] == 0
    ends = [r for r in rows if r["point"] == "end"]
    assert sorted(r["termination_reason"] for r in ends) == sorted(
        k for k, n in s["deme_end_reasons"].items() for _ in range(n))
    # at each end row, the evaluations are the sum of the deme requests so far
    assert [int(r["evals"]) for r in ends] == [sum(d["requests"][:i + 1]) for i in range(2)]


def test_a_time_budget_run(tmp_path):
    job = _job(tmp_path, {"time_s": 3}, wall_progress=True)
    s = runner._run_one(job)
    assert s["status"] == "ok" and s["progress_check"]["pass"] is True
    assert "--max-time" in s["argv"] and s["argv"][s["argv"].index("--max-time") + 1] == "3"
    assert s["deme_end_reasons"].get("time_limit", 0) + s["demes_without_evals"] >= 1
    rows = _rows(Path(job["run_dir"]))
    assert rows and all(r["seconds"] and r["evals"] for r in rows)
    assert int(rows[-1]["evals"]) == s["n_evals"] == s["actual_evals"]
    # the stop: MOSES ends its loop at 3 s of its own time; the last row is the last expansion
    assert rows[-1]["point"] == "expansion" and 2.0 < s["progress_last_s"] < s["wall_s"]


# ---- the records on made-up files


def _stamps(path: Path, demes: list[list[tuple]], n_evals: list[int]) -> None:
    """A wall_progress.jsonl: for each deme, its lines in order, ("trace", requests, raw),
    ("generation", requests) or ("end", requests); one expansion line after each deme with
    `n_evals[k]`. One second between two lines."""
    t = 100.5
    lines = [{"kind": "boot", "t": 100.0}, {"kind": "moses_start", "t": t}]
    for k, steps in enumerate(demes):
        lines.append({"kind": "event", "t": (t := t + 1), "type": "invocation_start"})
        lines.append({"kind": "event", "t": (t := t + 1), "type": "init"})
        g = 0
        for step in steps:
            t += 1
            if step[0] == "trace":
                lines.append({"kind": "trace", "t": t, "requests": step[1], "raw": step[2]})
            elif step[0] == "generation":
                lines.append({"kind": "event", "t": t, "type": "generation",
                              "requests": step[1], "generation": g})
                g += 1
            else:
                lines.append({"kind": "event", "t": t, "type": "end", "requests": step[1],
                              "termination_reason": "converged", "generations": g})
        lines.append({"kind": "expansion", "t": (t := t + 1), "expansion": k + 1,
                      "n_evals": n_evals[k]})
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


DEMES = [([(30, -800.0, None), (120, -600.0, None)], (120, -590.0), None),
         ([(50, -700.0, None)], (80, -500.0), None)]
TRACES = [[[1, -900.0], [25, -800.0], [100, -590.0]], [[60, -500.0]]]
STEPS = [[("trace", 1, -900.0), ("trace", 25, -800.0), ("generation", 30),
          ("trace", 100, -590.0), ("generation", 120), ("end", 120)],
         [("generation", 50), ("trace", 60, -500.0), ("end", 80)]]


def _made_up(tmp_path: Path, steps=STEPS, n_evals=(120, 200)) -> tuple[Path, Path]:
    ev, wp = tmp_path / "events.jsonl", tmp_path / "wall.jsonl"
    ev.write_text(gomea_log(DEMES, traces=TRACES))
    _stamps(wp, steps, list(n_evals))
    return ev, wp


def test_records_from_made_up_files(tmp_path):
    ev, wp = _made_up(tmp_path)
    rows, f = runner.wall_progress_records(wp, ev, 10, 100.0, n_evals=200)
    c = f["progress_check"]
    assert c["pass"] is True and f["progress_source"] == "trace"
    assert c["trace_lines"] == 4 and c["trace_lines_match"] is True
    got = [(r["point"], r["evals"], r["seconds"], r["deme"], r["best_raw"]) for r in rows]
    assert got == [
        ("trace", 1, 3.0, 1, -900.0), ("trace", 25, 4.0, 1, -800.0),
        ("generation", 30, 5.0, 1, -800.0), ("trace", 100, 6.0, 1, -590.0),
        ("generation", 120, 7.0, 1, -590.0), ("end", 120, 8.0, 1, -590.0),
        ("expansion", 120, 9.0, 1, -590.0), ("generation", 170, 12.0, 2, -590.0),
        ("trace", 180, 13.0, 2, -500.0), ("end", 200, 14.0, 2, -500.0),
        ("expansion", 200, 15.0, 2, -500.0)]
    # the conversion: 100 * (-raw / n_train) / var
    assert rows[-1]["best_train_nmse"] == pytest.approx(100 * (500.0 / 10) / 100.0)
    assert f["progress_last_s"] == 15.0 and f["moses_start_s"] == 0.5
    assert f["deme_end_reasons"] == {"converged": 2} and f["generations"] == 3
    assert f["demes"]["requests"] == [120, 80] and f["actual_evals"] == 200


def test_the_check_fails_on_wrong_lines(tmp_path):
    ev, wp = _made_up(tmp_path, n_evals=(120, 199))  # MOSES counts one less
    _rows_, f = runner.wall_progress_records(wp, ev, 10, 100.0, n_evals=200)
    c = f["progress_check"]
    assert c["expansion_evals_match"] is False and c["pass"] is False
    bad = [STEPS[0], [*STEPS[1][:2], ("end", 90)]]  # a deme that the log does not have
    ev, wp = _made_up(tmp_path, steps=bad, n_evals=(120, 210))
    _rows_, f = runner.wall_progress_records(wp, ev, 10, 100.0, n_evals=210)
    assert f["progress_check"]["demes_match"] is False and f["progress_check"]["pass"] is False
    bad = [STEPS[0], [STEPS[1][0], ("trace", 60, -501.0), STEPS[1][2]]]  # another raw score
    ev, wp = _made_up(tmp_path, steps=bad)
    _rows_, f = runner.wall_progress_records(wp, ev, 10, 100.0, n_evals=200)
    c = f["progress_check"]
    assert c["trace_lines_match"] is False and c["demes_match"] is True and c["pass"] is False
    # no "moses_start" line: the zero is the boot line, and the check fails
    ev, wp = _made_up(tmp_path)
    lines = [x for x in wp.read_text().splitlines() if "moses_start" not in x]
    wp.write_text("\n".join(lines) + "\n")
    rows, f = runner.wall_progress_records(wp, ev, 10, 100.0)
    assert f["progress_zero"] == "boot" and rows[0]["seconds"] == 3.5
    assert f["progress_check"]["moses_start_found"] is False
    assert f["progress_check"]["pass"] is False


def test_deme_end_facts_counts_the_reasons_of_the_demes_with_evaluations(tmp_path):
    ev = tmp_path / "events.jsonl"
    text = gomea_log(DEMES, traces=TRACES)
    # a deme of 0 evaluations (the time limit) and a last deme without an "end" event
    text += json.dumps({"type": "invocation_start"}) + "\n"
    text += json.dumps({"type": "end", "termination_reason": "time_limit", "generations": 0,
                        "ledger": {"requests": 0}}) + "\n"
    text += json.dumps({"type": "invocation_start"}) + "\n"
    text += json.dumps({"type": "generation", "generation": 0, "best_raw": -1.0,
                        "ledger": {"requests": 7}}) + "\n"
    ev.write_text(text)
    f = runner.deme_end_facts(ev)
    assert f == {"deme_end_reasons": {"converged": 2, "no_end_event": 1}, "generations": 4,
                 "generations_per_deme": [2, 1, 1], "demes_without_evals": 1}


# ---- the run script


def _sh(cmd: str, **env) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", f"source {SCRIPT}; {cmd}"], capture_output=True,
                          text=True, env={**os.environ, **env})


@pytest.mark.parametrize("avail, w", [(0, 1), (999, 1), (2499, 1), (2500, 1), (3999, 1),
                                      (4000, 2), (5499, 2), (5500, 3), (7000, 3), (64000, 3)])
def test_the_worker_rule(avail, w):
    r = _sh(f"workers_step1 {avail}")
    assert r.returncode == 0 and r.stdout.strip() == str(w)
    assert max(1, min(3, (avail - 1000) // 1500)) == w


def test_mem_available_is_read_in_mb(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal:       15710208 kB\nMemFree:  100 kB\nMemAvailable:    4096000 kB\n")
    assert _sh(f"mem_available_mb {p}").stdout.strip() == "4000"


def test_the_step_regexes():
    ids = [f"{d}__BASE-TLS-1000S__s{k}" for d in ("Air", "Con", "EnC", "EnH", "Tow", "Dow")
           for k in range(1, 11)]

    def pick(step: str, only: str = "") -> list[str]:
        rx = _sh(f"step_regex '{step}' '{only}'").stdout.strip()
        return [i for i in ids if re.search(rx, i)]

    one = pick("Air|Con|EnC|EnH|Tow")
    assert len(one) == 50 and not any(i.startswith("Dow") for i in one)
    assert pick("Dow") == [f"Dow__BASE-TLS-1000S__s{k}" for k in range(1, 11)]
    smoke = "^(Tow|Dow)__BASE-TLS-1000S__s1$"
    assert pick("Air|Con|EnC|EnH|Tow", smoke) == ["Tow__BASE-TLS-1000S__s1"]
    assert pick("Dow", smoke) == ["Dow__BASE-TLS-1000S__s1"]
    assert pick("Dow", "__s1$") == ["Dow__BASE-TLS-1000S__s1"]


FAKE_RUNNER = r'''import json, os, sys
from pathlib import Path
m = json.loads(Path(sys.argv[1]).read_text())
rec = {"argv": sys.argv[1:], "nice": os.nice(0),
       "budget": [a["budget"] for a in m["arms"].values()],
       "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                               "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                                               "TMPDIR")}}
with (Path(sys.argv[2]) / "calls.jsonl").open("a") as fh:
    fh.write(json.dumps(rec) + "\n")
'''
FAKE_REPORT = r'''import json, sys
from pathlib import Path
Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
(Path(sys.argv[1]) / "report-call.json").write_text(json.dumps(sys.argv[1:]))
'''


def fake_repo(root: Path) -> dict:
    """A repository with the script, the manifest, a fake runner and a fake report, and the
    inputs that the script checks, at the paths of the script (relative to the repository)."""
    repo = root / "repo"
    (repo / "tools" / "gomea").mkdir(parents=True)
    (repo / "configs" / "gomea" / "phase1bn").mkdir(parents=True)
    (repo / ".venv" / "bin").mkdir(parents=True)
    shutil.copy(SCRIPT, repo / "tools" / "gomea" / SCRIPT.name)
    shutil.copy(MANIFEST, repo / "configs" / "gomea" / "phase1bn" / MANIFEST.name)
    (repo / "tools" / "gomea" / "moses_sr_runner.py").write_text(FAKE_RUNNER)
    (repo / "tools" / "gomea" / "phase1bn_a3_report.py").write_text(FAKE_REPORT)
    (repo / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (repo / ".venv" / "bin" / "moses").write_text("#!/bin/sh\nexit 1\n")
    (repo / ".gitignore").write_text(".venv/\n")
    partb = root / "gomea-results" / "phase1f"
    partner = root / "partner"
    for ds in ("Air", "Con", "EnC", "EnH", "Tow", "Dow"):
        for k in range(1, 11):
            sd = partb / "datasets" / ds / "splits" / f"s{k}"
            sd.mkdir(parents=True)
            for f in ("train.csv", "val.csv", "test.csv", "trainval.dat"):
                (sd / f).write_text("x\n")
            rd = partb / "phase1f-B-gpgomea" / "runs" / f"{ds}__GPG-IMS4__s{k}"
            rd.mkdir(parents=True)
            (rd / "summary.json").write_text("{}\n")
            (rd / "stats_generations.txt").write_text("x\n")
            for sub, arm in (("phase1bn-gpgomea-1000s", "GPG-NOLS-1000S"),
                             ("partB-moses-raw", "MOSES-1000S")):
                rd = partner / sub / "runs" / f"{ds}__{arm}__s{k}"
                rd.mkdir(parents=True)
                (rd / "summary.json").write_text("{}\n")
    base = [root / "b16" / "phase1bk-sr", root / "b16" / "phase1bk-sr-Dow"]
    for b in base:
        (b / "runs").mkdir(parents=True)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], cwd=repo, check=True)
    out, report = root / "out", root / "report"
    env = {"PHASE1BN_OUT": str(out), "PHASE1BN_REPORT": str(report),
           "PHASE1BN_PARTNER_ROOT": str(partner),
           "PHASE1BN_BASE_TLS": ",".join(map(str, base))}
    return {"repo": repo, "out": out, "report": report, "env": env, "partb": partb,
            "partner": partner}


def _script(f: dict, **env) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if not k.startswith("PHASE1BN_")}
    e.update(f["env"])
    e.update(env)
    for k in [k for k, v in e.items() if v is None]:
        del e[k]
    return subprocess.run(["bash", str(f["repo"] / "tools" / "gomea" / SCRIPT.name)],
                          capture_output=True, text=True, env=e, timeout=120)


def _calls(f: dict) -> list[dict]:
    p = f["out"] / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_the_script_runs_the_two_steps_and_the_report(tmp_path):
    f = fake_repo(tmp_path)
    r = _script(f, PHASE1BN_ONLY="^(Tow|Dow)__BASE-TLS-1000S__s1$", PHASE1BN_SMOKE_TIME_S="60")
    assert r.returncode == 0, r.stderr
    log = (f["out"] / "run_phase1bn_a3.log").read_text()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=f["repo"], capture_output=True,
                          text=True).stdout.strip()
    assert f"start: git {head}, 0 changed tracked files" in log
    m = re.search(r"step 1: \S+, MemAvailable (\d+) MB, workers (\d+), only", log)
    assert m and int(m.group(2)) == max(1, min(3, (int(m.group(1)) - 1000) // 1500))
    c1, c2 = _calls(f)
    smoke = str(f["out"] / "smoke-manifests" / MANIFEST.name)
    assert c1["argv"][:4] == [smoke, str(f["out"]), "--workers", m.group(2)]
    assert c2["argv"][:4] == [smoke, str(f["out"]), "--workers", "1"]
    assert c1["budget"] == c2["budget"] == [{"time_s": 60}]
    ids = [f"{d}__BASE-TLS-1000S__s{k}" for d in ("Tow", "Dow", "Air") for k in (1, 2)]
    assert [i for i in ids if re.search(c1["argv"][-1], i)] == ["Tow__BASE-TLS-1000S__s1"]
    assert [i for i in ids if re.search(c2["argv"][-1], i)] == ["Dow__BASE-TLS-1000S__s1"]
    for c in (c1, c2):
        assert c["nice"] == 19
        assert c["env"] == {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                            "TMPDIR": str(f["out"] / "tmp-a3")}
    rep = json.loads((f["report"] / "report-call.json").read_text())
    assert rep[0] == str(f["report"])
    assert rep[rep.index("--base-1000s") + 1] == str(f["out"] / "phase1bn-base-1000s")
    assert rep[rep.index("--gpgomea-1000s") + 1] == str(f["partner"] / "phase1bn-gpgomea-1000s")
    assert rep[rep.index("--moses-1000s") + 1] == str(f["partner"] / "partB-moses-raw")
    assert "all done" in log
    pid = (f["out"] / "run_phase1bn_a3.pid").read_text()
    assert re.match(r"pid=\d+ pgid=\d+ start=", pid)


def test_the_script_without_smoke_variables_uses_the_manifest(tmp_path):
    f = fake_repo(tmp_path)
    r = _script(f)
    assert r.returncode == 0, r.stderr
    c1, c2 = _calls(f)
    assert c1["argv"][0] == "configs/gomea/phase1bn/phase1bn-base-1000s.json"
    assert c1["budget"] == [{"time_s": 1000}] and c1["argv"][-1] == "^(?:Air|Con|EnC|EnH|Tow)__"
    assert c2["argv"][-1] == "^(?:Dow)__" and not (f["out"] / "smoke-manifests").exists()


@pytest.mark.parametrize("env, why", [
    ({"PHASE1BN_OUT": None, "PHASE1BN_SMOKE_TIME_S": "60"}, "PHASE1BN_OUT set"),
    ({"PHASE1BN_REPORT": None, "PHASE1BN_ONLY": "__s1$"}, "PHASE1BN_REPORT set"),
    ({"PHASE1BN_SMOKE_TIME_S": "6x"}, "positive integer"),
])
def test_the_smoke_variables_need_other_folders(tmp_path, env, why):
    f = fake_repo(tmp_path)
    r = _script(f, **env)
    assert r.returncode == 1 and "REFUSED" in r.stderr and why in r.stderr
    assert not f["out"].exists() and _calls(f) == []


def test_the_script_refuses_a_changed_tracked_file(tmp_path):
    f = fake_repo(tmp_path)
    p = f["repo"] / "configs" / "gomea" / "phase1bn" / MANIFEST.name
    p.write_text(p.read_text().replace("1000", "999", 1))
    r = _script(f)
    assert r.returncode == 1 and "changed tracked files" in r.stderr
    assert not f["out"].exists()


def _refused(f: dict, why: str) -> None:
    r = _script(f)
    assert r.returncode == 1 and why in r.stderr, r.stderr
    assert "REFUSED" in (f["out"] / "run_phase1bn_a3.log").read_text()
    assert _calls(f) == [] and not (f["out"] / "run_phase1bn_a3.pid").exists()


def test_the_script_refuses_an_existing_run_folder(tmp_path):
    f = fake_repo(tmp_path)
    d = f["out"] / "phase1bn-base-1000s" / "runs" / "Air__BASE-TLS-1000S__s1"
    d.mkdir(parents=True)
    _refused(f, "has content")
    assert d.exists() and list(d.iterdir()) == []


def test_the_script_refuses_an_existing_report_file(tmp_path):
    f = fake_repo(tmp_path)
    f["report"].mkdir()
    (f["report"] / "medians.csv").write_text("keep\n")
    _refused(f, "does not overwrite a report")
    assert (f["report"] / "medians.csv").read_text() == "keep\n"


def test_the_script_refuses_a_live_pid(tmp_path):
    f = fake_repo(tmp_path)
    f["out"].mkdir()
    (f["out"] / "run_phase1bn_a3.pid").write_text(f"pid={os.getpid()} pgid=1 start=x\n")
    r = _script(f)
    assert r.returncode == 1 and "names the live process" in r.stderr
    assert _calls(f) == []


@pytest.mark.parametrize("missing, why", [
    ("partb/datasets/Tow/splits/s7/val.csv", "no "),
    ("partb/phase1f-B-gpgomea/runs/Dow__GPG-IMS4__s10/stats_generations.txt",
     "stats_generations.txt"),
    ("partner/phase1bn-gpgomea-1000s/runs/Air__GPG-NOLS-1000S__s1/summary.json",
     "GPG-NOLS-1000S"),
    ("partner/partB-moses-raw/runs/EnC__MOSES-1000S__s3/summary.json", "MOSES-1000S"),
])
def test_the_script_refuses_a_missing_input(tmp_path, missing, why):
    f = fake_repo(tmp_path)
    head, rest = missing.split("/", 1)
    (f[head] / rest).unlink()
    _refused(f, why)
