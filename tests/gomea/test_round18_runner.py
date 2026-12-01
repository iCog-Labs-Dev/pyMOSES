"""Server round 18 (``SERVER-ROUND18-PREREGISTRATION.md``, "Implementation"): the manifest key
``"hc_anytime"`` of ``tools/gomea/moses_sr_runner.py`` also accepts a pyMoses ``-a hc-capped``
arm (HC-TLS-PEN). ``-a hc-capped`` runs one deme per expansion, as ``-a hc`` does, so the
expansion hook (``hc_progress.py``) and the fields have the same rule.

* ``_wants_hc_anytime`` and ``expand``: the key accepts ``-a hc-capped`` (with or without a cap or
  the penalty) and still refuses the other algorithms, a run without an evaluation budget, a
  seeded run and classic MOSES.
* ``_run_one`` with a fake pyMoses: an HC-TLS-PEN job with the key gets the hook and the fields,
  and no GOMEA log.
* Byte identity against 48d3648 (the commit before this change, from git): the ``-a hc`` jobs
  (with and without the key) and the ``-a hc-capped`` jobs without the key give the same
  candidates, summary and command line. An HC-TLS-PEN job with the key gains only the fields of
  the hook.

Real runs: ``test_hc_tls_pen.py`` and ``test_hc_progress.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
sys.path.insert(0, str(TOOLS))
import moses_sr_runner as runner  # noqa: E402
import round18_design as design  # noqa: E402
from round17_data import EVENTS, HC_LM, HC_TLS, LINES, hc_job  # noqa: E402

OLD = "48d3648"  # the commit before the round 18 runner change
VOLATILE = ("argv", "wall_s", "cpu_s", "ru_maxrss_kb")
NEW = {"demes", "anytime", "anytime_source", "anytime_check"}
PEN = design.HC_TLS_PEN_ARGV
CAPPED = ["-a", "hc-capped", "--gomea-max-evals-per-deme", "250"]  # the arm of phases 1n to 1t


def _base(**kw) -> dict:
    return {"binary": "/x/.venv/bin/moses", "argv": PEN, "budget": {"evals": 10},
            "seed_spec": None, "hc_anytime": True, **kw}


# ---- the key


@pytest.mark.parametrize("argv", [
    PEN,
    CAPPED,
    ["-a", "hc-capped"],
    ["--opt-algo=hc-capped", "--linear-scaling", "terms"],
    ["-ahc-capped"],
    ["-a", "gomea", "-a", "hc-capped"],  # the last -a counts, as in argparse
])
def test_the_key_accepts_hc_capped(argv):
    assert runner._wants_hc_anytime(_base(argv=argv))


@pytest.mark.parametrize("change", [
    {"argv": ["-a", "hc-capped", "-a", "gomea"]},
    {"argv": ["-a", "hc-gomea"]},
    {"budget": {"time_s": 10}},
    {"seed_spec": {"binary": "x"}},
    {"binary": "/x/build/moses/moses/main/moses-exec"},  # classic MOSES
    {"hc_anytime": False},
])
def test_no_hc_checkpoints_otherwise(change):
    assert not runner._wants_hc_anytime(_base(**change))
    assert not runner._wants_anytime({**_base(), "anytime": True})  # round 16: -a gomea only


@pytest.mark.parametrize("argv", [HC_LM, HC_TLS, ["--opt-algo=hc"]])
def test_hc_still_gets_the_key(argv):
    assert runner._wants_hc_anytime(_base(argv=argv))


def _manifest(arms: dict, **kw) -> dict:
    return {"name": "m", "datasets_dir": "d", "datasets": ["Con"], "splits": [1, 2],
            "wall_cap_s": 10, "arms": arms, **kw}


def test_expand_carries_the_key_for_hc_capped_and_refuses_a_wrong_arm(tmp_path):
    pen = {"binary": ".venv/bin/moses", "budget": {"evals": 10}, "argv": PEN}
    hc = {**pen, "argv": HC_TLS}
    jobs = runner.expand(_manifest({"P": pen, "H": hc, "L": {"linear": "ols"}}, hc_anytime=True),
                         tmp_path, REPO)
    assert [j.get("hc_anytime") for j in jobs if "binary" in j] == [True] * 4
    assert all(runner._wants_hc_anytime(j) for j in jobs if "binary" in j)
    assert all("hc_anytime" not in j for j in jobs if "linear" in j)
    assert all("hc_anytime" not in j
               for j in runner.expand(_manifest({"P": pen}), tmp_path, REPO))
    for bad in ({**pen, "argv": ["-a", "gomea"]}, {**pen, "argv": ["-a", "hc-gomea"]},
                {**pen, "argv": ["--linear-scaling", "1"]},  # no -a: MOSES's default
                {**pen, "binary": "/x/build/moses/moses/main/moses-exec"}):
        with pytest.raises(ValueError, match="hc_anytime needs a pyMoses -a hc arm"):
            runner.expand(_manifest({"P": pen, "B": bad}, hc_anytime=True), tmp_path, REPO)
    # the round 16 key still refuses an HC arm
    with pytest.raises(ValueError, match="anytime needs -a gomea"):
        runner.expand(_manifest({"P": pen}, anytime=True), tmp_path, REPO)


# ---- _run_one with a fake pyMoses


def test_run_one_of_hc_tls_pen_installs_the_hook_and_writes_the_fields(tmp_path):
    s = runner._run_one(hc_job(tmp_path / "a", LINES, argv=PEN, hc_anytime=True))
    assert s["status"] == "ok" and NEW <= set(s)
    assert "hc_progress.install(" + repr(str(tmp_path / "a" / "run" / "hc_progress.jsonl")) \
        in s["argv"][2]
    assert s["anytime_source"] == "hc-demes" and s["demes"]["count"] == 3
    chk = s["anytime_check"]
    assert chk["log_evals_match_n_evals"] is True and chk["best_raw_monotone"] is True
    assert "hc_end_events" not in chk  # no GOMEA log, so no HC "end" events
    assert "--gomea-log" not in s["argv"]
    assert s["argv"][s["argv"].index("-m") + 2:] == PEN  # the flags as the manifest gives them


def test_run_one_of_hc_tls_pen_without_the_key_has_no_hook(tmp_path):
    s = runner._run_one(hc_job(tmp_path / "a", LINES, argv=PEN))
    assert not NEW & set(s) and "hc_progress" not in s["argv"][2]
    assert not (tmp_path / "a" / "run" / "hc_progress.jsonl").exists()


# ---- byte identity against 48d3648 (git)


def _old_tool(tmp_path: Path) -> Path:
    """tools/gomea/ files of the runner at OLD, in a directory of their own. A missing commit
    fails the test (no skip)."""
    d = tmp_path / f"old-{OLD}"
    d.mkdir()
    for n in ("moses_sr_runner.py", "sr_eval.py", "sr_linear.py", "hc_progress.py"):
        r = subprocess.run(["git", "show", f"{OLD}:tools/gomea/{n}"], cwd=REPO,
                           capture_output=True)
        if r.returncode != 0:
            pytest.fail(f"git show {OLD}:tools/gomea/{n} failed: {r.stderr.decode().strip()!r}. "
                        f"The byte-identity tests need the reference commit {OLD}; use a clone "
                        f"with the full history.")
        (d / n).write_bytes(r.stdout)
    return d


RUN_ONE = ("import json, sys; sys.path.insert(0, sys.argv[1]); import moses_sr_runner as r; "
           "r._run_one(json.loads(sys.argv[2]))")


def _run_in(tool_dir: Path, job: dict) -> dict:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, "-c", RUN_ONE, str(tool_dir), json.dumps(job)], env=env,
                   check=True, cwd=job["run_dir"].rsplit("/", 1)[0])
    return json.loads((Path(job["run_dir"]) / "summary.json").read_text())


KEYS = {"clip_test_nmse": True, "plain_nmse": True}
CASES = {
    "hc-lm-key": lambda w: hc_job(w, LINES, EVENTS, hc_anytime=True, **KEYS),
    "hc-tls-key": lambda w: hc_job(w, LINES, argv=HC_TLS, hc_anytime=True, **KEYS),
    "hc-tls-no-key": lambda w: hc_job(w, LINES, argv=HC_TLS, **KEYS),
    "hc-tls-pen-no-key": lambda w: hc_job(w, LINES, argv=PEN, **KEYS),
    "hc-capped-no-key": lambda w: hc_job(w, LINES, argv=CAPPED, **KEYS),
}


def _text(s: dict, drop=()) -> str:
    return json.dumps({k: v for k, v in s.items() if k not in VOLATILE and k not in drop},
                      indent=2, sort_keys=True)


def _argv(s: dict, w: Path, tool: Path) -> list[str]:
    """The command line, up to the work directory and the directory of the runner (the boot
    adds it to sys.path for the hook)."""
    return [x.replace(str(tool), "T").replace(str(w), "W") for x in s["argv"]]


@pytest.mark.parametrize("case", sorted(CASES))
def test_hc_and_hc_capped_without_the_key_are_byte_identical(case, tmp_path):
    old = _old_tool(tmp_path)
    jo, jn = CASES[case](tmp_path / "o"), CASES[case](tmp_path / "n")
    so, sn = _run_in(old, jo), _run_in(TOOLS, jn)
    co, cn = (Path(j["run_dir"]) / "candidates.json" for j in (jo, jn))
    assert cn.read_bytes() == co.read_bytes()
    assert _text(sn) == _text(so)
    assert _argv(sn, tmp_path / "n", TOOLS) == _argv(so, tmp_path / "o", old)


def test_hc_tls_pen_with_the_key_gains_only_the_fields_of_the_hook(tmp_path):
    """At 48d3648 the key did not reach an -a hc-capped job (no hook, no fields); now the job
    gets the hook in its boot and the four fields, and nothing else changes."""
    old = _old_tool(tmp_path)
    jo = hc_job(tmp_path / "o", LINES, argv=PEN, hc_anytime=True, **KEYS)
    jn = hc_job(tmp_path / "n", LINES, argv=PEN, hc_anytime=True, **KEYS)
    so, sn = _run_in(old, jo), _run_in(TOOLS, jn)
    assert not NEW & set(so) and set(sn) - set(so) == NEW
    assert _text(sn, drop=NEW) == _text(so)
    assert (Path(jn["run_dir"]) / "candidates.json").read_bytes() == (
        Path(jo["run_dir"]) / "candidates.json").read_bytes()
    ao, an = _argv(so, tmp_path / "o", old), _argv(sn, tmp_path / "n", TOOLS)
    assert "hc_progress" not in ao[2] and "hc_progress.install(" in an[2]
    assert an[:2] == ao[:2] and an[3:] == ao[3:]  # only the boot differs
