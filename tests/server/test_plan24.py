"""Server round 24 (phase 1bu): the plan plan24.json and the manifest of 1bu, as
SERVER-ROUND24-PREREGISTRATION.md registers them (sections 5 and 8).

Phase 1bu: the round 16 BASE-TLS-100K arm (configs/gomea/phase1bk/sr-100K.json) without a
change, plus `--contin-eval`: ROWS (rows) and COLS (columns) in one manifest; Air, Con, EnC,
EnH, Tow, Yac; splits 81 and 86; 24 runs. The plan is S0 (pytest, repro), the phase, then the
report. The guard "plan-done:round23" stops a start while round 23 is not DONE. No plan chains
to round24. Fake runners and made-up files only: no MOSES run."""

import json
import os
import subprocess
import sys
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

Q, R16 = CONFIGS / "phase1bu", CONFIGS / "phase1bk"
PLAN = json.loads((SERVER / "plan24.json").read_text())
DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]
ARMS = {"ROWS": "rows", "COLS": "columns"}
N_TRAIN = {d: json.loads((REPO / "data" / "gomea-sr" / d / "splits.json").read_text())["n_train"]
           for d in DS6}


def load(p):
    return json.loads(Path(p).read_text())


# ---- the manifest


def test_one_manifest_has_both_arms():
    assert sorted(f.name for f in Q.iterdir()) == ["spec.json", "sr.json"]
    assert list(load(Q / "sr.json")["arms"]) == ["ROWS", "COLS"]


def test_each_arm_is_base_tls_100k_of_round_16_plus_the_option():
    m, p = load(Q / "sr.json"), load(R16 / "sr-100K.json")
    assert m["name"] == "phase1bu-sr" and m["datasets"] == DS6 and m["splits"] == [81, 86]
    # every manifest key but the name, the datasets, the splits and the arms is round 16's
    own = ("name", "datasets", "splits", "arms")
    assert {k: v for k, v in m.items() if k not in own} \
        == {k: v for k, v in p.items() if k not in own}
    assert m["mem_limit_mb"] == 8192 and m["wall_cap_s"] == 36000
    assert m["anytime"] is m["clip_test_nmse"] is m["plain_nmse"] is True
    base = p["arms"]["BASE-TLS-100K"]
    assert base["budget"] == {"evals": 100000} and "--contin-eval" not in base["argv"]
    for arm, way in ARMS.items():
        assert m["arms"][arm] == {**base, "argv": [*base["argv"], "--contin-eval", way]}
    assert set(DS6) <= set(p["datasets"]) and {81, 86} <= set(p["splits"])


def test_the_24_jobs_equal_the_round_16_jobs_but_the_option():
    r16 = {(j["task"], j["seed"]): j
           for j in runner.expand(load(R16 / "sr-100K.json"), Path("/o"), REPO)
           if j["arm"] == "BASE-TLS-100K"}
    jobs = runner.expand(load(Q / "sr.json"), Path("/o"), REPO)
    assert len(jobs) == 24 and len({j["run_dir"] for j in jobs}) == 24
    same = {"run_id", "arm", "run_dir", "argv"}
    lines = {}
    for j in jobs:
        p = r16[(j["task"], j["seed"])]
        assert {k: v for k, v in j.items() if k not in same} == \
            {k: v for k, v in p.items() if k not in same}, j["run_id"]
        new = runner.moses_argv(j, Path("/r"), N_TRAIN[j["task"]])
        i = new.index("--contin-eval")
        assert new[i + 1] == ARMS[j["arm"]]
        # without the option the MOSES command line is that of round 16
        assert new[:i] + new[i + 2:] == runner.moses_argv(p, Path("/r"), N_TRAIN[j["task"]])
        lines[j["arm"], j["task"], j["seed"]] = new[:i] + new[i + 2:]
    assert sorted(lines) == sorted((a, d, s) for a in ARMS for d in DS6 for s in (81, 86))
    for d in DS6:
        for s in (81, 86):
            assert lines["ROWS", d, s] == lines["COLS", d, s]


@pytest.mark.parametrize("ds", DS6)
@pytest.mark.parametrize("arm", list(ARMS))
def test_every_command_line_parses_with_the_real_cli(arm, ds, tmp_path):
    argv = load(Q / "sr.json")["arms"][arm]["argv"]
    job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": 100000}, "argv": argv}
    pp, ns = cli(runner.moses_argv(job, tmp_path, N_TRAIN[ds])[1:])
    gp = pp.gomea_params
    assert pp.contin_eval == ARMS[arm] and pp.linear_scaling == "terms"
    assert ns.max_evals == 100000 and ns.opt_algo == "gomea"
    assert gp.fos == "lt-b" and gp.dynamic() and gp.trace is True and gp.const_opt == "none"


def test_the_spec_is_descriptive_without_nmse():
    assert load(Q / "spec.json") == {"phase": "1bu", "metrics": dict.fromkeys(DS6, "cpu_s"),
                                     "primary": [], "extend": False}


# ---- the plan


def test_the_plan_is_s0_the_phase_and_the_report():
    assert PLAN["name"] == "server-round24-2026-12" and PLAN["state_dir"] == "server-run24"
    assert PLAN["requires"] == ["plan-done:round23"] and "then" not in PLAN
    s0, ph, r = PLAN["steps"]
    assert s0 == {"id": "S0", "type": "check", "pytest": {"tmp_in_state": True}, "repro": {}}
    assert ph == {"id": "phase1bu", "type": "phase", "phase": "phase1bu",
                  "requires": ["datasets:Air,Con,EnC,EnH,Tow,Yac:81-81",
                               "datasets:Air,Con,EnC,EnH,Tow,Yac:86-86",
                               "disk-free:results=10"],  # no /tmp minimum: it is only 1 GB
                  "per_run_mb": 8192}
    assert load(Q / "sr.json")["mem_limit_mb"] == ph["per_run_mb"]
    assert r == {"id": "report", "type": "choice",
                 "argv": [".venv/bin/python", "tools/gomea/round24_columns_report.py",
                          "--results", "{results}", "--out", "{state}/round24-report"],
                 "record": "{state}/round24-report/verdict.json"}
    d = PLAN["description"]
    assert d.startswith("SERVER-ROUND24-PREREGISTRATION.md (approved)") and "24 MOSES runs" in d
    assert "about 40 CPU-h" in d
    assert "{state}/pytest-tmp" in d and "it never reads NMSE" in d


def test_the_report_command_of_the_plan_runs(tmp_path):
    """The argv of the report step is accepted by the script (no runs: its own exit code 1)."""
    argv = [a.format(results=tmp_path, state=tmp_path / "s") for a in PLAN["steps"][2]["argv"][1:]]
    p = subprocess.run([sys.executable, *argv], cwd=REPO, capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 1 and "no ROWS and no COLS runs" in p.stderr


def test_the_plan_name_resolves_and_no_plan_chains_to_it():
    import chain

    assert chain.PLAN_FILES["round24"] == "plan24.json"
    assert chain.members(SERVER / "plan24.json") == [SERVER / "plan24.json"]
    for f in SERVER.glob("plan*.json"):
        assert load(f).get("then") != "round24", f
    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round24; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan24.json")
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        assert "--plan round24 (column evaluator for regression: started by hand" in \
            (SERVER / script).read_text(), script


def test_server_run_has_the_steps_of_the_round():
    t = (REPO / "docs" / "gomea" / "SERVER-RUN.md").read_text()
    sec = t[t.index("\n## Round 24"):]
    for cmd in ("bash tools/server/status.sh --plan round23", "git checkout build/round24-columns",
                "bash tools/server/setup.sh", "bash tools/server/uninstall_autostart.sh",
                "bash tools/server/start.sh --plan round24",
                "bash tools/server/install_autostart.sh --plan round24"):
        assert cmd in sec, cmd
    assert "at least 10 GB free" in sec and "no minimum for\n   `/tmp`" in sec


# ---- the guard (fake runners)


@pytest.fixture
def grig(tmp_path):
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan23.json", _plan("server-run23", ["p23"]))
    r.write_plan("plan24.json", {**_plan("server-run24", ["p24"]),
                                 "requires": ["plan-done:round23"]})
    for ph in ("p23", "p24"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd23, r.sd24 = r.res / "server-run23", r.res / "server-run24"
    yield r
    for ph in ("p23", "p24"):
        r.release(ph)
    for sd in (r.sd23, r.sd24):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def test_round24_refuses_when_round23_is_not_done(grig):
    p = subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan24.json"], cwd=grig.repo, env=grig.env(),
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 4, p.stderr
    assert "requirement 'plan-done:round23' is not met" in p.stderr
    assert grig.begun("p24") == 0 and not (grig.sd24 / "state.json").exists()


def test_round24_starts_by_hand_after_round23_is_done(grig):
    assert grig.start("round23").returncode == 0
    grig.wait_begun("p23")
    grig.release("p23")
    grig.wait_done(grig.sd23)
    grig.wait("round 23 is gone", lambda: not grig.live(grig.sd23))
    assert grig.begun("p24") == 0  # no chain
    assert grig.start("round24").returncode == 0
    grig.wait_begun("p24")
    grig.release("p24")
    grig.wait_done(grig.sd24)
