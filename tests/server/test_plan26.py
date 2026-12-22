"""Server round 26 (phase 1bw): the plan plan26.json and the manifest and spec of 1bw, as
SERVER-ROUND26-PREREGISTRATION.md registers them (sections 5 and 8).

Phase 1bw: the COLS arm of round 24 (the round 16 BASE-TLS-100K arm of
configs/gomea/phase1bk/sr-100K.json plus `--contin-eval columns`) plus `--reduct-memo`: MEMO-OFF
(off) and MEMO-ON (on) in one manifest; Air, Con, EnC, EnH, Tow, Yac; splits 81 and 86; 24
runs. The manifest key "order": "split-major" (as round 25, review R25-1) makes the runner
start the two runs of a pair next to each other. The plan is S0 (pytest, repro), the phase,
then the report. The guard "plan-done:round25" stops a start while round 25 is not DONE. No
plan chains to round26. Fake runners and made-up files only: no MOSES run."""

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

Q, R16, R24, R25 = (CONFIGS / p for p in ("phase1bw", "phase1bk", "phase1bu", "phase1bv"))
PLAN = json.loads((SERVER / "plan26.json").read_text())
DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]
SPLITS = [81, 86]
ARMS = {"MEMO-OFF": "off", "MEMO-ON": "on"}
N_TRAIN = {d: json.loads((REPO / "data" / "gomea-sr" / d / "splits.json").read_text())["n_train"]
           for d in DS6}


def load(p):
    return json.loads(Path(p).read_text())


# ---- the manifest


def test_one_manifest_has_both_arms():
    assert sorted(f.name for f in Q.iterdir()) == ["spec.json", "sr.json"]
    assert list(load(Q / "sr.json")["arms"]) == ["MEMO-OFF", "MEMO-ON"]


def test_the_manifest_is_the_round_24_manifest_with_its_own_arms_and_the_order():
    m, p = load(Q / "sr.json"), load(R24 / "sr.json")
    assert m["name"] == "phase1bw-sr" and m["datasets"] == DS6 and m["splits"] == SPLITS
    # every manifest key but the name, the arms and the order is round 24's
    own = ("name", "arms", "order")
    assert {k: v for k, v in m.items() if k not in own} \
        == {k: v for k, v in p.items() if k not in own}
    assert m["order"] == "split-major" and "order" not in p
    assert m["datasets_dir"] == "../gomea-results/phase1f/datasets"
    assert m["mem_limit_mb"] == 8192 and m["wall_cap_s"] == 36000
    assert m["anytime"] is m["clip_test_nmse"] is m["plain_nmse"] is True


def test_each_arm_is_cols_of_round_24_plus_the_option():
    m = load(Q / "sr.json")
    cols = load(R24 / "sr.json")["arms"]["COLS"]
    base = load(R16 / "sr-100K.json")["arms"]["BASE-TLS-100K"]
    # COLS of round 24 is BASE-TLS-100K of round 16 plus columns, and LTB-COLS of round 25
    assert cols == {**base, "argv": [*base["argv"], "--contin-eval", "columns"]}
    assert cols == load(R25 / "sr.json")["arms"]["LTB-COLS"]
    assert cols["budget"] == {"evals": 100000} and "--reduct-memo" not in cols["argv"]
    for arm, value in ARMS.items():
        assert m["arms"][arm] == {**cols, "argv": [*cols["argv"], "--reduct-memo", value]}


def test_the_two_arms_differ_in_the_memo_value_only():
    arms = load(Q / "sr.json")["arms"]
    a, b = arms["MEMO-OFF"], arms["MEMO-ON"]
    assert {k: v for k, v in a.items() if k != "argv"} == {k: v for k, v in b.items()
                                                           if k != "argv"}
    assert [(x, y) for x, y in zip(a["argv"], b["argv"], strict=True) if x != y] \
        == [("off", "on")]
    for arm in (a, b):
        assert arm["argv"][-4:-1] == ["--contin-eval", "columns", "--reduct-memo"]
        assert arm["argv"].count("--reduct-memo") == 1 and arm["argv"].count("--contin-eval") == 1


def test_the_24_jobs_equal_the_round_24_cols_jobs_but_the_option():
    r24 = {(j["task"], j["seed"]): j
           for j in runner.expand(load(R24 / "sr.json"), Path("/o"), REPO) if j["arm"] == "COLS"}
    jobs = runner.expand(load(Q / "sr.json"), Path("/o"), REPO)
    assert len(jobs) == 24 and len({j["run_dir"] for j in jobs}) == 24
    same = {"run_id", "arm", "run_dir", "argv"}
    lines = {}
    for j in jobs:
        p = r24[j["task"], j["seed"]]
        assert {k: v for k, v in j.items() if k not in same} == \
            {k: v for k, v in p.items() if k not in same}, j["run_id"]
        assert j["budget"] == {"evals": 100000} and j["mem_limit_mb"] == 8192
        assert j["wall_cap_s"] == 36000
        new = runner.moses_argv(j, Path("/r"), N_TRAIN[j["task"]])
        i = new.index("--reduct-memo")
        assert new[i + 1] == ARMS[j["arm"]]
        # without the option the MOSES command line is that of COLS in round 24
        assert new[:i] + new[i + 2:] == runner.moses_argv(p, Path("/r"), N_TRAIN[j["task"]])
        lines[j["arm"], j["task"], j["seed"]] = new
    assert sorted(lines) == sorted((a, d, s) for a in ARMS for d in DS6 for s in SPLITS)
    for d in DS6:
        for s in SPLITS:
            a, b = lines["MEMO-OFF", d, s], lines["MEMO-ON", d, s]
            assert [(x, y) for x, y in zip(a, b, strict=True) if x != y] == [("off", "on")]


def test_the_run_order_is_split_dataset_arm_with_the_two_runs_of_a_pair_next_to_each_other():
    """The manifest key "order": "split-major" (round 25, review R25-1) makes main() give the
    jobs to the pool split by split: in each split the datasets by name, and for each dataset
    MEMO-OFF, then MEMO-ON."""
    m = load(Q / "sr.json")
    run = runner.order_jobs(runner.expand(m, Path("/o"), REPO), m)
    assert [(j["task"], j["arm"], j["seed"]) for j in run] \
        == [(d, a, s) for s in SPLITS for d in DS6 for a in ARMS]
    for a, b in zip(run[::2], run[1::2], strict=True):
        assert (a["task"], a["seed"]) == (b["task"], b["seed"])
        assert (a["arm"], b["arm"]) == ("MEMO-OFF", "MEMO-ON")
    src = (REPO / "tools" / "gomea" / "moses_sr_runner.py").read_text()
    assert "jobs = order_jobs(jobs, manifest, args.split_major)" in src


@pytest.fixture
def memo_off_after():
    """The parser switches the memo of the process; leave it off (the default)."""
    from pymoses.comboreduct.reduct import contin_reduction as cr

    yield cr
    cr.set_reduct_memo(False)


@pytest.mark.parametrize("ds", DS6)
@pytest.mark.parametrize("arm", list(ARMS))
def test_every_command_line_parses_with_the_real_cli(arm, ds, tmp_path, memo_off_after):
    argv = load(Q / "sr.json")["arms"][arm]["argv"]
    job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": 100000}, "argv": argv}
    pp, ns = cli(runner.moses_argv(job, tmp_path, N_TRAIN[ds])[1:])
    gp = pp.gomea_params
    assert pp.reduct_memo == ARMS[arm] and memo_off_after.reduct_memo_on() is (arm == "MEMO-ON")
    assert pp.contin_eval == "columns" and pp.linear_scaling == "terms"
    assert ns.max_evals == 100000 and ns.opt_algo == "gomea"
    assert gp.fos == "lt-b" and gp.dynamic() and gp.trace is True and gp.const_opt == "none"


def test_the_spec_is_descriptive_without_nmse():
    assert load(Q / "spec.json") == {"phase": "1bw", "metrics": dict.fromkeys(DS6, "cpu_s"),
                                     "primary": [], "extend": False}


def test_the_regression_manifest_needs_no_code_commit():
    """Only the Boolean manifests name a code commit (check_code_commit); the regression
    runner does not read the key, and the manifests of rounds 24 and 25 have none."""
    for q in (Q, R24, R25):
        assert "commit" not in load(q / "sr.json"), q
    assert '"commit"' not in (REPO / "tools" / "gomea" / "moses_sr_runner.py").read_text()


# ---- the plan


def test_the_plan_is_s0_the_phase_and_the_report():
    assert PLAN["name"] == "server-round26-2026-12" and PLAN["state_dir"] == "server-run26"
    assert PLAN["requires"] == ["plan-done:round25"] and "then" not in PLAN
    s0, ph, r = PLAN["steps"]
    assert s0 == {"id": "S0", "type": "check", "pytest": {"tmp_in_state": True}, "repro": {}}
    assert ph == {"id": "phase1bw", "type": "phase", "phase": "phase1bw",
                  "requires": ["datasets:Air,Con,EnC,EnH,Tow,Yac:81-81",
                               "datasets:Air,Con,EnC,EnH,Tow,Yac:86-86",
                               "disk-free:results=10"],  # no /tmp minimum: it is only 1 GB
                  "per_run_mb": 8192}
    assert load(Q / "sr.json")["mem_limit_mb"] == ph["per_run_mb"]
    assert r == {"id": "report", "type": "choice",
                 "argv": [".venv/bin/python", "tools/gomea/round26_memo_report.py",
                          "--results", "{results}", "--out", "{state}/round26-report"],
                 "record": "{state}/round26-report/verdict.json"}
    d = PLAN["description"]
    assert d.startswith("DRAFT: SERVER-ROUND26-PREREGISTRATION.md (the user has not approved")
    assert "24 MOSES runs" in d and "about 23 CPU-h" in d and "about 5-6 h" in d
    assert "split-major" in d and "{state}/pytest-tmp" in d and "it never prints an NMSE" in d


def test_the_report_command_of_the_plan_runs(tmp_path):
    """The argv of the report step is accepted by the script (no runs: its own exit code 1)."""
    argv = [a.format(results=tmp_path, state=tmp_path / "s") for a in PLAN["steps"][2]["argv"][1:]]
    p = subprocess.run([sys.executable, *argv], cwd=REPO, capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 1 and "no MEMO-OFF and no MEMO-ON runs" in p.stderr


def test_the_plan_name_resolves_and_no_plan_chains_to_it():
    import chain

    assert chain.PLAN_FILES["round26"] == "plan26.json"
    assert chain.members(SERVER / "plan26.json") == [SERVER / "plan26.json"]
    for f in SERVER.glob("plan*.json"):
        assert load(f).get("then") != "round26", f
    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round26; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan26.json")
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        assert "--plan round26 (memo of standalone reductions: started by hand" in \
            (SERVER / script).read_text(), script


def test_server_run_has_the_steps_of_the_round():
    t = (REPO / "docs" / "gomea" / "SERVER-RUN.md").read_text()
    sec = t[t.index("\n## Round 26"):]
    assert sec.startswith("\n## Round 26 (DRAFT")
    for cmd in ("bash tools/server/status.sh --plan round25", "git checkout build/round26",
                "bash tools/server/setup.sh", "bash tools/server/uninstall_autostart.sh",
                "bash tools/server/start.sh --plan round26",
                "bash tools/server/install_autostart.sh --plan round26"):
        assert cmd in sec, cmd
    assert "The server is on `build/round25-rt`" in sec
    assert "at least 10 GB free" in sec and "no minimum for\n   `/tmp`" in sec
    assert "../gomea-results/phase1bu/" in sec and "../gomea-results/phase1bv/" in sec
    assert "`8335046`" in sec


# ---- the guard (fake runners)


@pytest.fixture
def grig(tmp_path):
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan25.json", _plan("server-run25", ["p25"]))
    r.write_plan("plan26.json", {**_plan("server-run26", ["p26"]),
                                 "requires": ["plan-done:round25"]})
    for ph in ("p25", "p26"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd25, r.sd26 = r.res / "server-run25", r.res / "server-run26"
    yield r
    for ph in ("p25", "p26"):
        r.release(ph)
    for sd in (r.sd25, r.sd26):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def test_round26_refuses_when_round25_is_not_done(grig):
    p = subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan26.json"], cwd=grig.repo, env=grig.env(),
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 4, p.stderr
    assert "requirement 'plan-done:round25' is not met" in p.stderr
    assert grig.begun("p26") == 0 and not (grig.sd26 / "state.json").exists()


def test_round26_starts_by_hand_after_round25_is_done(grig):
    assert grig.start("round25").returncode == 0
    grig.wait_begun("p25")
    grig.release("p25")
    grig.wait_done(grig.sd25)
    grig.wait("round 25 is gone", lambda: not grig.live(grig.sd25))
    assert grig.begun("p26") == 0  # no chain
    assert grig.start("round26").returncode == 0
    grig.wait_begun("p26")
    grig.release("p26")
    grig.wait_done(grig.sd26)
