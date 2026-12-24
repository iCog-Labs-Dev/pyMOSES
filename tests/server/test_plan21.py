"""Server round 21 (phase 1bq, level A): the plan plan21.json and the orchestrator and launcher
changes it needs, as SERVER-ROUND21-PREREGISTRATION.md registers them.

The plan: S0, the capture step (round21_fixtures.py writes the stage-1 configuration into the
state directory), phase 1bq from that configuration, the stage-1 report (it writes the
extension configuration when a problem extends), the extension phase (skipped when there is
none) and the final report. The orchestrator now runs a configuration with Boolean manifests
only, and a choice step can have its own time limit; phase_run.sh runs extra stage-1 Boolean
manifests bool-<name>.json."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SERVER = REPO / "tools" / "server"
CONFIGS = REPO / "configs" / "gomea"
sys.path.insert(0, str(SERVER))
sys.path.insert(0, str(REPO / "tests" / "gomea"))
sys.path.insert(0, str(REPO / "tools" / "gomea"))


def load(p):
    return json.loads(Path(p).read_text())


PLAN = load(SERVER / "plan21.json")
MEM = {"per_run_mb": 3072, "manifest_per_run_mb": {"sr.json": 8192}}


def test_the_plan_is_s0_capture_phase_report_extension_report():
    assert PLAN["name"] == "server-round21-2026-12" and PLAN["state_dir"] == "server-run21"
    assert "then" not in PLAN
    steps = PLAN["steps"]
    assert [(s["id"], s["type"]) for s in steps] == [
        ("S0", "check"), ("capture", "choice"), ("phase1bq", "phase"), ("report1", "choice"),
        ("phase1bq-ext", "phase"), ("report2", "choice")]
    assert steps[0]["pytest"] == {} and steps[0]["repro"] == {}
    cap = steps[1]
    assert cap["argv"][:2] == [".venv/bin/python", "tools/gomea/round21_fixtures.py"]
    assert cap["argv"][2:] == ["--state", "{state}", "--results", "{results}", "--workers", "11"]
    assert cap["record"] == "{state}/round21/fixtures.json" and cap["timeout_s"] == 21600
    for s, ph in ((steps[2], "phase1bq"), (steps[4], "phase1bq-ext")):
        assert s["phase"] == ph and s["config_dir"] == f"{{state}}/{ph}"
        assert s["requires"] == ["datasets:Con:81-90"]
        assert {k: s[k] for k in MEM} == MEM
        assert (CONFIGS / ph / "spec.json").is_file()  # do_phase needs it in the checkout
    r1, r2 = steps[3], steps[5]
    assert r1["argv"][1] == r2["argv"][1] == "tools/gomea/round21_report.py"
    assert r1["argv"][2:4] == ["--stage", "1"] and r2["argv"][2:4] == ["--stage", "2"]
    assert r1["argv"][-4:] == ["--out", "{state}/round21-report-stage1",
                               "--ext-out", "{state}/phase1bq-ext"]
    assert r2["argv"][-2:] == ["--out", "{state}/round21-report-stage2"]
    assert r1["record"] == "{state}/round21-report-stage1/verdict.json"
    assert "372 runs" in PLAN["description"] and "40-95 h" in PLAN["description"]
    for s in steps[1:]:
        for a in s.get("argv", [])[1:2]:
            assert (REPO / a).is_file(), a


def test_the_extension_report_reads_the_stage_1_verdicts_of_the_plan():
    import round21_report as rr

    assert PLAN["steps"][3]["record"].endswith("round21-report-stage1/verdict.json")
    assert "round21-report-stage1" in rr.main.__code__.co_consts


def test_the_specs_are_descriptive_for_phase_report():
    for ph in ("phase1bq", "phase1bq-ext"):
        spec = load(CONFIGS / ph / "spec.json")
        assert spec["primary"] == [] and spec["secondary"] == [] and spec["extend"] is False
        assert set(spec["metrics"]) == {f"{p}-x{i}" for p in ("maj5", "mux11")
                                        for i in range(4)} | {"Con"}
    assert sorted(f.name for f in (CONFIGS / "phase1bq").iterdir()) == ["spec.json"]


def test_phase_report_runs_on_the_round_21_results(tmp_path):
    import round21_report as rr
    from test_round21 import build_rig

    state, res = build_rig(tmp_path)
    dirs = ",".join(str(d) for d, _ in rr.result_dirs(state, res, 1))
    r = subprocess.run([sys.executable, "tools/gomea/phase_report.py", "--stage", "1",
                        str(CONFIGS / "phase1bq/spec.json"), str(tmp_path / "pr"), dirs],
                       cwd=REPO, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert load(tmp_path / "pr" / "verdict.json") == {}


# ---- phase_run.sh with fake runners: the stage-1 order, and review R1 (a Boolean runner that
# ends every run but some runs are not ok is not a phase failure)

FAKE_RUNNER = r"""import json, sys
from pathlib import Path
args = [a for a in sys.argv[1:] if not a.startswith("--")]
m = json.loads(Path(args[0]).read_text())
res = Path(__file__).resolve().parents[3] / "gomea-results"
if "--dry-run" in sys.argv:  # the Boolean runner's dry run
    print(f"result directory: {res / '1' / m['name']}")
    print(f"already complete: {m.get('done', '1/1')}")
    sys.exit(m.get("dry_rc", 0))
with open(res / "order.txt", "a") as f:
    f.write(Path(args[0]).name + "\n")
sys.exit(m.get("rc", 0))
"""


def _phase_rig(tmp_path, manifests):
    repo, res = tmp_path / "pyMoses", tmp_path / "gomea-results"
    g = repo / "tools" / "gomea"
    g.mkdir(parents=True)
    res.mkdir()
    shutil.copy(REPO / "tools" / "gomea" / "phase_run.sh", g / "phase_run.sh")
    b = repo / "benchmarks" / "gomea"
    b.mkdir(parents=True)
    for f in (g / "gpgomea_sr_runner.py", g / "moses_sr_runner.py", b / "runner.py"):
        f.write_text(FAKE_RUNNER)
    (g / "phase_report.py").write_text(
        "import sys, pathlib\np = pathlib.Path(sys.argv[4]); p.mkdir(parents=True, exist_ok=True)"
        "\n(p / 'verdict.json').write_text('{}')\n")
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").symlink_to(sys.executable)
    q = repo / "configs" / "gomea" / "tp"
    q.mkdir(parents=True)
    (q / "spec.json").write_text(json.dumps({"primary": []}))
    for f, m in manifests.items():
        (q / f).write_text(json.dumps({"name": f"tp-{f[:-5]}", **m}))
    r = subprocess.run(["bash", "tools/gomea/phase_run.sh", "tp"], cwd=repo, capture_output=True,
                       text=True, timeout=60, env={**os.environ, "WORKERS": "1"})
    return r, res


def test_phase_run_stage_1_order_with_both_rounds_manifests(tmp_path):
    names = ["bool.json", "bool-mux11.json", "bool-ext-maj5.json", "sr.json", "sr-z.json",
             "sr-ext-Con.json", "gp.json", "gp-z.json", "gp-ext-Con.json"]
    r, res = _phase_rig(tmp_path, {n: {} for n in names})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (res / "order.txt").read_text().split() == [
        "bool.json", "bool-mux11.json", "sr.json", "sr-z.json", "gp.json", "gp-z.json"]


@pytest.mark.parametrize("bool_m, phase_rc, not_ok, error", [
    ({"rc": 1, "done": "3/3"}, 0, True, False),                 # R1: some runs not ok
    ({"rc": 1, "done": "2/3"}, 3, False, True),                 # a run has no summary
    ({"rc": 1, "done": "3/3", "dry_rc": 1}, 3, False, True),    # the code check refuses
    ({"rc": 2, "done": "3/3"}, 3, False, True),                 # another exit code
    ({"rc": 0, "done": "3/3"}, 0, False, False),                # all runs ok
])
def test_phase_run_and_the_boolean_runner_exit(tmp_path, bool_m, phase_rc, not_ok, error):
    r, res = _phase_rig(tmp_path, {"bool.json": bool_m, "sr.json": {}})
    assert r.returncode == phase_rc, r.stdout + r.stderr
    assert (res / "order.txt").read_text().split() == ["bool.json", "sr.json"]  # goes on
    assert "all done" in r.stdout
    assert (res / "tp" / "runs-not-ok.txt").exists() == not_ok
    assert (res / "tp" / "runner-errors.txt").exists() == error
    if not_ok:
        assert "for configs/gomea/tp/bool.json" in (res / "tp" / "runs-not-ok.txt").read_text()


def test_phase_run_keeps_f2_for_a_regression_or_gp_runner_exit_1(tmp_path):
    """R1 applies only to the Boolean runner: exit 1 of sr or gp runners stays a failure."""
    for f in ("sr.json", "gp.json"):
        sub = tmp_path / f[:2]
        sub.mkdir()
        r, res = _phase_rig(sub, {f: {"rc": 1, "done": "3/3"}})
        assert r.returncode == 3, r.stdout + r.stderr
        assert not (res / "tp" / "runs-not-ok.txt").exists()
        assert f"runner exit 1 for configs/gomea/tp/{f}" in (
            res / "tp" / "runner-errors.txt").read_text()


def test_the_plan_name_resolves_and_the_help_texts_name_it():
    import chain

    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round21; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan21.json")
    assert chain.PLAN_FILES["round21"] == "plan21.json"
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        text = (SERVER / script).read_text()
        # the round 20 list stays as it is (test_plan20.py); round 21 is on its own line
        assert "round20b|round20c|FILE" in text, script
        assert "--plan round21 (server round 21: start it only after round20c is DONE" in text, script


# ---- the orchestrator: a Boolean-only configuration, the time limit of a choice, no extension

FAKE_PHASE = r"""#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
echo "$1 $(ls ${PHASE_CONFIG_DIR:-none} | tr '\n' ' ')" >> ../gomea-results/trace.log
"""
FAKE_CHOICE = r"""import json, sys, time
from pathlib import Path
args = sys.argv[1:]
out = Path(args[args.index("--out") + 1])
if "--sleep" in args:
    time.sleep(float(args[args.index("--sleep") + 1]))
if "--none" not in args:
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text("{}")
    (out / "bool.json").write_text("{}")
rec = Path(args[args.index("--record") + 1])
rec.parent.mkdir(parents=True, exist_ok=True)
rec.write_text(json.dumps({"ok": True}))
"""


def _rig(tmp_path, steps):
    repo, res = tmp_path / "pyMoses", tmp_path / "gomea-results"
    (repo / "tools" / "server").mkdir(parents=True)
    res.mkdir()
    for f in SERVER.iterdir():
        if f.suffix in (".py", ".sh"):
            shutil.copy(f, repo / "tools" / "server" / f.name)
    (repo / "tools" / "gomea").mkdir()
    (repo / "tools" / "gomea" / "phase_run.sh").write_text(FAKE_PHASE)
    (repo / "tools" / "gomea" / "choice.py").write_text(FAKE_CHOICE)
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").symlink_to(sys.executable)
    for ph in ("pa", "pb"):
        (repo / "configs" / "gomea" / ph).mkdir(parents=True)
        (repo / "configs" / "gomea" / ph / "spec.json").write_text("{}")
    plan = {"name": "t21", "state_dir": "server-run21t", "steps": steps}
    (repo / "tools" / "server" / "plan-t21.json").write_text(json.dumps(plan))
    env = {k: v for k, v in os.environ.items()
           if k not in ("RETRY_FAILED", "REPRO_ONLY", "PLAN", "ORCH_CHAINED", "MAX_WORKERS",
                        "PHASE_CONFIG_DIR")}
    env.update(ORCH_NO_CHAIN="1", ORCH_POLL_S="1", ORCH_SCORES_S="100000",
               ORCH_BUNDLE_S="100000")
    subprocess.run([sys.executable, "tools/server/orchestrate.py", "--plan",
                    "tools/server/plan-t21.json"], cwd=repo, env=env, capture_output=True,
                   text=True, timeout=300, check=True)
    sd = res / "server-run21t"
    trace = (res / "trace.log").read_text().splitlines() if (res / "trace.log").exists() else []
    return sd, load(sd / "state.json")["steps"], trace


def _choice(sid, out, *extra, timeout=None):
    s = {"id": sid, "type": "choice",
         "argv": [".venv/bin/python", "tools/gomea/choice.py", "--out", f"{{state}}/{out}",
                  "--record", f"{{state}}/{sid}.json", *extra],
         "record": f"{{state}}/{sid}.json"}
    if timeout is not None:
        s["timeout_s"] = timeout
    return s


def test_a_boolean_only_configuration_runs_and_a_missing_one_is_skipped(tmp_path):
    sd, st, trace = _rig(tmp_path, [
        _choice("c1", "pa-config"),
        {"id": "pa", "type": "phase", "phase": "pa", "config_dir": "{state}/pa-config"},
        _choice("c2", "pb-config", "--none"),
        {"id": "pb", "type": "phase", "phase": "pb", "config_dir": "{state}/pb-config"}])
    assert trace == ["pa bool.json spec.json "]
    assert [st[s]["status"] for s in ("c1", "pa", "c2", "pb")] == ["done", "done", "done",
                                                                   "skipped"]
    assert "no spec.json and sr.json (or gp.json or bool.json)" in st["pb"]["reason"]
    assert "did the choice step fail?" in st["pb"]["reason"]


def test_a_choice_step_has_its_own_time_limit(tmp_path):
    sd, st, trace = _rig(tmp_path, [
        _choice("slow", "pa-config", "--sleep", "3", timeout=1),
        {"id": "pa", "type": "phase", "phase": "pa", "config_dir": "{state}/pa-config"},
        _choice("long", "pb-config", "--sleep", "2", timeout=30)])
    assert st["slow"]["status"] == "failed" and "TimeoutExpired" in st["slow"]["stderr"]
    assert st["pa"]["status"] == "skipped" and st["long"]["status"] == "done"
    assert trace == []


@pytest.mark.parametrize("plan", sorted(SERVER.glob("plan*.json")))
def test_no_other_plan_sets_a_choice_time_limit(plan):
    if plan.name == "plan21.json":
        return
    assert all("timeout_s" not in s for s in load(plan)["steps"])


# ---- review F2 and F3: round 21 starts only after round20c is DONE (a code guard)


def test_the_plan_requires_round20c_done_and_no_other_plan_has_the_key():
    assert PLAN["requires"] == ["plan-done:round20c"]
    for f in SERVER.glob("plan*.json"):
        # rounds 22, 22b, 23, 24, 25, 26 and 27 have their own guards (test_plan22.py,
        # test_plan22b.py, test_plan23.py, test_plan24.py, test_plan25.py, test_plan26.py,
        # test_plan27.py)
        if f.name not in ("plan21.json", "plan22.json", "plan22b.json", "plan23.json",
                          "plan24.json", "plan25.json", "plan26.json", "plan27.json"):
            assert "requires" not in load(f), f.name  # the guard is inert for them


@pytest.fixture
def grig(tmp_path):
    """The chain rig of test_chain.py with a fake round20c (phase p20) and a fake round21
    (phase p21) that requires round20c DONE."""
    sys.path.insert(0, str(REPO / "tests" / "server"))
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan20c.json", _plan("server-run20c", ["p20"]))
    r.write_plan("plan21.json", {**_plan("server-run21", ["p21"]),
                                 "requires": ["plan-done:round20c"]})
    for ph in ("p20", "p21"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd20c, r.sd21 = r.res / "server-run20c", r.res / "server-run21"
    yield r
    for ph in ("p20", "p21"):
        r.release(ph)
    for sd in (r.sd20c, r.sd21):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def _orch21(r):
    return subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                           "tools/server/plan21.json"], cwd=r.repo, env=r.env(),
                          capture_output=True, text=True, timeout=60)


def _refused(r, p, why):
    assert p.returncode == 4, p.stderr
    assert "not starting plan plan21.json: requirement 'plan-done:round20c' is not met" in p.stderr
    assert why in p.stderr and "No step ran" in p.stderr
    assert r.begun("p21") == 0
    assert not (r.sd21 / "state.json").exists() and not (r.sd21 / "events.jsonl").exists()
    assert not (r.sd21 / "DONE").exists() and not (r.sd21 / "chain.lock").exists()


def test_round21_refuses_when_round20c_has_no_state(grig):
    _refused(grig, _orch21(grig), "it has not started")


def test_round21_refuses_when_round20c_stopped_before_done(grig):
    grig.sd20c.mkdir(parents=True)
    (grig.sd20c / "state.json").write_text(json.dumps({"steps": {"p20": {"status": "running"}}}))
    _refused(grig, _orch21(grig), "it stopped before its end")


def test_round21_refuses_while_round20c_runs_and_start_sh_shows_why(grig):
    r = grig.start("round20c")
    assert r.returncode == 0, r.stderr
    grig.wait_begun("p20")
    _refused(grig, _orch21(grig), "it runs now")
    s = grig.start("round21")  # the launcher waits for the orchestrator, which exits 4
    assert s.returncode == 1
    assert "requirement 'plan-done:round20c' is not met" in s.stderr
    assert grig.begun("p21") == 0
    grig.release("p20")
    grig.wait_done(grig.sd20c)


def test_round21_runs_when_round20c_is_done(grig):
    grig.sd20c.mkdir(parents=True)
    (grig.sd20c / "DONE").write_text("2026-12-10T00:00:00Z\n")
    r = grig.start("round21")
    assert r.returncode == 0, r.stderr
    grig.wait_begun("p21")
    grig.release("p21")
    grig.wait_done(grig.sd21)
    assert grig.begun("p21") == 1
    assert grig.state(grig.sd21)["steps"]["p21"]["status"] == "done"
