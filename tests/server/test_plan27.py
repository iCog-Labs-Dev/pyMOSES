"""Server round 27 (phase 1bx): the plan plan27.json and the manifest and spec of 1bx, as
SERVER-ROUND27-PREREGISTRATION.md registers them (sections 4, 5 and 8).

Phase 1bx: the RT-COLS arm of round 25 (the round 16 BASE-TLS-100K arm with `--gomea-fos rt`
plus `--contin-eval columns`) and NP-COLS, the same argv with `--gomea-fos np`, in one manifest;
Tow, Air, Con, EnC, EnH, Yac; splits 81-90; 120 runs. The manifest key "order": "split-major"
(round 25, review R25-1) makes the runner start the two runs of a pair next to each other. The
plan is S0 (pytest, repro), the phase (with the standard phase report), then the round 27
report. The guard "plan-done:round26" stops a start while round 26 is not DONE. No plan chains
to round27. Fake runners and made-up files only: no MOSES run."""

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

Q, R16, R25 = (CONFIGS / p for p in ("phase1bx", "phase1bk", "phase1bv"))
R14 = CONFIGS / "server-smoke14-1bi"
PLAN = json.loads((SERVER / "plan27.json").read_text())
DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]
ORDER = ["Tow", "Air", "Con", "EnC", "EnH", "Yac"]  # the datasets of the manifest (round 16)
SPLITS = list(range(81, 91))
FOS = {"NP-COLS": "np", "RT-COLS": "rt"}
N_TRAIN = {d: json.loads((REPO / "data" / "gomea-sr" / d / "splits.json").read_text())["n_train"]
           for d in DS6}


def load(p):
    return json.loads(Path(p).read_text())


# ---- the manifest (section 4)


def test_one_manifest_has_both_arms():
    assert sorted(f.name for f in Q.iterdir()) == ["spec.json", "sr.json"]
    assert list(load(Q / "sr.json")["arms"]) == ["NP-COLS", "RT-COLS"]


def test_the_manifest_is_the_round_25_manifest_with_its_own_arms():
    m, p = load(Q / "sr.json"), load(R25 / "sr.json")
    assert m["name"] == "phase1bx-sr"
    assert m["datasets"] == ORDER and sorted(m["datasets"]) == DS6 and m["splits"] == SPLITS
    # every manifest key but the name and the arms is round 25's (the order too)
    own = ("name", "arms")
    assert {k: v for k, v in m.items() if k not in own} \
        == {k: v for k, v in p.items() if k not in own}
    assert m["order"] == "split-major"
    assert m["datasets_dir"] == "../gomea-results/phase1f/datasets"
    assert m["mem_limit_mb"] == 8192 and m["wall_cap_s"] == 36000
    assert m["anytime"] is m["clip_test_nmse"] is m["plain_nmse"] is True


def test_rt_cols_is_the_rt_cols_arm_of_round_25():
    assert load(Q / "sr.json")["arms"]["RT-COLS"] == load(R25 / "sr.json")["arms"]["RT-COLS"]


def test_the_two_arms_differ_in_the_fos_value_at_index_3_only():
    arms = load(Q / "sr.json")["arms"]
    a, b = arms["NP-COLS"], arms["RT-COLS"]
    assert {k: v for k, v in a.items() if k != "argv"} == {k: v for k, v in b.items()
                                                           if k != "argv"}
    assert [(i, x, y) for i, (x, y) in enumerate(zip(a["argv"], b["argv"], strict=True))
            if x != y] == [(3, "np", "rt")]
    assert a["argv"][2] == "--gomea-fos"
    for arm in (a, b):
        assert arm["budget"] == {"evals": 100000}
        assert arm["argv"][-4:] == ["--gomea-trace", "1", "--contin-eval", "columns"]
        assert arm["argv"].count("--contin-eval") == 1 and arm["argv"].count("--gomea-fos") == 1


def test_each_arm_is_base_tls_100k_with_its_fos_and_columns():
    m = load(Q / "sr.json")
    base = load(R16 / "sr-100K.json")["arms"]["BASE-TLS-100K"]
    assert base["argv"][2:4] == ["--gomea-fos", "lt-b"] and "--contin-eval" not in base["argv"]
    for arm, fos in FOS.items():
        argv = [*base["argv"][:3], fos, *base["argv"][4:], "--contin-eval", "columns"]
        assert m["arms"][arm] == {**base, "argv": argv}


def test_np_cols_is_tls_np_of_round_14_plus_the_trace_and_columns():
    tls_np = load(R14 / "sr.json")["arms"]["TLS-NP"]
    np_cols = load(Q / "sr.json")["arms"]["NP-COLS"]
    assert np_cols["argv"] == [*tls_np["argv"], "--gomea-trace", "1", "--contin-eval", "columns"]


def test_the_120_jobs_equal_the_jobs_of_round_25_but_the_fos():
    r25 = {(j["arm"], j["task"], j["seed"]): j
           for j in runner.expand(load(R25 / "sr.json"), Path("/o"), REPO)}
    jobs = runner.expand(load(Q / "sr.json"), Path("/o"), REPO)
    assert len(jobs) == 120 and len({j["run_dir"] for j in jobs}) == 120
    same = {"run_id", "arm", "run_dir", "argv"}
    lines = {}
    for j in jobs:
        p = r25["RT-COLS", j["task"], j["seed"]]
        assert {k: v for k, v in j.items() if k not in same} == \
            {k: v for k, v in p.items() if k not in same}, j["run_id"]
        assert j["budget"] == {"evals": 100000} and j["mem_limit_mb"] == 8192
        assert j["wall_cap_s"] == 36000
        new = runner.moses_argv(j, Path("/r"), N_TRAIN[j["task"]])
        old = runner.moses_argv(p, Path("/r"), N_TRAIN[j["task"]])
        if j["arm"] == "RT-COLS":
            assert new == old  # the MOSES command line of round 25 RT-COLS
        else:
            assert [(x, y) for x, y in zip(new, old, strict=True) if x != y] == [("np", "rt")]
        lines[j["arm"], j["task"], j["seed"]] = new
    assert sorted(lines) == sorted((a, d, s) for a in FOS for d in DS6 for s in SPLITS)


def test_the_run_order_is_split_dataset_arm_with_the_two_runs_of_a_pair_next_to_each_other():
    """The manifest key "order": "split-major" (round 25, review R25-1) makes main() give the
    jobs to the pool split by split: in each split the datasets by name, and for each dataset
    NP-COLS, then RT-COLS."""
    m = load(Q / "sr.json")
    jobs = runner.expand(m, Path("/o"), REPO)
    assert [(j["task"], j["arm"], j["seed"]) for j in jobs] \
        == [(d, a, s) for d in ORDER for a in FOS for s in SPLITS]
    run = runner.order_jobs(jobs, m)
    assert [(j["task"], j["arm"], j["seed"]) for j in run] \
        == [(d, a, s) for s in SPLITS for d in DS6 for a in FOS]
    for a, b in zip(run[::2], run[1::2], strict=True):
        assert (a["task"], a["seed"]) == (b["task"], b["seed"])
        assert (a["arm"], b["arm"]) == ("NP-COLS", "RT-COLS")
    assert [j["task"] for j in run[:12]] == [d for d in DS6 for _ in FOS]
    assert {j["seed"] for j in run[:12]} == {81}
    src = (REPO / "tools" / "gomea" / "moses_sr_runner.py").read_text()
    assert "jobs = order_jobs(jobs, manifest, args.split_major)" in src
    assert "pool.imap_unordered(_run_one, jobs)" in src


@pytest.mark.parametrize("ds", DS6)
@pytest.mark.parametrize("arm", list(FOS))
def test_every_command_line_parses_with_the_real_cli(arm, ds, tmp_path):
    argv = load(Q / "sr.json")["arms"][arm]["argv"]
    job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": 100000}, "argv": argv}
    pp, ns = cli(runner.moses_argv(job, tmp_path, N_TRAIN[ds])[1:])
    gp = pp.gomea_params
    assert pp.contin_eval == "columns" and pp.linear_scaling == "terms"
    assert ns.max_evals == 100000 and ns.opt_algo == "gomea"
    assert gp.fos == FOS[arm] and gp.dynamic() and gp.trace is True and gp.const_opt == "none"


def test_the_regression_manifest_needs_no_code_commit():
    """Only the Boolean manifests name a code commit (check_code_commit); the regression
    runner does not read the key."""
    assert "commit" not in load(Q / "sr.json")
    assert '"commit"' not in (REPO / "tools" / "gomea" / "moses_sr_runner.py").read_text()


# ---- the spec (section 5)


def test_the_spec_has_the_families_of_section_5():
    a, b = "NP-COLS", "RT-COLS"
    p = [["np-vs-rt-cpu", a, b, "cpu_s"]]
    s = [["np-vs-rt-test", a, b, "test_nmse"], ["np-vs-rt-train", a, b, "train_nmse"],
         ["np-vs-rt-size", a, b, "program_size"]]
    assert load(Q / "spec.json") == {
        "phase": "1bx", "metrics": dict.fromkeys(DS6, "cpu_s"), "primary": [], "extend": False,
        "pooled_problems": DS6,
        "contrast_families": [
            {"name": "P", "role": "primary", "contrasts": p},
            {"name": "S", "role": "secondary", "contrasts": s},
            {"name": "D", "role": "descriptive", "per_dataset": True, "contrasts": p + s}],
        "deme_table": True, "size_terms": True, "run_table": True}
    # the spec of round 25 with the new arms and names
    r25 = load(R25 / "spec.json")
    assert {k: v for k, v in r25.items() if k not in ("phase", "contrast_families")} \
        == {k: v for k, v in load(Q / "spec.json").items()
            if k not in ("phase", "contrast_families")}


def test_the_spec_passes_the_checks_of_the_standard_report():
    import budget_report
    import linkage_report
    import partner_report
    import phase_report

    spec = load(Q / "spec.json")
    assert phase_report._round13_keys(spec) is None
    assert partner_report.check_spec(spec) is None
    assert linkage_report.check_spec(spec, phase_report.METRICS) is None
    assert budget_report.check_spec(spec) is None
    assert phase_report.ALPHA == 0.025  # the alpha of rounds 17-25


# ---- the plan (section 8)


def test_the_plan_is_s0_the_phase_and_the_report():
    assert PLAN["name"] == "server-round27-2026-12" and PLAN["state_dir"] == "server-run27"
    assert PLAN["requires"] == ["plan-done:round26"] and "then" not in PLAN
    s0, ph, r = PLAN["steps"]
    assert s0 == {"id": "S0", "type": "check", "pytest": {"tmp_in_state": True}, "repro": {}}
    assert ph == {"id": "phase1bx", "type": "phase", "phase": "phase1bx",
                  "requires": ["datasets:Air,Con,EnC,EnH,Tow,Yac:81-90",
                               "disk-free:results=10"],  # no /tmp minimum: it is only 1 GB
                  "per_run_mb": 8192}
    assert load(Q / "sr.json")["mem_limit_mb"] == ph["per_run_mb"]
    assert r == {"id": "report", "type": "choice",
                 "argv": [".venv/bin/python", "tools/gomea/round27_np_report.py",
                          "--results", "{results}", "--out", "{state}/round27-report"],
                 "record": "{state}/round27-report/verdict.json"}
    d = PLAN["description"]
    assert d.startswith("DRAFT: SERVER-ROUND27-PREREGISTRATION.md (the user has not approved")
    assert "120 MOSES runs" in d and "about 116 CPU-h" in d and "about 19-20 h" in d
    assert "split-major" in d and "{state}/pytest-tmp" in d and "spec.json" in d
    assert "evaluations per deme" in d


def test_the_phase_runs_the_standard_report_with_the_spec():
    t = (REPO / "tools" / "gomea" / "phase_run.sh").read_text()
    assert '$PY tools/gomea/phase_report.py --stage 1 "$Q/spec.json"' in t
    assert '"$R/$P/report-stage1"' in t


def test_server_workers_are_7(tmp_path):
    """On the 12-CPU 64 GB server, 8,192 MB per run gives W = 7 (memory): section 7."""
    import resources

    s, pr = tmp_path / "sys", tmp_path / "proc"
    for c in range(12):
        t = s / f"devices/system/cpu/cpu{c}/topology"
        t.mkdir(parents=True)
        (t / "core_id").write_text(f"{c}\n")
        (t / "physical_package_id").write_text("0\n")
    (s / "fs/cgroup").mkdir(parents=True)
    (s / "fs/cgroup/memory.max").write_text(f"{65536 * 2**20}\n")
    pr.mkdir()
    (pr / "meminfo").write_text(f"MemTotal: {4 * 65536 * 1024} kB\n")
    (pr / "self").mkdir()
    (pr / "self/cgroup").write_text("0::/\n")
    got = resources.decide(s, pr, affinity=set(range(12)),
                           env={"PER_RUN_MB": str(PLAN["steps"][1]["per_run_mb"])})
    assert (got["workers"], got["limited_by"]) == (7, "memory")


def test_the_report_command_of_the_plan_runs(tmp_path):
    """The argv of the report step is accepted by the script (no runs: its own exit code 1)."""
    argv = [a.format(results=tmp_path, state=tmp_path / "s") for a in PLAN["steps"][2]["argv"][1:]]
    p = subprocess.run([sys.executable, *argv], cwd=REPO, capture_output=True, text=True,
                       timeout=60)
    assert p.returncode == 1 and "no NP-COLS and no RT-COLS runs" in p.stderr


def test_the_plan_name_resolves_and_no_plan_chains_to_it():
    import chain

    assert chain.PLAN_FILES["round27"] == "plan27.json"
    assert chain.members(SERVER / "plan27.json") == [SERVER / "plan27.json"]
    for f in SERVER.glob("plan*.json"):
        assert load(f).get("then") != "round27", f
    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round27; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan27.json")
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        assert "--plan round27 (NP against RT, both with columns: started by hand" in \
            (SERVER / script).read_text(), script


def test_server_run_has_the_steps_of_the_round():
    t = (REPO / "docs" / "gomea" / "SERVER-RUN.md").read_text()
    sec = t[t.index("\n## Round 27"):]
    assert sec.startswith("\n## Round 27 (DRAFT")
    for cmd in ("bash tools/server/status.sh --plan round26", "git checkout build/round27",
                "bash tools/server/setup.sh", "bash tools/server/uninstall_autostart.sh",
                "bash tools/server/start.sh --plan round27",
                "bash tools/server/install_autostart.sh --plan round27"):
        assert cmd in sec, cmd
    assert "The server is on `build/round26`" in sec
    assert "at least 10 GB free" in sec and "no minimum for\n   `/tmp`" in sec
    assert "../gomea-results/phase1bv/" in sec and "`8335046`" in sec


# ---- the guard (fake runners)


@pytest.fixture
def grig(tmp_path):
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan26.json", _plan("server-run26", ["p26"]))
    r.write_plan("plan27.json", {**_plan("server-run27", ["p27"]),
                                 "requires": ["plan-done:round26"]})
    for ph in ("p26", "p27"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd26, r.sd27 = r.res / "server-run26", r.res / "server-run27"
    yield r
    for ph in ("p26", "p27"):
        r.release(ph)
    for sd in (r.sd26, r.sd27):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def test_round27_refuses_when_round26_is_not_done(grig):
    p = subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan27.json"], cwd=grig.repo, env=grig.env(),
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 4, p.stderr
    assert "requirement 'plan-done:round26' is not met" in p.stderr
    assert grig.begun("p27") == 0 and not (grig.sd27 / "state.json").exists()


def test_round27_starts_by_hand_after_round26_is_done(grig):
    assert grig.start("round26").returncode == 0
    grig.wait_begun("p26")
    grig.release("p26")
    grig.wait_done(grig.sd26)
    grig.wait("round 26 is gone", lambda: not grig.live(grig.sd26))
    assert grig.begun("p27") == 0  # no chain
    assert grig.start("round27").returncode == 0
    grig.wait_begun("p27")
    grig.release("p27")
    grig.wait_done(grig.sd27)
