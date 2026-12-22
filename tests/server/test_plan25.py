"""Server round 25 (phase 1bv): the plan plan25.json and the manifest and spec of 1bv, as
SERVER-ROUND25-PREREGISTRATION.md registers them (sections 4, 5 and 8).

Phase 1bv: the round 16 BASE-TLS-100K arm (configs/gomea/phase1bk/sr-100K.json) plus
`--contin-eval columns`: LTB-COLS (`--gomea-fos lt-b`) and RT-COLS (`--gomea-fos rt`) in one
manifest; Tow, Air, Con, EnC, EnH, Yac; splits 81-90; 120 runs. Review R25-1: the manifest key
"order": "split-major" makes the runner start the runs split by split, with the two runs of a
pair next to each other. The plan is S0 (pytest, repro), the phase (with the standard phase
report), then the round 25 report. The guard "plan-done:round24" stops a start while round 24
is not DONE. No plan chains to round25. Fake runners and made-up files only: no MOSES run."""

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

Q, R16, R22, R24 = (CONFIGS / p for p in ("phase1bv", "phase1bk", "phase1br", "phase1bu"))
PLAN = json.loads((SERVER / "plan25.json").read_text())
DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]
ORDER = ["Tow", "Air", "Con", "EnC", "EnH", "Yac"]  # the datasets of the manifest (round 16)
SPLITS = list(range(81, 91))
FOS = {"LTB-COLS": "lt-b", "RT-COLS": "rt"}
N_TRAIN = {d: json.loads((REPO / "data" / "gomea-sr" / d / "splits.json").read_text())["n_train"]
           for d in DS6}


def load(p):
    return json.loads(Path(p).read_text())


# ---- the manifest


def test_one_manifest_has_both_arms():
    assert sorted(f.name for f in Q.iterdir()) == ["spec.json", "sr.json"]
    assert list(load(Q / "sr.json")["arms"]) == ["LTB-COLS", "RT-COLS"]


def test_the_manifest_is_the_round_16_100k_manifest_with_its_own_arms():
    m, p = load(Q / "sr.json"), load(R16 / "sr-100K.json")
    assert m["name"] == "phase1bv-sr"
    assert m["datasets"] == ORDER and sorted(m["datasets"]) == DS6 and m["splits"] == SPLITS
    # every manifest key but the name, the arms and the order (review R25-1) is round 16's (the
    # datasets in its order)
    own = ("name", "arms", "order")
    assert {k: v for k, v in m.items() if k not in own} \
        == {k: v for k, v in p.items() if k not in own}
    assert m["order"] == "split-major" and "order" not in p
    assert m["datasets_dir"] == "../gomea-results/phase1f/datasets"
    assert m["mem_limit_mb"] == 8192 and m["wall_cap_s"] == 36000
    assert m["anytime"] is m["clip_test_nmse"] is m["plain_nmse"] is True


def test_each_arm_is_base_tls_100k_with_its_fos_and_columns():
    m = load(Q / "sr.json")
    base = load(R16 / "sr-100K.json")["arms"]["BASE-TLS-100K"]
    assert base["budget"] == {"evals": 100000} and "--contin-eval" not in base["argv"]
    i = base["argv"].index("--gomea-fos")
    for arm, fos in FOS.items():
        argv = [*base["argv"][:i + 1], fos, *base["argv"][i + 2:], "--contin-eval", "columns"]
        assert m["arms"][arm] == {**base, "argv": argv}
    # LTB-COLS is COLS of round 24; RT-COLS is the RT arm of round 22 plus columns
    assert m["arms"]["LTB-COLS"] == load(R24 / "sr.json")["arms"]["COLS"]
    rt22 = load(R22 / "sr-100K.json")["arms"]["BASE-TLS-RT-100K"]
    assert m["arms"]["RT-COLS"] == {**rt22, "argv": [*rt22["argv"], "--contin-eval", "columns"]}


def test_the_two_arms_differ_in_the_fos_value_only():
    arms = load(Q / "sr.json")["arms"]
    a, b = arms["LTB-COLS"], arms["RT-COLS"]
    assert {k: v for k, v in a.items() if k != "argv"} == {k: v for k, v in b.items()
                                                           if k != "argv"}
    assert [(x, y) for x, y in zip(a["argv"], b["argv"], strict=True) if x != y] \
        == [("lt-b", "rt")]
    for arm in (a, b):
        assert arm["argv"][-2:] == ["--contin-eval", "columns"]
        assert arm["argv"].count("--contin-eval") == 1 and arm["argv"].count("--gomea-fos") == 1


def test_the_120_jobs_equal_the_jobs_of_rounds_16_and_22_but_the_option():
    old = {("LTB-COLS", j["task"], j["seed"]): j
           for j in runner.expand(load(R16 / "sr-100K.json"), Path("/o"), REPO)
           if j["arm"] == "BASE-TLS-100K"}
    old |= {("RT-COLS", j["task"], j["seed"]): j
            for j in runner.expand(load(R22 / "sr-100K.json"), Path("/o"), REPO)}
    jobs = runner.expand(load(Q / "sr.json"), Path("/o"), REPO)
    assert len(jobs) == 120 and len({j["run_dir"] for j in jobs}) == 120
    same = {"run_id", "arm", "run_dir", "argv"}
    lines = {}
    for j in jobs:
        p = old[j["arm"], j["task"], j["seed"]]
        assert {k: v for k, v in j.items() if k not in same} == \
            {k: v for k, v in p.items() if k not in same}, j["run_id"]
        assert j["budget"] == {"evals": 100000} and j["mem_limit_mb"] == 8192
        assert j["wall_cap_s"] == 36000
        new = runner.moses_argv(j, Path("/r"), N_TRAIN[j["task"]])
        i = new.index("--contin-eval")
        assert new[i + 1] == "columns"
        # without the option the MOSES command line is that of round 16 (LT-B) or 22 (RT)
        assert new[:i] + new[i + 2:] == runner.moses_argv(p, Path("/r"), N_TRAIN[j["task"]])
        lines[j["arm"], j["task"], j["seed"]] = new
    assert sorted(lines) == sorted((a, d, s) for a in FOS for d in DS6 for s in SPLITS)
    for d in DS6:
        for s in SPLITS:
            a, b = lines["LTB-COLS", d, s], lines["RT-COLS", d, s]
            assert [(x, y) for x, y in zip(a, b, strict=True) if x != y] == [("lt-b", "rt")]


def test_the_run_order_is_split_dataset_arm_with_the_two_runs_of_a_pair_next_to_each_other():
    """Review R25-1: the manifest key "order": "split-major" makes main() give the jobs to the
    pool split by split (the order of --split-major, which phase_run.sh does not give): in each
    split the datasets by name, and for each dataset LTB-COLS, then RT-COLS. expand() keeps its
    order (dataset, arm, split); main() applies the key with order_jobs()."""
    m = load(Q / "sr.json")
    jobs = runner.expand(m, Path("/o"), REPO)
    assert [(j["task"], j["arm"], j["seed"]) for j in jobs] \
        == [(d, a, s) for d in ORDER for a in FOS for s in SPLITS]
    run = runner.order_jobs(jobs, m)
    assert [(j["task"], j["arm"], j["seed"]) for j in run] \
        == [(d, a, s) for s in SPLITS for d in DS6 for a in FOS]
    for a, b in zip(run[::2], run[1::2], strict=True):
        assert (a["task"], a["seed"]) == (b["task"], b["seed"])
        assert (a["arm"], b["arm"]) == ("LTB-COLS", "RT-COLS")
    assert [j["task"] for j in run[:12]] == [d for d in DS6 for _ in FOS]
    assert {j["seed"] for j in run[:12]} == {81}
    assert "--split-major" not in (REPO / "tools" / "gomea" / "phase_run.sh").read_text()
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


# ---- the spec (section 5)


def test_the_spec_has_the_families_of_section_5():
    a, b = "RT-COLS", "LTB-COLS"
    p = [["rt-vs-ltb-cpu", a, b, "cpu_s"]]
    s = [["rt-vs-ltb-test", a, b, "test_nmse"], ["rt-vs-ltb-train", a, b, "train_nmse"],
         ["rt-vs-ltb-size", a, b, "program_size"]]
    assert load(Q / "spec.json") == {
        "phase": "1bv", "metrics": dict.fromkeys(DS6, "cpu_s"), "primary": [], "extend": False,
        "pooled_problems": DS6,
        "contrast_families": [
            {"name": "P", "role": "primary", "contrasts": p},
            {"name": "S", "role": "secondary", "contrasts": s},
            {"name": "D", "role": "descriptive", "per_dataset": True, "contrasts": p + s}],
        "deme_table": True, "size_terms": True, "run_table": True}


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
    assert phase_report.ALPHA == 0.025  # the alpha of rounds 17-22
    # size_terms: the program size is the node count plus n_terms
    s = {"status": "ok", "final_program": "+($1 $2)", "_size_terms": True,
         "terms": {"n_terms": 2, "fallback": False}}
    assert phase_report._value("program_size", s) == phase_report._nodes(s) + 2


# ---- the plan


def test_the_plan_is_s0_the_phase_and_the_report():
    assert PLAN["name"] == "server-round25-2026-12" and PLAN["state_dir"] == "server-run25"
    assert PLAN["requires"] == ["plan-done:round24"] and "then" not in PLAN
    s0, ph, r = PLAN["steps"]
    assert s0 == {"id": "S0", "type": "check", "pytest": {"tmp_in_state": True}, "repro": {}}
    assert ph == {"id": "phase1bv", "type": "phase", "phase": "phase1bv",
                  "requires": ["datasets:Air,Con,EnC,EnH,Tow,Yac:81-90",
                               "disk-free:results=10"],  # no /tmp minimum: it is only 1 GB
                  "per_run_mb": 8192}
    assert load(Q / "sr.json")["mem_limit_mb"] == ph["per_run_mb"]
    assert r == {"id": "report", "type": "choice",
                 "argv": [".venv/bin/python", "tools/gomea/round25_rt_report.py",
                          "--results", "{results}", "--out", "{state}/round25-report"],
                 "record": "{state}/round25-report/verdict.json"}
    d = PLAN["description"]
    assert d.startswith("DRAFT: SERVER-ROUND25-PREREGISTRATION.md (the user has not approved")
    assert "120 MOSES runs" in d and "about 128 CPU-h" in d and "about 22 h" in d
    assert "split-major" in d and "first: the longest runs" not in d  # review R25-1
    assert "{state}/pytest-tmp" in d and "spec.json" in d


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
    assert p.returncode == 1 and "no LTB-COLS and no RT-COLS runs" in p.stderr


def test_the_plan_name_resolves_and_no_plan_chains_to_it():
    import chain

    assert chain.PLAN_FILES["round25"] == "plan25.json"
    assert chain.members(SERVER / "plan25.json") == [SERVER / "plan25.json"]
    for f in SERVER.glob("plan*.json"):
        assert load(f).get("then") != "round25", f
    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round25; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan25.json")
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        assert "--plan round25 (RT against LT-B, both with columns: started by hand" in \
            (SERVER / script).read_text(), script


def test_server_run_has_the_steps_of_the_round():
    t = (REPO / "docs" / "gomea" / "SERVER-RUN.md").read_text()
    sec = t[t.index("\n## Round 25"):]
    assert sec.startswith("\n## Round 25 (DRAFT")
    for cmd in ("bash tools/server/status.sh --plan round24", "git checkout build/round25-rt",
                "bash tools/server/setup.sh", "bash tools/server/uninstall_autostart.sh",
                "bash tools/server/start.sh --plan round25",
                "bash tools/server/install_autostart.sh --plan round25"):
        assert cmd in sec, cmd
    assert "at least 10 GB free" in sec and "no minimum for\n   `/tmp`" in sec


# ---- the guard (fake runners)


@pytest.fixture
def grig(tmp_path):
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan24.json", _plan("server-run24", ["p24"]))
    r.write_plan("plan25.json", {**_plan("server-run25", ["p25"]),
                                 "requires": ["plan-done:round24"]})
    for ph in ("p24", "p25"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd24, r.sd25 = r.res / "server-run24", r.res / "server-run25"
    yield r
    for ph in ("p24", "p25"):
        r.release(ph)
    for sd in (r.sd24, r.sd25):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def test_round25_refuses_when_round24_is_not_done(grig):
    p = subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan25.json"], cwd=grig.repo, env=grig.env(),
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 4, p.stderr
    assert "requirement 'plan-done:round24' is not met" in p.stderr
    assert grig.begun("p25") == 0 and not (grig.sd25 / "state.json").exists()


def test_round25_starts_by_hand_after_round24_is_done(grig):
    assert grig.start("round24").returncode == 0
    grig.wait_begun("p24")
    grig.release("p24")
    grig.wait_done(grig.sd24)
    grig.wait("round 24 is gone", lambda: not grig.live(grig.sd24))
    assert grig.begun("p25") == 0  # no chain
    assert grig.start("round25").returncode == 0
    grig.wait_begun("p25")
    grig.release("p25")
    grig.wait_done(grig.sd25)
