"""Server round 22b (phase 1bs, level B of round 21 for maj5): the plan plan22b.json,
the manifest of 1bs and the report round22b_report.py, as SERVER-ROUND22B-PREREGISTRATION.md
registers them with the decisions D1-D9 of the user (2026-12-15).

Phase 1bs: LT-B and RT at fixed N = 16, 256 and 1,024 in the full MOSES loop on maj5 (the round
12 Boolean base argv with `--gomea-pop-size N` in place of the dynamic population), and the
reference arms LTB-DYN and RT-DYN (the round 12 base with the dynamic population; D7), -m 300,000
(D3), fresh seeds 22001-22040: 320 runs. round22 chains to round22b; the guard "plan-done:round22"
stops a start while round 22 is not DONE. Fake runners and made-up summaries only."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "gomea"
SERVER = REPO / "tools" / "server"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "server"))
sys.path.insert(0, str(SERVER))
import round22b_report as rep  # noqa: E402

from benchmarks.gomea.manifest import expand_runs, load_manifest, manifest_hash  # noqa: E402

Q = CONFIGS / "phase1bs"
M = load_manifest(Q / "bool.json")
PLAN = json.loads((SERVER / "plan22b.json").read_text())
NS = (16, 256, 1024)
SEEDS = list(range(22001, 22041))
FIXED = [f"{f}-N{n}" for n in NS for f in ("LTB", "RT")]
ARMS = FIXED + ["LTB-DYN", "RT-DYN"]


def load(p):
    return json.loads(Path(p).read_text())


def csv_rows(p):
    import csv
    return list(csv.DictReader(Path(p).open()))


def base_argv(fos: str) -> list[str]:
    """The round 12 Boolean base (configs/gomea/phase1bg/bool.json) for a FOS."""
    a = load(CONFIGS / "phase1bg" / "bool.json")["arms"]
    return a["LTB" if fos == "lt-b" else "RT"]["argv"]


# ---- the manifest


def test_the_manifest_is_maj5_320_runs_fresh_seeds():
    assert M["name"] == "phase1bs-maj5" and M["phase"] == 1
    assert M["tasks"] == {"maj5": {"argv": ["-H", "maj", "-k", "5"], "target_raw": 0}}
    assert M["common_argv"] == ["-l", "WARN"] and M["seeds"] == SEEDS
    assert M["budget"] == {"argv": ["-m", "300000"], "kind": "evaluations"}
    assert M["wall_cap_s"] == 43200 and list(M["arms"]) == ARMS
    runs = expand_runs(M)
    assert len(runs) == 320 and len({r["run_id"] for r in runs}) == 320
    assert sorted(f.name for f in Q.iterdir()) == ["bool.json", "spec.json"]


def test_the_commit_is_the_commit_of_the_other_boolean_manifests():
    """No pymoses change since 523eaf8, so the 1bs manifest names the same code commit."""
    pinned = {load(f)["commit"] for f in (CONFIGS / "phase1bg" / "bool.json",
                                          CONFIGS / "phase1ay" / "bool.json")}
    assert pinned == {M["commit"]}


def test_the_seeds_are_in_no_other_manifest():
    for f in CONFIGS.glob("*/*.json"):
        if f.parent.name == "phase1bs":
            continue
        m = load(f)
        if isinstance(m, dict) and isinstance(m.get("seeds"), list):
            assert not set(m["seeds"]) & set(SEEDS), f
    import round21_fixtures as rf
    assert not {s for pair in rf.SEEDS.values() for ss in pair for s in ss} & set(SEEDS)


@pytest.mark.parametrize("n", NS)
def test_each_arm_is_the_round_12_base_with_a_fixed_n(n):
    for fos, name in (("lt-b", "LTB"), ("rt", "RT")):
        b = base_argv(fos)
        i = b.index("--gomea-pop-size")
        assert b[i:i + 4] == ["--gomea-pop-size", "dynamic", "--hc-fraction-of-nn", "0.05"]
        want = b[:i] + ["--gomea-pop-size", str(n)] + b[i + 4:] + ["--gomea-trace", "1"]
        assert M["arms"][f"{name}-N{n}"]["argv"] == want
    a, b = M["arms"][f"LTB-N{n}"]["argv"], M["arms"][f"RT-N{n}"]["argv"]
    assert [(x, y) for x, y in zip(a, b, strict=True) if x != y] == [("lt-b", "rt")]
    assert "--gomea-restarts" not in a and "-e" not in a and "-g" not in a  # the full loop


def test_the_reference_arms_are_the_round_12_base_with_the_trace():
    for fos, name in (("lt-b", "LTB-DYN"), ("rt", "RT-DYN")):
        assert M["arms"][name]["argv"] == base_argv(fos) + ["--gomea-trace", "1"]
    a, b = M["arms"]["LTB-DYN"]["argv"], M["arms"]["RT-DYN"]["argv"]
    assert [(x, y) for x, y in zip(a, b, strict=True) if x != y] == [("lt-b", "rt")]


@pytest.mark.parametrize("arm", ARMS)
def test_every_command_line_parses_with_the_real_cli(arm):
    from test_plan19 import cli

    r = next(x for x in expand_runs(M) if x["arm"] == arm)
    pp, ns = cli(r["argv"])
    gp = pp.gomea_params
    assert ns.opt_algo == "gomea" and ns.max_evals == 300000
    assert gp.fos == ("lt-b" if arm.startswith("LTB") else "rt")
    if arm.endswith("-DYN"):
        assert gp.dynamic()
    else:
        assert not gp.dynamic() and gp.pop_size == int(arm.split("-N")[1])
    assert gp.trace is True and gp.max_evals_per_deme is None  # 0 on the command line: no cap


def test_the_spec_is_descriptive():
    s = load(Q / "spec.json")
    assert s == {"phase": "1bs", "metrics": {"maj5": "evals_to_target"}, "primary": [],
                 "secondary": [], "extend": False}


# ---- the report (made-up summaries)


def _put(root: Path, arm: str, seed: int, best_raw: float, status="ok", demes=3):
    rd = root / "runs" / f"maj5__{arm}__s{seed}"
    rd.mkdir(parents=True, exist_ok=True)
    ok = status == "ok"
    s = {"task": "maj5", "arm": arm, "seed": seed, "status": status,
         "best_raw": best_raw if ok else None, "best_cpx": 10, "n_calls": 100000,
         "success": ok and best_raw == 0, "evals_to_target": 5000 if best_raw == 0 else None,
         "cpu_s": 600.0}
    (rd / "summary.json").write_text(json.dumps(s))
    (rd / "events.jsonl").write_text("\n".join(json.dumps({"type": "end", "generations": 4})
                                               for _ in range(demes)) + "\n")


def _fake(results: Path, err) -> Path:
    d = results / str(M["phase"]) / f"{M['name']}-{manifest_hash(M)}"
    for arm in ARMS:
        for s in SEEDS:
            _put(d, arm, s, err(arm, s))
    return d


def _report(tmp_path, err):
    _fake(tmp_path / "res", err)
    out = tmp_path / "out"
    assert rep.main(["--results", str(tmp_path / "res"), "--out", str(out)]) == 0
    return load(out / "verdict.json"), out


def test_the_report_finds_ltb_better_and_growth(tmp_path):
    """LT-B makes 1 wrong row at N = 1,024 where RT makes 3; at N = 16 both make 2."""
    def err(arm, s):
        if arm.endswith("N1024"):
            return -(1 if arm.startswith("LTB") else 3) - (s % 2)
        return -2.0
    v, out = _report(tmp_path, err)
    assert v["runs"] == v["expected_runs"] == 320 and v["failed"] == 0
    assert v["primary"] == {"P1-interaction": "grows", "P2-ltb-vs-rt-N1024": "LT-B better"}
    assert v["secondary_S1"] == {"S1-ltb-vs-rt-N16": "tie", "S1-ltb-vs-rt-N256": "tie"}
    assert v["median_demes"]["LTB-N16"] == v["median_demes"]["RT-DYN"] == 3
    agg = {r["arm"]: r for r in csv_rows(out / "aggregate.csv")}
    assert set(agg) == set(ARMS) and agg["LTB-DYN"]["runs"] == "40"
    desc = {r["contrast"]: r for r in csv_rows(out / "descriptive.csv")}
    assert set(desc) == {"S3-LTB-N1024-vs-N16", "S3-RT-N1024-vs-N16",
                         "R-LTB-DYN-vs-RT-DYN", "R-LTB-N1024-vs-LTB-DYN",
                         "R-RT-N1024-vs-RT-DYN"}
    assert {r["verdict"] for r in desc.values()} == {"descriptive"}
    assert all(r["pairs"] == "40" for r in desc.values())
    runs = {r["arm"]: r for r in csv_rows(out / "runs.csv")}
    assert runs["LTB-DYN"]["n"] == "dynamic"
    import csv
    rows = list(csv.DictReader((out / "primary.csv").open()))
    assert [r["pairs"] for r in rows] == ["40", "40"]
    hp = [float(r["holm_p"]) for r in rows]
    ps = [float(r["p"]) for r in rows]
    assert min(hp) == pytest.approx(min(1.0, 2 * min(ps)))  # Holm across the 2


def test_the_report_ties_when_ltb_equals_rt(tmp_path):
    v, _ = _report(tmp_path, lambda arm, s: -float(s % 3))
    assert v["primary"] == {"P1-interaction": "tie", "P2-ltb-vs-rt-N1024": "tie"}


def test_failed_runs_count_and_too_many_give_undecided(tmp_path):
    res = tmp_path / "res"
    d = _fake(res, lambda arm, s: -1.0)
    for s in SEEDS[:11]:  # 11 of 40 pairs with a failed LT-B run: more than 25 %
        _put(d, "LTB-N1024", s, 0, status="timeout")
    out = tmp_path / "out"
    assert rep.main(["--results", str(res), "--out", str(out)]) == 0
    v = load(out / "verdict.json")
    assert v["failed"] == 11
    assert v["primary"]["P2-ltb-vs-rt-N1024"] == "undecided"
    assert v["primary_finished_pairs"]["P2-ltb-vs-rt-N1024"] == "29 of 40"
    assert "LTB-N1024:11" in v["primary_failed_runs"]["P2-ltb-vs-rt-N1024"]


def test_no_runs_is_an_error(tmp_path):
    assert rep.main(["--results", str(tmp_path), "--out", str(tmp_path / "o")]) == 1


def test_the_report_uses_the_round_21_rule():
    assert rep.r21.ALPHA == 0.025 and rep.r21.WORSE_AT == 1.111
    assert rep.r21.MAX_FAILED_SHARE == 0.25 and rep.r21.tilde("maj5", 0) == 1
    assert math.isclose(rep.r21.log_ratio(2, 4), math.log(0.5))


# ---- the plan


def test_the_plan_is_the_phase_then_the_report():
    assert PLAN["name"] == "server-round22b-2026-12" and PLAN["state_dir"] == "server-run22b"
    assert PLAN["then"] == "round23"  # server round 23 (test_plan23.py)
    assert PLAN["requires"] == ["plan-done:round22"]
    steps = PLAN["steps"]
    assert [(s["id"], s["type"]) for s in steps] == [("phase1bs", "phase"), ("report", "choice")]
    ph, r = steps
    assert ph["phase"] == "phase1bs" and "config_dir" not in ph and ph["per_run_mb"] == 3072
    assert (CONFIGS / "phase1bs" / "spec.json").is_file()
    assert r["argv"] == [".venv/bin/python", "tools/gomea/round22b_report.py", "--results",
                         "{results}", "--out", "{state}/round22b-report"]
    assert r["record"] == "{state}/round22b-report/verdict.json" and "timeout_s" not in r
    assert (REPO / r["argv"][1]).is_file()
    d = PLAN["description"]
    assert "(approved by the user, 2026-12-15" in d and "320 runs" in d and "about 14-35 h" in d
    assert "300,000" in d and "decided by the user on 2026-12-15" in d


def test_round22_chains_to_round22b():
    import chain

    assert load(SERVER / "plan22.json")["then"] == "round22b"
    assert chain.PLAN_FILES["round22b"] == "plan22b.json"
    assert chain.members(SERVER / "plan22b.json") == [SERVER / "plan22.json",
                                                      SERVER / "plan22b.json",
                                                      SERVER / "plan23.json"]  # round 23
    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round22b; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan22b.json")
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        assert "--plan round22b (level B for maj5" in (SERVER / script).read_text(), script


# ---- the guard and the chain (fake runners)


@pytest.fixture
def grig(tmp_path):
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan22.json", _plan("server-run22", ["p22"], "round22b"))
    r.write_plan("plan22b.json", {**_plan("server-run22b", ["p22b"]),
                                  "requires": ["plan-done:round22"]})
    for ph in ("p22", "p22b"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd22, r.sd22b = r.res / "server-run22", r.res / "server-run22b"
    yield r
    for ph in ("p22", "p22b"):
        r.release(ph)
    for sd in (r.sd22, r.sd22b):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def test_round22b_refuses_when_round22_is_not_done(grig):
    p = subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan22b.json"], cwd=grig.repo, env=grig.env(),
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 4, p.stderr
    assert "requirement 'plan-done:round22' is not met" in p.stderr
    assert "it has not started" in p.stderr
    assert grig.begun("p22b") == 0 and not (grig.sd22b / "state.json").exists()


def test_round22_chains_to_round22b_after_its_done(grig):
    r = grig.start("round22")
    assert r.returncode == 0, r.stderr
    grig.wait_begun("p22")
    assert grig.begun("p22b") == 0
    grig.release("p22")
    grig.wait_begun("p22b")
    assert (grig.sd22 / "DONE").exists()
    grig.release("p22b")
    grig.wait_done(grig.sd22b)
    assert grig.state(grig.sd22b)["steps"]["p22b"]["status"] == "done"
    start = next(e for e in grig.events(grig.sd22b) if e["event"] == "round_start")
    assert start["chained"] is True


def _pod_restart(r, sd):
    """The orchestrator of `sd` dies with its group, as in a pod restart (never this test's)."""
    d = r.pid(sd)
    assert d is not None and r.live(sd) and d["pgid"] != os.getpgrp()
    os.killpg(d["pgid"], 9)
    r.wait("the kill", lambda: not r.live(sd))


def test_autostart_of_round22_covers_round22b_and_ends_after_both(grig):
    """install_autostart.sh --plan round22: after a pod restart it resumes the first plan of the
    chain that is not DONE (round22, then round22b); with both DONE it starts nothing."""
    r = grig
    i = r.sh("install_autostart.sh", "--plan", "round22")
    assert i.returncode == 0, i.stderr
    text = (r.jupyter / "jupyter_server_config.py").read_text()
    assert "server-run22" in text and "server-run22b" in text
    assert r.start("round22").returncode == 0
    r.wait_begun("p22")
    _pod_restart(r, r.sd22)  # during round22
    r.autostart_block()
    r.wait_begun("p22", 2)
    r.release("p22")
    r.wait_begun("p22b")
    _pod_restart(r, r.sd22b)  # during round22b
    r.autostart_block()
    r.wait_begun("p22b", 2)
    assert r.begun("p22") == 2
    r.release("p22b")
    r.wait_done(r.sd22b)
    r.wait("all gone", lambda: not r.live(r.sd22) and not r.live(r.sd22b))
    n = len(r.trace())
    r.autostart_block()  # both plans are DONE: nothing starts
    import time
    time.sleep(2)
    assert len(r.trace()) == n
    assert not r.live(r.sd22) and not r.live(r.sd22b)
