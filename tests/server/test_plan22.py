"""Server round 22 (phase 1br): the plan plan22.json and the configuration of 1br, as
SERVER-ROUND22-PREREGISTRATION.md registers them.

Phase 1br: BASE-TLS-RT (the round 16 BASE-TLS argv with `--gomea-fos rt` in place of
`--gomea-fos lt-b`, nothing else changes) at 20,000 evaluations on 7 datasets and
BASE-TLS-RT-100K at 100,000 on 6 (no Dow), splits 81-90: 130 MOSES runs. Each run pairs with
BASE-TLS or BASE-TLS-100K of round 16 (../gomea-results/phase1bk/) of the same dataset, split
and budget. The plan is S0, then the phase (phase_run.sh runs the report), then it chains to
round22b (level B for maj5; test_plan22b.py). The code guard "plan-done:round21" stops a start
while round 21 is not DONE. Fake runners and
made-up summaries only: no MOSES run."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.gomea.stats import holm, wilcoxon_signed_rank

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "gomea"
SERVER = REPO / "tools" / "server"
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "server"))
sys.path.insert(0, str(SERVER))
import moses_sr_runner as runner  # noqa: E402
import phase_report  # noqa: E402
import sr_datasets  # noqa: E402
from test_plan19 import cli  # noqa: E402  (the real pymoses CLI with every check)
from test_round17_report import _put, templates  # noqa: E402, F401  (made-up summaries)

Q, R16 = CONFIGS / "phase1br", CONFIGS / "phase1bk"
PLAN = json.loads((SERVER / "plan22.json").read_text())
SPLITS = list(range(81, 91))
DS6 = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]
DS7 = ["Air", "Con", "Dow", "EnC", "EnH", "Tow", "Yac"]
MANIFESTS = ["sr.json", "sr-100K.json", "sr-Dow.json"]  # the stage-1 order of phase_run.sh
DATASETS_OF = {"sr.json": DS6, "sr-Dow.json": ["Dow"],
               "sr-100K.json": ["Tow", "Air", "Con", "EnC", "EnH", "Yac"]}
MB = {"sr.json": 5120, "sr-Dow.json": 8192, "sr-100K.json": 8192}
# arm -> (its manifest, its round 16 partner, the evaluation budget)
ARMS = {"BASE-TLS-RT": ("sr.json", "BASE-TLS", 20000),
        "BASE-TLS-RT-100K": ("sr-100K.json", "BASE-TLS-100K", 100000)}
PARTNERS = {a: p for a, (_, p, _) in ARMS.items()}
N_TRAIN = {d: json.loads((REPO / "data" / "gomea-sr" / d / "splits.json").read_text())["n_train"]
           for d in DS7}


def load(p):
    return json.loads(Path(p).read_text())


def stage1(q):
    """The stage-1 manifests of phase_run.sh: sr.json, then sr-*.json without sr-ext-*."""
    return [q / "sr.json"] + sorted(f for f in q.glob("sr-*.json")
                                    if not f.name.startswith("sr-ext-"))


def jobs_of(q):
    return [j for f in stage1(q) for j in runner.expand(load(f), Path("/o"), REPO)]


# ---- the manifests


def test_the_three_manifests_and_their_keys_are_round_16s():
    assert [f.name for f in stage1(Q)] == MANIFESTS
    assert sorted(f.name for f in Q.iterdir()) == sorted(["spec.json"] + MANIFESTS)
    assert sorted(Q.glob("*-ext-*.json")) == []
    for f in stage1(Q):
        m, p = load(f), load(R16 / f.name)
        assert m["name"] == f"phase1br-{f.stem}"  # result directories of its own
        assert m["datasets"] == DATASETS_OF[f.name] == p["datasets"], f
        assert m["splits"] == SPLITS == p["splits"]
        assert m["mem_limit_mb"] == MB[f.name] and m["wall_cap_s"] == 36000
        # every key but the name and the arms is the round 16 value
        assert {k: v for k, v in m.items() if k not in ("name", "arms")} == {
            k: v for k, v in p.items() if k not in ("name", "arms")}
    assert set(SPLITS) <= set(sr_datasets.SEEDS)


def test_each_manifest_has_one_arm_and_dow_has_no_100k_arm():
    assert list(load(Q / "sr.json")["arms"]) == ["BASE-TLS-RT"]
    assert list(load(Q / "sr-Dow.json")["arms"]) == ["BASE-TLS-RT"]
    assert list(load(Q / "sr-100K.json")["arms"]) == ["BASE-TLS-RT-100K"]


@pytest.mark.parametrize("name", MANIFESTS)
def test_the_rt_argv_differs_from_base_tls_only_in_the_fos_value(name):
    m, p = load(Q / name), load(R16 / name)
    for a, s in m["arms"].items():
        base = p["arms"][PARTNERS[a]]
        assert set(s) == {"binary", "budget", "argv"}  # no seed block
        assert s["binary"] == base["binary"] and s["budget"] == base["budget"]
        assert s["budget"] == {"evals": ARMS[a][2]}
        assert len(s["argv"]) == len(base["argv"])
        pairs = enumerate(zip(base["argv"], s["argv"], strict=True))
        diff = [(i, x, y) for i, (x, y) in pairs if x != y]
        assert len(diff) == 1
        i, old, new = diff[0]
        assert (base["argv"][i - 1], old, new) == ("--gomea-fos", "lt-b", "rt")


def test_130_jobs_with_the_splits_and_seeds_of_the_partners():
    jobs = jobs_of(Q)
    assert len(jobs) == 130 and len({j["run_id"] for j in jobs}) == 130
    assert len({j["run_dir"] for j in jobs}) == 130
    counts = {}
    for j in jobs:
        counts[j["arm"]] = counts.get(j["arm"], 0) + 1
    assert counts == {"BASE-TLS-RT": 70, "BASE-TLS-RT-100K": 60}
    r16 = {(j["arm"], j["task"], j["seed"]): j for j in jobs_of(R16)}
    keep = ("seed", "task", "budget", "split_dir", "wall_cap_s", "mem_limit_mb",
            "clip_test_nmse", "plain_nmse", "anytime", "seed_spec", "binary")
    for j in jobs:
        p = r16[(PARTNERS[j["arm"]], j["task"], j["seed"])]
        assert {k: j[k] for k in keep} == {k: p[k] for k in keep}, j["run_id"]
        assert j["seed"] in SPLITS and j["split_dir"].endswith(f"/s{j['seed']}")
    assert {(j["task"], j["seed"]) for j in jobs if j["arm"] == "BASE-TLS-RT"} == {
        (d, s) for d in DS7 for s in SPLITS}
    assert {(j["task"], j["seed"]) for j in jobs if j["arm"] == "BASE-TLS-RT-100K"} == {
        (d, s) for d in DS6 for s in SPLITS}


def test_the_runner_starts_the_tow_100k_jobs_first():
    jobs = runner.expand(load(Q / "sr-100K.json"), Path("/o"), REPO)
    assert [j["task"] for j in jobs[:10]] == ["Tow"] * 10


@pytest.mark.parametrize("arm", list(ARMS))
def test_every_command_line_parses_with_the_real_cli(arm, tmp_path):
    """The command line of each arm, as the runner builds it, passes every check of the real
    pymoses CLI; the FOS is rt and the rest is BASE-TLS."""
    name, _, budget = ARMS[arm]
    argv = load(Q / name)["arms"][arm]["argv"]
    for d in DATASETS_OF[name]:
        job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": budget},
               "argv": argv}
        out = runner.moses_argv(job, tmp_path, N_TRAIN[d])
        assert out[out.index("-m") + 1] == str(budget)
        assert out[-2:] == ["--gomea-log", str(tmp_path / "events.jsonl")]
        pp, ns = cli(out[1:])
        gp = pp.gomea_params
        assert ns.max_evals == budget and pp.linear_scaling == "terms"
        assert ns.opt_algo == "gomea" and gp.fos == "rt" and gp.dynamic()
        assert gp.const_opt == "none" and gp.accept_complexity_ratio == 0.125
        assert gp.deme_store == "accepted" and gp.trace is True and gp.contin == "copy"
        assert gp.max_evals_per_deme is None and gp.deme_share == 0


# ---- the spec


def test_the_families_of_the_preregistration():
    s = load(Q / "spec.json")
    assert s["phase"] == "1br" and s["primary"] == [] and s["extend"] is False
    assert s["metrics"] == {d: "test_nmse" for d in DS7}
    assert s["pooled_problems"] == DS6  # Dow is out of every verdict
    assert s["partners"] == {"dirs": [f"../gomea-results/phase1bk/phase1bk-{n}"
                                      for n in ("sr", "sr-100K", "sr-Dow")],
                             "pairs": PARTNERS}
    assert s["anytime_ratios"] == PARTNERS
    assert s["deme_table"] is s["size_terms"] is s["run_table"] is True
    fam = {f["name"]: f for f in s["contrast_families"]}
    assert [(f["name"], f["role"]) for f in s["contrast_families"]] == [
        ("P", "primary"), ("S", "secondary"), ("D", "descriptive"), ("DD", "descriptive")]
    p = [["BASE-TLS-RT", "BASE-TLS", "test_nmse"],
         ["BASE-TLS-RT-100K", "BASE-TLS-100K", "test_nmse"]]
    gain = ["BASE-TLS-RT-100K", "BASE-TLS-100K", "BASE-TLS-RT", "BASE-TLS", "test_nmse"]
    assert [c[1:] for c in fam["P"]["contrasts"]] == p
    assert sorted(tuple(c[1:]) for c in fam["S"]["contrasts"]) == sorted(
        [(a, b, m) for a, b, _ in p for m in ("train_nmse", "program_size", "cpu_s")]
        + [tuple(gain)])
    assert fam["D"]["per_dataset"] is True and "problems" not in fam["D"]
    assert [c[1:] for c in fam["D"]["contrasts"]] == p + [gain]
    assert fam["DD"]["problems"] == ["Dow"] and fam["DD"]["per_dataset"] is True
    assert [c[1:] for c in fam["DD"]["contrasts"]] == [p[0]]
    for f in ("P", "S"):  # the contrast names of a family are unique
        names = [c[0] for c in fam[f]["contrasts"]]
        assert len(names) == len(set(names)), f


def test_holm_families_at_60_pairs():
    """With 60 pooled pairs each family that gives verdicts (2 and 7) can give one."""
    p60 = wilcoxon_signed_rank([float(i + 1) for i in range(60)])[1]
    s = load(Q / "spec.json")
    sizes = [len(f["contrasts"]) for f in s["contrast_families"] if f["role"] != "descriptive"]
    assert sizes == [2, 7]
    for n in sizes:
        assert holm([p60] * n)[0] < phase_report.ALPHA


FACTOR = {"BASE-TLS": 1.0, "BASE-TLS-100K": 0.8, "BASE-TLS-RT": 1.02, "BASE-TLS-RT-100K": 0.7,
          "TLS-RV": 0.5, "TLS-RV-100K": 0.5}


def _summary(tpl, arm, d, k):
    import copy

    s = copy.deepcopy(tpl["gomea"])
    f = FACTOR[arm] * (1 + k / 100 + DS7.index(d) / 50) * (1 + (k % 3) / 7)
    if d == "Dow" and arm.startswith("BASE-TLS-RT"):
        f *= 1000.0  # a pooled family that took Dow would show it
    s.update(run_id=f"{d}__{arm}__s{k}", task=d, arm=arm, seed=k)
    for m in ("train_nmse", "val_nmse", "test_nmse", "test_nmse_clipped", "first_train_nmse",
              "first_test_nmse"):
        s[m] = s[m] * f
    s["cpu_s"] = 100.0 * f
    for pt in s["anytime"]:
        if pt["best_train_nmse"] is not None:
            pt["best_train_nmse"] *= f
    return s


def test_the_report_runs_on_made_up_runs_with_the_round_16_partners(tmp_path, templates):  # noqa: F811
    """phase_report.py with the spec of 1br on made-up summaries (no MOSES run): the families,
    60 pooled pairs, Dow out of the pooled families, and the 130 partners found."""
    import csv

    res = tmp_path / "res"
    own = []
    for f in stage1(Q):
        m = load(f)
        od = res / "phase1br" / m["name"]
        own.append(str(od))
        for a in m["arms"]:
            for d in m["datasets"]:
                for k in m["splits"]:
                    _put(od, _summary(templates, a, d, k))
    r16 = {"sr": (DS6, ["BASE-TLS", "TLS-RV"]), "sr-100K": (DS6, ["BASE-TLS-100K", "TLS-RV-100K"]),
           "sr-Dow": (["Dow"], ["BASE-TLS", "BASE-TLS-100K"])}
    dirs = []
    for n, (dsets, arms) in r16.items():
        rd = res / "phase1bk" / f"phase1bk-{n}"
        dirs.append(str(rd))
        for d in dsets:
            for a in arms:
                for k in SPLITS:
                    _put(rd, _summary(templates, a, d, k))
    spec = load(Q / "spec.json")
    spec["partners"]["dirs"] = dirs
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    out = tmp_path / "out"
    assert phase_report.main(["--stage", "1", str(sp), str(out), ",".join(own)]) == 0
    rows = list(csv.DictReader((out / "contrasts.csv").open()))
    by = {}
    for r in rows:
        by.setdefault(r["holm_family"], []).append(r)
    assert {k: len(v) for k, v in by.items()} == {"P": 2, "S": 7, "D": 18, "DD": 1}
    for k in ("P", "S"):
        assert all(r["problem"] == "pooled" and r["pairs"] == "60" for r in by[k]), k
    assert {r["problem"] for r in by["D"]} == set(DS6)
    assert [r["problem"] for r in by["DD"]] == ["Dow"]
    assert {r["verdict"] for r in by["D"] + by["DD"]} == {"descriptive"}
    p = {r["contrast"]: r for r in by["P"]}
    assert p["rt100k-vs-basetls100k"]["verdict"] == "A better"  # 0.7 / 0.8
    assert p["rt-vs-basetls"]["verdict"] == "tie"  # 1.02: inside the 10 % band
    agg = {(r["problem"], r["arm"]) for r in csv.DictReader((out / "aggregate.csv").open())}
    assert {a for _, a in agg} == set(ARMS) | set(PARTNERS.values())
    assert ("Dow", "BASE-TLS-100K") not in agg  # round 16 ran it, round 22 does not pair it
    assert load(out / "partners.json") == {"expected": 130, "found": 130, "missing": 0,
                                           "not_ok": 0, "missing_runs": []}


# ---- the plan


def test_the_plan_is_s0_then_the_phase_with_the_partner_requirements():
    assert PLAN["name"] == "server-round22-2026-12" and PLAN["state_dir"] == "server-run22"
    assert PLAN["then"] == "round22b"
    assert PLAN["requires"] == ["plan-done:round21"]
    steps = PLAN["steps"]
    assert [(s["id"], s["type"]) for s in steps] == [("S0", "check"), ("phase1br", "phase")]
    assert steps[0]["pytest"] == {} and steps[0]["repro"] == {}
    a = steps[1]
    assert a["phase"] == "phase1br" and "config_dir" not in a
    assert not a.get("pilot") and not a.get("set_commit_in")
    assert a["requires"] == [
        f"datasets:{','.join(DS7)}:81-90",
        f"summaries:phase1bk/phase1bk-sr:BASE-TLS:{','.join(DS6)}:81-90",
        f"summaries:phase1bk/phase1bk-sr-100K:BASE-TLS-100K:{','.join(DS6)}:81-90",
        "summaries:phase1bk/phase1bk-sr-Dow:BASE-TLS:Dow:81-90"]
    assert a["per_run_mb"] == 5120
    assert a["manifest_per_run_mb"] == {"sr-100K.json": 8192, "sr-Dow.json": 8192}
    for f in stage1(Q):
        assert a["manifest_per_run_mb"].get(f.name, a["per_run_mb"]) == load(f)["mem_limit_mb"]
    d = PLAN["description"]
    assert "(approved by the user, 2026-12-15" in d
    assert "130 MOSES runs" in d and "about 140 CPU-h" in d


def test_the_partner_requirements_cover_the_130_partner_runs():
    n = 0
    for req in PLAN["steps"][1]["requires"][1:]:
        _, rel, arm, names, span = req.split(":")
        lo, hi = (int(x) for x in span.split("-"))
        n += len(names.split(",")) * (hi - lo + 1)
        m = load(R16 / f"{rel.split('/')[1].replace('phase1bk-', '')}.json")
        assert arm in m["arms"] and set(names.split(",")) <= set(m["datasets"])
    assert n == 130


def test_the_round_16_partner_argv_of_the_100k_list_is_base_tls():
    """The 20,000 and the 100,000 partner arms have the same argv (only the budget differs)."""
    assert load(R16 / "sr.json")["arms"]["BASE-TLS"]["argv"] == load(
        R16 / "sr-100K.json")["arms"]["BASE-TLS-100K"]["argv"] == load(
        R16 / "sr-Dow.json")["arms"]["BASE-TLS"]["argv"]


def test_only_round22_chains_to_round22b_and_no_plan_chains_to_round22():
    for f in SERVER.glob("plan*.json"):
        assert load(f).get("then") != "round22", f
        if f.name != "plan22.json":
            assert load(f).get("then") != "round22b", f
    assert load(SERVER / "plan22b.json")["then"] == "round23"  # server round 23


def test_round_21_keeps_its_own_guard():
    """plan-done:round21 covers the round 20 chain: round 21 itself needs round20c DONE."""
    assert load(SERVER / "plan21.json")["requires"] == ["plan-done:round20c"]


def test_the_plan_name_resolves_and_the_help_texts_name_it():
    import chain

    r = subprocess.run(["bash", "-c", 'source tools/server/_common.sh --plan round22; '
                        'echo "$PLAN"'], cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / "plan22.json")
    assert chain.PLAN_FILES["round22"] == "plan22.json"
    assert [f.name for f in chain.forward(SERVER / "plan22.json")] == [
        "plan22.json", "plan22b.json", "plan23.json"]  # round 23 follows round 22b
    for script in ("_common.sh", "start.sh", "stop.sh", "status.sh", "install_autostart.sh"):
        text = (SERVER / script).read_text()
        assert "round20b|round20c|FILE" in text, script
        assert "--plan round22 (server round 22: start it only after round21 is DONE" in text, \
            script


# ---- the code guard: round 22 starts only after round 21 is DONE (fake runners)


@pytest.fixture
def grig(tmp_path):
    """The chain rig of test_chain.py with a fake round21 (phase p21) and a fake round22
    (phase p22) that requires round21 DONE."""
    from test_chain import Rig, _plan

    r = Rig(tmp_path)
    r.write_plan("plan21.json", _plan("server-run21", ["p21"]))
    r.write_plan("plan22.json", {**_plan("server-run22", ["p22"]),
                                 "requires": ["plan-done:round21"]})
    for ph in ("p21", "p22"):
        d = r.repo / "configs" / "gomea" / ph
        d.mkdir(parents=True)
        (d / "spec.json").write_text("{}")
    r.sd21, r.sd22 = r.res / "server-run21", r.res / "server-run22"
    yield r
    for ph in ("p21", "p22"):
        r.release(ph)
    for sd in (r.sd21, r.sd22):
        d = r.pid(sd)
        if d is not None and d["pgid"] != os.getpgrp():  # never the group of this test
            try:
                os.killpg(d["pgid"], 9)
            except OSError:
                pass
    r.cleanup()


def _orch22(r):
    return subprocess.run([".venv/bin/python", "tools/server/orchestrate.py", "--plan",
                           "tools/server/plan22.json"], cwd=r.repo, env=r.env(),
                          capture_output=True, text=True, timeout=60)


def _refused(r, p, why):
    assert p.returncode == 4, p.stderr
    assert "not starting plan plan22.json: requirement 'plan-done:round21' is not met" in p.stderr
    assert why in p.stderr and "No step ran" in p.stderr
    assert r.begun("p22") == 0
    assert not (r.sd22 / "state.json").exists() and not (r.sd22 / "events.jsonl").exists()
    assert not (r.sd22 / "DONE").exists() and not (r.sd22 / "chain.lock").exists()


def test_round22_refuses_when_round21_has_no_state(grig):
    _refused(grig, _orch22(grig), "it has not started")


def test_round22_refuses_when_round21_stopped_before_done(grig):
    grig.sd21.mkdir(parents=True)
    (grig.sd21 / "state.json").write_text(json.dumps({"steps": {"p21": {"status": "running"}}}))
    _refused(grig, _orch22(grig), "it stopped before its end")


def test_round22_refuses_while_round21_runs(grig):
    r = grig.start("round21")
    assert r.returncode == 0, r.stderr
    grig.wait_begun("p21")
    _refused(grig, _orch22(grig), "it runs now")
    grig.release("p21")
    grig.wait_done(grig.sd21)


def test_round22_runs_when_round21_is_done(grig):
    grig.sd21.mkdir(parents=True)
    (grig.sd21 / "DONE").write_text("2026-12-20T00:00:00Z\n")
    r = grig.start("round22")
    assert r.returncode == 0, r.stderr
    grig.wait_begun("p22")
    grig.release("p22")
    grig.wait_done(grig.sd22)
    assert grig.begun("p22") == 1
    assert grig.state(grig.sd22)["steps"]["p22"]["status"] == "done"
