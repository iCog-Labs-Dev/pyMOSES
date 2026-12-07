"""Server round 18: the plans (plan18.json, plan18b.json and their smoke plans) and the
configuration of 1bm and 1bm-b, as SERVER-ROUND18-PREREGISTRATION.md (with amendment A1) registers
them.

Part A, 1bm (plan18): HC-TLS-PEN (the HC-TLS flags of round 17 with the complexity penalty of
BASE-TLS: `-a hc-capped` with no deme cap and `--gomea-accept-complexity-ratio 0.125`) at 20,000
and at 100,000 evaluations per run, no time limit, on the 7 datasets of rounds 16 and 17 (Dow at
20,000 only), splits 81-90: 130 MOSES runs. Each run pairs with BASE-TLS of round 16
(../gomea-results/phase1bk/) and HC-TLS of round 17 (../gomea-results/phase1bl/) of the same
dataset, split and budget (the spec key "partners" with a list of two partner arms); the step
needs their 260 summaries (the requirement kind "summaries:").

Part B, 1bm-b (plan18b, amendment A1): BASE-TLS-ALL (the round 16 BASE-TLS argv with
`--gomea-deme-store all`) at the same budgets, datasets and splits: 130 MOSES runs. Each run pairs
with BASE-TLS of round 16 and HC-TLS-PEN of Part A (../gomea-results/phase1bm/); the step needs
their 260 summaries. Part B has its own config set, spec, report folder and families.

The chain is split by arm (amendment A1): round18 (plan18.json) runs S0 and Part A, then round18b
(plan18b.json) runs Part B. round18b has no S0. The smoke plans chain in the same way, on OLD
splits 1 and 2 (never 81-90). smoke18 first runs the partners in miniature, smoke18-1bk (BASE-TLS
of round 16) and smoke18-1bl (HC-TLS of round 17), so the smoke needs no results of rounds 16 and
17. The design is in tests/gomea/round18_design.py."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from benchmarks.gomea.stats import holm, wilcoxon_signed_rank

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "gomea"
SERVER = REPO / "tools" / "server"
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "gomea"))
sys.path.insert(0, str(SERVER))
import moses_sr_runner as runner  # noqa: E402
import phase_report  # noqa: E402
import round18_design as design  # noqa: E402
import sr_datasets  # noqa: E402

D7, D6 = ",".join(design.DS7), ",".join(design.DS6)
# each config set: (part, real phase it mirrors, splits)
SETS = {"phase1bm": ("A", design.SPLITS), "server-smoke18-1bm": ("A", design.SMOKE_SPLITS),
        "phase1bm-b": ("B", design.SPLITS), "server-smoke18-1bm-b": ("B", design.SMOKE_SPLITS)}
ARMS_OF = {"A": design.ARMS, "B": design.ARMS_B}
MB_OF = {"A": design.MB, "B": design.MB_B}
WALL_OF = {"A": design.WALL_CAP_S, "B": design.WALL_CAP_S_B}
KEY_OF = {"A": "hc_anytime", "B": "anytime"}
PARTNERS_OF = {"A": design.PARTNERS, "B": design.PARTNERS_B}
SMOKE_BUDGET = {20000: 1000, 100000: 2000}
N_TRAIN = {d: json.loads((REPO / "data" / "gomea-sr" / d / "splits.json").read_text())["n_train"]
           for d in design.DS7}


def load(path):
    return json.loads(path.read_text())


def stage1(q):
    """The stage-1 manifests of phase_run.sh: sr.json, then sr-*.json without sr-ext-*."""
    return [q / "sr.json"] + sorted(f for f in q.glob("sr-*.json")
                                    if not f.name.startswith("sr-ext-"))


def runs(ms):
    """{(dataset, split): [arm, ...]} over the manifests `ms`; no (dataset, split, arm) twice."""
    out = {}
    for f in ms:
        m = load(f)
        for d in m["datasets"]:
            for s in m["splits"]:
                for a in m["arms"]:
                    assert a not in out.get((d, s), []), (f, d, s, a)
                    out.setdefault((d, s), []).append(a)
    return out


def partners(phase: str, arms: tuple, span: str) -> list[str]:
    return [f"summaries:{phase}/{phase}-sr:{arms[0]}:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-100K:{arms[1]}:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-Dow:{arms[0]}:Dow:{span}"]


BASE, HCTLS, PEN = ("BASE-TLS", "BASE-TLS-100K"), ("HC-TLS", "HC-TLS-100K"), (
    "HC-TLS-PEN", "HC-TLS-PEN-100K")
REQUIRES_A = [f"datasets:{D7}:81-90"] + partners("phase1bk", BASE, "81-90") + partners(
    "phase1bl", HCTLS, "81-90")
REQUIRES_B = [f"datasets:{D7}:81-90"] + partners("phase1bk", BASE, "81-90") + partners(
    "phase1bm", PEN, "81-90")
SMOKE_REQUIRES_A = [f"datasets:{D7}:1-2"] + partners("server-smoke18-1bk", BASE, "1-2") + \
    partners("server-smoke18-1bl", HCTLS, "1-2")
SMOKE_REQUIRES_B = [f"datasets:{D7}:1-2"] + partners("server-smoke18-1bk", BASE, "1-2") + \
    partners("server-smoke18-1bm", PEN, "1-2")
MEM_A = (4096, {"sr-Dow.json": 8192, "sr-100K.json": 6553})  # round 17's limits
MEM_B = (5120, {"sr-100K.json": 8192, "sr-Dow.json": 8192})  # round 16's BASE-TLS limits


def cli(argv):
    """Parse `argv` (without the program name) as `moses_exec` does, with every check of
    `problem_params.parse_options`, and return the parameters (as test_plan17.cli)."""
    import argparse

    from pymoses.moses.main.demo_problems import register_demo_problems
    from pymoses.moses.main.moses_exec import _add_demo_options
    from pymoses.moses.main.problem import problem_manager
    from pymoses.moses.main.problem_params import problem_params
    from pymoses.moses.main.table_problems import ip_problem_params, register_table_problems

    pmr = problem_manager()
    ippp = ip_problem_params()
    tpp = register_table_problems(pmr, ippp)
    register_demo_problems(pmr)
    pp = problem_params()
    p = argparse.ArgumentParser(prog="moses", add_help=False)
    p.add_argument("-h", "--help", dest="help", action="store_true", default=False)
    pp.add_options(p)
    tpp.add_options(p)
    ippp.add_options(p)
    _add_demo_options(p)
    pp.add_gomea_options(p)
    ns = p.parse_args([str(x) for x in argv])
    pp.parse_options(ns)
    tpp.parse_options(ns)
    ippp.parse_options(ns)
    return pp, ns


def run_argv(job, run_dir, n_train):
    """The command line `moses_sr_runner._run_one` gives MOSES (without the program name)."""
    argv = runner.moses_argv(job, run_dir, n_train)
    if runner._const_opt(job["argv"]) == "polish" or runner._const_opt_guard(job["argv"]) == "val":
        argv += ["--const-opt-val", str(run_dir / "val_scaled.csv")]
    return argv[1:]


# ---- the arms


@pytest.mark.parametrize("prefix", list(SETS))
def test_arm_flags_match_the_preregistration(prefix):
    part = SETS[prefix][0]
    q = CONFIGS / prefix
    assert [f.name for f in stage1(q)] == design.MANIFESTS
    for f in stage1(q):
        m = load(f)
        assert list(m["arms"]) == design.arms_of(f.name, ARMS_OF[part]), f
        for a, s in m["arms"].items():
            assert set(s) == {"binary", "budget", "argv"}, (f, a)  # no seed block
            assert s["argv"] == ARMS_OF[part][a][0] and s["binary"] == ".venv/bin/moses", (f, a)


def test_hc_tls_pen_is_hc_tls_with_the_penalty_of_base_tls_and_no_cap():
    """"Arm": the HC-TLS argv of round 17 with -a hc-capped and the acceptance ratio of BASE-TLS
    (round 16), and no --gomea-max-evals-per-deme or --gomea-deme-share (no deme cap)."""
    tls = load(CONFIGS / "phase1bl" / "sr.json")["arms"]["HC-TLS"]["argv"]
    base = load(CONFIGS / "phase1bk" / "sr.json")["arms"]["BASE-TLS"]["argv"]
    pen = design.HC_TLS_PEN_ARGV
    ratio = base[base.index("--gomea-accept-complexity-ratio") + 1]
    assert tls == design.HC_TLS_ARGV and ratio == "0.125"
    assert pen == ["-a", "hc-capped", *tls[2:], "--gomea-accept-complexity-ratio", ratio]
    assert runner._opt_algo(pen) == "hc-capped"
    assert not any(t.startswith(("--gomea-max-evals-per-deme", "--gomea-deme-share",
                                 "--max-time")) for t in pen)
    for a, (argv, budget) in design.ARMS.items():
        assert argv == pen and budget == (100000 if a.endswith("-100K") else 20000)


def test_base_tls_all_is_base_tls_with_the_deme_store_all():
    """Amendment A1: the round 16 BASE-TLS argv with --gomea-deme-store all in place of
    --gomea-deme-store accepted; --gomea-trace 1 kept; nothing else changes."""
    for n, arm in (("sr.json", "BASE-TLS"), ("sr-100K.json", "BASE-TLS-100K"),
                   ("sr-Dow.json", "BASE-TLS")):
        base = load(CONFIGS / "phase1bk" / n)["arms"][arm]["argv"]
        assert base == design.BASE_TLS_ARGV, n
    allv, base = design.BASE_TLS_ALL_ARGV, design.BASE_TLS_ARGV
    diff = [(a, b) for a, b in zip(base, allv, strict=True) if a != b]
    assert diff == [("accepted", "all")]
    assert allv[allv.index("--gomea-deme-store") + 1] == "all"
    assert allv[allv.index("--gomea-trace") + 1] == "1"
    for a, (argv, budget) in design.ARMS_B.items():
        assert argv == allv and budget == (100000 if a.endswith("-100K") else 20000)


@pytest.mark.parametrize("prefix", list(SETS))
def test_every_manifest_has_the_keys_of_its_part(prefix):
    """clip_test_nmse and plain_nmse (round 16); Part A: hc_anytime (the HC progress curves at
    deme resolution, -a hc-capped since this round); Part B: anytime (the GOMEA trace curves of
    round 16)."""
    part = SETS[prefix][0]
    for f in stage1(CONFIGS / prefix):
        m = load(f)
        assert m["clip_test_nmse"] is True and m["plain_nmse"] is True
        assert m[KEY_OF[part]] is True and KEY_OF["B" if part == "A" else "A"] not in m
        jobs = runner.expand(m, Path("/o"), REPO)
        assert jobs and all(runner._wants_hc_anytime(j) == (part == "A") for j in jobs)
        assert all(runner._wants_anytime(j) == (part == "B") for j in jobs)


@pytest.mark.parametrize("part", ["A", "B"])
def test_budget_is_evaluations_with_no_time_limit(part):
    for f in stage1(CONFIGS / ("phase1bm" if part == "A" else "phase1bm-b")):
        m = load(f)
        assert m["wall_cap_s"] == WALL_OF[part][f.name], f
        assert m["datasets_dir"] == "../gomea-results/phase1f/datasets"
        for a, s in m["arms"].items():
            assert s["budget"] == {"evals": ARMS_OF[part][a][1]}, (f, a)
    # amendment A2: 86,400 s for the 100,000 list (it was 72,000 s)
    assert WALL_OF[part] == {"sr.json": 36000, "sr-Dow.json": 36000, "sr-100K.json": 86400}


@pytest.mark.parametrize("arm", list(design.ARMS) + list(design.ARMS_B))
def test_every_command_line_parses_with_the_real_cli(arm, tmp_path):
    """The command line of each arm on each dataset, as the runner builds it, passes every check
    of the real pymoses CLI and gives the options of the pre-registration."""
    argv, budget = {**design.ARMS, **design.ARMS_B}[arm]
    for d in design.DS7:
        job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": budget},
               "argv": argv}
        pp, ns = cli(run_argv(job, tmp_path, N_TRAIN[d]))
        gp = pp.gomea_params
        assert ns.max_evals == budget and pp.linear_scaling == "terms"
        assert gp.const_opt == "none" and ns.const_opt_val == ""
        assert gp.accept_complexity_ratio == 0.125
        assert gp.max_evals_per_deme is None and gp.deme_share == 0  # no deme cap
        assert pp.meta_params.exemplar_selection == "boltzmann"
        if arm in design.ARMS:
            assert ns.opt_algo == "hc-capped"
        else:
            assert ns.opt_algo == "gomea" and gp.fos == "lt-b" and gp.dynamic()
            assert gp.deme_store == "all" and ns.gomea_trace == 1 and gp.trace is True


@pytest.mark.parametrize("arm", list(design.ARMS) + list(design.ARMS_B))
def test_the_runner_gives_base_tls_all_its_log_and_hc_tls_pen_none(arm, tmp_path):
    """events_argv: -a gomea gets --gomea-log (its "end" events and trace); -a hc-capped gets
    none (its progress comes from the expansion hook)."""
    argv, budget = {**design.ARMS, **design.ARMS_B}[arm]
    job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": budget}, "argv": argv}
    out = runner.moses_argv(job, tmp_path, 100)
    i = out.index("-m")
    assert out[i + 1] == str(budget)
    if arm in design.ARMS:
        assert out[i + 2:] == argv
    else:
        assert out[i + 2:] == argv + ["--gomea-log", str(tmp_path / "events.jsonl")]


# ---- datasets, splits, memory


@pytest.mark.parametrize("prefix", ["phase1bm", "phase1bm-b"])
def test_datasets_splits_and_no_extension(prefix):
    part = SETS[prefix][0]
    q = CONFIGS / prefix
    arms = ARMS_OF[part]
    want = {(d, s): [a for a in arms if d != "Dow" or not a.endswith("-100K")]
            for d in design.DS7 for s in design.SPLITS}
    got = runs(stage1(q))
    assert set(got) == set(want) and all(sorted(got[k]) == sorted(want[k]) for k in want)
    assert sorted(q.glob("*-ext-*.json")) == []
    assert sorted(f.name for f in q.iterdir()) == ["spec.json"] + sorted(design.MANIFESTS)
    for f in stage1(q):
        m = load(f)
        assert m["datasets"] == design.DATASETS_OF[f.name], f
        assert m["name"] == f"{prefix}-{f.stem}"  # a result directory of its own
        assert m["splits"] == design.SPLITS
    assert set(design.SPLITS) <= set(sr_datasets.SEEDS)


def test_each_run_has_its_partners_in_the_configs_of_the_partner_rounds():
    """Part A: BASE-TLS in round 16 and HC-TLS in round 17; Part B: BASE-TLS in round 16 and
    HC-TLS-PEN in Part A; the same dataset, split and budget."""
    r16 = runs(stage1(CONFIGS / "phase1bk"))
    r17 = runs(stage1(CONFIGS / "phase1bl"))
    ra = runs(stage1(CONFIGS / "phase1bm"))
    for (d, s), arms in ra.items():
        for a in arms:
            p16, p17 = design.PARTNERS[a]
            assert p16 in r16[(d, s)] and p17 in r17[(d, s)], (d, s, a)
    for (d, s), arms in runs(stage1(CONFIGS / "phase1bm-b")).items():
        for a in arms:
            p16, pa = design.PARTNERS_B[a]
            assert p16 in r16[(d, s)] and pa in ra[(d, s)], (d, s, a)


@pytest.mark.parametrize("prefix", ["phase1bm", "phase1bm-b"])
def test_run_count(prefix):
    arms = ARMS_OF[SETS[prefix][0]]
    jobs = [j for f in stage1(CONFIGS / prefix) for j in runner.expand(load(f), Path("/o"), REPO)]
    assert len(jobs) == 130 and len({j["run_id"] for j in jobs}) == 130
    assert len({j["run_dir"] for j in jobs}) == 130
    counts = {}
    for j in jobs:
        counts[j["arm"]] = counts.get(j["arm"], 0) + 1
    assert counts == {a: 70 if b == 20000 else 60 for a, (_, b) in arms.items()}


@pytest.mark.parametrize("prefix", list(SETS))
def test_memory_limits(prefix):
    mb = MB_OF[SETS[prefix][0]]
    for f in stage1(CONFIGS / prefix):
        assert load(f)["mem_limit_mb"] == mb[f.name], f


@pytest.mark.parametrize("prefix", ["phase1bm", "phase1bm-b"])
def test_the_runner_starts_the_tow_100k_jobs_first(prefix):
    jobs = runner.expand(load(CONFIGS / prefix / "sr-100K.json"), Path("/o"), REPO)
    assert [j["task"] for j in jobs[:10]] == ["Tow"] * 10


# ---- the specs (test_round18_report.py checks the reports)


def test_the_specs_are_the_design():
    assert load(CONFIGS / "phase1bm" / "spec.json") == design.spec("1bm",
                                                                   design.REAL_PARTNER_DIRS)
    assert load(CONFIGS / "server-smoke18-1bm" / "spec.json") == design.spec(
        "smoke18-1bm", design.SMOKE_PARTNER_DIRS)
    assert load(CONFIGS / "phase1bm-b" / "spec.json") == design.spec_b(
        "1bm-b", design.REAL_PARTNER_DIRS_B)
    assert load(CONFIGS / "server-smoke18-1bm-b" / "spec.json") == design.spec_b(
        "smoke18-1bm-b", design.SMOKE_PARTNER_DIRS_B)


def test_the_families_of_the_preregistration():
    a = {f["name"]: f for f in load(CONFIGS / "phase1bm" / "spec.json")["contrast_families"]}
    assert [c[1:] for c in a["P"]["contrasts"]] == [
        ["BASE-TLS", "HC-TLS-PEN", "test_nmse"], ["BASE-TLS-100K", "HC-TLS-PEN-100K", "test_nmse"],
        ["BASE-TLS", "HC-TLS-PEN", "program_size"],
        ["BASE-TLS-100K", "HC-TLS-PEN-100K", "program_size"]]
    assert sorted(tuple(c[1:]) for c in a["S"]["contrasts"]) == sorted(
        [(x, y, m) for x, y in (("HC-TLS-PEN", "HC-TLS"), ("HC-TLS-PEN-100K", "HC-TLS-100K"))
         for m in ("test_nmse", "program_size", "cpu_s")]
        + [(x, y, m) for x, y in (("BASE-TLS", "HC-TLS-PEN"), ("BASE-TLS-100K", "HC-TLS-PEN-100K"))
           for m in ("train_nmse", "cpu_s")])
    b = {f["name"]: f for f in load(CONFIGS / "phase1bm-b" / "spec.json")["contrast_families"]}
    assert [c[1:] for c in b["BP"]["contrasts"]] == [
        [x, y, m] for x, y in (("BASE-TLS-ALL", "BASE-TLS"), ("BASE-TLS-ALL-100K", "BASE-TLS-100K"))
        for m in ("test_nmse", "program_size", "cpu_s")]
    assert sorted(tuple(c[1:]) for c in b["BS"]["contrasts"]) == sorted(
        [(x, y, m) for x, y in (("HC-TLS-PEN", "BASE-TLS-ALL"),
                                ("HC-TLS-PEN-100K", "BASE-TLS-ALL-100K"))
         for m in ("test_nmse", "program_size", "cpu_s")]
        + [("BASE-TLS-ALL", "BASE-TLS", "train_nmse"),
           ("BASE-TLS-ALL-100K", "BASE-TLS-100K", "train_nmse")])
    for fam, prim in ((a, "P"), (b, "BP")):
        d = [f for f in fam.values() if f["role"] == "descriptive"]
        assert [f["per_dataset"] for f in d] == [True, True]
        assert d[0]["contrasts"] == fam[prim]["contrasts"] and d[1]["problems"] == ["Dow"]
        assert all(c[1:3] in ([x[1], x[2]] for x in fam[prim]["contrasts"]
                              + list(fam["S" if prim == "P" else "BS"]["contrasts"]))
                   for c in d[1]["contrasts"])


@pytest.mark.parametrize("prefix", ["phase1bm", "phase1bm-b"])
def test_holm_families_at_60_pairs(prefix):
    """With 60 pooled pairs each family that gives verdicts (4 and 10; 6 and 8) can give one."""
    p60 = wilcoxon_signed_rank([float(i + 1) for i in range(60)])[1]
    s = load(CONFIGS / prefix / "spec.json")
    sizes = [len(f["contrasts"]) for f in s["contrast_families"] if f["role"] != "descriptive"]
    assert sizes == ([4, 10] if prefix == "phase1bm" else [6, 8])
    for f in s["contrast_families"]:
        if f["role"] != "descriptive":
            assert holm([p60] * len(f["contrasts"]))[0] < phase_report.ALPHA, f["name"]


# ---- the plans


def _memory_keys_match_the_manifests(step, q, mem):
    assert step["per_run_mb"] == mem[0] and step["manifest_per_run_mb"] == mem[1]
    for f in stage1(q):
        assert step["manifest_per_run_mb"].get(f.name, step["per_run_mb"]) == load(f)[
            "mem_limit_mb"], f
    assert all((q / n).exists() for n in step["manifest_per_run_mb"])


@pytest.mark.parametrize("plan, name, state_dir, sid, prefix, then, requires", [
    ("plan18.json", "server-round18-2026-12", "server-run18", "phase1bm", "phase1bm",
     "round18b", REQUIRES_A),
    ("plan18-smoke.json", "server-round18-smoke", "server-run18-smoke", "smoke18-1bm",
     "server-smoke18-1bm", "smoke18b", SMOKE_REQUIRES_A),
])
def test_the_first_plan_is_s0_then_part_a(plan, name, state_dir, sid, prefix, then, requires):
    p = load(SERVER / plan)
    assert p["name"] == name and p["state_dir"] == state_dir and p["then"] == then
    steps = p["steps"]
    assert steps[0]["id"] == "S0" and steps[0]["type"] == "check"
    if plan == "plan18-smoke.json":
        # the smoke makes its own partners first (rounds 16 and 17 in miniature)
        assert [s["id"] for s in steps] == ["S0", "smoke18-1bk", "smoke18-1bl", sid]
        pk, pl = steps[1], steps[2]
        assert pk["phase"] == "server-smoke18-1bk" and pl["phase"] == "server-smoke18-1bl"
        assert pk["requires"] == pl["requires"] == [f"datasets:{D7}:1-2"]
        assert "config_dir" not in pk and "config_dir" not in pl
        _memory_keys_match_the_manifests(pk, CONFIGS / "server-smoke18-1bk",
                                         (5120, {"sr-100K.json": 8192, "sr-Dow.json": 8192}))
        _memory_keys_match_the_manifests(pl, CONFIGS / "server-smoke18-1bl", MEM_A)
    else:
        assert [s["id"] for s in steps] == ["S0", sid]
        assert "about 42 h (35-49 h)" in p["description"] and "86,400 s" in p["description"]
    a = steps[-1]
    assert a["phase"] == prefix and a["type"] == "phase" and "config_dir" not in a
    assert not a.get("pilot") and not a.get("set_commit_in")
    assert a["requires"] == requires
    _memory_keys_match_the_manifests(a, CONFIGS / prefix, MEM_A)


@pytest.mark.parametrize("plan, name, state_dir, sid, prefix, requires", [
    ("plan18b.json", "server-round18b-2026-12", "server-run18b", "phase1bm-b", "phase1bm-b",
     REQUIRES_B),
    ("plan18b-smoke.json", "server-round18b-smoke", "server-run18b-smoke", "smoke18-1bm-b",
     "server-smoke18-1bm-b", SMOKE_REQUIRES_B),
])
def test_the_second_plan_is_part_b_with_no_s0(plan, name, state_dir, sid, prefix, requires):
    p = load(SERVER / plan)
    assert p["name"] == name and p["state_dir"] == state_dir and "then" not in p
    assert [s["type"] for s in p["steps"]] == ["phase"]
    a = p["steps"][0]
    assert a["id"] == sid and a["phase"] == prefix and "config_dir" not in a
    assert a["requires"] == requires
    _memory_keys_match_the_manifests(a, CONFIGS / prefix, MEM_B)


@pytest.mark.parametrize("full, smoke", [("phase1bm", "server-smoke18-1bm"),
                                         ("phase1bm-b", "server-smoke18-1bm-b")])
def test_the_smoke_has_the_same_arms_and_is_small(full, smoke):
    q, f0 = CONFIGS / smoke, CONFIGS / full
    assert [f.name for f in stage1(q)] == [f.name for f in stage1(f0)]
    for f in stage1(q):
        m, fm = load(f), load(f0 / f.name)
        assert m["name"] == fm["name"].replace(full, smoke)
        assert m["datasets"] == fm["datasets"] and m["splits"] == design.SMOKE_SPLITS
        assert not set(m["splits"]) & set(design.SPLITS)  # never splits 81-90
        assert m["wall_cap_s"] <= 300 and m["mem_limit_mb"] == fm["mem_limit_mb"]
        assert {k: v for k, v in m.items() if k not in ("name", "splits", "wall_cap_s", "arms")} \
            == {k: v for k, v in fm.items() if k not in ("name", "splits", "wall_cap_s", "arms")}
        assert list(m["arms"]) == list(fm["arms"])
        for a, s in m["arms"].items():
            assert s["argv"] == fm["arms"][a]["argv"]
            assert s["budget"] == {"evals": SMOKE_BUDGET[fm["arms"][a]["budget"]["evals"]]}


@pytest.mark.parametrize("smoke, src, keep", [
    ("server-smoke18-1bk", "phase1bk", {"sr.json": "BASE-TLS", "sr-100K.json": "BASE-TLS-100K",
                                        "sr-Dow.json": "BASE-TLS"}),
    ("server-smoke18-1bl", "phase1bl", {"sr.json": "HC-TLS", "sr-100K.json": "HC-TLS-100K",
                                        "sr-Dow.json": "HC-TLS"}),
])
def test_the_smoke_partners_are_the_partner_arms_of_rounds_16_and_17(smoke, src, keep):
    q, r = CONFIGS / smoke, CONFIGS / src
    assert sorted(f.name for f in q.iterdir()) == ["spec.json"] + sorted(design.MANIFESTS)
    for n, arm in keep.items():
        m, fm = load(q / n), load(r / n)
        assert m["name"] == fm["name"].replace(src, smoke)
        assert list(m["arms"]) == [arm] and m["splits"] == design.SMOKE_SPLITS
        s0 = fm["arms"][arm]
        assert m["arms"][arm] == {**s0, "budget": {"evals": SMOKE_BUDGET[s0["budget"]["evals"]]}}
        assert {k: v for k, v in m.items() if k not in ("name", "splits", "wall_cap_s", "arms")} \
            == {k: v for k, v in fm.items() if k not in ("name", "splits", "wall_cap_s", "arms")}
        assert m["wall_cap_s"] == 300


def test_the_partner_requirements_name_the_partner_directories_of_the_spec():
    """Each "summaries:" requirement names one directory of the spec's "partners" (relative to
    ../gomea-results), a partner arm and the datasets and splits of the runs whose partners it
    has: 2 * (60 + 60 + 10) = 260 summaries for each real part, 52 for each smoke part."""
    for plan, prefix, part in (("plan18.json", "phase1bm", "A"),
                               ("plan18b.json", "phase1bm-b", "B"),
                               ("plan18-smoke.json", "server-smoke18-1bm", "A"),
                               ("plan18b-smoke.json", "server-smoke18-1bm-b", "B")):
        step = load(SERVER / plan)["steps"][-1]
        dirs = load(CONFIGS / prefix / "spec.json")["partners"]["dirs"]
        reqs = [r for r in step["requires"] if r.startswith("summaries:")]
        assert ["../gomea-results/" + r.split(":")[1] for r in reqs] == dirs, plan
        n = 0
        for r in reqs:
            _, _, arm, names, span = r.split(":")
            lo, hi = (int(x) for x in span.split("-"))
            n += len(names.split(",")) * (hi - lo + 1)
            assert arm in {x for v in PARTNERS_OF[part].values() for x in v}
        assert n == (52 if "smoke" in plan else 260)


def _write_summary(res: Path, rel: str, task: str, arm: str, seed: int, **kw) -> Path:
    d = res / rel / "runs" / f"{task}__{arm}__s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "summary.json"
    f.write_text(json.dumps({"task": task, "arm": arm, "seed": seed, "status": "ok", **kw}))
    return f


def _write_partners(res: Path, reqs: list[str]) -> list[Path]:
    files = []
    for q in reqs:
        _, rel, arm, names, span = q.split(":")
        lo, hi = (int(x) for x in span.split("-"))
        for a in names.split(","):
            for k in range(lo, hi + 1):
                files.append(_write_summary(res, rel, a, arm, k))
    return files


@pytest.mark.parametrize("plan, reqs", [("plan18.json", REQUIRES_A[1:]),
                                        ("plan18b.json", REQUIRES_B[1:])])
def test_the_partner_requirement(plan, reqs, tmp_path, monkeypatch):
    """None when the 260 partner summaries exist; else the reason, with the count and the first
    missing run."""
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    r = orchestrate.Round(SERVER / plan)
    for q in reqs:
        assert "missing" in r.requirement(q)
    files = _write_partners(tmp_path, reqs)
    assert len(files) == 260
    assert all(r.requirement(q) is None for q in reqs)
    files[-1].unlink()  # the last HC-TLS or HC-TLS-PEN run on Dow
    why = r.requirement(reqs[-1])
    arm = reqs[-1].split(":")[2]
    assert why.startswith(f"1 of 10 {arm} summaries missing under {tmp_path}/")
    assert why.endswith(f"first: Dow__{arm}__s90)")


def test_part_b_is_skipped_with_the_reason_while_part_a_has_no_summaries(tmp_path, monkeypatch):
    """The same failure behaviour as round 17: the step is skipped, the reason is in the state,
    the events and run.log. Part B needs the HC-TLS-PEN summaries of Part A."""
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    _write_partners(tmp_path, REQUIRES_B[1:4])  # round 16 only
    r = orchestrate.Round(SERVER / "plan18b.json")
    step = {**load(SERVER / "plan18b.json")["steps"][0], "requires": REQUIRES_B[1:]}
    st = r.step_state(step["id"])
    r.do_phase(step, st)
    assert st["status"] == "skipped" and "HC-TLS-PEN summaries missing" in st["reason"]
    ev = [json.loads(x) for x in (r.sd / "events.jsonl").read_text().splitlines()]
    assert ev[-1]["event"] == "step_skip" and ev[-1]["reason"] == st["reason"]
    assert "SKIP phase1bm-b:" in (r.sd / "run.log").read_text()


@pytest.mark.parametrize("plan, phase, run, keep", [
    ("plan18.json", "phase1bm", "Con__HC-TLS-PEN__s81", {"summary.json", "hc_progress.jsonl"}),
    ("plan18b.json", "phase1bm-b", "Con__BASE-TLS-ALL__s81", {"summary.json", "events.jsonl"}),
])
def test_the_bundle_holds_the_progress_lines_and_the_gomea_log(plan, phase, run, keep, tmp_path,
                                                               monkeypatch):
    """The lines of the expansion hook of an HC-TLS-PEN run (one per deme) and the GOMEA log of a
    BASE-TLS-ALL run go into the bundle of their plan beside the summary; moses.log does not."""
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    r = orchestrate.Round(SERVER / plan)
    d = tmp_path / phase / f"{phase}-sr" / "runs" / run
    d.mkdir(parents=True)
    for f in ("summary.json", "hc_progress.jsonl" if "PEN" in run else "events.jsonl",
              "moses.log", "train_scaled.csv", "candidates.json"):
        (d / f).write_text("{}\n")
    with tarfile.open(orchestrate.make_bundle(r)) as tf:
        names = {n.rsplit("/", 1)[1] for n in tf.getnames() if "/runs/" in n}
    assert names == keep


def test_s0_of_the_round_is_complete():
    s0 = load(SERVER / "plan18.json")["steps"][0]
    assert s0["pytest"] == {} and s0["repro"] == {}


def test_s0_of_the_smoke_runs_the_new_tests():
    s0 = load(SERVER / "plan18-smoke.json")["steps"][0]
    args = s0["pytest"]["args"]
    for t in ("tests/server", "tests/gomea/test_round18_runner.py",
              "tests/gomea/test_round18_report.py", "tests/gomea/test_hc_tls_pen.py",
              "tests/gomea/test_hc_progress.py", "tests/gomea/test_round17_report.py",
              "tests/gomea/test_round16_report.py"):
        assert t in args
    for t in args:
        assert (REPO / t).exists(), t
    assert s0["repro"] == {"only": ["1ae-mux11-GOMEA-s3001"]}


@pytest.mark.parametrize("first, second", [("plan18.json", "round18b"),
                                           ("plan18-smoke.json", "smoke18b")])
def test_the_plans_chain(first, second):
    import chain
    assert chain.next_plan(SERVER / first) == chain.resolve(second)
    assert chain.root(chain.resolve(second)) == SERVER / first
    assert chain.lock_path(SERVER / first) == chain.lock_path(chain.resolve(second))
    assert chain.members(chain.resolve(second)) == [SERVER / first, chain.resolve(second)]


def test_no_other_plan_chains_to_round_18():
    for f in SERVER.glob("plan*.json"):
        if f.name in ("plan18.json", "plan18-smoke.json"):
            continue
        assert load(f).get("then") not in ("round18", "smoke18", "round18b", "smoke18b"), f
    for f in ("plan18b.json", "plan18b-smoke.json"):
        assert "then" not in load(SERVER / f)


@pytest.mark.parametrize("name, plan, chain_files", [
    ("round18", "plan18.json", ["plan18.json", "plan18b.json"]),
    ("smoke18", "plan18-smoke.json", ["plan18-smoke.json", "plan18b-smoke.json"]),
    ("round18b", "plan18b.json", ["plan18b.json"]),
    ("smoke18b", "plan18b-smoke.json", ["plan18b-smoke.json"]),
])
def test_plan_names_resolve(name, plan, chain_files):
    r = subprocess.run(
        ["bash", "-c", f'source tools/server/_common.sh --plan {name}; echo "$PLAN"'],
        cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / plan)
    import chain
    assert chain.PLAN_FILES[name] == plan
    assert chain.resolve(name) == SERVER / plan
    assert [f.name for f in chain.forward(SERVER / plan)] == chain_files


@pytest.mark.parametrize("script", ["_common.sh", "start.sh", "stop.sh", "status.sh",
                                    "install_autostart.sh"])
def test_help_text_names_the_plans(script):
    # server round 19 adds its plan names after these (test_plan19.py), so no "|FILE" here
    assert "round17b|smoke17b|round18|smoke18|round18b|smoke18b" in (
        SERVER / script).read_text()


# ---- W for each manifest


def test_server_workers(tmp_path):
    """On the 12-CPU 64 GB server (reserve 6,553 MB): Part A as round 17 (4,096 MB W 11, 6,553
    MB W 9, 8,192 MB W 7); Part B as round 16 (5,120 MB W 11, 8,192 MB W 7)."""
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
    want = {"A": {"sr.json": (11, "cpu"), "sr-Dow.json": (7, "memory"),
                  "sr-100K.json": (9, "memory")},
            "B": {"sr.json": (11, "cpu"), "sr-Dow.json": (7, "memory"),
                  "sr-100K.json": (7, "memory")}}
    for part, w_of in want.items():
        for name, w in w_of.items():
            got = resources.decide(s, pr, affinity=set(range(12)),
                                   env={"PER_RUN_MB": str(MB_OF[part][name])})
            assert (got["workers"], got["limited_by"]) == w, (part, name)


FAKE_SR = r"""import json, os, sys
from pathlib import Path
w = sys.argv[sys.argv.index("--workers") + 1]
m = json.loads(Path(sys.argv[1]).read_text())
with open(Path(__file__).resolve().parents[3] / "gomea-results" / "trace.jsonl", "a") as fh:
    fh.write(json.dumps({"manifest": Path(sys.argv[1]).name, "workers": int(w),
                         "config": Path(sys.argv[1]).parent.name, "name": m["name"],
                         "splits": m["splits"], "mem": m["mem_limit_mb"],
                         "out": sys.argv[2]}) + "\n")
"""
FAKE_REPORT = r"""import json, sys
from pathlib import Path
out = Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
(out / "verdict.json").write_text("{}")
spec = json.loads(Path(sys.argv[3]).read_text())
with open(Path(__file__).resolve().parents[3] / "gomea-results" / "trace.jsonl", "a") as fh:
    fh.write(json.dumps({"report": sys.argv[1:5], "dirs": sys.argv[5].split(","),
                         "partners": spec["partners"]["dirs"]}) + "\n")
"""


def test_the_phases_run_with_their_own_workers_and_the_partner_requirements(tmp_path):
    """The real orchestrate.py and phase_run.sh on the real 1bm and 1bm-b configs and the phase
    steps of both plans (the runner and the report are fakes). Without the partner summaries both
    steps are skipped; with those of rounds 16 and 17 only, Part A runs and Part B is skipped (no
    HC-TLS-PEN summaries yet); with all of them both steps run their three manifests with their
    own W into their own result directories, and each report gets its own directories, its own
    report folder and (in the spec) its partner directories, which resolve from the repository
    root."""
    repo, res = tmp_path / "pyMoses", tmp_path / "gomea-results"
    (repo / "tools" / "server").mkdir(parents=True)
    res.mkdir()
    for f in SERVER.iterdir():
        if f.suffix in (".py", ".sh"):
            shutil.copy(f, repo / "tools" / "server" / f.name)
    g = repo / "tools" / "gomea"
    g.mkdir()
    shutil.copy(REPO / "tools" / "gomea" / "phase_run.sh", g / "phase_run.sh")
    (g / "moses_sr_runner.py").write_text(FAKE_SR)
    (g / "phase_report.py").write_text(FAKE_REPORT)
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").symlink_to(sys.executable)
    for q in ("phase1bm", "phase1bm-b"):
        shutil.copytree(CONFIGS / q, repo / "configs" / "gomea" / q)
    steps = ([dict(s) for s in load(SERVER / "plan18.json")["steps"][1:]]
             + [dict(s) for s in load(SERVER / "plan18b.json")["steps"]])
    for s in steps:
        s["requires"] = [x for x in s["requires"] if x.startswith("summaries:")]
    plan = {"name": "t18", "state_dir": "server-run18-t", "steps": steps}
    (repo / "tools" / "server" / "plan-t18.json").write_text(json.dumps(plan))
    env = {k: v for k, v in os.environ.items()
           if k not in ("RETRY_FAILED", "REPRO_ONLY", "PLAN", "ORCH_CHAINED", "MAX_WORKERS",
                        "PHASE_CONFIG_DIR", "PER_RUN_MB", "RESERVE_MB", "MANIFEST_WORKERS",
                        "PYTHONPATH")}
    env.update(ORCH_NO_CHAIN="1", ORCH_POLL_S="1", ORCH_SCORES_S="100000",
               ORCH_BUNDLE_S="100000", PER_RUN_MB="1024")
    sd = res / "server-run18-t"

    def orchestrate():
        shutil.rmtree(sd, ignore_errors=True)
        subprocess.run([sys.executable, "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan-t18.json"], cwd=repo, env=env, capture_output=True,
                       text=True, timeout=120, check=True)
        return load(sd / "state.json")["steps"]

    st = orchestrate()
    assert [st[s["id"]]["status"] for s in steps] == ["skipped", "skipped"]
    assert "60 BASE-TLS summaries missing" in st["phase1bm"]["reason"]
    assert not (res / "trace.jsonl").exists()
    # the partners of rounds 16 and 17: Part A runs, Part B waits for the HC-TLS-PEN summaries
    _write_partners(res, REQUIRES_A[1:])
    st = orchestrate()
    assert [st[s["id"]]["status"] for s in steps] == ["done", "skipped"]
    assert "60 HC-TLS-PEN summaries missing" in st["phase1bm-b"]["reason"]
    # the HC-TLS-PEN summaries (the fake runner writes none)
    _write_partners(res, REQUIRES_B[4:])
    (res / "trace.jsonl").unlink()
    st = orchestrate()
    assert [st[s["id"]]["status"] for s in steps] == ["done", "done"]
    trace = [json.loads(x) for x in (res / "trace.jsonl").read_text().splitlines()]
    runs_, reports = [t for t in trace if "manifest" in t], [t for t in trace if "report" in t]
    assert [t["manifest"] for t in runs_] == design.MANIFESTS * 2
    assert [t["config"] for t in runs_] == ["phase1bm"] * 3 + ["phase1bm-b"] * 3
    assert all(t["splits"] == design.SPLITS for t in runs_)
    for t in runs_[:3]:
        assert t["mem"] == design.MB[t["manifest"]] and t["out"] == "../gomea-results/phase1bm"
    for t in runs_[3:]:
        assert t["mem"] == design.MB_B[t["manifest"]] and t["out"] == "../gomea-results/phase1bm-b"
    for t, ph, pdirs in zip(reports, ("phase1bm", "phase1bm-b"),
                            (design.REAL_PARTNER_DIRS, design.REAL_PARTNER_DIRS_B), strict=True):
        assert t["dirs"] == [f"../gomea-results/{ph}/{ph}-{x}" for x in ("sr", "sr-100K", "sr-Dow")]
        assert t["report"][2] == f"configs/gomea/{ph}/spec.json"
        assert t["report"][3] == f"../gomea-results/{ph}/report-stage1"  # a folder of its own
        assert t["partners"] == pdirs
        assert all((repo / d).resolve() == (res / d.split("/", 2)[2]).resolve()
                   and (repo / d).is_dir() for d in t["partners"])
    events = [json.loads(x) for x in (sd / "events.jsonl").read_text().splitlines()]
    wd = [(e.get("manifest"), e["per_run_mb"]) for e in events if e["event"] == "workers_decision"]
    assert wd == [(None, 4096), ("sr-Dow.json", 8192), ("sr-100K.json", 6553),
                  (None, 5120), ("sr-100K.json", 8192), ("sr-Dow.json", 8192)]


# ---- the local pilot (run by hand, not by a plan)


@pytest.mark.parametrize("pilot, full", [("phase1bm-pilot", "phase1bm"),
                                         ("phase1bm-b-pilot", "phase1bm-b")])
def test_the_pilot_runs_the_arms_of_the_phase_on_old_split_1(pilot, full):
    """"Local pilot" and A1: Con and Yac at both budgets, Tow at 100,000, old split 1, with the
    arm, flags, keys and limits of the phase's own manifests. A2 stopped the pilot after 2 of its
    10 runs and changed the wall cap of the phase's 100,000 list to 86,400 s; the pilot lists keep
    the wall caps of the build (72,000 s at 100,000)."""
    q = CONFIGS / pilot
    assert sorted(f.name for f in q.iterdir()) == ["spec.json", "sr-100K.json", "sr.json"]
    for n, ds in (("sr.json", ["Con", "Yac"]), ("sr-100K.json", ["Con", "Yac", "Tow"])):
        m, fm = load(q / n), load(CONFIGS / full / n)
        assert m["name"] == fm["name"].replace(full, pilot)
        assert m["datasets"] == ds and m["splits"] == [1]
        skip = ("name", "datasets", "splits", "wall_cap_s")
        assert {k: v for k, v in m.items() if k not in skip} == {
            k: v for k, v in fm.items() if k not in skip}
        assert m["wall_cap_s"] == design.PILOT_WALL_CAP_S[n]
    assert load(q / "spec.json")["metrics"] == dict.fromkeys(("Con", "Yac", "Tow"), "test_nmse")
