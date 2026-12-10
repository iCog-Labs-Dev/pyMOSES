"""Server round 19: the plans (plan19.json, plan19b.json and their smoke plans) and the
configuration of 1bo, as SERVER-ROUND19-PREREGISTRATION.md registers them.

Phase 1bo: TLS-STEP and TLS-MUT (the round 16 BASE-TLS argv with `--const-opt-during step` or
`--const-opt-during mutate`) at 20,000 and at 100,000 evaluations per run, and the tolerance arms
TLS-STEP-TOL and TLS-MUT-TOL (with `--const-opt-tolerance 1e-4`) at 20,000 only, no time limit,
on the 7 datasets of rounds 16 to 18 (Dow at 20,000 only), splits 81-90: 400 MOSES runs. Each
run pairs with BASE-TLS of round 16 (../gomea-results/phase1bk/) of the same dataset, split and
budget; the steps need their 130 summaries (the requirement kind "summaries:").

The chain is split by arm (the rule of round 18; the estimate is over 20 h): round19
(plan19.json) runs S0 and the STEP arms with configs/gomea/phase1bo-a (the full spec, the
manifests with the STEP arms), then round19b (plan19b.json) runs the full config: the runner keeps
the STEP runs and runs the MUT runs, and the report covers all 400. round19b has no S0. The smoke
plans chain in the same way, on OLD splits 1 and 2 (never 81-90); smoke19 first runs the partners
in miniature (smoke19-1bk, BASE-TLS of round 16), so the smoke needs no results of round 16. The
design is in tests/gomea/round19_design.py."""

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
import round19_design as design  # noqa: E402
import sr_datasets  # noqa: E402

D7, D6 = ",".join(design.DS7), ",".join(design.DS6)
STEP_ONLY = [a for a in design.ARMS if a in design.STEP_ARMS]
# each config set: (arms, splits)
SETS = {"phase1bo": (list(design.ARMS), design.SPLITS),
        "phase1bo-a": (STEP_ONLY, design.SPLITS),
        "server-smoke19-1bo": (list(design.ARMS), design.SMOKE_SPLITS),
        "server-smoke19-1bo-a": (STEP_ONLY, design.SMOKE_SPLITS)}
# the result directories of a config set: the "-a" sets write to the same ones as the full sets
NAME_OF = {"phase1bo": "phase1bo", "phase1bo-a": "phase1bo",
           "server-smoke19-1bo": "server-smoke19-1bo",
           "server-smoke19-1bo-a": "server-smoke19-1bo"}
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


def partners(phase: str, span: str) -> list[str]:
    return [f"summaries:{phase}/{phase}-sr:BASE-TLS:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-100K:BASE-TLS-100K:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-Dow:BASE-TLS:Dow:{span}"]


REQUIRES = [f"datasets:{D7}:81-90"] + partners("phase1bk", "81-90")
SMOKE_REQUIRES = [f"datasets:{D7}:1-2"] + partners("server-smoke19-1bk", "1-2")
MEM = (5120, {"sr-100K.json": 8192, "sr-Dow.json": 8192})  # round 16's BASE-TLS limits


def cli(argv):
    """Parse `argv` (without the program name) as `moses_exec` does, with every check of
    `problem_params.parse_options`, and return the parameters (as test_plan18.cli)."""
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


# ---- the arms


@pytest.mark.parametrize("prefix", list(SETS))
def test_arm_flags_match_the_preregistration(prefix):
    arms = SETS[prefix][0]
    q = CONFIGS / prefix
    assert [f.name for f in stage1(q)] == design.MANIFESTS
    for f in stage1(q):
        m = load(f)
        assert list(m["arms"]) == design.arms_of(f.name, arms), f
        for a, s in m["arms"].items():
            assert set(s) == {"binary", "budget", "argv"}, (f, a)  # no seed block
            assert s["argv"] == design.ARMS[a][0] and s["binary"] == ".venv/bin/moses", (f, a)


def test_each_arm_is_base_tls_plus_its_move_flags():
    """"Arms": the round 16 BASE-TLS argv (with --gomea-trace 1) plus --const-opt-during step or
    mutate, and --const-opt-tolerance 1e-4 for the tolerance arms; nothing else changes (the cap
    keeps its default)."""
    for n, arm in (("sr.json", "BASE-TLS"), ("sr-100K.json", "BASE-TLS-100K"),
                   ("sr-Dow.json", "BASE-TLS")):
        assert load(CONFIGS / "phase1bk" / n)["arms"][arm]["argv"] == design.BASE_TLS_ARGV, n
    base = design.BASE_TLS_ARGV
    want = {"TLS-STEP": ["--const-opt-during", "step"],
            "TLS-STEP-100K": ["--const-opt-during", "step"],
            "TLS-MUT": ["--const-opt-during", "mutate"],
            "TLS-MUT-100K": ["--const-opt-during", "mutate"],
            "TLS-STEP-TOL": ["--const-opt-during", "step", "--const-opt-tolerance", "1e-4"],
            "TLS-MUT-TOL": ["--const-opt-during", "mutate", "--const-opt-tolerance", "1e-4"]}
    assert set(design.ARMS) == set(want)
    for a, (argv, budget) in design.ARMS.items():
        assert argv == base + want[a]
        assert budget == (100000 if a.endswith("-100K") else 20000)
        assert not any(t.startswith(("--const-opt-move-share", "--gomea-max-evals-per-deme",
                                     "--gomea-deme-share", "--max-time")) for t in argv)
    assert sorted(design.STEP_ARMS + design.MUT_ARMS) == sorted(design.ARMS)


@pytest.mark.parametrize("prefix", list(SETS))
def test_every_manifest_has_the_keys_of_round_16(prefix):
    """clip_test_nmse, plain_nmse and anytime (the GOMEA trace curves of round 16)."""
    for f in stage1(CONFIGS / prefix):
        m = load(f)
        assert m["clip_test_nmse"] is True and m["plain_nmse"] is True
        assert m["anytime"] is True and "hc_anytime" not in m
        jobs = runner.expand(m, Path("/o"), REPO)
        assert jobs and all(runner._wants_anytime(j) for j in jobs)


@pytest.mark.parametrize("prefix", ["phase1bo", "phase1bo-a"])
def test_budget_is_evaluations_with_no_time_limit(prefix):
    for f in stage1(CONFIGS / prefix):
        m = load(f)
        assert m["wall_cap_s"] == design.WALL_CAP_S[f.name] == 36000, f
        assert m["datasets_dir"] == "../gomea-results/phase1f/datasets"
        for a, s in m["arms"].items():
            assert s["budget"] == {"evals": design.ARMS[a][1]}, (f, a)


@pytest.mark.parametrize("arm", list(design.ARMS))
def test_every_command_line_parses_with_the_real_cli(arm, tmp_path):
    """The command line of each arm on each dataset, as the runner builds it, passes every check
    of the real pymoses CLI and gives the options of the pre-registration."""
    argv, budget = design.ARMS[arm]
    for d in design.DS7:
        job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": budget},
               "argv": argv}
        pp, ns = cli(runner.moses_argv(job, tmp_path, N_TRAIN[d])[1:])
        gp = pp.gomea_params
        assert ns.max_evals == budget and pp.linear_scaling == "terms"
        assert ns.opt_algo == "gomea" and gp.fos == "lt-b" and gp.dynamic()
        assert gp.const_opt == "none" and gp.accept_complexity_ratio == 0.125
        assert gp.deme_store == "accepted" and gp.trace is True and gp.contin == "copy"
        assert gp.max_evals_per_deme is None and gp.deme_share == 0
        assert gp.const_opt_during == ("step" if "STEP" in arm else "mutate")
        assert gp.const_opt_tolerance == (1e-4 if arm.endswith("-TOL") else 0.0)
        assert gp.const_opt_move_share == 0.1 and gp.const_opt_move_seed == 81
        assert gp.moves()


@pytest.mark.parametrize("arm", list(design.ARMS))
def test_the_runner_gives_each_arm_its_gomea_log(arm, tmp_path):
    argv, budget = design.ARMS[arm]
    job = {"binary": ".venv/bin/moses", "seed": 81, "budget": {"evals": budget}, "argv": argv}
    out = runner.moses_argv(job, tmp_path, 100)
    i = out.index("-m")
    assert out[i + 1] == str(budget)
    assert out[i + 2:] == argv + ["--gomea-log", str(tmp_path / "events.jsonl")]


# ---- datasets, splits, memory


@pytest.mark.parametrize("prefix", list(SETS))
def test_datasets_splits_and_no_extension(prefix):
    arms, splits = SETS[prefix]
    q = CONFIGS / prefix
    want = {(d, s): [a for a in arms if d != "Dow" or not a.endswith("-100K")]
            for d in design.DS7 for s in splits}
    got = runs(stage1(q))
    assert set(got) == set(want) and all(sorted(got[k]) == sorted(want[k]) for k in want)
    assert sorted(q.glob("*-ext-*.json")) == []
    assert sorted(f.name for f in q.iterdir()) == ["spec.json"] + sorted(design.MANIFESTS)
    for f in stage1(q):
        m = load(f)
        assert m["datasets"] == design.DATASETS_OF[f.name], f
        assert m["name"] == f"{NAME_OF[prefix]}-{f.stem}"  # the result directory of the phase
        assert m["splits"] == splits
    assert set(design.SPLITS) <= set(sr_datasets.SEEDS)


def test_the_first_plan_config_is_the_full_config_with_the_step_arms_only():
    """phase1bo-a: the same spec and the same manifests as phase1bo, with the STEP arms only."""
    q, f0 = CONFIGS / "phase1bo-a", CONFIGS / "phase1bo"
    assert load(q / "spec.json") == load(f0 / "spec.json")
    for n in design.MANIFESTS:
        m, fm = load(q / n), load(f0 / n)
        assert {k: v for k, v in m.items() if k != "arms"} == {
            k: v for k, v in fm.items() if k != "arms"}
        assert m["arms"] == {a: s for a, s in fm["arms"].items() if a in design.STEP_ARMS}


def test_each_run_has_its_partner_in_the_config_of_round_16():
    r16 = runs(stage1(CONFIGS / "phase1bk"))
    for (d, s), arms in runs(stage1(CONFIGS / "phase1bo")).items():
        for a in arms:
            assert design.PARTNERS[a] in r16[(d, s)], (d, s, a)


@pytest.mark.parametrize("prefix, n", [("phase1bo", 400), ("phase1bo-a", 200)])
def test_run_count(prefix, n):
    arms = SETS[prefix][0]
    jobs = [j for f in stage1(CONFIGS / prefix) for j in runner.expand(load(f), Path("/o"), REPO)]
    assert len(jobs) == n and len({j["run_id"] for j in jobs}) == n
    assert len({j["run_dir"] for j in jobs}) == n
    counts = {}
    for j in jobs:
        counts[j["arm"]] = counts.get(j["arm"], 0) + 1
    assert counts == {a: 70 if design.ARMS[a][1] == 20000 else 60 for a in arms}


def test_the_second_plan_keeps_the_runs_of_the_first():
    """The runs of phase1bo-a are runs of phase1bo with the same run directories, so the runner
    of round19b finds their summaries and runs only the MUT runs."""
    full = {j["run_dir"]: j for f in stage1(CONFIGS / "phase1bo")
            for j in runner.expand(load(f), Path("/o"), REPO)}
    first = {j["run_dir"]: j for f in stage1(CONFIGS / "phase1bo-a")
             for j in runner.expand(load(f), Path("/o"), REPO)}
    assert set(first) <= set(full)
    for k, j in first.items():
        assert j == full[k]
    assert {j["arm"] for k, j in full.items() if k not in first} == set(design.MUT_ARMS)


@pytest.mark.parametrize("prefix", list(SETS))
def test_memory_limits(prefix):
    for f in stage1(CONFIGS / prefix):
        assert load(f)["mem_limit_mb"] == design.MB[f.name], f


@pytest.mark.parametrize("prefix", ["phase1bo", "phase1bo-a"])
def test_the_runner_starts_the_tow_100k_jobs_first(prefix):
    jobs = runner.expand(load(CONFIGS / prefix / "sr-100K.json"), Path("/o"), REPO)
    n = len(design.arms_of("sr-100K.json", SETS[prefix][0]))
    assert [j["task"] for j in jobs[: 10 * n]] == ["Tow"] * (10 * n)


# ---- the spec (test_round19_report.py checks the report)


def test_the_specs_are_the_design():
    for q in ("phase1bo", "phase1bo-a"):
        assert load(CONFIGS / q / "spec.json") == design.spec("1bo", design.REAL_PARTNER_DIRS)
    for q in ("server-smoke19-1bo", "server-smoke19-1bo-a"):
        assert load(CONFIGS / q / "spec.json") == design.spec("smoke19-1bo",
                                                              design.SMOKE_PARTNER_DIRS)


def test_the_families_of_the_preregistration():
    fam = {f["name"]: f for f in load(CONFIGS / "phase1bo" / "spec.json")["contrast_families"]}
    assert [(f["name"], f["role"]) for f in fam.values()] == [
        ("P", "primary"), ("T", "secondary"), ("S", "secondary"), ("D", "descriptive"),
        ("DD", "descriptive")]
    assert [c[1:] for c in fam["P"]["contrasts"]] == [
        ["TLS-STEP", "BASE-TLS", "test_nmse"], ["TLS-STEP-100K", "BASE-TLS-100K", "test_nmse"],
        ["TLS-MUT", "BASE-TLS", "test_nmse"], ["TLS-MUT-100K", "BASE-TLS-100K", "test_nmse"]]
    assert [c[1:] for c in fam["T"]["contrasts"]] == [
        ["TLS-STEP-TOL", "BASE-TLS", "test_nmse"], ["TLS-MUT-TOL", "BASE-TLS", "test_nmse"]]
    arms = [("TLS-STEP", "BASE-TLS"), ("TLS-STEP-100K", "BASE-TLS-100K"),
            ("TLS-MUT", "BASE-TLS"), ("TLS-MUT-100K", "BASE-TLS-100K"),
            ("TLS-STEP-TOL", "BASE-TLS"), ("TLS-MUT-TOL", "BASE-TLS")]
    assert sorted(tuple(c[1:]) for c in fam["S"]["contrasts"]) == sorted(
        [(a, b, m) for a, b in arms for m in ("train_nmse", "program_size", "cpu_s")]
        + [("TLS-STEP", "TLS-MUT", "test_nmse"), ("TLS-STEP-100K", "TLS-MUT-100K", "test_nmse")]
        + [(a, b, m) for a, b in (("TLS-STEP-TOL", "TLS-STEP"), ("TLS-MUT-TOL", "TLS-MUT"))
           for m in ("test_nmse", "program_size", "cpu_s")])
    assert fam["D"]["per_dataset"] is True and "problems" not in fam["D"]
    assert fam["D"]["contrasts"] == fam["P"]["contrasts"] + fam["T"]["contrasts"]
    assert fam["DD"]["problems"] == ["Dow"] and fam["DD"]["per_dataset"] is True
    assert [c[1:] for c in fam["DD"]["contrasts"]] == [
        [a, "BASE-TLS", "test_nmse"] for a in ("TLS-STEP", "TLS-MUT", "TLS-STEP-TOL",
                                               "TLS-MUT-TOL")]
    s = load(CONFIGS / "phase1bo" / "spec.json")
    assert s["pooled_problems"] == design.DS6
    assert s["partners"]["pairs"] == design.PARTNERS
    assert s["anytime_ratios"] == design.PARTNERS
    assert s["moves_table"] is s["deme_table"] is s["size_terms"] is s["run_table"] is True


def test_holm_families_at_60_pairs():
    """With 60 pooled pairs each family that gives verdicts (4, 2 and 26) can give one."""
    p60 = wilcoxon_signed_rank([float(i + 1) for i in range(60)])[1]
    s = load(CONFIGS / "phase1bo" / "spec.json")
    sizes = [len(f["contrasts"]) for f in s["contrast_families"] if f["role"] != "descriptive"]
    assert sizes == [4, 2, 26]
    for f in s["contrast_families"]:
        if f["role"] != "descriptive":
            assert holm([p60] * len(f["contrasts"]))[0] < phase_report.ALPHA, f["name"]


# ---- the plans


def _memory_keys_match_the_manifests(step, q):
    assert step["per_run_mb"] == MEM[0] and step["manifest_per_run_mb"] == MEM[1]
    for f in stage1(q):
        assert step["manifest_per_run_mb"].get(f.name, step["per_run_mb"]) == load(f)[
            "mem_limit_mb"], f
    assert all((q / n).exists() for n in step["manifest_per_run_mb"])


@pytest.mark.parametrize("plan, name, state_dir, sid, phase, then, requires", [
    ("plan19.json", "server-round19-2026-12", "server-run19", "phase1bo", "phase1bo",
     "round19b", REQUIRES),
    ("plan19-smoke.json", "server-round19-smoke", "server-run19-smoke", "smoke19-1bo",
     "server-smoke19-1bo", "smoke19b", SMOKE_REQUIRES),
])
def test_the_first_plan_is_s0_then_the_step_arms(plan, name, state_dir, sid, phase, then,
                                                 requires):
    p = load(SERVER / plan)
    assert p["name"] == name and p["state_dir"] == state_dir and p["then"] == then
    steps = p["steps"]
    assert steps[0]["id"] == "S0" and steps[0]["type"] == "check"
    if plan == "plan19-smoke.json":
        # the smoke makes its own partners first (round 16 in miniature)
        assert [s["id"] for s in steps] == ["S0", "smoke19-1bk", sid]
        pk = steps[1]
        assert pk["phase"] == "server-smoke19-1bk" and pk["requires"] == [f"datasets:{D7}:1-2"]
        assert "config_dir" not in pk
        _memory_keys_match_the_manifests(pk, CONFIGS / "server-smoke19-1bk")
    else:
        assert [s["id"] for s in steps] == ["S0", sid]
        assert "about 45-60 h" in p["description"] and "36,000 s" in p["description"]
    a = steps[-1]
    assert a["phase"] == phase and a["type"] == "phase"
    assert a["config_dir"] == f"{{repo}}/configs/gomea/{phase}-a"
    assert not a.get("pilot") and not a.get("set_commit_in")
    assert a["requires"] == requires
    _memory_keys_match_the_manifests(a, CONFIGS / f"{phase}-a")


@pytest.mark.parametrize("plan, name, state_dir, sid, phase, requires", [
    ("plan19b.json", "server-round19b-2026-12", "server-run19b", "phase1bo", "phase1bo",
     REQUIRES),
    ("plan19b-smoke.json", "server-round19b-smoke", "server-run19b-smoke", "smoke19-1bo",
     "server-smoke19-1bo", SMOKE_REQUIRES),
])
def test_the_second_plan_is_the_full_config_with_no_s0(plan, name, state_dir, sid, phase,
                                                       requires):
    p = load(SERVER / plan)
    assert p["name"] == name and p["state_dir"] == state_dir and "then" not in p
    assert [s["type"] for s in p["steps"]] == ["phase"]
    a = p["steps"][0]
    assert a["id"] == sid and a["phase"] == phase and "config_dir" not in a
    assert a["requires"] == requires
    _memory_keys_match_the_manifests(a, CONFIGS / phase)


@pytest.mark.parametrize("full, smoke", [("phase1bo", "server-smoke19-1bo"),
                                         ("phase1bo-a", "server-smoke19-1bo-a")])
def test_the_smoke_has_the_same_arms_and_is_small(full, smoke):
    q, f0 = CONFIGS / smoke, CONFIGS / full
    assert [f.name for f in stage1(q)] == [f.name for f in stage1(f0)]
    for f in stage1(q):
        m, fm = load(f), load(f0 / f.name)
        assert m["name"] == fm["name"].replace("phase1bo", "server-smoke19-1bo")
        assert m["datasets"] == fm["datasets"] and m["splits"] == design.SMOKE_SPLITS
        assert not set(m["splits"]) & set(design.SPLITS)  # never splits 81-90
        assert m["wall_cap_s"] <= 300 and m["mem_limit_mb"] == fm["mem_limit_mb"]
        assert {k: v for k, v in m.items() if k not in ("name", "splits", "wall_cap_s", "arms")} \
            == {k: v for k, v in fm.items() if k not in ("name", "splits", "wall_cap_s", "arms")}
        assert list(m["arms"]) == list(fm["arms"])
        for a, s in m["arms"].items():
            assert s["argv"] == fm["arms"][a]["argv"]
            assert s["budget"] == {"evals": SMOKE_BUDGET[fm["arms"][a]["budget"]["evals"]]}


def test_the_smoke_partners_are_base_tls_of_round_16():
    q, r = CONFIGS / "server-smoke19-1bk", CONFIGS / "phase1bk"
    keep = {"sr.json": "BASE-TLS", "sr-100K.json": "BASE-TLS-100K", "sr-Dow.json": "BASE-TLS"}
    assert sorted(f.name for f in q.iterdir()) == ["spec.json"] + sorted(design.MANIFESTS)
    for n, arm in keep.items():
        m, fm = load(q / n), load(r / n)
        assert m["name"] == fm["name"].replace("phase1bk", "server-smoke19-1bk")
        assert list(m["arms"]) == [arm] and m["splits"] == design.SMOKE_SPLITS
        s0 = fm["arms"][arm]
        assert m["arms"][arm] == {**s0, "budget": {"evals": SMOKE_BUDGET[s0["budget"]["evals"]]}}
        assert {k: v for k, v in m.items() if k not in ("name", "splits", "wall_cap_s", "arms")} \
            == {k: v for k, v in fm.items() if k not in ("name", "splits", "wall_cap_s", "arms")}
        assert m["wall_cap_s"] == 300
    assert load(q / "spec.json")["phase"] == "smoke19-1bk"


def test_the_partner_requirements_name_the_partner_directories_of_the_spec():
    """Each "summaries:" requirement names one directory of the spec's "partners" (relative to
    ../gomea-results), the partner arm and the datasets and splits of the runs whose partners it
    has: 60 + 60 + 10 = 130 summaries for the real plans, 26 for the smoke plans."""
    for plan, prefix in (("plan19.json", "phase1bo-a"), ("plan19b.json", "phase1bo"),
                         ("plan19-smoke.json", "server-smoke19-1bo-a"),
                         ("plan19b-smoke.json", "server-smoke19-1bo")):
        step = load(SERVER / plan)["steps"][-1]
        dirs = load(CONFIGS / prefix / "spec.json")["partners"]["dirs"]
        reqs = [r for r in step["requires"] if r.startswith("summaries:")]
        assert ["../gomea-results/" + r.split(":")[1] for r in reqs] == dirs, plan
        n = 0
        for r in reqs:
            _, _, arm, names, span = r.split(":")
            lo, hi = (int(x) for x in span.split("-"))
            n += len(names.split(",")) * (hi - lo + 1)
            assert arm in set(design.PARTNERS.values())
        assert n == (26 if "smoke" in plan else 130)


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


@pytest.mark.parametrize("plan", ["plan19.json", "plan19b.json"])
def test_the_partner_requirement(plan, tmp_path, monkeypatch):
    """None when the 130 partner summaries exist; else the reason, with the count and the first
    missing run."""
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    r = orchestrate.Round(SERVER / plan)
    reqs = REQUIRES[1:]
    for q in reqs:
        assert "missing" in r.requirement(q)
    files = _write_partners(tmp_path, reqs)
    assert len(files) == 130
    assert all(r.requirement(q) is None for q in reqs)
    files[-1].unlink()  # the last BASE-TLS run on Dow
    why = r.requirement(reqs[-1])
    assert why.startswith(f"1 of 10 BASE-TLS summaries missing under {tmp_path}/")
    assert why.endswith("first: Dow__BASE-TLS__s90)")


def test_the_bundle_holds_the_gomea_log(tmp_path, monkeypatch):
    """The GOMEA log of a run (its "end" events have the move records) goes into the bundle
    beside the summary; moses.log does not."""
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    r = orchestrate.Round(SERVER / "plan19.json")
    d = tmp_path / "phase1bo" / "phase1bo-sr" / "runs" / "Con__TLS-STEP__s81"
    d.mkdir(parents=True)
    for f in ("summary.json", "events.jsonl", "moses.log", "train_scaled.csv",
              "candidates.json"):
        (d / f).write_text("{}\n")
    with tarfile.open(orchestrate.make_bundle(r)) as tf:
        names = {n.rsplit("/", 1)[1] for n in tf.getnames() if "/runs/" in n}
    assert names == {"summary.json", "events.jsonl"}


def test_s0_of_the_round_is_complete():
    s0 = load(SERVER / "plan19.json")["steps"][0]
    assert s0["pytest"] == {} and s0["repro"] == {}


def test_s0_of_the_smoke_runs_the_new_tests():
    s0 = load(SERVER / "plan19-smoke.json")["steps"][0]
    args = s0["pytest"]["args"]
    for t in ("tests/server", "tests/gomea/test_const_moves.py",
              "tests/gomea/test_round19_report.py", "tests/gomea/test_round16_runner.py",
              "tests/gomea/test_round16_report.py"):
        assert t in args
    for t in args:
        assert (REPO / t).exists(), t
    assert s0["repro"] == {"only": ["1ae-mux11-GOMEA-s3001"]}


@pytest.mark.parametrize("first, second", [("plan19.json", "round19b"),
                                           ("plan19-smoke.json", "smoke19b")])
def test_the_plans_chain(first, second):
    import chain
    assert chain.next_plan(SERVER / first) == chain.resolve(second)
    assert chain.root(chain.resolve(second)) == SERVER / first
    assert chain.lock_path(SERVER / first) == chain.lock_path(chain.resolve(second))
    assert chain.members(chain.resolve(second)) == [SERVER / first, chain.resolve(second)]


def test_no_other_plan_chains_to_round_19():
    for f in SERVER.glob("plan*.json"):
        if f.name in ("plan19.json", "plan19-smoke.json"):
            continue
        assert load(f).get("then") not in ("round19", "smoke19", "round19b", "smoke19b"), f
    for f in ("plan19b.json", "plan19b-smoke.json"):
        assert "then" not in load(SERVER / f)


@pytest.mark.parametrize("name, plan, chain_files", [
    ("round19", "plan19.json", ["plan19.json", "plan19b.json"]),
    ("smoke19", "plan19-smoke.json", ["plan19-smoke.json", "plan19b-smoke.json"]),
    ("round19b", "plan19b.json", ["plan19b.json"]),
    ("smoke19b", "plan19b-smoke.json", ["plan19b-smoke.json"]),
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
    # server round 20 adds its plan names after these (test_plan20.py), so no "|FILE" here
    assert "round18b|smoke18b|round19|smoke19|round19b|smoke19b" in (
        SERVER / script).read_text()


# ---- W for each manifest


def test_server_workers(tmp_path):
    """On the 12-CPU 64 GB server (reserve 6,553 MB): as round 16 (5,120 MB W 11, 8,192 MB
    W 7)."""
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
    want = {"sr.json": (11, "cpu"), "sr-Dow.json": (7, "memory"), "sr-100K.json": (7, "memory")}
    for name, w in want.items():
        got = resources.decide(s, pr, affinity=set(range(12)),
                               env={"PER_RUN_MB": str(design.MB[name])})
        assert (got["workers"], got["limited_by"]) == w, name


FAKE_SR = r"""import json, os, sys
from pathlib import Path
w = sys.argv[sys.argv.index("--workers") + 1]
m = json.loads(Path(sys.argv[1]).read_text())
with open(Path(__file__).resolve().parents[3] / "gomea-results" / "trace.jsonl", "a") as fh:
    fh.write(json.dumps({"manifest": Path(sys.argv[1]).name, "workers": int(w),
                         "config": Path(sys.argv[1]).parent.name, "name": m["name"],
                         "arms": list(m["arms"]), "splits": m["splits"],
                         "mem": m["mem_limit_mb"], "out": sys.argv[2]}) + "\n")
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


def test_the_phase_runs_with_its_own_workers_and_the_partner_requirements(tmp_path):
    """The real orchestrate.py and phase_run.sh on the real 1bo and 1bo-a configs and the phase
    steps of both plans (the runner and the report are fakes). Without the partner summaries both
    steps are skipped; with them, the first step runs the three manifests of 1bo-a (the STEP
    arms) and the second those of 1bo (all arms), each with its own W, into the result
    directories of 1bo, and each report gets the same directories, report folder and partner
    directories, which resolve from the repository root."""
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
    for q in ("phase1bo", "phase1bo-a"):
        shutil.copytree(CONFIGS / q, repo / "configs" / "gomea" / q)
    first = dict(load(SERVER / "plan19.json")["steps"][1], id="first")
    second = dict(load(SERVER / "plan19b.json")["steps"][0], id="second")
    steps = [first, second]
    for s in steps:
        s["requires"] = [x for x in s["requires"] if x.startswith("summaries:")]
    plan = {"name": "t19", "state_dir": "server-run19-t", "steps": steps}
    (repo / "tools" / "server" / "plan-t19.json").write_text(json.dumps(plan))
    env = {k: v for k, v in os.environ.items()
           if k not in ("RETRY_FAILED", "REPRO_ONLY", "PLAN", "ORCH_CHAINED", "MAX_WORKERS",
                        "PHASE_CONFIG_DIR", "PER_RUN_MB", "RESERVE_MB", "MANIFEST_WORKERS",
                        "PYTHONPATH")}
    env.update(ORCH_NO_CHAIN="1", ORCH_POLL_S="1", ORCH_SCORES_S="100000",
               ORCH_BUNDLE_S="100000", PER_RUN_MB="1024")
    sd = res / "server-run19-t"

    def orchestrate():
        shutil.rmtree(sd, ignore_errors=True)
        subprocess.run([sys.executable, "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan-t19.json"], cwd=repo, env=env, capture_output=True,
                       text=True, timeout=120, check=True)
        return load(sd / "state.json")["steps"]

    st = orchestrate()
    assert [st[s["id"]]["status"] for s in steps] == ["skipped", "skipped"]
    assert "60 BASE-TLS summaries missing" in st["first"]["reason"]
    assert not (res / "trace.jsonl").exists()
    _write_partners(res, REQUIRES[1:])
    st = orchestrate()
    assert [st[s["id"]]["status"] for s in steps] == ["done", "done"]
    trace = [json.loads(x) for x in (res / "trace.jsonl").read_text().splitlines()]
    runs_, reports = [t for t in trace if "manifest" in t], [t for t in trace if "report" in t]
    assert [t["manifest"] for t in runs_] == design.MANIFESTS * 2
    assert [t["config"] for t in runs_] == ["phase1bo-a"] * 3 + ["phase1bo"] * 3
    assert all(t["splits"] == design.SPLITS for t in runs_)
    for t in runs_:
        assert t["mem"] == design.MB[t["manifest"]] and t["out"] == "../gomea-results/phase1bo"
        assert t["name"] == f"phase1bo-{t['manifest'][:-5]}"
    assert {a for t in runs_[:3] for a in t["arms"]} == set(design.STEP_ARMS)
    assert {a for t in runs_[3:] for a in t["arms"]} == set(design.ARMS)
    assert len(reports) == 2
    for t, cfg in zip(reports, ("phase1bo-a", "phase1bo"), strict=True):
        assert t["dirs"] == [f"../gomea-results/phase1bo/phase1bo-{x}"
                             for x in ("sr", "sr-100K", "sr-Dow")]
        assert t["report"][2].endswith(f"configs/gomea/{cfg}/spec.json")
        assert t["report"][3] == "../gomea-results/phase1bo/report-stage1"
        assert t["partners"] == design.REAL_PARTNER_DIRS
        assert all((repo / d).resolve() == (res / d.split("/", 2)[2]).resolve()
                   and (repo / d).is_dir() for d in t["partners"])
    events = [json.loads(x) for x in (sd / "events.jsonl").read_text().splitlines()]
    wd = [(e.get("manifest"), e["per_run_mb"]) for e in events if e["event"] == "workers_decision"]
    assert wd == [(None, 5120), ("sr-100K.json", 8192), ("sr-Dow.json", 8192)] * 2
