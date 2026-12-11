"""Server round 20: the plans (plan20.json, plan20b.json, plan20c.json and the smoke plan) and the
configuration of 1bp, as SERVER-ROUND20-PREREGISTRATION.md registers them.

Phase 1bp: the authors' C++ code base (GP-GOMEA 750220c with the exact evaluation limit of phase
1bn, built by setup.sh step 6b) against BASE-TLS of round 16 (../gomea-results/phase1bk/), on the
7 datasets of rounds 16 to 19 (the 100,000 arms without Dow), splits 81-90: GP-GOMEA (GPG-20K,
GPG-SIZE, GPG-100K, GPG-CPU; 270 runs) and SB (SB-LS, SB-LS-100K; 130 runs). Three plans:
round20 (the probe, then S0 and the A1 step; amendment A0: it chains to round20b), round20b (a
limited S0, then the GP-GOMEA manifests; it chains to round20c), round20c (the full config: the
SB manifests run with the A1 limits; it chains to round21). The smoke plan runs
all of it in miniature on OLD splits 1 and 2. The design is in tests/gomea/round20_design.py."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "gomea"
SERVER = REPO / "tools" / "server"
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "gomea"))
sys.path.insert(0, str(SERVER))
import gpgomea_sr_runner as gpg  # noqa: E402
import round20_design as design  # noqa: E402

# config set: (smoke, kind); kind "full", "gpg" (the GP-GOMEA manifests only) or "probe"
SETS = {"phase1bp": (False, "full"), "phase1bp-gpg": (False, "gpg"),
        "phase1bp-probe": (False, "probe"), "server-smoke20-1bp": (True, "full"),
        "server-smoke20-1bp-gpg": (True, "gpg"), "server-smoke20-1bp-probe": (True, "probe")}
NAMES = {"full": list(design.MANIFESTS), "gpg": design.GPG_MANIFESTS, "probe": list(design.PROBE)}


def load(path):
    return json.loads(path.read_text())


def stage1(q: Path) -> list[Path]:
    """The stage-1 GP-GOMEA manifests of phase_run.sh: gp.json, then gp-*.json without gp-ext-*."""
    return [q / "gp.json"] + sorted(f for f in q.glob("gp-*.json")
                                    if not f.name.startswith("gp-ext-"))


def _want(q):
    smoke, kind = SETS[q]
    if kind == "probe":
        return {m: design.probe_manifest(m, smoke) for m in design.PROBE}
    return {m: design.manifest(m, smoke) for m in NAMES[kind]}


# ---- the configuration


@pytest.mark.parametrize("q", list(SETS))
def test_the_configs_are_the_design(q):
    smoke, kind = SETS[q]
    d = CONFIGS / q
    assert sorted(f.name for f in d.iterdir()) == sorted(["spec.json", *NAMES[kind]])
    assert [f.name for f in stage1(d)] == NAMES[kind]  # the run order of phase_run.sh
    for m, want in _want(q).items():
        assert load(d / m) == want, m
    if kind == "probe":
        assert load(d / "spec.json") == design.probe_spec(
            "smoke20-1bp-probe" if smoke else "1bp-probe")
    else:
        phase, dirs = (("smoke20-1bp", design.SMOKE_PARTNER_DIRS) if smoke
                       else ("1bp", design.REAL_PARTNER_DIRS))
        assert load(d / "spec.json") == design.spec(phase, dirs)


def test_the_gpg_config_is_the_full_config_without_sb():
    """round20b runs 1bp with phase1bp-gpg: the same spec, and the same GP-GOMEA manifests (so
    the same result directories) as phase1bp, which round20c then runs in full."""
    for full, part in (("phase1bp", "phase1bp-gpg"),
                       ("server-smoke20-1bp", "server-smoke20-1bp-gpg")):
        for f in (CONFIGS / part).iterdir():
            assert load(f) == load(CONFIGS / full / f.name), f


def _arms():
    seen = {}
    for f in stage1(CONFIGS / "phase1bp"):
        for arm, a in load(f)["arms"].items():
            seen.setdefault(arm, []).append((f.name, a))
    return seen


def test_the_arms_of_the_preregistration():
    """Both tools: the server build, trainval with --validation (decision 3; the runner adds the
    flag), the target standardized, the progress check and the MOSES-style size. GP-GOMEA:
    +_*_p/ (decision 4), linear scaling, ERC, GOMEA, IMS 4_1, population 64 (decision 5). SB: the
    paper's RDOxLS+LS with +_*_aq (O1), population 500, --maxsize 500 and --caching (decisions 2,
    6)."""
    seen = _arms()
    assert sorted(seen) == sorted(a for a in design.ARMS if a != "SB-LS-DIAG")  # probe only
    for arm, uses in seen.items():
        for _, a in uses:
            assert a["binary"] == "../gomea-results/gpgomea-evallimit-build/gpgomea"
            assert "binary_sha256" not in a  # the server's build has its own hash (step 6b)
            assert a["train"] == "trainval"
            assert a["standardize_target"] is a["progress"] is a["moses_size"] is True
            argv = a["argv"]
            assert argv[argv.index("--functions") + 1] == (
                "+_*_p/" if arm.startswith("GPG") else "+_*_aq")  # O1: p/ has no Invert in SB
            assert "--validation" not in argv  # the runner adds it with the split's fraction
            assert "--time" not in argv  # GPG-CPU: in argv_by_dataset
            assert "--linearscaling" in argv
            if arm.startswith("GPG"):
                assert argv[:11] == design.COMMON
            else:
                assert argv[argv.index("--popsize") + 1] == "500"
                assert argv[argv.index("--maxsize") + 1] == "500"
                assert "--caching" in argv and "--gomea" not in argv
    first = {a: uses[0][1] for a, uses in seen.items()}
    ev = {a: first[a]["argv"][first[a]["argv"].index("--evaluations") + 1]
          for a in seen if a != "GPG-CPU"}
    assert ev == {"GPG-20K": "20000", "GPG-SIZE": "20000", "GPG-100K": "100000",
                  "SB-LS": "20000", "SB-LS-100K": "100000"}
    assert "--evaluations" not in first["GPG-CPU"]["argv"]
    for a in ("GPG-20K", "GPG-100K", "GPG-CPU"):
        h = first[a]["argv"]
        assert h[h.index("--initmaxtreeheight") + 1] == "4"
    assert "--initmaxtreeheight" not in first["GPG-SIZE"]["argv"]
    assert first["GPG-SIZE"]["argv_by_dataset"] == {  # decision 7
        d: ["--initmaxtreeheight", str(h)] for d, h in design.SIZE_HEIGHT.items()}
    assert design.SIZE_HEIGHT == {"Air": 5, "Con": 5, "Dow": 5, "EnC": 5, "EnH": 5, "Tow": 6,
                                  "Yac": 4}
    assert first["GPG-CPU"]["argv_by_dataset"] == {
        d: ["--time", str(t)] for d, t in design.BASE_TLS_MEDIAN_CPU_S.items()}


def test_the_cpu_limits_are_the_round_16_medians():
    """The values of the pre-registration ("GPG-CPU"): the median CPU seconds of BASE-TLS at
    20,000 on splits 81-90, rounded to whole seconds."""
    assert design.BASE_TLS_MEDIAN_CPU_S == {"Air": 560, "Con": 425, "Dow": 366, "EnC": 320,
                                           "EnH": 345, "Tow": 1896, "Yac": 305}
    assert sum(design.BASE_TLS_MEDIAN_CPU_S.values()) * 10 == 42170  # about 11.7 CPU-h


def _fake_datasets(root: Path) -> Path:
    for ds in design.DS7:
        sd = root / ds / "splits"
        sd.mkdir(parents=True)
        (sd / "splits.json").write_text(json.dumps({"gpgomea_validation_fraction": 0.33}))
    return root


def _jobs(q, tmp_path):
    ddir = _fake_datasets(tmp_path / "data")
    jobs = []
    for f in stage1(CONFIGS / q):
        m = {**load(f), "datasets_dir": str(ddir)}
        for j in gpg.expand(m, tmp_path / "out", REPO):
            j["_manifest"] = f.name
            jobs.append(j)
    return jobs


@pytest.mark.parametrize("q", ["phase1bp", "server-smoke20-1bp"])
def test_the_jobs(q, tmp_path):
    """The runner's jobs: 400 runs (the smoke 80), one for each (dataset, split, arm), each with
    the arm's argv plus its dataset flags, --validation with the split's fraction, trainval and
    the memory limit of its manifest."""
    smoke = SETS[q][0]
    jobs = _jobs(q, tmp_path)
    for j in jobs:
        _, _, mb, cap = design.MANIFESTS[j["_manifest"]]
        assert j["mem_limit_mb"] == mb
        assert j["wall_cap_s"] == (design.SMOKE_WALL_CAP_S if smoke else cap)
        assert j["moses_size"] and j["progress"] and j["standardize_target"]
        assert j["argv"][-2:] == ["--validation", "0.33"]  # the runner adds it last
        assert j["train_file"].endswith("trainval_std.dat")
        assert j["src_train_file"].endswith("trainval.dat")
    keys = [(j["task"], j["arm"], j["seed"]) for j in jobs]
    assert len(keys) == len(set(keys))
    splits = design.SMOKE_SPLITS if smoke else design.SPLITS
    want = {(d, a, s) for a in ("GPG-20K", "GPG-SIZE", "GPG-CPU", "SB-LS") for d in design.DS7
            for s in splits}
    want |= {(d, a, s) for a in ("GPG-100K", "SB-LS-100K") for d in design.DS6 for s in splits}
    assert set(keys) == want
    assert len(keys) == (80 if smoke else 400)
    assert sum(j["arm"].startswith("SB") for j in jobs) == (26 if smoke else 130)
    cpu = [j for j in jobs if j["arm"] == "GPG-CPU"]
    assert cpu[0]["task"] == "Tow"  # the longest runs start first
    for j in cpu:
        t = design.SMOKE_TIME_S if smoke else design.BASE_TLS_MEDIAN_CPU_S[j["task"]]
        assert j["argv"][-4:-2] == ["--time", str(t)]


def test_the_sb_memory_classes():
    """Decision 2b: the SB runs of each dataset are in one memory class (one manifest); the
    small datasets have one class for each budget, Air and Tow one class each."""
    cls = {}
    for m in design.SB_MANIFESTS:
        ds, arms, _, _ = design.MANIFESTS[m]
        for d in ds:
            for a in arms:
                assert (d, a) not in cls
                cls[(d, a)] = m
    assert {d for d, _ in cls} == set(design.DS7)
    assert {cls[("Air", a)] for a in design.SB_ARMS} == {"gp-sb3-Air.json"}
    assert {cls[("Tow", a)] for a in design.SB_ARMS} == {"gp-sb4-Tow.json"}
    assert ("Dow", "SB-LS-100K") not in cls


def test_the_probe_jobs(tmp_path):
    """The probe: 15 runs. The SB memory probe (decision 2a): SB-LS on Tow and Air, split 81,
    20,000 evaluations, 24,576 MB. The GP-GOMEA pilot: Con and Yac, old split 1, all 4 arms; Tow,
    old split 1, GPG-CPU. O2: SB-LS on the D1 build and on the build of step 6b, Con and Yac, old
    split 1, the same argv and seed (the D1 check compares them)."""
    jobs = _jobs("phase1bp-probe", tmp_path)
    keys = {(j["task"], j["arm"], j["seed"]) for j in jobs}
    assert len(jobs) == len(keys) == 15
    sb = [j for j in jobs if j["arm"] == "SB-LS" and j["seed"] == 81]
    assert {j["task"] for j in sb} == {"Tow", "Air"}
    for j in sb:
        assert j["mem_limit_mb"] == 24576
        assert j["argv"][j["argv"].index("--evaluations") + 1] == "20000"
    diag = {(j["task"], j["arm"]): j for j in jobs if j["_manifest"] == "gp-sb-diag.json"}
    assert set(diag) == {(d, a) for d in ("Con", "Yac") for a in ("SB-LS", "SB-LS-DIAG")}
    for d in ("Con", "Yac"):
        ref, dg = diag[(d, "SB-LS")], diag[(d, "SB-LS-DIAG")]
        assert ref["seed"] == dg["seed"] == 1
        assert dg["argv"][0].endswith("gpgomea-rdodiag-build/gpgomea")
        assert ref["argv"][0].endswith("gpgomea-evallimit-build/gpgomea")
        assert dg["argv"][11:] == ref["argv"][11:]  # the arm argv and --validation
        assert dg["argv"][7:9] == ref["argv"][7:9] == ["--seed", "1"]
    gp = {k for k in keys if k[1].startswith("GPG")}
    assert gp == ({(d, a, 1) for d in ("Con", "Yac") for a in design.GPG_ARMS}
                  | {("Tow", "GPG-CPU", 1)})
    for j in jobs:  # the same argv as the main runs
        assert j["argv"][-2:] == ["--validation", "0.33"]


def test_splits_81_to_90_and_no_extension():
    for q, (smoke, kind) in SETS.items():
        for f in stage1(CONFIGS / q):
            s = load(f)["splits"]
            if smoke:
                assert set(s) <= {1, 2}, f  # the smoke never uses splits 81-90
            elif kind != "probe":
                assert s == list(range(81, 91)), f
        assert not list((CONFIGS / q).glob("*-ext-*.json"))
        if kind != "probe":
            assert load(CONFIGS / q / "spec.json")["extend"] is False


def test_each_run_has_its_partner_in_round_16():
    """Each arm's partner arm runs in round 16 on the same datasets and splits."""
    m16 = {f.name: load(f) for f in (CONFIGS / "phase1bk").glob("sr*.json")}
    have = {(d, a, s) for m in m16.values() for d in m["datasets"] for a in m["arms"]
            for s in m["splits"]}
    for f in stage1(CONFIGS / "phase1bp"):
        m = load(f)
        for arm in m["arms"]:
            for d in m["datasets"]:
                for s in m["splits"]:
                    assert (d, design.PARTNERS[arm], s) in have, (d, arm, s)


def test_the_families_of_the_preregistration():
    """Decision 11: P = every equal-evaluation contrast (4, Holm across the 4); M = GPG-SIZE and
    GPG-CPU; S = secondary. Dow is out of every verdict (decision 10)."""
    fams = {f["name"]: f for f in load(CONFIGS / "phase1bp" / "spec.json")["contrast_families"]}
    assert list(fams) == ["P", "M", "S", "D", "DD"]
    assert [c[:3] for c in fams["P"]["contrasts"]] == [
        ["gpg20k-vs-basetls", "GPG-20K", "BASE-TLS"],
        ["gpg100k-vs-basetls100k", "GPG-100K", "BASE-TLS-100K"],
        ["sb-vs-basetls", "SB-LS", "BASE-TLS"],
        ["sb100k-vs-basetls100k", "SB-LS-100K", "BASE-TLS-100K"]]
    assert [c[:3] for c in fams["M"]["contrasts"]] == [
        ["gpgsize-vs-basetls", "GPG-SIZE", "BASE-TLS"],
        ["gpgcpu-vs-basetls", "GPG-CPU", "BASE-TLS"]]
    assert all(c[-1] == "test_nmse" for k in ("P", "M") for c in fams[k]["contrasts"])
    assert fams["P"]["role"] == "primary"
    assert fams["M"]["role"] == fams["S"]["role"] == "secondary"
    assert len(fams["S"]["contrasts"]) == 22
    assert fams["DD"]["problems"] == ["Dow"]
    spec = load(CONFIGS / "phase1bp" / "spec.json")
    assert spec["pooled_problems"] == design.DS6
    assert spec["gpgomea_moses_size"] is True and spec["size_terms"] is True
    assert spec["partners"]["pairs"] == design.PARTNERS


def test_the_specs_pass_the_report_checks():
    import linkage_report
    import partner_report
    import phase_report

    for q in SETS:
        spec = load(CONFIGS / q / "spec.json")
        assert phase_report._round13_keys(spec) is None
        assert linkage_report.check_spec(spec, phase_report.METRICS) is None
        assert partner_report.check_spec(spec) is None


# ---- the plans


def test_the_probe_plan_runs_a1_and_chains_to_round20b():
    """Decision 2a: the probe is the first step, then S0. Amendment A0 (2026-12-11) replaces the
    stop: the A1 step (round20_a1.py) follows S0, and the plan chains to round20b."""
    p = load(SERVER / "plan20.json")
    assert p["state_dir"] == "server-run20" and p["then"] == "round20b"
    probe, check, s0, a1 = p["steps"]
    assert a1["id"] == "a1" and a1["type"] == "choice"
    assert check == design.rdodiag_step("phase1bp-probe", "rdodiag-check")
    assert check["argv"][2] == "{results}/phase1bp-probe/" + design.probe_manifest(
        "gp-sb-diag.json")["name"]
    assert probe["id"] == "probe" and probe["phase"] == "phase1bp-probe"
    assert probe["requires"] == design.PROBE_REQUIRES and "config_dir" not in probe
    assert s0 == {"id": "S0", "type": "check", "pytest": {}, "repro": {}}
    assert "STOPS" not in p["description"] and "round20b" in p["description"]


def test_round20b_runs_the_gpg_arms_then_chains_to_round20c():
    p = load(SERVER / "plan20b.json")
    assert p["state_dir"] == "server-run20b" and p["then"] == "round20c"
    s0, step = p["steps"]
    assert s0["pytest"] == {"args": design.ROUND20B_PYTEST} and s0["repro"] == {"skip": True}
    for t in s0["pytest"]["args"]:
        assert (REPO / t).exists(), t
    assert step["phase"] == "phase1bp"
    assert step["config_dir"] == "{repo}/configs/gomea/phase1bp-gpg"
    assert step["requires"] == design.REQUIRES
    c = load(SERVER / "plan20c.json")
    assert c["state_dir"] == "server-run20c" and c["then"] == "round21"  # amendment A0
    (full,) = c["steps"]
    assert full["phase"] == "phase1bp" and "config_dir" not in full
    assert full["requires"] == design.REQUIRES


def test_the_smoke_plan():
    p = load(SERVER / "plan20-smoke.json")
    assert p["state_dir"] == "server-run20-smoke" and "then" not in p
    s0, probe, check, partners_step, gpg_step, full = p["steps"]
    assert check["type"] == "choice" and check["argv"][2].endswith(
        design.probe_manifest("gp-sb-diag.json", True)["name"])
    for t in s0["pytest"]["args"]:
        assert (REPO / t).exists(), t
    assert "tests/gomea/test_round20_sb_manifests.py" in s0["pytest"]["args"]
    assert s0["repro"] == {"only": ["1ae-mux11-GOMEA-s3001"]}
    assert probe["phase"] == "server-smoke20-1bp-probe"
    assert probe["requires"] == design.SMOKE_PROBE_REQUIRES
    assert partners_step["phase"] == "server-smoke19-1bk"
    assert gpg_step["phase"] == full["phase"] == "server-smoke20-1bp"
    assert gpg_step["config_dir"] == "{repo}/configs/gomea/server-smoke20-1bp-gpg"
    assert gpg_step["requires"] == full["requires"] == design.SMOKE_REQUIRES


PHASE_STEPS = [("plan20.json", "probe", "phase1bp-probe"),
               ("plan20b.json", "phase1bp", "phase1bp-gpg"),
               ("plan20c.json", "phase1bp", "phase1bp"),
               ("plan20-smoke.json", "smoke20-probe", "server-smoke20-1bp-probe"),
               ("plan20-smoke.json", "smoke20-1bp-gpg", "server-smoke20-1bp-gpg"),
               ("plan20-smoke.json", "smoke20-1bp", "server-smoke20-1bp")]


@pytest.mark.parametrize("plan, sid, q", PHASE_STEPS)
def test_the_plan_gives_each_manifest_the_per_run_mb_of_its_memory_limit(plan, sid, q):
    step = next(s for s in load(SERVER / plan)["steps"] if s["id"] == sid)
    per = step["manifest_per_run_mb"]
    assert step["per_run_mb"] == 2048
    for f in stage1(CONFIGS / q):
        assert per.get(f.name, step["per_run_mb"]) == load(f)["mem_limit_mb"], f
    assert set(per) <= {f.name for f in stage1(CONFIGS / q)}


def test_the_partner_requirements_name_the_partner_directories_of_the_spec():
    for plan, sid, q in PHASE_STEPS:
        if "probe" in q:
            continue
        step = next(s for s in load(SERVER / plan)["steps"] if s["id"] == sid)
        dirs = load(CONFIGS / q / "spec.json")["partners"]["dirs"]
        reqs = [r for r in step["requires"] if r.startswith("summaries:")]
        assert ["../gomea-results/" + r.split(":")[1] for r in reqs] == dirs, plan
        n = 0
        for r in reqs:
            _, _, arm, names, span = r.split(":")
            lo, hi = (int(x) for x in span.split("-"))
            n += len(names.split(",")) * (hi - lo + 1)
        assert n == (26 if "smoke" in plan else 130)


def test_only_the_round20_chain_chains_to_its_plans():
    """Amendment A0 (2026-12-11): round20 -> round20b -> round20c -> round21, and no other plan
    names one of them."""
    want = {"plan20.json": "round20b", "plan20b.json": "round20c", "plan20c.json": "round21"}
    for f in SERVER.glob("plan*.json"):
        t = load(f).get("then")
        if f.name in want:
            assert t == want[f.name], f
        else:
            assert t not in ("round20", "smoke20", "round20b", "round20c", "round21"), f


@pytest.mark.parametrize("name, plan, forward", [
    ("round20", "plan20.json", ["plan20.json", "plan20b.json", "plan20c.json", "plan21.json"]),
    ("smoke20", "plan20-smoke.json", ["plan20-smoke.json"]),
    ("round20b", "plan20b.json", ["plan20b.json", "plan20c.json", "plan21.json"]),
    ("round20c", "plan20c.json", ["plan20c.json", "plan21.json"])])
def test_plan_names_resolve(name, plan, forward):
    r = subprocess.run(
        ["bash", "-c", f'source tools/server/_common.sh --plan {name}; echo "$PLAN"'],
        cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / plan)
    import chain
    assert chain.PLAN_FILES[name] == plan
    assert [f.name for f in chain.forward(SERVER / plan)] == forward


@pytest.mark.parametrize("script", ["_common.sh", "start.sh", "stop.sh", "status.sh",
                                    "install_autostart.sh"])
def test_help_text_names_the_plans(script):
    assert "round19b|smoke19b|round20|smoke20|round20b|round20c|FILE" in (
        SERVER / script).read_text()


# ---- the requirement of the patched build, and the bundle


def test_the_evallimit_requirement(tmp_path, monkeypatch):
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    r = orchestrate.Round(SERVER / "plan20.json")
    assert "not built" in r.requirement("gpgomea-evallimit")
    j = tmp_path / "server-run" / "gpgomea-evallimit-build.json"
    j.parent.mkdir(parents=True)
    j.write_text(json.dumps({"ok": False, "error": "the build failed"}))
    assert "build failed" in r.requirement("gpgomea-evallimit")
    j.write_text(json.dumps({"ok": True, "exact": False}))
    assert "did not stop at its limit" in r.requirement("gpgomea-evallimit")
    j.write_text(json.dumps({"ok": True, "exact": True}))
    assert "missing" in r.requirement("gpgomea-evallimit")
    b = tmp_path / "gpgomea-evallimit-build" / "gpgomea"
    b.parent.mkdir()
    b.write_text("#!/bin/sh\n")
    b.chmod(0o755)
    assert r.requirement("gpgomea-evallimit") is None


def test_the_bundle_holds_the_progress_and_the_build_record(tmp_path, monkeypatch):
    import orchestrate

    monkeypatch.setattr(orchestrate, "RES", tmp_path)
    r = orchestrate.Round(SERVER / "plan20c.json")
    d = tmp_path / "phase1bp" / "phase1bp-gp-sb4-Tow" / "runs" / "Tow__SB-LS__s81"
    d.mkdir(parents=True)
    for f in ("summary.json", "progress.csv", "stdout.txt", "stats_generations.txt",
              "trainval_std.dat", "test_std.dat", "train_scaled.csv"):
        (d / f).write_text("x\n")
    sr = tmp_path / "server-run"
    sr.mkdir()
    for f in ("gpgomea-evallimit-build.json", "gpgomea-evallimit-smoke.json",
              "gpgomea-rdodiag-build.json"):
        (sr / f).write_text("{}\n")
    with tarfile.open(orchestrate.make_bundle(r)) as tf:
        names = tf.getnames()
    runs = {n.rsplit("/", 1)[1] for n in names if "/runs/" in n}
    assert runs == {"summary.json", "progress.csv"}
    assert "gomea-results/server-run/gpgomea-evallimit-build.json" in names
    assert "gomea-results/server-run/gpgomea-evallimit-smoke.json" in names
    assert "gomea-results/server-run/gpgomea-rdodiag-build.json" in names


# ---- W, and the real orchestrator and phase_run.sh on the real config


def test_server_workers(tmp_path):
    """On the server (CPU quota 12, cgroup 65,536 MB; round 19 environment.json): 2,048 MB gives
    W 11 (the CPUs), 6,144 MB W 9, 8,192 MB W 7, 16,384 MB W 3, 24,576 MB W 2 (memory)."""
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
    want = {2048: (11, "cpu"), 6144: (9, "memory"), 8192: (7, "memory"),
            16384: (3, "memory"), 24576: (2, "memory")}
    for mb, w in want.items():
        got = resources.decide(s, pr, affinity=set(range(12)), env={"PER_RUN_MB": str(mb)})
        assert (got["workers"], got["limited_by"]) == w, mb
        assert design.server_w(mb) == w[0], mb
    mbs = {v[2] for v in design.MANIFESTS.values()} | {v[3] for v in design.PROBE.values()}
    assert mbs <= set(want)


FAKE_GP = r"""import json, sys
from pathlib import Path
w = sys.argv[sys.argv.index("--workers") + 1]
m = json.loads(Path(sys.argv[1]).read_text())
with open(Path(__file__).resolve().parents[3] / "gomea-results" / "trace.jsonl", "a") as fh:
    fh.write(json.dumps({"manifest": Path(sys.argv[1]).name, "workers": int(w),
                         "name": m["name"], "arms": list(m["arms"]), "splits": m["splits"],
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
                         "partners": spec.get("partners", {}).get("dirs")}) + "\n")
"""


def test_the_three_phase_steps_run_their_manifests_with_their_own_workers(tmp_path):
    """The real orchestrate.py and phase_run.sh on the real configs and the phase steps of
    plan20 (the probe), plan20b (1bp with config_dir phase1bp-gpg) and plan20c (1bp in full);
    the runner and the report are fakes. Without the patched build the steps are skipped; with
    it and the partner summaries, each step runs its manifests in the registered order, each with
    the W of its memory limit, and the report gets their result directories."""
    repo, res = tmp_path / "pyMoses", tmp_path / "gomea-results"
    (repo / "tools" / "server").mkdir(parents=True)
    res.mkdir()
    for f in SERVER.iterdir():
        if f.suffix in (".py", ".sh"):
            shutil.copy(f, repo / "tools" / "server" / f.name)
    g = repo / "tools" / "gomea"
    g.mkdir()
    shutil.copy(REPO / "tools" / "gomea" / "phase_run.sh", g / "phase_run.sh")
    (g / "gpgomea_sr_runner.py").write_text(FAKE_GP)
    (g / "moses_sr_runner.py").write_text("raise SystemExit('no MOSES runner in round 20')\n")
    (g / "phase_report.py").write_text(FAKE_REPORT)
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").symlink_to(sys.executable)
    for q in ("phase1bp", "phase1bp-gpg", "phase1bp-probe"):
        shutil.copytree(CONFIGS / q, repo / "configs" / "gomea" / q)
    steps = []
    for plan, sid, _ in PHASE_STEPS[:3]:
        st = dict(next(s for s in load(SERVER / plan)["steps"] if s["id"] == sid),
                  id=plan.split(".")[0])
        st["requires"] = [x for x in st["requires"] if not x.startswith("datasets:")]
        steps.append(st)
    plan = {"name": "t20", "state_dir": "server-run20-t", "steps": steps}
    (repo / "tools" / "server" / "plan-t20.json").write_text(json.dumps(plan))
    env = {k: v for k, v in os.environ.items()
           if k not in ("RETRY_FAILED", "REPRO_ONLY", "PLAN", "ORCH_CHAINED", "MAX_WORKERS",
                        "PHASE_CONFIG_DIR", "PER_RUN_MB", "RESERVE_MB", "MANIFEST_WORKERS",
                        "PYTHONPATH")}
    env.update(ORCH_NO_CHAIN="1", ORCH_POLL_S="1", ORCH_SCORES_S="100000",
               ORCH_BUNDLE_S="100000", PER_RUN_MB="1024")
    sd = res / "server-run20-t"

    def orchestrate():
        shutil.rmtree(sd, ignore_errors=True)
        (res / "trace.jsonl").unlink(missing_ok=True)
        subprocess.run([sys.executable, "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan-t20.json"], cwd=repo, env=env, capture_output=True,
                       text=True, timeout=120, check=True)
        return load(sd / "state.json")["steps"]

    st = orchestrate()
    assert all(v["status"] == "skipped" and "not built" in v["reason"] for v in st.values())
    (res / "server-run").mkdir()
    (res / "server-run" / "gpgomea-evallimit-build.json").write_text(
        json.dumps({"ok": True, "exact": True}))
    b = res / "gpgomea-evallimit-build" / "gpgomea"
    b.parent.mkdir()
    b.write_text("#!/bin/sh\n")
    b.chmod(0o755)
    st = orchestrate()
    assert st["plan20"]["status"] == "done", st  # the probe needs no partner
    for k in ("plan20b", "plan20c"):
        assert st[k]["status"] == "skipped" and "60 BASE-TLS summaries missing" in st[k]["reason"]
    for q in steps[1]["requires"][1:]:
        _, rel, arm, names, span = q.split(":")
        lo, hi = (int(x) for x in span.split("-"))
        for a in names.split(","):
            for k in range(lo, hi + 1):
                d = res / rel / "runs" / f"{a}__{arm}__s{k}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "summary.json").write_text(json.dumps(
                    {"task": a, "arm": arm, "seed": k, "status": "ok"}))
    st = orchestrate()
    assert all(v["status"] == "done" for v in st.values()), st
    trace = [json.loads(x) for x in (res / "trace.jsonl").read_text().splitlines()]
    events = [json.loads(x) for x in (sd / "events.jsonl").read_text().splitlines()]
    wd = [(e["phase"], e.get("manifest"), e["per_run_mb"], e["workers"]) for e in events
          if e["event"] == "workers_decision"]
    runs_ = [t for t in trace if "manifest" in t]
    reports = [t for t in trace if "report" in t]
    groups = [("phase1bp-probe", list(design.PROBE)), ("phase1bp", design.GPG_MANIFESTS),
              ("phase1bp", list(design.MANIFESTS))]
    i = 0
    for (phase, names), rep in zip(groups, reports, strict=True):
        got, i = runs_[i:i + len(names)], i + len(names)
        assert [t["manifest"] for t in got] == names
        assert rep["dirs"] == [t["out"] + "/" + t["name"] for t in got]
        assert rep["report"][3] == f"../gomea-results/{phase}/report-stage1"
        for t in got:
            assert t["out"] == f"../gomea-results/{phase}"
            mb = (design.PROBE[t["manifest"]][3] if phase.endswith("probe")
                  else design.MANIFESTS[t["manifest"]][2])
            assert t["mem"] == mb
            # each manifest runs with the W of its own memory limit
            want_w = next(w for p, m, per, w in wd if p == phase and per == mb
                          and m in (None, t["manifest"]))
            assert t["workers"] == want_w
    assert i == len(runs_)
    assert reports[2]["partners"] == design.REAL_PARTNER_DIRS
    assert reports[0]["partners"] is None  # the probe has no partner
    assert [t["arms"] for t in runs_[-4:]] == [["SB-LS"], ["SB-LS-100K"], design.SB_ARMS,
                                               design.SB_ARMS]


# ---- O2: the diagnostic build D1 (setup.sh step 6c), its output line and the D1 check

DIFF = REPO / "docs" / "gomea" / "round20" / "gpgomea-rdodiag.diff"
COUNTERS = ["rdo_calls", "rdo_impossible", "rdo_no_branch", "lib_query_nonfinite",
            "lib_search_inf", "const_inserts", "const_inserts_after_inf"]


def test_setup_step_6c_checks_the_patch_and_is_not_fatal():
    import hashlib
    text = (SERVER / "setup.sh").read_text()
    sha = hashlib.sha256(DIFF.read_bytes()).hexdigest()
    assert f"GPG_RD_DIFF_SHA={sha}" in text
    assert "GPG_RD_DIFF=docs/gomea/round20/gpgomea-rdodiag.diff" in text
    assert "GPG_B4=$RES/gpgomea-rdodiag-build" in text
    assert "\n    step_gpgomea_evallimit\n    step_gpgomea_rdodiag\n" in text
    assert "gpgomea-rd:*|*:OK) ;;" in text  # not fatal
    assert design.RDODIAG_BINARY == "../gomea-results/gpgomea-rdodiag-build/gpgomea"
    assert subprocess.run(["bash", "-n", str(SERVER / "setup.sh")]).returncode == 0


def test_the_d1_patch_only_counts():
    """D1 adds counters and one stdout line. It removes no line of the authors' code, apart from
    `if (!branch)`, which it puts in braces with a counter; it calls no random number and
    changes no value."""
    lines = DIFF.read_text().splitlines()
    removed = [x[1:].strip() for x in lines if x.startswith("-") and not x.startswith("---")]
    assert removed == ["if (!branch)"]
    added = [x[1:].strip() for x in lines if x.startswith("+") and not x.startswith("+++")]
    code = [x for x in added if x and not x.startswith(("//", "/*", "*", "#"))]
    for x in code:
        assert "rand" not in x, x
        assert ("RDODiag::" in x or x.startswith(("inline std::atomic", "namespace RDODiag", "<<",
                                                  "cout <<", "if (", "}", "if (!branch) {",
                                                  "return o;"))), x
    for c in COUNTERS:
        assert sum(f"RDODiag::{c}++" in x for x in added) == 1, c
        assert f'"\\t{c}=" << RDODiag::{c}' in DIFF.read_text() or (
            f'"RDO diagnostics:\\t{c}=" << RDODiag::{c}' in DIFF.read_text()), c
    assert "result.txt does not change" in DIFF.read_text()


def test_the_runner_reads_the_d1_line():
    out = ("Best solution found:\t(x0+x1)\nNumber of nodes:\t3\nTrain fit:\t1.0\nTest fit:\t2.0\n"
           "Evaluations:\t1001\n")
    assert "rdo_diag" not in gpg.parse_stdout(out)
    line = "RDO diagnostics:\t" + "\t".join(f"{c}={i}" for i, c in enumerate(COUNTERS)) + "\n"
    assert gpg.parse_stdout(out + line)["rdo_diag"] == {c: i for i, c in enumerate(COUNTERS)}


def _diag_runs(root: Path, prog_diag="(x0+x1)", diag=True):
    for task in ("Con", "Yac"):
        for arm, prog in (("SB-LS", "(x0+x1)"), ("SB-LS-DIAG", prog_diag)):
            d = root / "runs" / f"{task}__{arm}__s1"
            d.mkdir(parents=True)
            s = {"task": task, "arm": arm, "seed": 1, "status": "ok", "final_program": prog,
                 "actual_evals": 20000, "evaluations": 20001.0, "final_program_nodes": 3.0}
            if arm == "SB-LS-DIAG" and diag:
                s["rdo_diag"] = {c: 1 for c in COUNTERS}
            (d / "summary.json").write_text(json.dumps(s))
    return root


def _diag_inputs(tmp_path: Path, record_ok=True, record_sha=None):
    """The probe manifest gp-sb-diag.json with its D1 binary in tmp_path, and the build record
    of setup.sh step 6c."""
    import hashlib
    b = tmp_path / "bin" / "gpgomea"
    b.parent.mkdir(parents=True, exist_ok=True)
    b.write_text("#!/bin/sh\n")
    m = load(CONFIGS / "phase1bp-probe" / "gp-sb-diag.json")
    m["arms"]["SB-LS-DIAG"]["binary"] = str(b)
    mp = tmp_path / "gp-sb-diag.json"
    mp.write_text(json.dumps(m))
    rec = tmp_path / "server-run" / "gpgomea-rdodiag-build.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    sha = record_sha or hashlib.sha256(b.read_bytes()).hexdigest()
    rec.write_text(json.dumps({"ok": record_ok, "binary": str(b), "binary_sha256": sha}))
    return mp, rec, b


def _check(res: Path, out: Path, mp: Path, rec: Path) -> int:
    import rdodiag_compare
    return rdodiag_compare.main([str(res), str(out), "--manifest", str(mp),
                                 "--build-record", str(rec)])


def _drop_task(res):  # RV16 F1: one task missing (no Yac run at all)
    for d in (res / "runs").glob("Yac__*"):
        shutil.rmtree(d)


def _drop_summary(res):  # RV16 F1: one summary missing (the Con reference run)
    (res / "runs" / "Con__SB-LS__s1" / "summary.json").unlink()


def _change_binary(b):  # the D1 binary is not the one that step 6c recorded
    b.write_text("#!/bin/sh\n# another build\n")


@pytest.mark.parametrize("kw, damage, record, ok", [
    ({}, None, {}, True),
    ({"prog_diag": "(x0*x1)"}, None, {}, False),
    ({"diag": False}, None, {}, False),
    ({}, "task", {}, False),
    ({}, "summary", {}, False),
    ({}, "binary", {}, False),
    ({}, None, {"record_ok": False}, False),
    ({}, None, {"record_sha": "0" * 64}, False),
])
def test_the_d1_check(tmp_path, kw, damage, record, ok):
    res = _diag_runs(tmp_path / "r", **kw)
    mp, rec, b = _diag_inputs(tmp_path, **record)
    if damage == "task":
        _drop_task(res)
    elif damage == "summary":
        _drop_summary(res)
    elif damage == "binary":
        _change_binary(b)
    out = tmp_path / "state" / "rdodiag-check.json"
    assert _check(res, out, mp, rec) == (0 if ok else 1)
    r = load(out)
    assert r["ok"] is ok
    # the expected pairs come from the manifest, also when a run is missing
    assert [(t["task"], t["seed"]) for t in r["tasks"]] == [("Con", 1), ("Yac", 1)]
    assert r["binary"]["ok"] is (damage != "binary" and not record)
    if damage == "task":
        assert [t["ok"] for t in r["tasks"]] == [True, False]
        assert r["tasks"][1]["ref_status"] == r["tasks"][1]["diag_status"] == "missing"
    if damage == "summary":
        assert [t["ok"] for t in r["tasks"]] == [False, True]
        assert r["tasks"][0]["ref_status"] == "missing"


def test_the_d1_check_without_runs_or_record_fails(tmp_path):
    mp, rec, _ = _diag_inputs(tmp_path)
    out = tmp_path / "o.json"
    assert _check(tmp_path / "empty", out, mp, rec) == 1
    assert [t["ok"] for t in load(out)["tasks"]] == [False, False]
    res = _diag_runs(tmp_path / "r")
    assert _check(res, out, mp, tmp_path / "no-record.json") == 1
    assert load(out)["binary"]["record_ok"] is False


@pytest.mark.parametrize("plan, sid, phase", [("plan20.json", "rdodiag-check", "phase1bp-probe"),
                                              ("plan20-smoke.json", "smoke20-rdodiag-check",
                                               "server-smoke20-1bp-probe")])
def test_the_d1_check_step_names_the_manifest_and_the_build_record(plan, sid, phase):
    step = next(s for s in load(SERVER / plan)["steps"] if s["id"] == sid)
    a = step["argv"]
    assert a[a.index("--manifest") + 1] == f"configs/gomea/{phase}/gp-sb-diag.json"
    assert (REPO / a[a.index("--manifest") + 1]).is_file()
    assert a[a.index("--build-record") + 1] == "{results}/server-run/gpgomea-rdodiag-build.json"


# ---- RV16 F3: setup.sh steps 6b and 6c record and compare measured hashes; a rebuild first
# moves the old binary away


def _setup_functions() -> str:
    text = (SERVER / "setup.sh").read_text()
    out = []
    for name in ("gpg_fast_ok() {", "gpg_retire() {"):
        i = text.index(name)
        out.append(text[i:text.index("\n}\n", i) + 3])
    return "".join(out)


def _bash(tmp_path: Path, script: str) -> int:
    (tmp_path / ".venv" / "bin").mkdir(parents=True, exist_ok=True)
    py = tmp_path / ".venv" / "bin" / "python"
    if not py.exists():
        py.symlink_to(sys.executable)
    return subprocess.run(["bash", "-c", _setup_functions() + script], cwd=tmp_path,
                          env={**os.environ, "GPG_LOG": str(tmp_path / "gpg.log")}).returncode


def _sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("damage, rc", [(None, 0), ("binary", 1), ("patch file", 1),
                                         ("record patch", 1), ("record not ok", 1),
                                         ("not exact", 1), ("no record", 1)])
def test_the_fast_path_compares_measured_hashes(tmp_path, damage, rc):
    b, diff, rec = tmp_path / "gpgomea", tmp_path / "x.diff", tmp_path / "build.json"
    b.write_text("binary 1\n")
    diff.write_text("patch 1\n")
    want = _sha(diff)
    d = {"ok": True, "exact": True, "binary_sha256": _sha(b), "diff_sha256": want}
    if damage == "binary":
        b.write_text("binary 2 (stale or changed)\n")
    elif damage == "patch file":
        diff.write_text("patch 2\n")
    elif damage == "record patch":
        d["diff_sha256"] = "0" * 64
    elif damage == "record not ok":
        d["ok"] = False
    elif damage == "not exact":
        d["exact"] = False
    if damage != "no record":
        rec.write_text(json.dumps(d))
    assert _bash(tmp_path, f'gpg_fast_ok "{rec}" "{b}" exact "diff_sha256={diff}={want}"') == rc


def test_the_fast_path_without_an_extra_key_checks_both_patches(tmp_path):
    b, d1, d2, rec = (tmp_path / "gpgomea", tmp_path / "a.diff", tmp_path / "b.diff",
                      tmp_path / "rd.json")
    for f, t in ((b, "bin"), (d1, "el"), (d2, "rd")):
        f.write_text(t)
    rec.write_text(json.dumps({"ok": True, "binary_sha256": _sha(b),
                               "evallimit_diff_sha256": _sha(d1),
                               "rdodiag_diff_sha256": _sha(d2)}))
    args = (f'"{rec}" "{b}" "" "evallimit_diff_sha256={d1}={_sha(d1)}" '
            f'"rdodiag_diff_sha256={d2}={_sha(d2)}"')
    assert _bash(tmp_path, f"gpg_fast_ok {args}") == 0
    d2.write_text("rd 2")
    assert _bash(tmp_path, f"gpg_fast_ok {args}") == 1


def test_a_rebuild_moves_the_old_binary_away(tmp_path):
    b = tmp_path / "build" / "gpgomea"
    b.parent.mkdir()
    b.write_text("old")
    assert _bash(tmp_path, f'gpg_retire "{b}"') == 0
    assert not b.exists() and (b.parent / "gpgomea.stale").read_text() == "old"
    assert _bash(tmp_path, f'gpg_retire "{b}"') == 0  # no binary: nothing to do


def test_steps_6b_and_6c_use_the_measured_hashes():
    text = (SERVER / "setup.sh").read_text()
    b6 = text[text.index("step_gpgomea_evallimit() {"):text.index("# ---- 6c.")]
    c6 = text[text.index("step_gpgomea_rdodiag() {"):text.index("# ---- 7. environment")]
    for body, binary in ((b6, "$GPG_B3/gpgomea"), (c6, "$GPG_B4/gpgomea")):
        fast = body.index("gpg_fast_ok")
        retire = body.index(f'gpg_retire "{binary}"')
        build = body.index("build_gpgomea.sh")
        assert fast < retire < build  # the rebuild path first moves the old binary away
        assert "sys.exit(0 if d['ok']" not in body  # no comparison of a constant with itself
    assert '"diff_sha256=$REPO/$GPG_EL_DIFF=$GPG_EL_DIFF_SHA"' in b6
    assert '"rdodiag_diff_sha256=$REPO/$GPG_RD_DIFF=$GPG_RD_DIFF_SHA"' in c6
    assert '"evallimit_diff_sha256=$REPO/$GPG_EL_DIFF=$GPG_EL_DIFF_SHA"' in c6
    # the records measure the patch files; they do not copy the constants
    assert '"$GPG_EL_SRC" "$REPO/$GPG_EL_DIFF" <<' in text
    assert '"$GPG_RD_SRC" "$REPO/$GPG_EL_DIFF" "$REPO/$GPG_RD_DIFF" <<' in text
    assert "dsha = sha(diff)" in text and "el_sha, rd_sha = sha(el_diff), sha(rd_diff)" in text


# ---- RV16 F2: phase_run.sh records a runner that exits non-zero and goes on


FAIL_GP = r"""import json, sys
from pathlib import Path
m = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2]) / m["name"]
out.mkdir(parents=True, exist_ok=True)
(out / "ran").write_text("1")
sys.exit(1 if m["name"].endswith("-bad") else 0)
"""


def test_phase_run_records_a_runner_exit_and_runs_the_next_manifest(tmp_path):
    repo, res = tmp_path / "pyMoses", tmp_path / "gomea-results"
    g = repo / "tools" / "gomea"
    g.mkdir(parents=True)
    res.mkdir()
    shutil.copy(REPO / "tools" / "gomea" / "phase_run.sh", g / "phase_run.sh")
    (g / "gpgomea_sr_runner.py").write_text(FAIL_GP)
    (g / "phase_report.py").write_text(
        "import sys, pathlib\np = pathlib.Path(sys.argv[4]); p.mkdir(parents=True, exist_ok=True)"
        "\n(p / 'verdict.json').write_text('{}')\n")
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").symlink_to(sys.executable)
    q = repo / "configs" / "gomea" / "tp"
    q.mkdir(parents=True)
    (q / "spec.json").write_text(json.dumps({"primary": []}))
    for f, name in (("gp.json", "tp-gp-bad"), ("gp-z.json", "tp-gp-z")):
        (q / f).write_text(json.dumps({"name": name}))
    r = subprocess.run(["bash", "tools/gomea/phase_run.sh", "tp"], cwd=repo, capture_output=True,
                       text=True, timeout=60, env={**os.environ, "WORKERS": "1"})
    assert r.returncode == 3, r.stdout + r.stderr
    assert (res / "tp" / "tp-gp-bad" / "ran").exists() and (res / "tp" / "tp-gp-z" / "ran").exists()
    errs = (res / "tp" / "runner-errors.txt").read_text()
    assert "runner exit 1 for configs/gomea/tp/gp.json" in errs and "gp-z" not in errs
    assert "all done" in r.stdout
    # all runners exit 0: exit 0
    (q / "gp.json").write_text(json.dumps({"name": "tp-gp-good"}))
    (res / "tp" / "runner-errors.txt").unlink()
    r = subprocess.run(["bash", "tools/gomea/phase_run.sh", "tp"], cwd=repo, capture_output=True,
                       text=True, timeout=60, env={**os.environ, "WORKERS": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (res / "tp" / "runner-errors.txt").exists()
