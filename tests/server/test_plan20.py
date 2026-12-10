"""Server round 20: the plan (plan20.json and its smoke plan) and the configuration of 1bp, as
SERVER-ROUND20-PREREGISTRATION.md (a DRAFT, not approved) registers them.

Phase 1bp: the authors' C++ GP-GOMEA (750220c with the exact evaluation limit of phase 1bn, built
by setup.sh step 6b) against BASE-TLS of round 16 (../gomea-results/phase1bk/), on the 7
datasets of rounds 16 to 19 (GPG-100K without Dow), splits 81-90: GPG-20K, GPG-SIZE, GPG-100K and
GPG-CPU, 270 GP-GOMEA runs. One plan (S0, then 1bp); the smoke plan runs the partners in
miniature (smoke19-1bk) and then 1bp in miniature on OLD splits 1 and 2. The design is in
tests/gomea/round20_design.py."""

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

D7, D6 = ",".join(design.DS7), ",".join(design.DS6)
SETS = {"phase1bp": False, "server-smoke20-1bp": True}  # config set: smoke


def load(path):
    return json.loads(path.read_text())


def partners(phase: str, span: str) -> list[str]:
    return [f"summaries:{phase}/{phase}-sr:BASE-TLS:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-100K:BASE-TLS-100K:{D6}:{span}",
            f"summaries:{phase}/{phase}-sr-Dow:BASE-TLS:Dow:{span}"]


REQUIRES = ["gpgomea-evallimit", f"datasets:{D7}:81-90"] + partners("phase1bk", "81-90")
SMOKE_REQUIRES = (["gpgomea-evallimit", f"datasets:{D7}:1-2"]
                  + partners("server-smoke19-1bk", "1-2"))


def stage1(q: Path) -> list[Path]:
    """The stage-1 GP-GOMEA manifests of phase_run.sh: gp.json, then gp-*.json without gp-ext-*."""
    return [q / "gp.json"] + sorted(f for f in q.glob("gp-*.json")
                                    if not f.name.startswith("gp-ext-"))


# ---- the configuration


@pytest.mark.parametrize("q, smoke", list(SETS.items()))
def test_the_configs_are_the_design(q, smoke):
    d = CONFIGS / q
    assert sorted(f.name for f in d.iterdir()) == sorted(["spec.json", *design.MANIFESTS])
    assert [f.name for f in stage1(d)] == design.MANIFESTS
    for m in design.MANIFESTS:
        assert load(d / m) == design.manifest(m, smoke), m
    phase, dirs = (("smoke20-1bp", design.SMOKE_PARTNER_DIRS) if smoke
                   else ("1bp", design.REAL_PARTNER_DIRS))
    assert load(d / "spec.json") == design.spec(phase, dirs)


def test_the_arms_of_the_preregistration():
    """Linear scaling, +_*_p/, ERC, GOMEA, IMS 4_1, population 64, no generation limit; the
    training rows of BASE-TLS (train.dat, no --validation); the budgets."""
    seen = {}
    for f in stage1(CONFIGS / "phase1bp"):
        m = load(f)
        assert m["datasets_dir"] == "../gomea-results/phase1f/datasets"
        for arm, a in m["arms"].items():
            seen[arm] = a
            assert a["binary"] == "../gomea-results/gpgomea-evallimit-build/gpgomea"
            assert "binary_sha256" not in a  # the server's build has its own hash (step 6b)
            assert a["train"] == "train"
            assert a["standardize_target"] is a["progress"] is a["moses_size"] is True
            argv = a["argv"]
            assert argv[:11] == design.COMMON
            assert argv[argv.index("--functions") + 1] == "+_*_p/"
            assert "--validation" not in argv
            assert "--time" not in argv  # GPG-CPU: in argv_by_dataset
    assert sorted(seen) == sorted(design.ARMS)
    ev = {a: seen[a]["argv"][seen[a]["argv"].index("--evaluations") + 1]
          for a in ("GPG-20K", "GPG-SIZE", "GPG-100K")}
    assert ev == {"GPG-20K": "20000", "GPG-SIZE": "20000", "GPG-100K": "100000"}
    assert "--evaluations" not in seen["GPG-CPU"]["argv"]
    for a in ("GPG-20K", "GPG-100K", "GPG-CPU"):
        h = seen[a]["argv"]
        assert h[h.index("--initmaxtreeheight") + 1] == "4"
    assert "--initmaxtreeheight" not in seen["GPG-SIZE"]["argv"]
    assert seen["GPG-SIZE"]["argv_by_dataset"] == {
        d: ["--initmaxtreeheight", str(h)] for d, h in design.SIZE_HEIGHT.items()}
    assert seen["GPG-CPU"]["argv_by_dataset"] == {
        d: ["--time", str(t)] for d, t in design.BASE_TLS_MEDIAN_CPU_S.items()}


def test_the_cpu_limits_are_the_round_16_medians():
    """The values of the pre-registration ("GPG-CPU"): the median CPU seconds of BASE-TLS at
    20,000 on splits 81-90, rounded to whole seconds."""
    assert design.BASE_TLS_MEDIAN_CPU_S == {"Air": 560, "Con": 425, "Dow": 366, "EnC": 320,
                                           "EnH": 345, "Tow": 1896, "Yac": 305}
    assert sum(design.BASE_TLS_MEDIAN_CPU_S.values()) * 10 == 42170  # about 11.7 CPU-h


def _fake_datasets(root: Path, splits) -> Path:
    for ds in design.DS7:
        sd = root / ds / "splits"
        sd.mkdir(parents=True)
        (sd / "splits.json").write_text(json.dumps({"gpgomea_validation_fraction": 0.33}))
    return root


@pytest.mark.parametrize("q, smoke", list(SETS.items()))
def test_the_jobs(q, smoke, tmp_path):
    """The runner's jobs: 270 runs (the smoke 54), one for each (dataset, split, arm), each with
    the arm's argv plus its dataset flags, the memory limit of its manifest and no validation."""
    ddir = _fake_datasets(tmp_path / "data", None)
    jobs = []
    for f in stage1(CONFIGS / q):
        m = {**load(f), "datasets_dir": str(ddir)}
        for j in gpg.expand(m, tmp_path / "out", REPO):
            assert j["mem_limit_mb"] == design.MB[f.name]
            assert j["wall_cap_s"] == (design.SMOKE_WALL_CAP_S if smoke
                                       else design.WALL_CAP_S[f.name])
            assert j["moses_size"] and j["progress"] and j["standardize_target"]
            assert "--validation" not in j["argv"]
            assert j["train_file"].endswith("train_std.dat")
            jobs.append(j)
    keys = [(j["task"], j["arm"], j["seed"]) for j in jobs]
    assert len(keys) == len(set(keys))
    splits = design.SMOKE_SPLITS if smoke else design.SPLITS
    want = {(d, a, s) for a in ("GPG-20K", "GPG-SIZE", "GPG-CPU") for d in design.DS7
            for s in splits}
    want |= {(d, "GPG-100K", s) for d in design.DS6 for s in splits}
    assert set(keys) == want
    assert len(keys) == (54 if smoke else 270)
    cpu = [j for j in jobs if j["arm"] == "GPG-CPU"]
    assert cpu[0]["task"] == "Tow"  # the longest runs start first
    for j in cpu:
        t = design.SMOKE_TIME_S if smoke else design.BASE_TLS_MEDIAN_CPU_S[j["task"]]
        assert j["argv"][-2:] == ["--time", str(t)]


def test_splits_81_to_90_and_no_extension():
    m = [load(f) for f in stage1(CONFIGS / "phase1bp")]
    assert all(x["splits"] == list(range(81, 91)) for x in m)
    sm = [load(f) for f in stage1(CONFIGS / "server-smoke20-1bp")]
    assert all(x["splits"] == [1, 2] for x in sm)  # the smoke never uses splits 81-90
    for q in SETS:
        assert load(CONFIGS / q / "spec.json")["extend"] is False
        assert not list((CONFIGS / q).glob("*-ext-*.json"))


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
    fams = {f["name"]: f for f in load(CONFIGS / "phase1bp" / "spec.json")["contrast_families"]}
    assert list(fams) == ["P", "M", "S", "D", "DD"]
    assert [c[:3] for c in fams["P"]["contrasts"]] == [
        ["gpg20k-vs-basetls", "GPG-20K", "BASE-TLS"],
        ["gpg100k-vs-basetls100k", "GPG-100K", "BASE-TLS-100K"]]
    assert [c[:3] for c in fams["M"]["contrasts"]] == [
        ["gpgsize-vs-basetls", "GPG-SIZE", "BASE-TLS"],
        ["gpgcpu-vs-basetls", "GPG-CPU", "BASE-TLS"]]
    assert all(c[-1] == "test_nmse" for k in ("P", "M") for c in fams[k]["contrasts"])
    assert fams["P"]["role"] == "primary"
    assert fams["M"]["role"] == fams["S"]["role"] == "secondary"
    assert len(fams["S"]["contrasts"]) == 15
    assert fams["DD"]["problems"] == ["Dow"]
    spec = load(CONFIGS / "phase1bp" / "spec.json")
    assert spec["pooled_problems"] == design.DS6  # Dow is out of every verdict
    assert spec["gpgomea_moses_size"] is True and spec["size_terms"] is True


def test_the_spec_passes_the_report_checks():
    import linkage_report
    import partner_report
    import phase_report

    for q in SETS:
        spec = load(CONFIGS / q / "spec.json")
        assert phase_report._round13_keys(spec) is None
        assert linkage_report.check_spec(spec, phase_report.METRICS) is None
        assert partner_report.check_spec(spec) is None


# ---- the plans


def test_the_plan():
    p = load(SERVER / "plan20.json")
    assert p["state_dir"] == "server-run20" and "then" not in p
    s0, step = p["steps"]
    assert s0 == {"id": "S0", "type": "check", "pytest": {}, "repro": {}}
    assert step["phase"] == "phase1bp" and "config_dir" not in step
    assert step["requires"] == REQUIRES
    assert "DRAFT" in p["description"]


def test_the_smoke_plan():
    p = load(SERVER / "plan20-smoke.json")
    assert p["state_dir"] == "server-run20-smoke" and "then" not in p
    s0, partners_step, step = p["steps"]
    for t in s0["pytest"]["args"]:
        assert (REPO / t).exists(), t
    assert "tests/gomea/test_round20_runner.py" in s0["pytest"]["args"]
    assert s0["repro"] == {"only": ["1ae-mux11-GOMEA-s3001"]}
    assert partners_step["phase"] == "server-smoke19-1bk"
    assert step["phase"] == "server-smoke20-1bp" and step["requires"] == SMOKE_REQUIRES


@pytest.mark.parametrize("plan, q", [("plan20.json", "phase1bp"),
                                     ("plan20-smoke.json", "server-smoke20-1bp")])
def test_the_plan_gives_each_manifest_the_per_run_mb_of_its_memory_limit(plan, q):
    step = load(SERVER / plan)["steps"][-1]
    per = step["manifest_per_run_mb"]
    assert per == {"gp-CPU.json": 6144}
    for f in stage1(CONFIGS / q):
        assert per.get(f.name, step["per_run_mb"]) == load(f)["mem_limit_mb"], f


def test_the_partner_requirements_name_the_partner_directories_of_the_spec():
    for plan, q in (("plan20.json", "phase1bp"), ("plan20-smoke.json", "server-smoke20-1bp")):
        step = load(SERVER / plan)["steps"][-1]
        dirs = load(CONFIGS / q / "spec.json")["partners"]["dirs"]
        reqs = [r for r in step["requires"] if r.startswith("summaries:")]
        assert ["../gomea-results/" + r.split(":")[1] for r in reqs] == dirs, plan
        n = 0
        for r in reqs:
            _, _, arm, names, span = r.split(":")
            lo, hi = (int(x) for x in span.split("-"))
            n += len(names.split(",")) * (hi - lo + 1)
        assert n == (26 if "smoke" in plan else 130)


def test_no_plan_chains_to_round_20():
    for f in SERVER.glob("plan*.json"):
        assert load(f).get("then") not in ("round20", "smoke20"), f


@pytest.mark.parametrize("name, plan", [("round20", "plan20.json"),
                                        ("smoke20", "plan20-smoke.json")])
def test_plan_names_resolve(name, plan):
    r = subprocess.run(
        ["bash", "-c", f'source tools/server/_common.sh --plan {name}; echo "$PLAN"'],
        cwd=REPO, capture_output=True, text=True, check=True)
    assert r.stdout.strip() == str(SERVER / plan)
    import chain
    assert chain.PLAN_FILES[name] == plan
    assert [f.name for f in chain.forward(SERVER / plan)] == [plan]


@pytest.mark.parametrize("script", ["_common.sh", "start.sh", "stop.sh", "status.sh",
                                    "install_autostart.sh"])
def test_help_text_names_the_plans(script):
    assert "round19b|smoke19b|round20|smoke20|FILE" in (SERVER / script).read_text()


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
    r = orchestrate.Round(SERVER / "plan20.json")
    d = tmp_path / "phase1bp" / "phase1bp-gp" / "runs" / "Con__GPG-20K__s81"
    d.mkdir(parents=True)
    for f in ("summary.json", "progress.csv", "stdout.txt", "stats_generations.txt",
              "train_std.dat", "test_std.dat", "train_scaled.csv"):
        (d / f).write_text("x\n")
    sr = tmp_path / "server-run"
    sr.mkdir()
    for f in ("gpgomea-evallimit-build.json", "gpgomea-evallimit-smoke.json"):
        (sr / f).write_text("{}\n")
    with tarfile.open(orchestrate.make_bundle(r)) as tf:
        names = tf.getnames()
    runs = {n.rsplit("/", 1)[1] for n in names if "/runs/" in n}
    assert runs == {"summary.json", "progress.csv"}
    assert "gomea-results/server-run/gpgomea-evallimit-build.json" in names
    assert "gomea-results/server-run/gpgomea-evallimit-smoke.json" in names


# ---- W, and the real orchestrator and phase_run.sh on the real config


def test_server_workers(tmp_path):
    """On the 12-CPU 64 GB server: 2,048 MB gives W 11 (the CPUs), 6,144 MB gives W 9."""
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
    want = {"gp.json": (11, "cpu"), "gp-100K.json": (11, "cpu"), "gp-CPU.json": (9, "memory")}
    for name, w in want.items():
        got = resources.decide(s, pr, affinity=set(range(12)),
                               env={"PER_RUN_MB": str(design.MB[name])})
        assert (got["workers"], got["limited_by"]) == w, name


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
                         "partners": spec["partners"]["dirs"]}) + "\n")
"""


def test_the_phase_runs_its_gp_manifests_with_their_own_workers(tmp_path):
    """The real orchestrate.py and phase_run.sh on the real 1bp config and the phase step of
    plan20 (the runner and the report are fakes). Without the patched build the step is skipped;
    with it and the partner summaries, phase_run.sh runs gp.json, gp-100K.json and gp-CPU.json
    (a phase with GP-GOMEA manifests only), each with its own W, into the result directories of
    1bp, and the report gets the three directories."""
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
    shutil.copytree(CONFIGS / "phase1bp", repo / "configs" / "gomea" / "phase1bp")
    step = dict(load(SERVER / "plan20.json")["steps"][1], id="p")
    step["requires"] = [x for x in step["requires"] if not x.startswith("datasets:")]
    plan = {"name": "t20", "state_dir": "server-run20-t", "steps": [step]}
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
        subprocess.run([sys.executable, "tools/server/orchestrate.py", "--plan",
                        "tools/server/plan-t20.json"], cwd=repo, env=env, capture_output=True,
                       text=True, timeout=120, check=True)
        return load(sd / "state.json")["steps"]["p"]

    st = orchestrate()
    assert st["status"] == "skipped" and "not built" in st["reason"]
    (res / "server-run").mkdir()
    (res / "server-run" / "gpgomea-evallimit-build.json").write_text(
        json.dumps({"ok": True, "exact": True}))
    b = res / "gpgomea-evallimit-build" / "gpgomea"
    b.parent.mkdir()
    b.write_text("#!/bin/sh\n")
    b.chmod(0o755)
    st = orchestrate()
    assert st["status"] == "skipped" and "60 BASE-TLS summaries missing" in st["reason"]
    for q in step["requires"][1:]:
        _, rel, arm, names, span = q.split(":")
        lo, hi = (int(x) for x in span.split("-"))
        for a in names.split(","):
            for k in range(lo, hi + 1):
                d = res / rel / "runs" / f"{a}__{arm}__s{k}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "summary.json").write_text(json.dumps(
                    {"task": a, "arm": arm, "seed": k, "status": "ok"}))
    st = orchestrate()
    assert st["status"] == "done", st
    trace = [json.loads(x) for x in (res / "trace.jsonl").read_text().splitlines()]
    runs_, reports = [t for t in trace if "manifest" in t], [t for t in trace if "report" in t]
    assert [t["manifest"] for t in runs_] == design.MANIFESTS
    for t in runs_:
        assert t["mem"] == design.MB[t["manifest"]] and t["out"] == "../gomea-results/phase1bp"
        assert t["name"] == f"phase1bp-{t['manifest'][:-5]}"
        assert t["arms"] == design.arms_of(t["manifest"])
    (rep,) = reports
    assert rep["dirs"] == [f"../gomea-results/phase1bp/phase1bp-{x}"
                           for x in ("gp", "gp-100K", "gp-CPU")]
    assert rep["report"][3] == "../gomea-results/phase1bp/report-stage1"
    assert rep["partners"] == design.REAL_PARTNER_DIRS
    events = [json.loads(x) for x in (sd / "events.jsonl").read_text().splitlines()]
    wd = [(e.get("manifest"), e["per_run_mb"], e["workers"]) for e in events
          if e["event"] == "workers_decision"]
    assert [x[:2] for x in wd] == [(None, 2048), ("gp-CPU.json", 6144)]
    # gp.json and gp-100K.json run with the step's W, gp-CPU.json with its own
    assert [t["workers"] for t in runs_] == [wd[0][2], wd[0][2], wd[1][2]]
