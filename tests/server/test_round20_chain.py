"""Server round 20, amendment A0: the chain round20 -> round20b -> round20c -> round21 with no
human step. The real start.sh, stop.sh, orchestrate.py, chain.py, round20_a1.py and autostart
block run on a copy of tools/server (the rig of test_chain.py), with a fake phase_run.sh and
fake probe results. No GP-GOMEA, SB or MOSES process runs. A second test runs the real
phase_run.sh and the real expand() of the GP-GOMEA runner on the round20c configuration that
`limits_from` writes."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SERVER = REPO / "tools" / "server"
CONFIGS = REPO / "configs" / "gomea"
sys.path.insert(0, str(REPO / "tests" / "server"))
from test_chain import Rig  # noqa: E402
from test_round20_a1 import fake_probe  # noqa: E402

FAKE_PHASE = r"""#!/usr/bin/env bash
# args: PHASE. Writes the trace (with PHASE_CONFIG_DIR and MANIFEST_WORKERS), waits for
# ../gomea-results/release-PHASE, exits with the content of ../gomea-results/rc-PHASE.
cd "$(dirname "$0")/../.."
R=../gomea-results
C="cfg=${PHASE_CONFIG_DIR:-none} mw=${MANIFEST_WORKERS:-none}"
echo "begin $1 $(date +%s.%N) $C" >> "$R/trace.log"
while [ ! -e "$R/release-$1" ]; do sleep 0.1; done
echo "end $1 $(date +%s.%N)" >> "$R/trace.log"
exit "$(cat "$R/rc-$1" 2>/dev/null || echo 0)"
"""
PHASES = ("p20", "p20b", "phase1bp", "p21")
SB = ("gp-sb1-small.json", "gp-sb2-small-100K.json", "gp-sb3-Air.json", "gp-sb4-Tow.json")


def _real(name):
    return json.loads((SERVER / name).read_text())


class Chain20(Rig):
    def __init__(self, root: Path, a1_argv=None):
        super().__init__(root)
        (self.repo / "tools" / "gomea" / "phase_run.sh").write_text(FAKE_PHASE)
        for f in ("plan4.json", "plan5.json"):
            (self.repo / "tools" / "server" / f).unlink()
        for q in ("phase1bp", "phase1bp-probe"):
            shutil.copytree(CONFIGS / q, self.repo / "configs" / "gomea" / q)
        for ph in ("p20", "p20b", "p21"):
            d = self.repo / "configs" / "gomea" / ph
            d.mkdir(parents=True)
            (d / "spec.json").write_text("{}")
        a1 = next(s for s in _real("plan20.json")["steps"] if s["id"] == "a1")
        if a1_argv is not None:
            a1 = {**a1, "argv": a1_argv}
        self.write_plan("plan20.json", {
            "name": "r20", "state_dir": "server-run20", "then": _real("plan20.json")["then"],
            "steps": [{"id": "probe", "type": "phase", "phase": "p20"}, a1]})
        self.write_plan("plan20b.json", {
            "name": "r20b", "state_dir": "server-run20b", "then": _real("plan20b.json")["then"],
            "steps": [{"id": "gpg", "type": "phase", "phase": "p20b"}]})
        c = _real("plan20c.json")
        step = {**c["steps"][0], "requires": []}
        self.write_plan("plan20c.json", {"name": "r20c", "state_dir": c["state_dir"],
                                         "then": c["then"], "steps": [step]})
        self.write_plan("plan21.json", {
            "name": "r21", "state_dir": "server-run21",
            "requires": _real("plan21.json")["requires"],
            "steps": [{"id": "p21", "type": "phase", "phase": "p21"}]})
        self.sds = {k: self.res / v for k, v in (
            ("20", "server-run20"), ("20b", "server-run20b"), ("20c", "server-run20c"),
            ("21", "server-run21"))}
        self.sd4 = self.sd5 = self.sds["20"]  # Rig.dump and Rig.cleanup

    def kill_all(self):
        for sd in self.sds.values():
            d = self.pid(sd)
            if d is not None and self.live(sd) and d["pgid"] != os.getpgrp():
                os.killpg(d["pgid"], signal.SIGKILL)
                self.wait("the kill", lambda s=sd: not self.live(s))

    def live_count(self):
        return sum(self.live(sd) for sd in self.sds.values())

    def dump(self):
        out = []
        for sd in self.sds.values():
            for n in ("run.log", "orchestrator.out", "chain-start.log"):
                if (sd / n).exists():
                    out.append(f"--- {sd.name}/{n}\n{(sd / n).read_text()[-2000:]}")
        return "\n".join(out + self.trace())

    def cleanup(self):
        for ph in PHASES:
            self.release(ph)
        for sd in self.sds.values():
            d = self.pid(sd)
            if d is not None and d["pgid"] != os.getpgrp():
                try:
                    os.killpg(d["pgid"], signal.SIGKILL)
                except OSError:
                    pass


@pytest.fixture
def c20(tmp_path):
    r = Chain20(tmp_path)
    yield r
    r.cleanup()


def _run_in_order(r, check_one=True):
    """Release the 4 phases one after the other; at each point only one plan runs."""
    for ph in PHASES:
        r.wait_begun(ph)
        if check_one:
            assert r.live_count() == 1, r.dump()
            assert [x.split()[1] for x in r.trace() if x.startswith("begin")][-1] == ph
        r.release(ph)
    r.wait_done(r.sds["21"])


def test_the_four_plans_run_in_order_and_the_a1_values_reach_round20c(c20):
    r = c20
    fake_probe(r.res, peaks={"Air": 5000, "Tow": 9000}, wall={"Air": 4000.0, "Tow": 20000.0})
    (r.sds["20"]).mkdir(parents=True)
    (r.sds["20"] / "rdodiag-check.json").write_text(json.dumps({"ok": True}))
    assert r.start("round20").returncode == 0
    _run_in_order(r)
    tr = [x.split() for x in r.trace()]
    assert [(x[0], x[1]) for x in tr] == [(a, p) for p in PHASES for a in ("begin", "end")]
    times = [float(x[2]) for x in tr]
    assert times == sorted(times)  # no overlap
    for k in ("20", "20b", "20c", "21"):
        assert (r.sds[k] / "DONE").exists() and len(r.bundles(r.sds[k])) == 1
    # each plan starts after the DONE of the plan before it; round 21's guard passes
    for a, b in (("20", "20b"), ("20b", "20c"), ("20c", "21")):
        done = (r.sds[a] / "DONE").read_text().strip()
        start = next(e for e in r.events(r.sds[b]) if e["event"] == "round_start")
        assert start["time"] >= done and start["chained"] is True
        names = r.names(r.sds[a])
        assert names.index("round_end") < names.index("chain_start")
    # the A1 step ran and its record is in the bundle of round20
    a1 = json.loads((r.sds["20"] / "a1.json").read_text())
    lim = json.loads((r.sds["20"] / "a1-limits.json").read_text())
    assert a1["ok"] and lim["manifests"]["gp-sb4-Tow.json"]["mem_limit_mb"] == 28672
    assert lim["manifests"]["gp-sb3-Air.json"]["mem_limit_mb"] == 16384
    assert lim["manifests"]["gp-sb1-small.json"]["mem_limit_mb"] == 16384  # Air > 3,500 MB
    import tarfile
    with tarfile.open(r.bundles(r.sds["20"])[0]) as tf:
        assert "gomea-results/server-run20/a1.json" in tf.getnames()
    # round20c ran a copy of phase1bp with the A1 limits, W and wall caps
    st = r.state(r.sds["20c"])["steps"]["phase1bp"]
    out = r.sds["20c"] / "phase1bp-limits"
    assert st["limits"]["applied"] is True and st["limits"]["config_dir"] == str(out)
    begin = next(x for x in r.trace() if x.startswith("begin phase1bp"))
    assert f"cfg={out}" in begin
    for f in sorted((CONFIGS / "phase1bp").iterdir()):
        got, want = json.loads((out / f.name).read_text()), json.loads(f.read_text())
        if f.name in SB:
            m = lim["manifests"][f.name]
            assert (got["mem_limit_mb"], got["wall_cap_s"]) == (m["mem_limit_mb"],
                                                                 m["wall_cap_s"])
            for k in ("mem_limit_mb", "wall_cap_s"):
                got.pop(k), want.pop(k)
        assert got == want, f.name  # argv, arms, seeds, budgets, names: unchanged
    assert sorted(p.name for p in out.iterdir()) == sorted(
        p.name for p in (CONFIGS / "phase1bp").iterdir())
    wd = {e.get("manifest"): e["per_run_mb"] for e in r.events(r.sds["20c"])
          if e["event"] == "workers_decision"}
    for n in SB:
        assert wd[n] == lim["manifest_per_run_mb"][n]
    assert wd["gp-CPU.json"] == 6144 and wd[None] == 2048
    assert all(f"{n}=" in begin for n in SB)
    assert "limits_from applied" in (r.sds["20c"] / "run.log").read_text()


def test_a_failed_round20_step_and_no_a1_file_still_lead_to_round21(tmp_path):
    r = Chain20(tmp_path, a1_argv=[".venv/bin/python", "-c", "raise SystemExit(1)"])
    try:
        (r.res / "rc-p20").write_text("1")
        assert r.start("round20").returncode == 0
        _run_in_order(r)
        s20 = r.state(r.sds["20"])["steps"]
        assert s20["probe"]["status"] == "failed" and s20["a1"]["status"] == "failed"
        st = r.state(r.sds["20c"])["steps"]["phase1bp"]
        assert st["limits"]["applied"] is False and "no readable" in st["limits"]["reason"]
        begin = next(x for x in r.trace() if x.startswith("begin phase1bp"))
        assert "cfg=none" in begin  # the repository config with the provisional values
        wd = {e.get("manifest"): e["per_run_mb"] for e in r.events(r.sds["20c"])
              if e["event"] == "workers_decision"}
        assert wd["gp-sb4-Tow.json"] == 24576 and wd["gp-sb3-Air.json"] == 16384
        assert "provisional values stay" in (r.sds["20c"] / "run.log").read_text()
        assert r.state(r.sds["21"])["steps"]["p21"]["status"] == "done"
        r.wait("all gone", lambda: r.live_count() == 0)
    finally:
        r.cleanup()


def test_a_bad_a1_file_is_not_applied(c20):
    r = c20
    r.sds["20"].mkdir(parents=True)
    (r.sds["20"] / "a1-limits.json").write_text(json.dumps({
        "manifests": {"gp.json": {"mem_limit_mb": 1, "wall_cap_s": 1}},
        "manifest_per_run_mb": {"gp.json": 1}}))
    for ph in ("p20", "p20b", "phase1bp"):
        r.release(ph)
    r.write_plan("plan20.json", {**json.loads((r.repo / "tools/server/plan20.json").read_text()),
                                 "steps": [{"id": "probe", "type": "phase", "phase": "p20"}]})
    assert r.start("round20").returncode == 0
    r.release("p21")
    r.wait_done(r.sds["21"])
    st = r.state(r.sds["20c"])["steps"]["phase1bp"]
    assert st["limits"]["applied"] is False and "'gp.json'" in st["limits"]["reason"]
    assert not (r.sds["20c"] / "phase1bp-limits").exists()
    r.wait("all gone", lambda: r.live_count() == 0)


def test_a_stop_does_not_start_the_next_plan(c20):
    r = c20
    r.release("p20")
    assert r.start("round20").returncode == 0
    r.wait_begun("p20b")
    s = r.sh("stop.sh", "--plan", "round20")
    assert s.returncode == 0 and "plan20b.json" in s.stdout
    r.wait("round20b gone", lambda: not r.live(r.sds["20b"]))
    r.release("p20b")
    import time
    time.sleep(2)
    assert r.begun("phase1bp") == 0 and not (r.sds["20b"] / "DONE").exists()
    assert not (r.sds["20c"] / "run.log").exists()
    # the next start resumes round20b, and the chain goes on to the end
    assert r.start("round20").returncode == 0
    r.wait_begun("p20b", 2)
    for ph in ("phase1bp", "p21"):
        r.release(ph)
    r.wait_done(r.sds["21"])
    assert r.begun("p20") == 1


def test_one_lock_for_the_whole_chain():
    sys.path.insert(0, str(SERVER))
    import chain
    plans = [chain.resolve(n) for n in ("round20", "round20b", "round20c", "round21")]
    assert chain.members(plans[3]) == plans
    assert {chain.lock_path(p) for p in plans} == {chain.lock_path(plans[0])}
    assert chain.lock_path(plans[0]).parent.name == "server-run20"
    assert [p.name for p in chain.forward(plans[0])] == [
        "plan20.json", "plan20b.json", "plan20c.json", "plan21.json"]


def test_autostart_resumes_the_right_plan_and_ends_after_round21(c20):
    r = c20
    i = r.sh("install_autostart.sh", "--plan", "round20")
    assert i.returncode == 0
    text = (r.jupyter / "jupyter_server_config.py").read_text()
    assert all(sd.name in text for sd in r.sds.values())
    assert r.start("round20").returncode == 0
    for ph in ("p20", "p20b"):
        r.wait_begun(ph)
        r.release(ph)
    r.wait_begun("phase1bp")
    r.kill_all()  # a pod restart during round20c
    r.autostart_block()
    r.wait_begun("phase1bp", 2)
    assert r.begun("p20") == 1 and r.begun("p20b") == 1
    assert r.state(r.sds["20c"])["sessions"] == 2
    r.release("phase1bp")
    r.wait_begun("p21")
    r.kill_all()  # a pod restart during round21
    r.autostart_block()
    r.wait_begun("p21", 2)
    r.release("p21")
    r.wait_done(r.sds["21"])
    r.wait("all gone", lambda: r.live_count() == 0)
    n = len(r.trace())
    r.autostart_block()  # all four plans are DONE: nothing starts
    import time
    time.sleep(2)
    assert len(r.trace()) == n


# ---- the real phase_run.sh and runner expand() on the round20c configuration


def test_round20c_with_the_a1_config_has_the_same_gpgomea_jobs_as_round20b(tmp_path):
    """The GP-GOMEA jobs (run directories, argv, seeds) that round20c expands from the A1 copy
    of phase1bp are those of round20b (phase1bp-gpg), so the runner skips the 270 runs that
    have a summary; the SB jobs differ only in mem_limit_mb and wall_cap_s."""
    sys.path.insert(0, str(REPO / "tools" / "gomea"))
    import gpgomea_sr_runner as gp
    sys.path.insert(0, str(SERVER))
    import orchestrate

    data = tmp_path / "data"
    for ds in ("Air", "Con", "Dow", "EnC", "EnH", "Tow", "Yac"):
        (data / ds / "splits").mkdir(parents=True)
        (data / ds / "splits" / "splits.json").write_text(
            json.dumps({"gpgomea_validation_fraction": 0.33}))
    r = orchestrate.Round.__new__(orchestrate.Round)
    r.sd = tmp_path / "server-run20c"
    r.sd.mkdir()
    r.events_path, r.log_path = r.sd / "events.jsonl", r.sd / "run.log"
    import threading
    r.lock = threading.RLock()
    lim = tmp_path / "a1-limits.json"
    new = {"gp-sb1-small.json": (12288, 40000), "gp-sb2-small-100K.json": (20480, 90000),
           "gp-sb3-Air.json": (16384, 90000), "gp-sb4-Tow.json": (49152, 400000)}
    lim.write_text(json.dumps({
        "manifests": {n: {"mem_limit_mb": m, "wall_cap_s": w} for n, (m, w) in new.items()},
        "manifest_per_run_mb": {n: m for n, (m, w) in new.items()}}))
    step = {**_real("plan20c.json")["steps"][0], "limits_from": str(lim)}
    st: dict = {}
    cfg, step2 = r.apply_limits(step, st, None)
    assert cfg == r.sd / "phase1bp-limits" and st["limits"]["applied"]
    assert step2["manifest_per_run_mb"] == {**step["manifest_per_run_mb"],
                                            **{n: m for n, (m, w) in new.items()}}

    def jobs(q, name):
        m = json.loads((q / name).read_text())
        m["datasets_dir"] = str(data)
        return gp.expand(m, tmp_path / "out", REPO)

    for name in ("gp.json", "gp-100K.json", "gp-CPU.json"):
        assert jobs(cfg, name) == jobs(CONFIGS / "phase1bp-gpg", name), name
    for name, (m, w) in new.items():
        a, b = jobs(cfg, name), jobs(CONFIGS / "phase1bp", name)
        assert len(a) == len(b) > 0
        for x, y in zip(a, b, strict=True):
            assert x["mem_limit_mb"] == m and x["wall_cap_s"] == w
            for k in ("mem_limit_mb", "wall_cap_s"):
                x.pop(k), y.pop(k)
            assert x == y
