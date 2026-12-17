"""Unattended runner of the server round (SERVER-ROUND-PREREGISTRATION.md; how to use it:
docs/gomea/SERVER-RUN.md). Normally started by tools/server/start.sh, which detaches it.

    .venv/bin/python tools/server/orchestrate.py [--plan PLAN.json]     # run / resume
    .venv/bin/python tools/server/orchestrate.py [--plan ..] --status   # what status.sh prints
    .venv/bin/python tools/server/orchestrate.py [--plan ..] --bundle   # write bundle-latest

The plan (tools/server/plan.json) lists the steps in order and names the state directory
(`state_dir`, under ../gomea-results). Everything the round records goes there:

* `run.log`: human-readable, timestamped;
* `events.jsonl`: one JSON object per line (`time`, `event`, ...), appended at once:
  round_start / round_resume (environment and resources), step_start, step_end, step_skip
  (reason), workers_decision, phase_attempt, run_end (every finished run with its full
  summary, deduplicated across restarts), report and verdict (every row of
  report-stage{1,2}/contrasts.csv), pilot_p, pytest, repro, resources (every 5 min),
  scoreboard (every 10 min), bundle, error, stopped, round_end, and for a chain chain_start,
  chain_started, chain_not_started;
* `state.json`: per step its status (running, done, failed, skipped) and details, so a
  restart skips finished steps and resumes the current one (the runners skip runs that
  already have a summary.json); RETRY_FAILED=1 reruns failed and skipped steps;
* `scores-latest.txt`, `scores-history.txt`: tools/gomea/scores_now.py every 10 min;
* `bundle-latest.tar.gz` every hour and at the end, plus `bundle-final-<UTC>.tar.gz`,
  `round-summary.md` and `DONE` at the end.

A step's `duration_s` is its active time: the sum over the orchestrator sessions, without the
idle time between them. Its `elapsed_s` is the wall clock since the step first started.

A plan's optional `"then": "<plan name>"` makes a chain (tools/server/chain.py, and "Round 5"
in docs/gomea/SERVER-RUN.md). When the plan finishes (with failed or skipped steps too, which
the log reports), and after its own `round-summary.md`, final bundle and `DONE`, the
orchestrator releases its locks, starts the next plan's start.sh in a new session, logs the
`chain_start` event and exits. A stopped round does not start the next one, and a `--force` start
does not either. RETRY_FAILED and REPRO_ONLY do not pass to the next plan. Each orchestrator of
a chain holds the chain's lock (`chain.lock`), so no two of them run at the same time.

Step types: `check` (S0: pytest and the reproducibility check; failures are flagged, never
fatal), `choice` (server round 8: `argv`, a command run once from the repository root, with
`{repo}`, `{results}` and `{state}` replaced; done when it exits 0, else failed; its
`record` file, a JSON object that the command writes, goes into the `choice` event) and
`phase` (optionally `requires: ["gpgomea"]`, `["gpgomea-evallimit"]` (server round 20: the
GP-GOMEA build with the exact evaluation limit, setup.sh step 6b), `["knob-cap:PILOT"]` (PILOT's
`knob-cap.json`, written by tools/gomea/set_knob_cap.py), `["const-opt:PHASE"]` (round 3:
PHASE's `const-opt-choice.json`, written by tools/gomea/set_const_opt.py) or
`["datasets:A,B,..."]` (round 3: each dataset built and verified by setup.sh under
phase1f/datasets/; round 11: `"datasets:A,B,...:LO-HI"` also needs the splits LO to HI of
each dataset) or `["summaries:DIR:ARM:A,B,...:LO-HI"]` (round 17: the runs of another round
that the phase's report reads; each of DIR/runs/A__ARM__sK/summary.json under
../gomea-results, for each dataset and each split K from LO to HI, is a JSON object with that
task, arm and seed), and a `pilot` phase plus an
`after_pilot` command that must succeed before the phase). A phase step's `set_commit_in`
manifests get the current HEAD as `commit` before its pilot and phase run. A phase step's optional
`config_dir` (round 8; `{state}` and `{results}` replaced) is passed to phase_run.sh as
PHASE_CONFIG_DIR, and the step is skipped while that directory has no spec.json and sr.json
(for example when the choice step failed; server round 20: or spec.json and gp.json, a config
with GP-GOMEA manifests only; server round 21: or spec.json and bool.json, a config with Boolean
manifests only, or when the choice step wrote no configuration on purpose). A choice step's
optional `timeout_s` (round 21) replaces its default limit of 3,600 s. A phase step's optional
`limits_from` (server round 20, amendment A0; `{state}` and `{results}` replaced) names a JSON
file of an earlier plan's choice step with new `mem_limit_mb` and `wall_cap_s` values of some
of its manifests and their `manifest_per_run_mb`; the step then runs a copy of its config in
{state}/<phase>-limits/ with only those values changed (Round.apply_limits). A missing or bad
file leaves the plan's values, with the reason in the log. A phase runs as
`WORKERS=W tools/gomea/phase_run.sh PHASE >> ../gomea-results/PHASE.log`, W from
resources.py at the phase's start. A phase step's optional `per_run_mb` (server round 9) is the
PER_RUN_MB of that decision, in place of the environment's. Its optional `manifest_per_run_mb`
({manifest file name: MB}) gives each named manifest a W of its own, decided with that
PER_RUN_MB and passed as MANIFEST_WORKERS="name=W ..." (phase_run.sh runs one manifest at a
time, so the runs of such a manifest never run beside others). Without the keys nothing
changes; a MANIFEST_WORKERS in the environment never reaches phase_run.sh. A non-zero exit
is retried once, then the step is marked failed and the round goes on. A step whose
requirement or configuration is missing is skipped with the reason logged.
Server round 23: a check step's optional `pyspy` object (`{"mem_limit_mb": MB}`) also runs
tools/server/pyspy_selfcheck.py beside pytest and the repro check. The result goes to
{state}/pyspy-selfcheck.json and the `pyspy_selfcheck` event; {state}/profiler.json gets
`profiler_fallback` (null when the check passed, else "cprofile", also when the check wrote no
result). A failed check is flagged, never fatal. A phase step's optional `profiler_from` (`{state}`
replaced) names that profiler.json: when its `profiler_fallback` is "cprofile", or the file is
missing or unreadable, phase_run.sh gets PROFILER_FALLBACK=cprofile, and moses_sr_runner.py runs
the arms with `"profiler": "py-spy"` with cProfile. A PROFILER_FALLBACK in the environment never
reaches phase_run.sh. The requirement `"disk-free:PATH=GB,..."` (server round 23) needs at least
GB GiB free on the volume of each PATH (`results` is ../gomea-results).
Server round 23, amendment R2 (the server /tmp is 1 GB): a check step's `"pytest":
{"tmp_in_state": true}` puts the temporary files of S0 in {state}/pytest-tmp on the results
volume: pytest gets `--basetemp={state}/pytest-tmp/base`, and pytest and the py-spy self-check
get TMPDIR={state}/pytest-tmp/tmp. The folder is made new before S0 and deleted after S0 on
every path; it is never in a bundle. Without the key the commands and the env do not change.
A plan's optional top-level `requires` (server round 21, review F2 and F3; for example
`["plan-done:round20c"]`: that plan's DONE file must exist) is checked before the locks, the
state and the first step: when one is not met, the orchestrator prints the reason, runs no
step and exits 4. A plan without the key does not change.

Single instance (flock on `orchestrator.lock`); `orchestrator.pid` records the PID and the
process group, which stop.sh signals. The orchestrator never commits or pushes.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import glob
import hashlib
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain  # noqa: E402
import resources  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO.parent / "gomea-results"
PY = REPO / ".venv" / "bin" / "python"
DEFAULT_PLAN = REPO / "tools" / "server" / "plan.json"

POLL_S = int(os.environ.get("ORCH_POLL_S", 60))
RESOURCES_S = int(os.environ.get("ORCH_RESOURCES_S", 300))
SCORES_S = int(os.environ.get("ORCH_SCORES_S", 600))
BUNDLE_S = int(os.environ.get("ORCH_BUNDLE_S", 3600))
BUNDLE_SKIP = {"moses.log", "train_scaled.csv"}
RUN_FILES = {"summary.json", "manifest.json", "events.jsonl", "environment.json",
             "run_order.json", "seeds.json", "lineage.json", "reseed.json",
             "longrand-p.json", "knob-cap.json", "const-opt-choice.json",
             "hc_progress.jsonl",  # round 17: the HC progress lines (one per deme)
             "progress.csv"}  # round 20: the GP-GOMEA progress per generation
# Server round 23 (amendment R1, I1): the profile files of a run go into the FINAL bundle only
# (they are large; the hourly bundles stay small). A run folder of another plan has none.
FINAL_RUN_SUFFIXES = (".speedscope.json.gz", ".pstats.gz")
FINAL_RUN_FILES = {"py-spy.log"}
PYTEST_TMP = "pytest-tmp"  # server round 23, amendment R2: never in a bundle
# What one plan's environment must not give to the next plan of a chain.
CHAIN_ENV_DROP = ("RETRY_FAILED", "REPRO_ONLY", "PLAN", "ORCH_CHAINED", "ORCH_NO_CHAIN",
                  "PROFILER_FALLBACK")
CHAIN_START_WAIT_S = 120


def utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def since(stamp: str) -> int:
    """Seconds from a `utc()` stamp to now (wall clock, so it includes any idle time)."""
    t = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    return round((datetime.now(UTC) - t).total_seconds())


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class Stopped(Exception):
    pass


class Round:
    def __init__(self, plan_path: Path):
        self.plan_path = plan_path
        self.plan = json.loads(plan_path.read_text())
        self.sd = RES / self.plan.get("state_dir", "server-run")
        self.sd.mkdir(parents=True, exist_ok=True)
        self.events_path = self.sd / "events.jsonl"
        self.log_path = self.sd / "run.log"
        self.state_path = self.sd / "state.json"
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists()
                      else {"plan": str(plan_path), "steps": {}})
        self.phases: list[str] = []
        for s in self.plan["steps"]:
            for key in ("pilot", "phase"):
                if s.get(key) and s[key] not in self.phases:
                    self.phases.append(s[key])
        self.seen: set[str] = set()
        self.current: dict = {}
        self.clocks: list[list] = []  # [record, monotonic start, active seconds before]

    # ---- logging
    def log(self, msg: str) -> None:
        line = f"{utc()} {msg}"
        with self.lock:
            with self.log_path.open("a") as f:
                f.write(line + "\n")
        print(line, flush=True)

    def event(self, name: str, **kw) -> None:
        rec = {"time": utc(), "event": name, **kw}
        text = json.dumps(rec, default=str)
        with self.lock:
            with self.events_path.open("a") as f:
                f.write(text + "\n")
                f.flush()
                os.fsync(f.fileno())

    def save_state(self) -> None:
        with self.lock:
            _atomic_write(self.state_path, json.dumps(self.state, indent=1, default=str) + "\n")

    def step_state(self, sid: str) -> dict:
        return self.state["steps"].setdefault(sid, {})

    # ---- active time of a step: the sum over the sessions, without the idle time between them
    def clock_start(self, rec: dict) -> None:
        with self.lock:
            self.clocks.append([rec, time.monotonic(), float(rec.get("duration_s") or 0)])

    def clock_tick(self) -> None:
        """Write the active time of the running records. The monitor calls it at each poll, so a
        kill loses at most one poll interval."""
        with self.lock:
            now = time.monotonic()
            for rec, t0, before in self.clocks:
                rec["duration_s"] = round(before + now - t0)

    def clock_stop(self, rec: dict) -> None:
        self.clock_tick()
        with self.lock:
            self.clocks = [c for c in self.clocks if c[0] is not rec]

    # ---- dedupe keys from earlier sessions
    def load_seen(self) -> None:
        if not self.events_path.exists():
            return
        with self.events_path.open() as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("key"):
                    self.seen.add(e["key"])

    # ---- runs and reports
    def phase_of_bool_dir(self, d: Path) -> str | None:
        best = None
        for p in self.phases:
            if d.name.startswith(p + "-") and (best is None or len(p) > len(best)):
                best = p
        return best

    def summary_files(self, phase: str | None = None) -> list[tuple[str, Path]]:
        out = []
        for p in self.phases if phase is None else [phase]:
            for f in glob.glob(str(RES / p / "*" / "runs" / "*" / "summary.json")):
                out.append((p, Path(f)))
        for d in glob.glob(str(RES / "1" / "*")):
            p = self.phase_of_bool_dir(Path(d))
            if p is not None and (phase is None or p == phase):
                for f in glob.glob(str(Path(d) / "runs" / "*" / "summary.json")):
                    out.append((p, Path(f)))
        return sorted(out)

    def scan(self) -> None:
        with self.lock:
            self._scan()

    def _scan(self) -> None:
        for phase, f in self.summary_files():
            key = "run:" + str(f.relative_to(RES))
            if key in self.seen:
                continue
            try:
                s = json.loads(f.read_text())
            except (OSError, ValueError):
                continue  # half-written; next poll
            self.event("run_end", key=key, phase=phase, path=str(f.relative_to(RES)), summary=s)
            self.seen.add(key)
        for phase in self.phases:
            for stage in (1, 2):
                rd = RES / phase / f"report-stage{stage}"
                c = rd / "contrasts.csv"
                if not c.exists():
                    continue
                try:
                    text = c.read_text()
                    rows = list(csv.DictReader(io.StringIO(text)))
                except (OSError, ValueError):
                    continue
                rkey = f"report:{c.relative_to(RES)}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"
                if rkey not in self.seen:
                    verdict = None
                    try:
                        verdict = json.loads((rd / "verdict.json").read_text())
                    except (OSError, ValueError):
                        pass
                    self.event("report", key=rkey, phase=phase, stage=stage,
                               path=str(c.relative_to(RES)), verdicts=verdict, n_rows=len(rows))
                    self.seen.add(rkey)
                    self.log(f"report {phase} stage {stage}: {verdict}")
                for row in rows:
                    vkey = (f"verdict:{c.relative_to(RES)}:"
                            + hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:16])
                    if vkey not in self.seen:
                        self.event("verdict", key=vkey, phase=phase, stage=stage, **row)
                        self.seen.add(vkey)

    # ---- snapshots
    def resource_snapshot(self, pgid: int | None = None) -> dict:
        snap: dict = {}
        try:
            snap["loadavg"] = Path("/proc/loadavg").read_text().split()[:3]
        except OSError:
            pass
        mi = resources.meminfo(Path("/proc"))
        snap["mem_available_mb"] = mi.get("MemAvailable", 0) // 2**20 or None
        cur = resources.cgroup_mem_current()
        snap["cgroup_mem_current_mb"] = cur // 2**20 if cur is not None else None
        du = shutil.disk_usage(RES)
        snap["disk_free_gb"] = round(du.free / 2**30, 1)
        snap.update(self.process_counts(pgid))
        return snap

    @staticmethod
    def process_counts(pgid: int | None = None) -> dict:
        """Processes of the round's process group (default: ours) by kind."""
        me = os.getpgrp() if pgid is None else pgid
        group = moses = gpg = runners = 0
        for d in glob.glob("/proc/[0-9]*"):
            try:
                pid = int(d.rsplit("/", 1)[1])
                if os.getpgid(pid) != me:
                    continue
                cmd = Path(d, "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            except (OSError, ValueError):
                continue
            group += 1
            if "moses_exec" in cmd or "multiprocessing.spawn" in cmd:
                moses += 1
            if "gpgomea" in cmd and "python" not in cmd:
                gpg += 1
            if re.search(r"benchmarks\.gomea\.runner|moses_sr_runner\.py|gpgomea_sr_runner\.py", cmd) \
                    and "multiprocessing" not in cmd:
                runners += 1
        return {"procs_in_group": group, "moses_procs": moses, "gpgomea_procs": gpg,
                "runner_procs": runners}

    def scoreboard(self) -> None:
        try:
            r = subprocess.run([str(PY), "tools/gomea/scores_now.py", *self.phases], cwd=REPO,
                               capture_output=True, text=True, timeout=600)
            text = r.stdout + (f"\n[stderr]\n{r.stderr}" if r.returncode else "")
        except (OSError, subprocess.TimeoutExpired) as exc:
            text = f"scores_now.py failed: {exc}\n"
        stamp = utc()
        _atomic_write(self.sd / "scores-latest.txt", f"# {stamp}\n{text}")
        with self.lock:
            with (self.sd / "scores-history.txt").open("a") as f:
                f.write(f"\n===== {stamp} =====\n{text}")
        self.event("scoreboard", n_lines=text.count("\n"))

    def bundle_async(self) -> None:
        """Hourly bundle in a niced child, so it never delays the main loop."""
        try:
            subprocess.Popen(["nice", "-n", "10", str(PY), str(Path(__file__)), "--plan",
                              str(self.plan_path), "--bundle"], cwd=REPO,
                             stdout=subprocess.DEVNULL, stderr=open(self.sd / "bundle.err", "a"))
        except OSError as exc:
            self.event("error", where="bundle", error=str(exc))

    def monitor(self) -> None:
        last = {"res": 0.0, "scores": time.time() - SCORES_S + 120, "bundle": time.time()}
        while not self.stop.is_set():
            try:
                self.scan()
                self.clock_tick()
                try:
                    self.save_state()
                except RuntimeError:  # the main thread changed a record; the next poll saves
                    pass
                t = time.time()
                if t - last["res"] >= RESOURCES_S:
                    last["res"] = t
                    self.event("resources", current=self.current, **self.resource_snapshot())
                if t - last["scores"] >= SCORES_S:
                    last["scores"] = t
                    self.scoreboard()
                if t - last["bundle"] >= BUNDLE_S:
                    last["bundle"] = t
                    self.bundle_async()
            except Exception as exc:  # the monitor must never die
                self.event("error", where="monitor", error=f"{type(exc).__name__}: {exc}")
            self.stop.wait(POLL_S)

    # ---- steps
    def workers(self, phase: str, per_run_mb: int | None = None,
                manifest: str | None = None) -> int:
        """W from resources.py. `per_run_mb` (a plan key, server round 9) replaces the
        environment's PER_RUN_MB for this decision; `manifest` names the manifest it is for."""
        env = dict(os.environ)
        if per_run_mb is not None:
            env["PER_RUN_MB"] = str(int(per_run_mb))
        try:
            r = subprocess.run([str(PY), "tools/server/resources.py"], cwd=REPO, env=env,
                               capture_output=True, text=True, timeout=60)
            d = json.loads(r.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            d = {"workers": 1, "error": str(exc)}
        extra = {"manifest": manifest} if manifest is not None else {}
        self.event("workers_decision", phase=phase, **extra, **d)
        what = f"{phase} {manifest}" if manifest else phase
        mb = "" if per_run_mb is None else f", per run {d.get('per_run_mb')} MB"
        self.log(f"{what}: workers W={d['workers']} (limited by {d.get('limited_by')}; "
                 f"usable CPUs {d.get('usable_cpus')}, memory {d.get('mem_mb')} MB{mb})")
        return int(d["workers"])

    def run_counts(self, phase: str) -> dict:
        ok = bad = 0
        for _, f in self.summary_files(phase):
            try:
                s = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if s.get("status") == "ok":
                ok += 1
            else:
                bad += 1
        return {"runs_ok": ok, "runs_failed": bad}

    def run_phase(self, phase: str, st: dict, config_dir: Path | None = None,
                  step: dict | None = None) -> int:
        """Run one phase through phase_run.sh, retrying once on a non-zero exit. The step's
        optional `per_run_mb` sets PER_RUN_MB for W, and `manifest_per_run_mb` ({manifest
        file name: MB}) gives those manifests a W of their own (MANIFEST_WORKERS)."""
        step = step or {}
        w = self.workers(phase, step.get("per_run_mb"))
        mw = {name: self.workers(phase, mb, manifest=name)
              for name, mb in step.get("manifest_per_run_mb", {}).items()}
        st.setdefault("workers", []).append(w)
        if mw:
            st.setdefault("manifest_workers", []).append(mw)
        fallback = self.profiler_fallback(step, st) if step.get("profiler_from") else None
        rc = None
        for attempt in (1, 2):
            st["attempts"] = st.get("attempts", 0) + 1
            self.save_state()
            logp = RES / f"{phase}.log"
            with logp.open("a") as lf:
                lf.write(f"\n=== orchestrator: {phase} attempt {attempt}, WORKERS={w}, {utc()}\n")
            self.event("phase_attempt", phase=phase, attempt=attempt, workers=w, log=str(logp),
                       **({"manifest_workers": mw} if mw else {}))
            self.log(f"{phase}: attempt {attempt} (log {logp})")
            self.current = {"phase": phase, "attempt": attempt, "workers": w}
            with logp.open("a") as lf:
                env = {k: v for k, v in os.environ.items()
                       if k not in ("PHASE_CONFIG_DIR", "MANIFEST_WORKERS", "PROFILER_FALLBACK")}
                if fallback:
                    env["PROFILER_FALLBACK"] = fallback  # server round 23
                if config_dir is not None:
                    env["PHASE_CONFIG_DIR"] = str(config_dir)
                if mw:
                    env["MANIFEST_WORKERS"] = " ".join(f"{k}={v}" for k, v in mw.items())
                p = subprocess.Popen(["bash", "tools/gomea/phase_run.sh", phase], cwd=REPO,
                                     stdout=lf, stderr=subprocess.STDOUT,
                                     env={**env, "WORKERS": str(w)})
                rc = p.wait()
            self.scan()
            self.log(f"{phase}: attempt {attempt} exited rc={rc}")
            if rc == 0:
                break
            self.event("error", where=phase, error=f"phase_run.sh exited {rc} (attempt {attempt})")
        self.current = {}
        return rc

    def profiler_fallback(self, step: dict, st: dict) -> str | None:
        """Server round 23: "cprofile" when the step's `profiler_from` file (S0's profiler.json)
        says so, or is missing or unreadable (py-spy is then not known to work); else None."""
        path = Path(self.fmt(step["profiler_from"]))
        try:
            fb = json.loads(path.read_text()).get("profiler_fallback")
            why = f"{path}: profiler_fallback {fb!r}"
        except (OSError, ValueError, AttributeError) as exc:
            fb, why = "cprofile", f"no readable {path} ({type(exc).__name__})"
        fb = "cprofile" if fb is not None else None
        st["profiler_fallback"] = fb
        self.event("profiler", step=step["id"], profiler_fallback=fb, reason=why)
        self.log(f"{step['id']}: profiler fallback {fb} ({why})")
        return fb

    def set_commit(self, step: dict) -> None:
        """`set_commit_in`: Boolean manifests whose `commit` is set to the current HEAD before
        the phase runs (the smoke plans'), so the runner's code check passes on whatever
        commit runs them. Rewrites them in the working tree."""
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
        for rel in step.get("set_commit_in", []):
            p = REPO / rel
            m = json.loads(p.read_text())
            if m.get("commit") != head:
                old, m["commit"] = m.get("commit"), head
                p.write_text(json.dumps(m, indent=2) + "\n")
                self.event("set_commit", path=rel, old=old, new=head)
                self.log(f"{step['id']}: set commit of {rel} to HEAD {head}")

    def requirement(self, req: str) -> str | None:
        """None when met, else the reason it is not."""
        if req == "gpgomea":
            j = RES / "server-run" / "gpgomea-build.json"
            try:
                d = json.loads(j.read_text())
            except (OSError, ValueError):
                return f"GP-GOMEA not built ({j} missing or unreadable; run setup.sh)"
            if not d.get("ok"):
                return f"GP-GOMEA build failed ({j}: {d.get('error')})"
            for b in (RES / "phase1b/gpgomea-build/gpgomea", RES / "gpgomea-seed-build/gpgomea-seed"):
                if not os.access(b, os.X_OK):
                    return f"GP-GOMEA binary {b} missing"
            return None
        if req == "gpgomea-evallimit":
            # server round 20: setup.sh step 6b (the patch of Phase 1bn, amendment A1)
            j = RES / "server-run" / "gpgomea-evallimit-build.json"
            try:
                d = json.loads(j.read_text())
            except (OSError, ValueError):
                return f"GP-GOMEA (exact evaluation limit) not built ({j} missing or unreadable; run setup.sh)"
            if not d.get("ok"):
                return f"GP-GOMEA (exact evaluation limit) build failed ({j}: {d.get('error')})"
            if d.get("exact") is not True:
                return f"GP-GOMEA (exact evaluation limit): the smoke run did not stop at its limit ({j})"
            b = RES / "gpgomea-evallimit-build" / "gpgomea"
            if not os.access(b, os.X_OK):
                return f"GP-GOMEA binary {b} missing"
            return None
        if req.startswith("knob-cap:"):
            # round 2: the pilot's K must be set (tools/gomea/set_knob_cap.py) first
            j = RES / req.split(":", 1)[1] / "knob-cap.json"
            try:
                d = json.loads(j.read_text())
            except (OSError, ValueError):
                return f"knob cap not set: {j} missing or unreadable (the pilot step failed?)"
            if not d.get("problems"):
                return f"knob cap not set: {j} has no problems"
            return None
        if req.startswith("const-opt:"):
            # round 3: the 1an choice must be written (tools/gomea/set_const_opt.py) first
            j = RES / req.split(":", 1)[1] / "const-opt-choice.json"
            try:
                d = json.loads(j.read_text())
            except (OSError, ValueError):
                return f"const-opt choice not set: {j} missing or unreadable (did 1an or set_const_opt.py fail?)"
            if d.get("choice") not in ("lm", "mutate"):
                return f"const-opt choice not set: {j} has choice {d.get('choice')!r}"
            return None
        if req.startswith("datasets:"):
            # round 3: datasets that setup.sh builds (Dow and Tow are downloaded). Round 11:
            # "datasets:A,B,...:LO-HI" also needs the splits sLO..sHI of each dataset (their
            # train, val and test tables); setup.sh builds splits 1-90 (41-50: round 12,
            # 51-60: round 13, 61-70: round 14, 71-80: round 15, 81-90: round 16).
            names, _, span = req.split(":", 1)[1].partition(":")
            splits = []
            if span:
                lo, _, hi = span.partition("-")
                splits = range(int(lo), int(hi or lo) + 1)
            bad, short = [], []
            for a in names.split(","):
                d = RES / "phase1f" / "datasets" / a
                if not (d / "full.csv").is_file() or not (d / "splits" / "splits.json").is_file():
                    bad.append(a)
                elif any(not (d / "splits" / f"s{k}" / f"{t}.csv").is_file()
                         for k in splits for t in ("train", "val", "test")):
                    short.append(a)
            if bad:
                return (f"dataset(s) {', '.join(bad)} missing under {RES / 'phase1f' / 'datasets'} "
                        "(setup.sh failed to build them; see server-run/setup.log)")
            if short:
                return (f"dataset(s) {', '.join(short)} under {RES / 'phase1f' / 'datasets'} have "
                        f"not all splits {span} (run setup.sh again; see server-run/setup.log)")
            return None
        if req.startswith("summaries:"):
            return self.summaries_requirement(req)
        if req.startswith("plan-done:"):
            return self.plan_done_requirement(req)
        if req.startswith("disk-free:"):
            return self.disk_free_requirement(req)
        return f"unknown requirement {req!r}"

    @staticmethod
    def disk_free_requirement(req: str) -> str | None:
        """Server round 23: "disk-free:PATH=GB,..." is met when the volume of each PATH has at
        least GB GiB free (PATH `results` is ../gomea-results)."""
        low = []
        for part in req.split(":", 1)[1].split(","):
            path, _, gb = part.partition("=")
            try:
                want = float(gb)
            except ValueError:
                return f"bad requirement {req!r} (want disk-free:PATH=GB,...)"
            p = RES if path == "results" else Path(path)
            try:
                free = shutil.disk_usage(p).free / 2**30
            except OSError as exc:
                return f"no free space known for {p} ({type(exc).__name__}: {exc})"
            if free < want:
                low.append(f"{p} has {free:.1f} GB free (want >= {want:g} GB)")
        return "not enough free disk: " + "; ".join(low) if low else None

    @staticmethod
    def plan_done_requirement(req: str) -> str | None:
        """Server round 21 (review F2, F3): "plan-done:NAME" is met when the plan NAME
        (chain.PLAN_FILES) has its DONE file. Only a plan that names it uses it."""
        name = req.split(":", 1)[1]
        p = chain.resolve(name)
        if p is None:
            return f"unknown plan {name!r} in requirement {req!r}"
        sd = chain.state_dir(p)
        if (sd / "DONE").exists():
            return None
        d = chain.live_pid(p)
        now = (f"it runs now (pid {d['pid']})" if d is not None
               else "it stopped before its end" if (sd / "state.json").exists()
               else "it has not started")
        return f"plan {name} is not DONE ({sd / 'DONE'} missing; {now})"

    @staticmethod
    def summaries_requirement(req: str) -> str | None:
        """Server round 17: "summaries:DIR:ARM:A,B,...:LO-HI" (the partner runs of another round
        that the phase's report reads, for example round 16's BASE-TLS). None when each run
        DIR/runs/<dataset>__ARM__s<K>/summary.json under ../gomea-results exists and is a JSON
        object with that task, arm and seed (the runner's names), for each dataset and each
        split K from LO to HI; else the reason. The status of a run does not matter: a failed
        partner run counts as infinitely bad in the report."""
        parts = req.split(":")
        if len(parts) != 5 or not all(parts[1:]):
            return f"bad requirement {req!r} (want summaries:DIR:ARM:A,B,...:LO-HI)"
        _, rel, arm, names, span = parts
        lo, _, hi = span.partition("-")
        try:
            splits = range(int(lo), int(hi or lo) + 1)
        except ValueError:
            return f"bad requirement {req!r} (want summaries:DIR:ARM:A,B,...:LO-HI)"
        d = RES / rel
        missing = []
        for a in names.split(","):
            for k in splits:
                f = d / "runs" / f"{a}__{arm}__s{k}" / "summary.json"
                try:
                    s = json.loads(f.read_text())
                    ok = isinstance(s, dict) and (s.get("task"), s.get("arm"), s.get("seed")) \
                        == (a, arm, k)
                except (OSError, ValueError):
                    ok = False
                if not ok:
                    missing.append(f"{a}__{arm}__s{k}")
        if missing:
            n = len(names.split(",")) * len(splits)
            return (f"{len(missing)} of {n} {arm} summaries missing under {d} (the partner runs "
                    f"of the report; first: {', '.join(missing[:5])})")
        return None

    def skip(self, sid: str, st: dict, reason: str) -> None:
        st.update(status="skipped", reason=reason, end=utc())
        self.save_state()
        self.event("step_skip", step=sid, reason=reason)
        self.log(f"SKIP {sid}: {reason}")

    def do_phase(self, step: dict, st: dict) -> None:
        sid, phase = step["id"], step["phase"]
        for req in step.get("requires", []):
            why = self.requirement(req)
            if why:
                return self.skip(sid, st, why)
        for p in [step.get("pilot"), phase]:
            if p and not (REPO / "configs" / "gomea" / p / "spec.json").exists():
                return self.skip(sid, st, f"no configs/gomea/{p}/spec.json in this checkout")
        config_dir = None
        if step.get("config_dir"):
            config_dir = Path(self.fmt(step["config_dir"]))
            # server round 20: a config with GP-GOMEA manifests only (gp.json) is valid too;
            # server round 21: a config with Boolean manifests only (bool.json) also runs
            if not ((config_dir / "spec.json").is_file()
                    and ((config_dir / "sr.json").is_file() or (config_dir / "gp.json").is_file()
                         or (config_dir / "bool.json").is_file())):
                return self.skip(sid, st, f"no spec.json and sr.json (or gp.json or bool.json) in "
                                 f"{config_dir} (did the choice step fail?)")
        if step.get("limits_from"):
            config_dir, step = self.apply_limits(step, st, config_dir)
        self.set_commit(step)  # before the pilot too, whose manifests it may name
        if step.get("pilot"):
            pst = st.setdefault("pilot", {})
            if pst.get("status") not in ("done", "failed"):
                self.event("step_start", step=f"{sid}:pilot", phase=step["pilot"])
                pst.setdefault("start", utc())
                self.clock_start(pst)
                rc = self.run_phase(step["pilot"], pst)
                self.clock_stop(pst)
                pst.update(status="done" if rc == 0 else "failed", rc=rc,
                           elapsed_s=since(pst["start"]), **self.run_counts(step["pilot"]))
                self.save_state()
                self.event("step_end", step=f"{sid}:pilot", phase=step["pilot"], **pst)
            if pst["status"] != "done":
                return self.skip(sid, st, f"pilot {step['pilot']} failed (rc={pst.get('rc')})")
            if step.get("after_pilot"):
                ast = st.setdefault("after_pilot", {})
                if ast.get("status") != "done":
                    argv = [a.format(repo=REPO, results=RES) for a in step["after_pilot"]]
                    try:
                        r = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, timeout=3600)
                        rc, out, err = r.returncode, r.stdout, r.stderr
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        rc, out, err = -1, "", f"{type(exc).__name__}: {exc}"
                    ast.update(status="done" if rc == 0 else "failed", rc=rc, argv=argv,
                               stdout=out[-20000:], stderr=err[-5000:])
                    self.save_state()
                    self.event("pilot_p", step=sid, argv=argv, rc=rc, stdout=out[-20000:],
                               stderr=err[-5000:])
                    self.log(f"{sid}: after-pilot command rc={rc}: {out.strip()[-2000:]} {err.strip()[-500:]}")
                if ast["status"] != "done":
                    return self.skip(sid, st, f"after-pilot command failed (rc={ast.get('rc')}): "
                                     f"{(ast.get('stderr') or '').strip()[-300:]}")
        rc = self.run_phase(phase, st, config_dir, step)
        st.update(status="done" if rc == 0 else "failed", rc=rc, end=utc(),
                  **self.run_counts(phase))
        self.save_state()

    LIMIT_KEYS = ("mem_limit_mb", "wall_cap_s")

    def read_limits(self, step: dict, base: Path) -> tuple[dict, dict]:
        """Server round 20 (amendment A0): the file of `limits_from`, checked. Returns
        ({manifest: {key: value}}, {manifest: per-run MB}); raises ValueError with the reason."""
        path = Path(self.fmt(step["limits_from"]))
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"no readable {path} ({type(exc).__name__}: {exc})") from None
        own = step.get("manifest_per_run_mb", {})
        man = d.get("manifests") if isinstance(d, dict) else None
        per = d.get("manifest_per_run_mb") if isinstance(d, dict) else None
        if not isinstance(man, dict) or not isinstance(per, dict) or not man:
            raise ValueError(f"{path}: no 'manifests' and 'manifest_per_run_mb' objects")

        def pos_int(v):
            return isinstance(v, int) and not isinstance(v, bool) and v > 0

        for name, kv in man.items():
            if name not in own or not (base / name).is_file():
                raise ValueError(f"{path}: manifest {name!r} is not a manifest of this step with "
                                 f"its own W")
            if not isinstance(kv, dict) or set(kv) != set(self.LIMIT_KEYS) \
                    or not all(pos_int(v) for v in kv.values()):
                raise ValueError(f"{path}: {name}: want positive integers {self.LIMIT_KEYS}")
        if set(per) != set(man) or not all(pos_int(v) for v in per.values()):
            raise ValueError(f"{path}: manifest_per_run_mb must name the same manifests with "
                             f"positive integers")
        for name in man:
            if per[name] != man[name]["mem_limit_mb"]:
                raise ValueError(f"{path}: {name}: per-run MB {per[name]} is not its "
                                 f"mem_limit_mb {man[name]['mem_limit_mb']}")
        return man, per

    def apply_limits(self, step: dict, st: dict, config_dir: Path | None
                     ) -> tuple[Path | None, dict]:
        """Server round 20 (amendment A0): a phase step's optional `limits_from` names a file
        that a choice step of an earlier plan wrote (round20's `a1` step: a1-limits.json). When
        it is readable and valid, the step runs a copy of its configuration in
        {state}/<phase>-limits/, in which only `mem_limit_mb` and `wall_cap_s` of the named
        manifests change, and those manifests get the file's per-run MB (so their W). The
        manifest names, and so the result directories, do not change. When the file is
        missing or not valid, the step runs with the plan's values and the log says why. It
        never blocks the step."""
        base = config_dir or (REPO / "configs" / "gomea" / step["phase"])
        try:
            man, per = self.read_limits(step, base)
        except ValueError as exc:
            st["limits"] = {"applied": False, "reason": str(exc)}
            self.event("limits", step=step["id"], applied=False, reason=str(exc))
            self.log(f"{step['id']}: limits_from not applied ({exc}); the plan's provisional "
                     f"values stay")
            return config_dir, step
        out = self.sd / f"{step['phase']}-limits"
        tmp = self.sd / f".{step['phase']}-limits.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(base, tmp)
        changed = {}
        for name, kv in man.items():
            m = json.loads((tmp / name).read_text())
            changed[name] = {k: [m.get(k), v] for k, v in kv.items()}
            m.update(kv)
            (tmp / name).write_text(json.dumps(m, indent=2) + "\n")
        shutil.rmtree(out, ignore_errors=True)
        os.replace(tmp, out)
        step = {**step, "manifest_per_run_mb": {**step.get("manifest_per_run_mb", {}), **per}}
        st["limits"] = {"applied": True, "config_dir": str(out), "changed": changed,
                        "manifest_per_run_mb": per}
        self.event("limits", step=step["id"], applied=True, config_dir=str(out),
                   changed=changed, manifest_per_run_mb=per)
        self.log(f"{step['id']}: limits_from applied: {changed}; per-run MB {per}")
        return out, step

    def fmt(self, text: str) -> str:
        return text.format(repo=REPO, results=RES, state=self.sd)

    def do_choice(self, step: dict, st: dict) -> None:
        """Round 8: run the step's command once; log its record file as the `choice` event."""
        sid = step["id"]
        argv = [self.fmt(a) for a in step["argv"]]
        timeout = int(step.get("timeout_s", 3600))  # server round 21: optional, default 3600
        try:
            r = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, timeout=timeout)
            rc, out, err = r.returncode, r.stdout, r.stderr
        except (OSError, subprocess.TimeoutExpired) as exc:
            rc, out, err = -1, "", f"{type(exc).__name__}: {exc}"
        record = None
        if step.get("record"):
            rp = Path(self.fmt(step["record"]))
            try:
                record = json.loads(rp.read_text())
            except (OSError, ValueError) as exc:
                record = None
                if rc == 0:
                    rc, err = -2, err + f"\nno readable record {rp}: {type(exc).__name__}: {exc}"
        st.update(status="done" if rc == 0 else "failed", rc=rc, argv=argv,
                  stdout=out[-20000:], stderr=err[-5000:], end=utc())
        self.save_state()
        self.event("choice", step=sid, argv=argv, rc=rc, record=record, stdout=out[-20000:],
                   stderr=err[-5000:])
        self.log(f"{sid}: choice command rc={rc}: {out.strip()[-2000:]} {err.strip()[-500:]}")

    def do_check(self, step: dict, st: dict) -> None:
        sid = step["id"]
        flags = []
        w = self.workers(sid)
        procs = {}
        pcfg = step.get("pytest", {})
        ptmp = self.sd / PYTEST_TMP if pcfg.get("tmp_in_state") else None
        try:
            self._start_checks(step, st, pcfg, ptmp, procs, flags, w)
            self._wait_checks(step, st, procs)
        finally:
            if ptmp is not None:  # server round 23, amendment R2: on every path
                shutil.rmtree(ptmp, ignore_errors=True)
                self.log(f"S0: removed {ptmp}")
        self._finish_check(step, st, flags)

    def pytest_command(self, pcfg: dict, ptmp: Path | None) -> tuple[list[str], dict | None]:
        """The S0 pytest argv and env. With "tmp_in_state" (server round 23, amendment R2: the
        server's /tmp is 1 GB) the temporary files of pytest go to {state}/pytest-tmp on the
        results volume: --basetemp for tmp_path, TMPDIR for tempfile. Without it the argv is
        that of the earlier rounds and the env is the orchestrator's own (None)."""
        argv = [str(PY), "-m", "pytest", "-p", "no:cacheprovider",
                f"--junitxml={self.sd / 'pytest.xml'}", *pcfg.get("args", [])]
        if ptmp is None:
            return argv, None
        argv.append(f"--basetemp={ptmp / 'base'}")
        return argv, {**os.environ, "TMPDIR": str(ptmp / "tmp")}

    def _start_checks(self, step, st, pcfg, ptmp, procs, flags, w) -> None:
        tmp_env = None
        if ptmp is not None:
            shutil.rmtree(ptmp, ignore_errors=True)  # a stopped S0 can leave it
            (ptmp / "tmp").mkdir(parents=True)
            tmp_env = {**os.environ, "TMPDIR": str(ptmp / "tmp")}
            self.log(f"S0: temporary files of pytest and the py-spy self-check in {ptmp}")
        if "pytest" not in st and not pcfg.get("skip"):
            argv, env = self.pytest_command(pcfg, ptmp)
            logf = (self.sd / "pytest.log").open("w")
            procs["pytest"] = (subprocess.Popen(argv, cwd=REPO, stdout=logf, stderr=subprocess.STDOUT,
                                                env=env),
                               logf, time.time(), argv)
            self.log(f"S0: pytest started: {' '.join(argv[1:])}")
        elif pcfg.get("skip"):
            st["pytest"] = {"skipped": True}
            flags.append("pytest skipped by the plan")
        rcfg = step.get("repro", {})
        if "repro" not in st and not rcfg.get("skip"):
            only = os.environ.get("REPRO_ONLY") or ",".join(rcfg.get("only") or [])
            argv = [str(PY), "tools/server/repro_check.py", "--out", str(self.sd / "repro"),
                    "--report", str(self.sd / "repro.json"), "--workers", str(min(w, 4))]
            argv += ["--only", only] if only else []
            logf = (self.sd / "repro.log").open("a")
            procs["repro"] = (subprocess.Popen(argv, cwd=REPO, stdout=logf, stderr=subprocess.STDOUT),
                              logf, time.time(), argv)
            self.log(f"S0: reproducibility check started ({only or 'all four runs'})")
        elif rcfg.get("skip"):
            st["repro"] = {"skipped": True}
            flags.append("repro check skipped by the plan")
        scfg = step.get("pyspy")  # server round 23: the py-spy self-check
        if scfg is not None and "pyspy" not in st:
            argv = [str(PY), "tools/server/pyspy_selfcheck.py", "--out",
                    str(self.sd / "pyspy-selfcheck.json"), "--mem-limit-mb",
                    str(int(scfg.get("mem_limit_mb", 8192)))]
            logf = (self.sd / "pyspy-selfcheck.log").open("w")
            procs["pyspy"] = (subprocess.Popen(argv, cwd=REPO, stdout=logf, stderr=subprocess.STDOUT,
                                               env=tmp_env),  # its TemporaryDirectory (R2)
                              logf, time.time(), argv)
            self.log("S0: py-spy self-check started")

    def _wait_checks(self, step, st, procs) -> None:
        self.current = {"step": step["id"], "running": list(procs)}
        for name, (p, logf, t0, argv) in procs.items():
            rc = p.wait()
            logf.close()
            dur = round(time.time() - t0)
            if name == "pytest":
                st["pytest"] = res = {"rc": rc, "duration_s": dur,
                                      "args": list(step.get("pytest", {}).get("args", [])),
                                      **self.pytest_counts(self.sd / "pytest.log"),
                                      **self.junit_counts(self.sd / "pytest.xml")}
                res["ok"] = rc == 0
                self.event("pytest", **res)
                self.log(f"S0: pytest rc={rc} {res}")
            elif name == "pyspy":
                try:
                    rep = json.loads((self.sd / "pyspy-selfcheck.json").read_text())
                except (OSError, ValueError):
                    rep = {"ok": False, "reason": "no pyspy-selfcheck.json"}
                ok = rep.get("ok") is True
                fb = None if ok else "cprofile"
                _atomic_write(self.sd / "profiler.json", json.dumps(
                    {"profiler_fallback": fb, "self_check_ok": ok, "reason": rep.get("reason"),
                     "time": utc()}, indent=2) + "\n")
                st["pyspy"] = {"rc": rc, "duration_s": dur, "ok": ok, "samples": rep.get("samples"),
                               "errors": rep.get("errors"), "reason": rep.get("reason"),
                               "version": rep.get("version"), "profiler_fallback": fb}
                self.event("pyspy_selfcheck", rc=rc, duration_s=dur, report=rep,
                           profiler_fallback=fb)
                self.log(f"S0: py-spy self-check rc={rc} ok={ok} fallback={fb}")
            else:
                try:
                    rep = json.loads((self.sd / "repro.json").read_text())
                except (OSError, ValueError):
                    rep = {"ok": False, "error": "no repro.json"}
                st["repro"] = {"rc": rc, "duration_s": dur, "ok": rep.get("ok"),
                               "n_match": rep.get("n_match"), "n_selected": rep.get("n_selected"),
                               "match": {k: v.get("match") for k, v in rep.get("runs", {}).items()}}
                self.event("repro", rc=rc, duration_s=dur, report=rep)
                self.log(f"S0: reproducibility check rc={rc}: {st['repro']['match']}")
            self.save_state()

    def _finish_check(self, step, st, flags) -> None:
        pcfg, rcfg, scfg = step.get("pytest", {}), step.get("repro", {}), step.get("pyspy")
        pt, rp = st.get("pytest", {}), st.get("repro", {})
        if not pt.get("skipped") and not pt.get("ok"):
            flags.append(f"pytest failed ({pt.get('failed')} failed, {pt.get('errors')} errors)")
        if pcfg.get("args"):
            flags.append(f"pytest limited by the plan to {pcfg['args']}")
        if not rp.get("skipped") and not rp.get("ok"):
            flags.append("reproducibility MISMATCH (cross-machine comparisons invalid)")
        if (os.environ.get("REPRO_ONLY") or rcfg.get("only")) and not rp.get("skipped"):
            flags.append("repro check limited to a subset")
        if scfg is not None and not st.get("pyspy", {}).get("ok"):
            flags.append(f"py-spy self-check failed ({st.get('pyspy', {}).get('reason')}): "
                         "profiler_fallback cprofile")
        self.current = {}
        st.update(status="done", flags=flags, end=utc())
        self.save_state()

    @staticmethod
    def junit_counts(xml: Path) -> dict:
        """Counts from pytest's JUnit XML (present whatever the verbosity)."""
        try:
            import xml.etree.ElementTree as ET

            root = ET.parse(xml).getroot()
            suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
            tot = {k: sum(int(x.get(k, 0)) for x in suites)
                   for k in ("tests", "failures", "errors", "skipped")}
        except (OSError, ValueError, Exception):
            return {}
        return {"tests": tot["tests"], "failed": tot["failures"], "errors": tot["errors"],
                "skipped": tot["skipped"],
                "passed": tot["tests"] - tot["failures"] - tot["errors"] - tot["skipped"]}

    @staticmethod
    def pytest_counts(logp: Path) -> dict:
        try:
            tail = logp.read_text()[-5000:]
        except OSError:
            return {}
        line = next((ln for ln in reversed(tail.splitlines())
                     if re.search(r"\d+ (passed|failed|error)", ln)), "")
        out = {"summary_line": line.strip("= ").strip()}
        for k in ("passed", "failed", "skipped", "errors", "error", "xfailed", "xpassed", "deselected"):
            m = re.search(rf"(\d+) {k}\b", line)
            if m:
                out["errors" if k == "error" else k] = int(m.group(1))
        return out

    def run(self) -> int:
        fresh = not self.state["steps"]
        self.load_seen()
        try:
            env = __import__("envinfo").collect()
        except Exception as exc:
            env = {"error": f"{type(exc).__name__}: {exc}"}
        self.state.setdefault("round_started", utc())
        self.state["sessions"] = self.state.get("sessions", 0) + 1
        self.save_state()
        self.event("round_start" if fresh else "round_resume", plan=self.plan,
                   session=self.state["sessions"], environment=env,
                   pid=os.getpid(), pgid=os.getpgrp(),
                   chained=os.environ.get("ORCH_CHAINED") == "1")
        self.log(f"{'start' if fresh else 'resume'} round {self.plan.get('name')} "
                 f"(session {self.state['sessions']}, plan {self.plan_path}, state {self.sd})")
        mon = threading.Thread(target=self.monitor, daemon=True)
        mon.start()
        retry = os.environ.get("RETRY_FAILED") == "1"
        for step in self.plan["steps"]:
            sid = step["id"]
            st = self.step_state(sid)
            if st.get("status") == "done" or (st.get("status") in ("failed", "skipped") and not retry):
                self.log(f"{sid}: already {st['status']}, not rerun")
                continue
            if st.get("status") == "running":
                self.log(f"{sid}: resuming (was running when the last session ended)")
            st.update(status="running", start=st.get("start") or utc())
            st.pop("reason", None)
            self.save_state()
            self.event("step_start", step=sid, type=step["type"], resumed=st.get("attempts", 0) > 0)
            t0 = time.time()
            self.clock_start(st)
            try:
                if step["type"] == "check":
                    self.do_check(step, st)
                elif step["type"] == "phase":
                    self.do_phase(step, st)
                elif step["type"] == "choice":
                    self.do_choice(step, st)
                else:
                    self.skip(sid, st, f"unknown step type {step['type']!r}")
            except Stopped:
                raise
            except Exception as exc:
                st.update(status="failed", error=f"{type(exc).__name__}: {exc}", end=utc())
                self.save_state()
                self.event("error", where=sid, error=st["error"])
                self.log(f"{sid}: ERROR {st['error']}")
            self.clock_stop(st)
            if st["status"] != "skipped":
                st["elapsed_s"] = since(st["start"])
                self.save_state()
                self.event("step_end", step=sid, rc=st.get("rc"), status=st["status"],
                           duration_s=st["duration_s"], elapsed_s=st["elapsed_s"],
                           session_s=round(time.time() - t0),
                           workers=st.get("workers"), runs_ok=st.get("runs_ok"),
                           runs_failed=st.get("runs_failed"), flags=st.get("flags"))
                self.log(f"{sid}: {st['status']} (rc={st.get('rc')}, {st['duration_s']} s active, "
                         f"{st['elapsed_s']} s since the step first started)")
        self.finish()
        return 0

    def finish(self) -> None:
        self.scan()
        self.stop.set()
        self.scoreboard()
        self.state["round_ended"] = utc()
        self.save_state()
        self.write_summary()
        self.event("round_end", steps={k: v.get("status") for k, v in self.state["steps"].items()})
        self.log("round finished; writing the final bundle")
        b = make_bundle(self, final=True)
        final = self.sd / f"bundle-final-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.tar.gz"
        shutil.copyfile(b, final)
        self.event("bundle", path=str(final), bytes=final.stat().st_size, final=True)
        (self.sd / "DONE").write_text(utc() + "\n")
        self.log(f"DONE. Bring back {final}")

    def write_summary(self) -> None:
        events = []
        if self.events_path.exists():
            for line in self.events_path.read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass
        env = next((e.get("environment") for e in events if e["event"] == "round_start"), None) or {}
        L = [f"# Server round summary: {self.plan.get('name')}", "",
             f"Started {self.state.get('round_started')}, ended {self.state.get('round_ended')}, "
             f"{self.state.get('sessions')} orchestrator session(s). Plan `{self.plan_path.name}`, "
             f"state `{self.sd}`."
             + (f" Next plan: `{self.plan['then']}`." if self.plan.get("then") else ""),
             "", "## Environment", ""]
        res = env.get("resources", {})
        L += [f"* host `{env.get('hostname')}`, {env.get('os_release', {}).get('PRETTY_NAME')}, "
              f"kernel {env.get('kernel')}",
              f"* CPU {env.get('cpu_model')}: {env.get('logical_cpus')} logical, "
              f"{env.get('physical_cores_in_affinity')} physical in affinity, cgroup quota "
              f"{env.get('cgroup_cpu_quota')}",
              f"* memory {env.get('memtotal_mb')} MB total, cgroup limit "
              f"{env.get('cgroup_mem_limit_mb')} MB; workers decision {res.get('workers')} "
              f"(limited by {res.get('limited_by')})",
              f"* Python {(env.get('python') or '').split()[0] if env.get('python') else None}, "
              f"git HEAD `{env.get('git_head')}`, dirty: "
              f"{bool((env.get('git_status_porcelain') or '').strip())}", ""]
        L += ["## Steps", "", "Active time: the sum over the orchestrator sessions, without the "
              "idle time between them.", "",
              "| step | status | active time | workers | runs ok | runs failed | notes |",
              "|---|---|---|---|---|---|---|"]
        for step in self.plan["steps"]:
            st = self.state["steps"].get(step["id"], {})
            notes = st.get("reason") or "; ".join(st.get("flags") or []) or st.get("error") or ""
            if st.get("pilot"):
                p = st["pilot"]
                notes = (f"pilot {p.get('status')} ({p.get('runs_ok')} ok, {p.get('runs_failed')} failed); "
                         + notes)
            dur = st.get("duration_s")
            L.append(f"| {step['id']} | {st.get('status', 'not run')} | "
                     f"{f'{dur / 3600:.2f} h' if dur is not None else ''} | {st.get('workers', '')} | "
                     f"{st.get('runs_ok', '')} | {st.get('runs_failed', '')} | {notes} |")
        s0 = next((self.state["steps"].get(s["id"], {}) for s in self.plan["steps"]
                   if s["type"] == "check"), {})
        L += ["", "## S0", "", f"* pytest: {s0.get('pytest')}", f"* reproducibility: {s0.get('repro')}"]
        if "pyspy" in s0:
            L += [f"* py-spy self-check: {s0.get('pyspy')}"]  # server round 23
        pp = [e for e in events if e["event"] == "pilot_p"]
        if pp:
            L += ["", "## Pilot", ""] + [f"* `{' '.join(e['argv'][1:])}` rc={e['rc']}:\n\n```\n"
                                           f"{e['stdout'].strip()[-3000:]}\n```" for e in pp]
        ch = [e for e in events if e["event"] == "choice"]
        if ch:
            L += ["", "## Choice", ""] + [f"* `{e['step']}` rc={e['rc']}:\n\n```\n"
                                            f"{(e.get('stdout') or '').strip()[-3000:]}\n```"
                                            for e in ch]
        L += ["", "## Verdicts (contrasts.csv)", ""]
        for phase in self.phases:
            for stage in (1, 2):
                c = RES / phase / f"report-stage{stage}" / "contrasts.csv"
                if not c.exists():
                    continue
                rows = list(csv.DictReader(io.StringIO(c.read_text())))
                L += [f"### {phase} stage {stage}", "",
                      "| problem | contrast | family | a lower | b lower | Holm p | verdict |",
                      "|---|---|---|---|---|---|---|"]
                L += [verdict_row(r) for r in rows]
                L.append("")
        skips = [e for e in events if e["event"] == "step_skip"]
        if skips:
            L += ["## Skips", ""] + [f"* {e['step']}: {e['reason']}" for e in skips] + [""]
        errs = [e for e in events if e["event"] == "error"]
        if errs:
            L += ["## Errors", ""] + [f"* {e['time']} {e.get('where')}: {e.get('error')}"
                                      for e in errs[-50:]] + [""]
        n_runs = sum(e["event"] == "run_end" for e in events)
        L += [f"{n_runs} run_end events, {len(events)} events in total."]
        _atomic_write(self.sd / "round-summary.md", "\n".join(L) + "\n")


def verdict_row(r: dict) -> str:
    """One row of the table "Verdicts (contrasts.csv)" of the round summary.

    Server round 15 (RV16 nit 1): a contrasts.csv with the column `a2` can have interaction
    contrasts. A row with values in `a2` and `b2` shows its contrast name and its four arms.
    In such a file, each row with a value in `holm_family` shows that Holm family in the family
    cell, for example "primary (P1)". A file without the column `a2` (each round before 15)
    gives the same text as before.
    """
    pair, family = f"{r.get('a')} vs {r.get('b')}", r.get("family")
    if "a2" in r:
        if r.get("a2") and r.get("b2"):
            pair = (f"{r.get('contrast')}: ({r.get('a')} vs {r.get('b')}) vs "
                    f"({r['a2']} vs {r['b2']})")
        if r.get("holm_family"):
            family = f"{family} ({r['holm_family']})"
    return (f"| {r.get('problem')} | {pair} | {family} | "
            f"{r.get('a_lower')} | {r.get('b_lower')} | {r.get('p_holm')} | "
            f"{r.get('verdict')} |")


def plan_state(plan: Path) -> tuple[str, str]:
    """(state, bundle) of one plan of a chain, in words."""
    sd = chain.state_dir(plan)
    finals = sorted(sd.glob("bundle-final-*.tar.gz"))
    bundle = str(finals[-1]) if finals else (
        f"no final bundle yet, latest: {sd / 'bundle-latest.tar.gz'}"
        if (sd / "bundle-latest.tar.gz").exists() else "no bundle yet")
    if (sd / "DONE").exists():
        st = f"DONE {(sd / 'DONE').read_text().strip()}"
        try:
            steps = json.loads((sd / "state.json").read_text()).get("steps", {})
        except (OSError, ValueError):
            steps = {}
        bad = {k: v.get("status") for k, v in steps.items() if v.get("status") != "done"}
        return (st + (f", not done: {bad}" if bad else ""), bundle)
    d = chain.live_pid(plan)
    if d is not None:
        return (f"RUNNING pid {d['pid']} pgid {d['pgid']}", bundle)
    if (sd / "state.json").exists():
        return ("stopped or interrupted, not running (start.sh resumes it)", bundle)
    return ("not started", bundle)


def print_chain(plan: Path) -> None:
    members = chain.members(plan)
    if len(members) < 2:
        return
    print("\nchain:")
    for p in members:
        state, bundle = plan_state(p)
        print(f"  {chain.name_of(p) or p.name} (state {chain.state_dir(p)}): {state}")
        print(f"    bundle: {bundle}")


def start_next(r: Round, locks: list) -> None:
    """Start the next plan of the chain, after this plan's summary, bundle and DONE. The new
    start.sh runs in a new session, so a later stop of this process group never reaches it."""
    then = r.plan.get("then")
    if not then:
        return
    bad = {k: v.get("status") for k, v in r.state["steps"].items() if v.get("status") != "done"}
    flags = {k: v["flags"] for k, v in r.state["steps"].items() if v.get("flags")}
    if bad or flags:
        r.log(f"chain: this round ended with steps not done {bad} and flags {flags}; "
              f"the chain goes on to {then}")
    if os.environ.get("ORCH_NO_CHAIN") == "1":
        r.event("chain_not_started", next=then, reason="this session started with --force")
        r.log(f"chain: {then} not started, because this session started with --force")
        return
    nxt = chain.resolve(then)
    if nxt is None:
        r.event("error", where="chain", error=f"no plan named {then!r}")
        r.log(f"chain: ERROR: no plan named {then!r}; nothing started")
        return
    if chain.stop_marker(r.plan_path).exists():
        r.event("chain_not_started", next=then, reason="stop.sh ran")
        r.log(f"chain: {then} not started, because stop.sh ran")
        return
    # From here this process does no more work. It gives up its place before the next start.
    try:
        (r.sd / "orchestrator.pid").unlink()
    except OSError:
        pass
    for lk in locks:
        fcntl.flock(lk, fcntl.LOCK_UN)
        lk.close()
    env = {k: v for k, v in os.environ.items() if k not in CHAIN_ENV_DROP}
    nsd = chain.state_dir(nxt)
    nsd.mkdir(parents=True, exist_ok=True)
    argv = ["bash", str(REPO / "tools" / "server" / "start.sh"), "--plan", then, "--chained"]
    with (nsd / "chain-start.log").open("a") as log:
        log.write(f"\n=== {utc()} started by the end of {r.plan.get('name')}\n")
        log.flush()
        try:
            p = subprocess.Popen(argv, cwd=REPO, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            r.event("error", where="chain", error=f"{type(exc).__name__}: {exc}")
            r.log(f"chain: ERROR: cannot start {then}: {exc}")
            return
    r.event("chain_start", next=then, plan=str(nxt), pid=p.pid, log=str(nsd / "chain-start.log"))
    r.log(f"chain: started {then} (start.sh pid {p.pid}, log {nsd / 'chain-start.log'})")
    try:
        rc = p.wait(CHAIN_START_WAIT_S)
    except subprocess.TimeoutExpired:
        rc = None
    r.event("chain_started", next=then, start_rc=rc)
    r.log(f"chain: start.sh of {then} returned {rc}")


def make_bundle(r: Round, final: bool = False) -> Path:
    """bundle-latest.tar.gz: server-run/ (no bundles), every summary/manifest/events file
    of the round's phases, the report dirs, the phase logs and the git HEAD. With `final`
    (the bundle at the end of the round; server round 23) also the profile files of the runs
    (FINAL_RUN_SUFFIXES, FINAL_RUN_FILES)."""
    out = r.sd / "bundle-latest.tar.gz"
    tmp = r.sd / f".bundle-{os.getpid()}.tar.gz.tmp"
    added: set[str] = set()

    def add(tf: tarfile.TarFile, p: Path) -> None:
        arc = "gomea-results/" + str(p.relative_to(RES))
        if arc in added or not p.is_file():
            return
        added.add(arc)
        try:
            tf.add(p, arcname=arc, recursive=False)
        except OSError:
            pass

    with tarfile.open(tmp, "w:gz", compresslevel=6) as tf:
        for dirpath, dirnames, files in os.walk(r.sd):
            if Path(dirpath) == r.sd and PYTEST_TMP in dirnames:
                dirnames.remove(PYTEST_TMP)  # the S0 pytest temporary files (amendment R2)
            for f in files:
                if f.startswith(("bundle-", ".bundle-")) or f.endswith(".tmp") or f in BUNDLE_SKIP:
                    continue
                add(tf, Path(dirpath) / f)
        for p in [RES / "server-run" / n for n in ("environment.json", "setup.log", "pip-freeze.txt",
                                                   "gpgomea-build.json", "gpgomea-smoke.json",
                                                   "gpgomea-evallimit-build.json",
                                                   "gpgomea-evallimit-smoke.json",
                                                   "gpgomea-rdodiag-build.json")]:
            add(tf, p)
        dirs = [RES / ph for ph in r.phases]
        dirs += [Path(d) for d in glob.glob(str(RES / "1" / "*")) if r.phase_of_bool_dir(Path(d))]
        for d in dirs:
            for dirpath, dirnames, files in os.walk(d):
                rep = "/report-stage" in dirpath + "/"
                for f in files:
                    if f in BUNDLE_SKIP:
                        continue
                    if rep or f in RUN_FILES or (final and (
                            f in FINAL_RUN_FILES or f.endswith(FINAL_RUN_SUFFIXES))):
                        add(tf, Path(dirpath) / f)
        for ph in r.phases:
            for f in glob.glob(str(RES / f"{ph}*.log")):
                add(tf, Path(f))
        git = "\n".join(
            subprocess.run(a, cwd=REPO, capture_output=True, text=True).stdout
            for a in (["git", "rev-parse", "HEAD"], ["git", "status", "--porcelain"],
                      ["git", "diff", "--stat"]))
        info = tarfile.TarInfo("gomea-results/git-head.txt")
        data = f"repo {REPO}\nbundled {utc()}\n{git}".encode()
        info.size, info.mtime = len(data), int(time.time())
        tf.addfile(info, io.BytesIO(data))
    os.replace(tmp, out)
    r.event("bundle", path=str(out), bytes=out.stat().st_size, files=len(added) + 1)
    return out


def status(r: Round) -> int:
    pidf = r.sd / "orchestrator.pid"
    alive = False
    info = {}
    if pidf.exists():
        try:
            info = json.loads(pidf.read_text())
            os.kill(int(info["pid"]), 0)
            alive = "orchestrate.py" in Path(f"/proc/{info['pid']}/cmdline").read_bytes().decode(errors="replace")
        except (OSError, ValueError, KeyError):
            alive = False
    done = (r.sd / "DONE").exists()
    print(f"round {r.plan.get('name')} (state {r.sd})")
    print(f"orchestrator: {'RUNNING pid ' + str(info.get('pid')) + ' pgid ' + str(info.get('pgid')) if alive else 'not running'}"
          f"{'; DONE ' + (r.sd / 'DONE').read_text().strip() if done else ''}")
    print_chain(r.plan_path)
    print("\nsteps:")
    for step in r.plan["steps"]:
        st = r.state["steps"].get(step["id"], {})
        extra = st.get("reason") or "; ".join(st.get("flags") or []) or ""
        w = st.get("workers")
        print(f"  {step['id']:16} {st.get('status', '-'):8} "
              f"{'W=' + str(w[-1]) if w else '':6} "
              f"{'ok ' + str(st.get('runs_ok')) + ' failed ' + str(st.get('runs_failed')) if 'runs_ok' in st else ''} {extra}")
    events = []
    if r.events_path.exists():
        with r.events_path.open() as f:
            events = [json.loads(x) for x in f.readlines()[-400:] if x.strip()]
    cur = [e for e in events if e["event"] in ("phase_attempt", "workers_decision")]
    if alive and cur:
        e = cur[-1]
        print(f"\ncurrent: {e.get('phase')} attempt {e.get('attempt', '?')} with W={e.get('workers')}")
    n_run_end = 0
    if r.events_path.exists():
        with r.events_path.open() as f:
            n_run_end = sum('"event": "run_end"' in x for x in f)
    print(f"\nrun_end events so far: {n_run_end}")
    print("\nlast events:")
    for e in [e for e in events if e["event"] not in ("resources",)][-15:]:
        brief = {k: v for k, v in e.items() if k not in ("time", "event", "summary", "environment",
                                                         "plan", "report", "key", "stdout")}
        if e["event"] == "run_end":
            s = e.get("summary", {})
            brief = {"phase": e.get("phase"), "run": s.get("run_id"), "status": s.get("status")}
        print(f"  {e['time']} {e['event']:16} {json.dumps(brief, default=str)[:150]}")
    print("\nresources now:", json.dumps(r.resource_snapshot(int(info["pgid"]) if alive else None)))
    d = resources.decide()
    print(f"workers decision now: {d['workers']} (limited by {d['limited_by']})")
    sl = r.sd / "scores-latest.txt"
    if sl.exists():
        print(f"\nscoreboard ({sl}):")
        print(sl.read_text()[-6000:])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--bundle", action="store_true")
    a = ap.parse_args()
    plan = Path(a.plan)
    if not plan.is_absolute():
        plan = (Path.cwd() / plan).resolve()
    r = Round(plan)
    if a.status:
        return status(r)
    if a.bundle:
        make_bundle(r)
        print(r.sd / "bundle-latest.tar.gz")
        return 0
    # Server round 21 (review F2, F3): a plan's optional top-level "requires" (for example
    # "plan-done:round20c") must be met before anything else; else no step and no state.
    for req in r.plan.get("requires", []):
        why = r.requirement(req)
        if why:
            print(f"not starting plan {plan.name}: requirement {req!r} is not met: {why}. "
                  "No step ran. Start it again after the requirement is met.", file=sys.stderr)
            return 4
    # The chain's lock first: at most one orchestrator of a chain, whichever plan it runs.
    chain_lock = chain.lock_path(plan)
    chain_lock.parent.mkdir(parents=True, exist_ok=True)
    chain_lockf = open(chain_lock, "w")
    try:
        fcntl.flock(chain_lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"another orchestrator of this chain holds {chain_lock}; not starting",
              file=sys.stderr)
        return 3
    lockf = open(r.sd / "orchestrator.lock", "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"another orchestrator holds {r.sd / 'orchestrator.lock'}; not starting", file=sys.stderr)
        return 3
    _atomic_write(r.sd / "orchestrator.pid", json.dumps(
        {"pid": os.getpid(), "pgid": os.getpgrp(), "started": utc(), "plan": str(plan)}) + "\n")
    # The pid file first, then the marker: a stop.sh that wrote the marker too late for this
    # check reads this pid file and signals this process.
    marker = chain.stop_marker(plan)
    if os.environ.get("ORCH_CHAINED") == "1":
        if marker.exists():
            r.event("chain_not_started", reason="stop.sh ran before this chained start")
            r.log("not starting: stop.sh ran before this chained start")
            (r.sd / "orchestrator.pid").unlink(missing_ok=True)
            return 0
    else:
        marker.unlink(missing_ok=True)  # a person or the autostart started this session

    def on_signal(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise Stopped(signal.Signals(signum).name)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        rc = r.run()
        start_next(r, [lockf, chain_lockf])
        return rc
    except Stopped as exc:
        r.stop.set()
        r.clock_tick()
        try:
            os.killpg(os.getpgrp(), signal.SIGTERM)  # our children, if the signal was ours only
        except OSError:
            pass
        r.save_state()
        r.event("stopped", signal=str(exc), current=r.current)
        r.log(f"stopped by {exc}; rerun tools/server/start.sh to resume")
        return 143
    except Exception as exc:
        r.event("error", where="orchestrator", error=f"{type(exc).__name__}: {exc}")
        r.log(f"orchestrator crashed: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    sys.exit(main())
