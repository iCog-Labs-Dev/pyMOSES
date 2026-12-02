"""NOT A PORT: Phase 1bn, amendment A3 (`docs/gomea/PHASE1BN-PREREGISTRATION.md`, "Amendment
A3", descriptive): the wall time of the progress of a pyMoses `-a gomea` run.

The GOMEA log (`--gomea-log`, `pymoses/gomea/telemetry.py`) has no clock time. The round 16
trace (`--gomea-trace 1`) gives the exact best raw score against the evaluations, but not
against the seconds. This hook gives the seconds. It runs in the MOSES process, as
`hc_progress.py` does, and writes one JSON line to its own file (`path`) at these points:

* `{"kind": "boot", "t": T}`: at `install` (before MOSES reads its data);
* `{"kind": "moses_start", "t": T}`: when `local_moses` starts. This is the start of the
  MOSES time limit (`--max-time`) and of the line "MOSES starts" of the C++ log;
* `{"kind": "event", "t": T, "type": TYPE, ...}`: after each event that `TelemetrySink.emit`
  writes to the GOMEA log. The line has `requests` (the deme's `ledger.requests`, when the
  event has a ledger), `generation` (a "generation" event), and `termination_reason` and
  `generations` (an "end" event);
* `{"kind": "trace", "t": T, "requests": R, "raw": V}`: after each point of the round 16 trace
  (`--gomea-trace 1`): a charged evaluation of the deme whose raw score V is a new best of the
  deme, at the deme's request count R. These lines give the time of each step of the
  best-so-far curve. (A GOMEA generation can take minutes: one generation of Tow took more than
  60 s in the A3 smoke run, so the "generation" lines alone are too coarse for a curve against
  the seconds.)
* `{"kind": "expansion", "t": T, "expansion": N, "n_evals": E}`: after each expansion of
  `local_moses` (`stats.n_expansions`, `stats.n_evals`; an `expansion_hooks` entry).

T is `time.monotonic()` in seconds. `moses_sr_runner.py` (the manifest key `"wall_progress"`)
turns the lines and the GOMEA log into `progress.csv`: the seconds since "moses_start", the
run's evaluations and the best training NMSE so far (`wall_progress_records`).

**The hook does not change the search.** It wraps three functions and adds one expansion hook:

* `TelemetrySink.emit`: the wrapper first calls the original method with the same arguments,
  so the GOMEA log does not change. Then it reads the event fields and writes its own line;
* `local_moses.local_moses`: the wrapper writes the "moses_start" line and then calls the
  original function with the same arguments. `run_moses` imports `local_moses` inside its
  body, at the call, so it gets the wrapper;
* `EvaluationOracle._trace_point`: the wrapper calls the original method and then, when the
  trace has a new pair, reads that pair and writes its line. Without the trace option the
  oracle does not call the method;
* the expansion hook only reads `stats`.

The hook draws no random number and changes no state of MOSES. Each line costs one file
append (a few tens of microseconds), once for each GOMEA event (a few per generation), each
trace point (a new best of a deme) and each expansion. `tests/gomea/test_phase1bn_a3.py`
checks that the stdout and the GOMEA log of a run with an evaluation budget are the same with
and without the hook.

**A write error does not stop the run** (the rule of `hc_progress.py`, the RV16 review of
round 17, F8). On an `OSError` of the file, the hook writes no more lines and writes one line
to stderr that starts with `ERROR_PREFIX`. The runner copies that line into the summary key
`wall_progress_error`. MOSES goes on and ends normally.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ERROR_PREFIX = "wall_progress: write error"  # the stderr line of a write error
_INSTALLED: dict = {}


class WallProgress:
    """The writer of the lines (see the module docstring)."""

    def __init__(self, path: str | Path, clock=time.monotonic) -> None:
        self.path = Path(path)
        self.clock = clock
        self.lines = 0
        self.failed = False
        self.error: str | None = None

    def write(self, rec: dict) -> None:
        """Append one line; after a write error, do nothing."""
        if self.failed:
            return
        try:
            with self.path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError as exc:
            self._fail(rec.get("kind"), exc)
            return
        self.lines += 1

    def boot(self) -> None:
        self.write({"kind": "boot", "t": self.clock()})

    def moses_start(self) -> None:
        self.write({"kind": "moses_start", "t": self.clock()})

    def event(self, event_type: str, fields: dict) -> None:
        """The line of one GOMEA event (after the event is in the GOMEA log)."""
        rec: dict = {"kind": "event", "t": self.clock(), "type": str(event_type)}
        ledger = fields.get("ledger")
        if isinstance(ledger, dict) and isinstance(ledger.get("requests"), int):
            rec["requests"] = ledger["requests"]
        if event_type == "generation" and isinstance(fields.get("generation"), int):
            rec["generation"] = fields["generation"]
        if event_type == "end":
            rec["termination_reason"] = str(fields.get("termination_reason"))
            if isinstance(fields.get("generations"), int):
                rec["generations"] = fields["generations"]
        self.write(rec)

    def trace(self, requests: int, raw: float) -> None:
        """The line of one new pair of the deme's trace."""
        self.write({"kind": "trace", "t": self.clock(), "requests": int(requests),
                    "raw": float(raw)})

    def __call__(self, mp, dex, pa, stats) -> None:
        """The expansion hook of `local_moses.expansion_hooks`."""
        self.write({"kind": "expansion", "t": self.clock(),
                    "expansion": int(stats.n_expansions), "n_evals": int(stats.n_evals)})

    def _fail(self, kind, exc: OSError) -> None:
        """Stop writing and write one line to stderr. This never raises."""
        self.failed = True
        self.error = f"{type(exc).__name__}: {exc}"[:300]
        try:
            print(f"{ERROR_PREFIX} at a {kind} line: {self.error}; no more lines",
                  file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass


def install(path: str | Path) -> WallProgress:
    """Install the hook for the lines in `path` (see the module docstring). A second call
    removes the first hook before it installs the new one."""
    from pymoses.gomea import oracle, telemetry
    from pymoses.moses.moses import local_moses as lm

    uninstall()
    hook = WallProgress(path)
    orig_emit = telemetry.TelemetrySink.emit
    orig_local = lm.local_moses
    orig_trace = oracle.EvaluationOracle._trace_point

    def emit(self, event_type, **fields):
        orig_emit(self, event_type, **fields)
        if self.path is not None:
            hook.event(event_type, fields)

    def local_moses(*args, **kwargs):
        hook.moses_start()
        return orig_local(*args, **kwargs)

    def _trace_point(self, score):
        n = len(self.trace)
        orig_trace(self, score)
        if len(self.trace) > n:
            requests, raw = self.trace[-1]
            hook.trace(requests, raw)

    telemetry.TelemetrySink.emit = emit
    lm.local_moses = local_moses
    oracle.EvaluationOracle._trace_point = _trace_point
    lm.expansion_hooks.append(hook)
    _INSTALLED.update(hook=hook, emit=orig_emit, local=orig_local, trace=orig_trace)
    hook.boot()
    return hook


def uninstall() -> None:
    """Remove the hook of `install` and put back the original functions."""
    from pymoses.gomea import oracle, telemetry
    from pymoses.moses.moses import local_moses as lm

    if not _INSTALLED:
        return
    hook = _INSTALLED.pop("hook")
    telemetry.TelemetrySink.emit = _INSTALLED.pop("emit")
    lm.local_moses = _INSTALLED.pop("local")
    oracle.EvaluationOracle._trace_point = _INSTALLED.pop("trace")
    if hook in lm.expansion_hooks:
        lm.expansion_hooks.remove(hook)
