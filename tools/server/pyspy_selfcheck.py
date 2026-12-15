"""Server round 23, S0: the py-spy self-check (SERVER-ROUND23-PREREGISTRATION.md, section 4).

    .venv/bin/python tools/server/pyspy_selfcheck.py --out STATE/pyspy-selfcheck.json \\
        [--mem-limit-mb 8192] [--seconds 2]

It runs a small Python script (a busy loop of about `--seconds` s, no MOSES) under py-spy
with the wrapper and the flags of the PROF-SPY runs (`sr_profiler.run_pyspy`) and with the
RLIMIT_AS of the runs. It passes when the script exits 0 and py-spy took at least 20 samples
with 0 errors (py-spy's own count, and the samples in the speedscope file). It writes a JSON
object to `--out`: `ok`, `samples`, `speedscope_samples`, `errors`, `exit_code` (the
script's), `pyspy_exit_code`, `version`, `reason` (when not ok) and `profiler_fallback`
(null, or "cprofile" when not ok). It exits 0 when ok, else 1. It never stops the plan: the
orchestrator reads the file and records the fallback.
"""

from __future__ import annotations

import argparse
import gzip
import json
import resource
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import sr_profiler  # noqa: E402

MIN_SAMPLES = 20
SCRIPT = """import sys, time
def busy(n):
    s = 0
    for i in range(n):
        s += i * i
    return s
t = time.monotonic()
while time.monotonic() - t < {seconds}:
    busy(20000)
print("self-check done")
"""


def _limit(mem_mb):
    def fn():
        if mem_mb:
            lim = int(mem_mb) * 2**20
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))

    return fn


def speedscope_samples(path: Path) -> int | None:
    try:
        with gzip.open(path, "rt") as fh:
            d = json.load(fh)
        return sum(len(p.get("samples", [])) for p in d.get("profiles", []))
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def check(python: str, pyspy: str, mem_limit_mb: int | None, seconds: float) -> dict:
    res: dict = {"python": python, "py_spy": pyspy, "mem_limit_mb": mem_limit_mb,
                 "seconds": seconds, "min_samples": MIN_SAMPLES}
    with tempfile.TemporaryDirectory(prefix="pyspy-selfcheck-") as d:
        d = Path(d)
        (d / "busy.py").write_text(SCRIPT.format(seconds=seconds))
        try:
            r = sr_profiler.run_pyspy([python, str(d / "busy.py")], d, "selfcheck",
                                      pyspy=pyspy, env=None, timeout=60 + 10 * seconds,
                                      preexec_fn=_limit(mem_limit_mb))
        except OSError as exc:
            res.update(ok=False, reason=f"py-spy did not start: {type(exc).__name__}: {exc}",
                       profiler_fallback="cprofile")
            return res
        rec = r["record"]
        sr_profiler.finish_pyspy(d, "selfcheck", rec)
        n = speedscope_samples(d / "selfcheck.speedscope.json.gz") if rec["file"] else None
        log = (d / "py-spy.log").read_text(errors="replace") if (d / "py-spy.log").exists() \
            else ""
    res.update(samples=rec["samples"], errors=rec["errors"], speedscope_samples=n,
               exit_code=r["exit_code"], pyspy_exit_code=rec["exit_code"],
               version=rec["version"], timed_out=r["timed_out"], log_tail=log[-2000:])
    why = []
    if rec.get("start_error"):
        why.append(f"py-spy did not start: {rec['start_error']}")
    if r["timed_out"]:
        why.append("the script did not end in time")
    if r["exit_code"] != 0:
        why.append(f"the script exit status is {r['exit_code']}")
    if rec["samples"] is None or rec["samples"] < MIN_SAMPLES:
        why.append(f"py-spy samples {rec['samples']} < {MIN_SAMPLES}")
    if rec["errors"] != 0:
        why.append(f"py-spy errors {rec['errors']}")
    if n is None or n < MIN_SAMPLES:
        why.append(f"speedscope samples {n} < {MIN_SAMPLES}")
    res["ok"] = not why
    res["reason"] = "; ".join(why) or None
    res["profiler_fallback"] = None if res["ok"] else "cprofile"
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=str(REPO / ".venv" / "bin" / "python"))
    ap.add_argument("--py-spy", default=None, help="default: the py-spy next to --python")
    ap.add_argument("--mem-limit-mb", type=int, default=8192)
    ap.add_argument("--seconds", type=float, default=2.0)
    a = ap.parse_args(argv)
    pyspy = a.py_spy or sr_profiler.pyspy_binary(a.python)
    res = check(a.python, pyspy, a.mem_limit_mb, a.seconds)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: res.get(k) for k in ("ok", "samples", "errors", "reason",
                                               "profiler_fallback")}))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
