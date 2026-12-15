"""Server round 23 (phase 1bt): the profiler wrapper of a pyMoses regression run.

`moses_sr_runner.py` uses it for an arm with the key `"profiler"` (`"py-spy"` or `"cprofile"`;
see SERVER-ROUND23-PREREGISTRATION.md, sections 3, 4 and 6). The MOSES argv, the budget, the
seed, the mem limit and the wall cap of the run do not change.

py-spy
------

The command is::

    py-spy record --rate 50 --subprocesses --format speedscope -o RUN.speedscope.json -- \\
        /bin/sh -c WRAP sh OUT ERR RC TIMES <the normal command>

* py-spy starts the run as its child, so it can read the memory of the run also when the
  kernel lets a process trace only its own descendants (`ptrace_scope` 1).
* py-spy writes its own lines ("py-spy> ...") to its stdout and always exits 0. So a small
  `/bin/sh` wrapper (WRAP) sends the stdout and the stderr of the run to their own files and
  writes the exit status of the run and the CPU time of the run (`times`, without the CPU
  time of py-spy) to two more files. The runner reads them as it reads the pipes of a normal
  run. The shell is not Python: py-spy takes no samples from it.
* The mem limit: the runner gives RLIMIT_AS to py-spy (the same `preexec_fn` as a normal
  run). The shell and the Python process inherit it unchanged, so the Python process has the
  same limit as in a normal run. RLIMIT_AS counts each process alone, so the memory of py-spy
  does not count against the limit of the run. py-spy runs under a limit of 512 MB (checked
  on 0.4.4), so the limit of the run (8,192 MB) does not stop it.
* The wall cap: at the cap the runner kills the shell and the Python process (SIGKILL), then
  gives py-spy up to `PYSPY_GRACE_S` to write its file, then kills py-spy too.
* After the run the runner compresses the speedscope file with gzip.

cProfile
--------

The boot string of the Python process (`python -c BOOT ARGS`) gets a `cProfile.Profile` that
is on from the start of the process to the end of `moses_exec`, and a `dump_stats` to
RUN.pstats in a `finally`. The MOSES argv (ARGS) does not change. After the run the runner
compresses the pstats file with gzip.
"""

from __future__ import annotations

import gzip
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

PROFILERS = ("py-spy", "cprofile")
PYSPY_RECORD = ["record", "--rate", "50", "--subprocesses", "--format", "speedscope"]
PYSPY_GRACE_S = 120
# $1 stdout file, $2 stderr file, $3 exit-status file, $4 times file, then the run's argv.
# `times` prints two lines: the shell's own CPU time, then that of its waited children (the
# run). It runs after the exit status is saved.
WRAP = ('o=$1 e=$2 r=$3 t=$4; shift 4; "$@" >"$o" 2>"$e"; echo "$?" >"$r"; times >"$t"')
ENV_FALLBACK = "PROFILER_FALLBACK"  # set by orchestrate.py when the py-spy self-check fails


def pyspy_binary(python: str) -> str:
    """The py-spy of the venv of `python` (setup.sh installs it next to pytest)."""
    return str(Path(python).with_name("py-spy"))


def pyspy_argv(pyspy: str, out_file: Path, files: dict, child_argv: list[str]) -> list[str]:
    """The py-spy command of a run. `files` has the keys stdout, stderr, rc and times."""
    return [pyspy, *PYSPY_RECORD, "-o", str(out_file), "--", "/bin/sh", "-c", WRAP, "sh",
            str(files["stdout"]), str(files["stderr"]), str(files["rc"]),
            str(files["times"]), *child_argv]


def cprofile_boot(prefix: str, tail: str, pstats_path: Path) -> str:
    """The boot string with cProfile. `prefix` holds the statements before the import of
    `moses_exec` (the recursion limit and the optional hooks); `tail` is the normal end
    (the import and `sys.exit(moses_exec([...]))`). The profile is on before the import, as
    py-spy sees the import too."""
    call = tail.split("sys.exit(", 1)
    if len(call) != 2 or not call[1].endswith(")"):
        raise ValueError(f"unexpected boot tail {tail!r}")
    imp, expr = call[0].strip().rstrip(";"), call[1][:-1]
    return (prefix + "import cProfile as _cp; _prof = _cp.Profile(); _prof.enable()\n"
            + "try:\n"
            + f"    {imp}\n"
            + f"    _rc = {expr}\n"
            + "finally:\n"
            + "    _prof.disable()\n"
            + f"    _prof.dump_stats({str(pstats_path)!r})\n"
            + "sys.exit(_rc)\n")


def tool_version(pyspy: str) -> str | None:
    try:
        r = subprocess.run([pyspy, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() or None


def python_version() -> str:
    return f"cProfile (Python {sys.version.split()[0]})"


def parse_pyspy_log(text: str) -> tuple[int | None, int | None]:
    """(samples, errors) of the last "Samples: N Errors: M" line of py-spy's output."""
    m = re.findall(r"Samples:\s*(\d+)\s+Errors:\s*(\d+)", text or "")
    if not m:
        return None, None
    return int(m[-1][0]), int(m[-1][1])


def parse_times(text: str) -> float | None:
    """The children's CPU s (user + system) of the shell's `times` (second line)."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    vals = re.findall(r"(\d+)m([\d.]+)s", lines[1])
    if len(vals) != 2:
        return None
    return sum(60 * int(m) + float(s) for m, s in vals)


def gzip_file(src: Path, dst: Path) -> bool:
    """Compress `src` to `dst` and remove `src`. False when `src` does not exist."""
    if not src.exists():
        return False
    tmp = dst.with_name(dst.name + ".tmp")
    with src.open("rb") as fi, gzip.open(tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    os.replace(tmp, dst)
    src.unlink()
    return True


def descendants(pid: int) -> list[int]:
    """The live descendants of `pid` (from /proc), deepest first."""
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        ppid = int(stat.rsplit(")", 1)[1].split()[1])
        kids.setdefault(ppid, []).append(int(d.name))
    out: list[int] = []

    def walk(p: int) -> None:
        for c in kids.get(p, []):
            walk(c)
            out.append(c)

    walk(pid)
    return out


def _read(p: Path) -> str:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


def run_pyspy(child_argv: list[str], run_dir: Path, stem: str, *, pyspy: str, env: dict,
              timeout: float, preexec_fn) -> dict:
    """Run `child_argv` (the normal command of the run) under py-spy. Returns `stdout`,
    `stderr`, `exit_code` (the run's; None when unknown; a negative signal number as
    `subprocess` gives it), `timed_out` and `record` (for the summary's `profiler`;
    `finish_pyspy` completes it)."""
    raw = run_dir / f"{stem}.speedscope.json"
    files = {k: run_dir / f".profiled.{k}" for k in ("stdout", "stderr", "rc", "times")}
    for f in [raw, *files.values()]:
        f.unlink(missing_ok=True)
    argv = pyspy_argv(pyspy, raw, files, child_argv)
    log = run_dir / "py-spy.log"
    timed_out = False
    with log.open("w") as lf:
        try:
            p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, env=env,
                                 cwd=run_dir, preexec_fn=preexec_fn)
        except OSError as exc:  # no py-spy: the run did not start
            return {"stdout": "", "stderr": f"py-spy did not start: {exc}\n", "exit_code": None,
                    "timed_out": False,
                    "record": {"tool": "py-spy", "version": None, "argv": argv,
                               "exit_code": None, "samples": None, "errors": None,
                               "file": None, "run_cpu_s": None,
                               "start_error": f"{type(exc).__name__}: {exc}"}}
        try:
            spy_rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            for pid in descendants(p.pid):  # the Python process first, then the shell
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                spy_rc = p.wait(timeout=PYSPY_GRACE_S)
            except subprocess.TimeoutExpired:
                p.kill()
                spy_rc = p.wait()
    rc_text = _read(files["rc"]).strip()
    exit_code = int(rc_text) if rc_text.lstrip("-").isdigit() else None
    if exit_code is not None and exit_code > 128:
        exit_code = -(exit_code - 128)  # killed by a signal, as subprocess reports it
    samples, errors = parse_pyspy_log(_read(log))
    record = {
        "tool": "py-spy",
        "version": None,
        "argv": argv,
        "exit_code": spy_rc,
        "samples": samples,
        "errors": errors,
        "file": None,
        "run_cpu_s": parse_times(_read(files["times"])),
    }
    out, err = _read(files["stdout"]), _read(files["stderr"])
    for f in files.values():
        f.unlink(missing_ok=True)
    return {"stdout": out, "stderr": err, "exit_code": exit_code, "timed_out": timed_out,
            "record": record}


def finish_pyspy(run_dir: Path, stem: str, record: dict) -> None:
    """Compress RUN.speedscope.json after a py-spy run (after the wall time is measured) and
    put the file name and py-spy's version into `record`."""
    gz = run_dir / f"{stem}.speedscope.json.gz"
    if gzip_file(run_dir / f"{stem}.speedscope.json", gz):
        record["file"] = gz.name
    record["version"] = tool_version(record["argv"][0])


def finish_cprofile(run_dir: Path, stem: str, argv: list[str]) -> dict:
    """Compress RUN.pstats after a cProfile run; the record for the summary's `profiler`."""
    raw = run_dir / f"{stem}.pstats"
    gz = run_dir / f"{stem}.pstats.gz"
    wrote = gzip_file(raw, gz)
    return {"tool": "cprofile", "version": python_version(), "argv": argv,
            "file": gz.name if wrote else None}
