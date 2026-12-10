"""Run stand-alone GP-GOMEA (the authors' C++ code) on the Phase 1f regression datasets.

Usage (from the repository root)::

    .venv/bin/python tools/gomea/gpgomea_sr_runner.py MANIFEST OUTPUT_ROOT [--workers N]
        [--only REGEX]

A manifest (JSON) has these keys:

* `name`, `datasets_dir` (the `phase1f/datasets` folder built by `sr_datasets.py`),
  `datasets` (abbreviations), `splits` (split seeds), `wall_cap_s`;
* `arms`: `{arm: {"binary": path, "argv": [GP-GOMEA flags], "train": "train" |
  "trainval"}}`. With `"trainval"`, the run gets `trainval.dat` and
  `--validation <gpgomea_validation_fraction>` from `splits.json`. GP-GOMEA then draws its
  own validation rows at random (seeded by `--seed`), so they are not our `val` rows.

Every run executes `binary --prob symbreg --train T --test test.dat --seed S --parallel 1
<arm argv>` in its own directory (GP-GOMEA appends `result.txt` to its cwd). The GP-GOMEA
seed is the split seed, so the arms of one split share a seed.

GP-GOMEA prints linearly-scaled MSEs (the scaling is fitted on the training rows). The
summary converts them to the paper's NMSE, 100 * MSE / var(y), with the population
variance of that split's targets: `train_nmse`, `val_nmse` (GP-GOMEA's internal validation
rows; the variance used is that of the rows it was trained on plus held out, i.e. the
train file) and `test_nmse`. Without `--linearscaling`, GP-GOMEA prints the plain MSE of the
program's own output, (y - p)^2, on each split (`SymbolicRegressionFitness::ComputeMSE`,
`GetValidationFit` and `GetTestFit` with a = 0, b = 1), so the same conversion gives the plain
NMSE. With `--linearscaling` (Phase 1bn A2, GPG-LS-20K), each printed MSE is that of the scaled
model a + b*p, with (a, b) the least-squares fit on GP-GOMEA's training rows, on the training,
validation and test rows; `best_fit` of `stats_generations.txt` is the same training value. So
`train_nmse`, `test_nmse` and the progress curve are the NMSE of the scaled model's predictions,
in % of the variance of the target, as for the other arms (`tests/gomea/test_phase1bn_a2.py`
checks this against the real binary).

**Phase 1bn (`PHASE1BN-PREREGISTRATION.md`; opt-in, new fields only).** An arm without these
keys, and a manifest without `mem_limit_mb`, give the command line, the files and the summary of
before. `expand` refuses a value of an arm key that is not true or false.

* Manifest key `mem_limit_mb` (optional): RLIMIT_AS of each GP-GOMEA process, as in
  `moses_sr_runner.py`.
* Arm key `"binary_sha256": "<64 hex digits>"` (amendment A1; the patched binary with the exact
  evaluation limit, `docs/gomea/phase1bn-results/GPGOMEA-EVALLIMIT.md`): `expand` refuses the
  manifest when the binary has another SHA-256. Each run checks it again before it starts (a
  mismatch gives status "error" and no run), and its summary gets `binary_sha256`.
* Arm key `"standardize_target": true`: GP-GOMEA gets the target standardized exactly as the
  MOSES arm standardizes it (`moses_sr_runner._scale_train`): y' = 10 (y - mean) / sd, with the
  mean and the population sd of `train.csv` of the split (the MOSES training rows). The runner
  writes `train_scaled.csv` (the same file as the MOSES arm), and `<train>_std.dat` and
  `test_std.dat` in the run directory (the `.dat` file of the split with only the last token,
  the target, replaced, by the same expression as `moses_sr_runner._write_scaled`), and gives
  these two files to GP-GOMEA. The summary then gets `target_standardization` (the rule, the mean,
  the sd, the rows and the files). The NMSE values stay correct: the runner divides by the
  variance of the files that GP-GOMEA read, and an affine map of the target does not change an
  NMSE when the predictions are in the same units (`tests/gomea/test_phase1bn_runner.py`). The
  validation rows of `--validation` do not change: GP-GOMEA draws them from the row count and
  its seed only (`EvolutionState.cpp`).
* Arm key `"progress": true`: the runner writes `progress.csv` from `stats_generations.txt`
  (the rows after its last header; GP-GOMEA appends to the file): one row for each generation,
  with `evals` (the evaluations so far), `seconds` (GP-GOMEA's own time since the start of the
  search), `best_train_nmse` (100 * `best_fit` / var(y) of the `--train` file, the rule of
  `train_nmse`), `gen`, `best_mse` (`best_fit`), `best_size` and `pop_size`. `best_fit` is the
  best training MSE of the elitists of the IMS runs so far. The summary gets `actual_evals` (the
  evaluations of the last row: the stdout count has one more, the evaluation of the "Train fit"
  line), `progress_points` and `progress_check` (`gpgomea_progress_check`). The check passes
  (`pass`) when the rows are well formed (`evals_monotone`, `best_monotone`), the stdout count is
  that of the last row plus 1 (`stdout_minus_log_evals`), and the last `best_fit` is at most the
  summary's `train_mse` plus the print tolerance (`end_not_worse_than_summary`; both values print
  with 6 decimals). Why not "equal": with `--validation`, GP-GOMEA reports the elitist of the IMS
  run with the best VALIDATION MSE (`IMSHandler::GetFinalElitist`), and its training MSE can be
  higher than the best training MSE of all runs. `end_equals_summary` tells whether they are
  equal (within the tolerance). Without `--validation` they must be equal.

**Server round 20 (`SERVER-ROUND20-PREREGISTRATION.md`; opt-in, new fields only).** An arm
without these keys gives the command line, the files and the summary of before.

* Arm key `"argv_by_dataset": {dataset: [flags], ...}`: the flags of a dataset go after the
  arm's `argv` (round 20: `--time T` of GPG-CPU, the median CPU seconds of BASE-TLS on that
  dataset). `expand` refuses the key when it is not an object of lists of strings, or when a
  dataset of the manifest has no entry.
* Arm key `"moses_size": true`: the summary gets `moses_style_nodes`, `scaling_params` and
  `moses_style_size` (`moses_style_nodes(final_program)`, plus 2 for a and b when the argv has
  `--linearscaling`, else 0). The rule counts the program as a MOSES combo program is counted
  (`phase_report._nodes`: each "(" and each atom), after three rewrites that MOSES would do: a
  subtree without a variable is one constant; a chain of `+` (or of `*`) is one n-ary node; and
  `a-b` is `+(a *(-1 b))` (MOSES has no minus). `p/` and `aq` count as one binary node (MOSES
  has `/`, and no analytic quotient). It is an approximation: MOSES reduces more than this. A
  program that does not parse gives `moses_style_nodes` None and `moses_style_error`.
* The stdout line `RDO diagnostics:` (server round 20, the diagnostic build D1 of setup.sh step
  6c, `docs/gomea/round20/gpgomea-rdodiag.diff`) gives the summary key `rdo_diag`, an object of
  the integer counters of the line (`rdo_calls`, `rdo_impossible`, `rdo_no_branch`,
  `lib_query_nonfinite`, `lib_search_inf`, `const_inserts`, `const_inserts_after_inf`). Without
  the line the summary has no such key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

_FIELDS = {
    "train_mse": r"^Train fit:\s*(\S+)",
    "val_mse": r"^Validation fit:\s*(\S+)",
    "test_mse": r"^Test fit:\s*(\S+)",
    "running_time_s": r"^Running time:\s*(\S+)",
    "evaluations": r"^Evaluations:\s*(\S+)",
    "final_program_nodes": r"^Number of nodes:\s*(\S+)",
}


def _var(path: Path) -> float:
    ys = [float(line.split()[-1]) for line in path.read_text().splitlines() if line.strip()]
    m = sum(ys) / len(ys)
    return sum((y - m) ** 2 for y in ys) / len(ys)


def parse_stdout(text: str) -> dict:
    out: dict = {}
    for key, pat in _FIELDS.items():
        m = re.search(pat, text, re.M)
        out[key] = float(m.group(1)) if m else None
    prog = re.search(r"^Best solution found:\s*(.*)$", text, re.M)
    out["final_program"] = prog.group(1).strip() if prog else None
    diag = re.search(r"^RDO diagnostics:\t(.*)$", text, re.M)
    if diag:  # server round 20: the diagnostic build D1 only (no key without the line)
        try:
            out["rdo_diag"] = {k: int(v) for k, v in
                               (kv.split("=", 1) for kv in diag.group(1).strip().split("\t"))}
        except ValueError:  # RV16 F2: a malformed line does not stop the run or the pool
            out["rdo_diag"] = None
            out["rdo_diag_error"] = diag.group(0)
    return out


def _limit(mem_mb):
    """Phase 1bn: RLIMIT_AS of the child process (as `moses_sr_runner._limit`)."""
    def fn():
        lim = int(mem_mb) * 2**20
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))

    return fn


def _die_with_parent() -> None:
    """Server round 20 (RV16 F2): the child gets SIGKILL when its worker process dies (for
    example when the pool is terminated), so no GP-GOMEA process is left as an orphan. Linux
    prctl(PR_SET_PDEATHSIG); elsewhere nothing. The child stays in the process group of the
    round, so stop.sh still reaches it."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def _preexec(mem_mb):
    """The preexec function of a run: the parent-death signal, then the memory limit (if any)."""
    lim = _limit(mem_mb) if mem_mb else None

    def fn():
        _die_with_parent()
        if lim is not None:
            lim()

    return fn


def _tools():
    """Phase 1bn: `moses_sr_runner` (imported only by the new options)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import moses_sr_runner

    return moses_sr_runner


def scale_dat(src: Path, dst: Path, mean: float, sd: float) -> int:
    """Phase 1bn: `src` (GP-GOMEA format: space separated, the target last) with its target
    mapped as `moses_sr_runner._write_scaled` maps it, y' = 10 (y - mean) / sd. The other tokens
    do not change. Returns the number of rows."""
    out = []
    for line in src.read_text().splitlines():
        if not line.strip():
            continue
        tok = line.split()
        tok[-1] = repr(10.0 * (float(tok[-1]) - mean) / sd)
        out.append(" ".join(tok) + "\n")
    dst.write_text("".join(out))
    return len(out)


def standardize(job: dict) -> dict:
    """Phase 1bn: write the standardized files of a run (see the module docstring) and return
    the `target_standardization` record."""
    msr = _tools()
    run_dir, sdir = Path(job["run_dir"]), Path(job["split_dir"])
    n, mean, sd = msr._scale_train(sdir / "train.csv", run_dir / "train_scaled.csv")
    n_tr = scale_dat(Path(job["src_train_file"]), Path(job["train_file"]), mean, sd)
    n_te = scale_dat(Path(job["src_test_file"]), Path(job["test_file"]), mean, sd)
    return {
        "rule": "10 * (y - mean) / sd", "mean": mean, "sd": sd,
        "stats_rows": n, "stats_file": str(sdir / "train.csv"),
        "train_file": job["train_file"], "train_rows": n_tr,
        "test_file": job["test_file"], "test_rows": n_te,
    }


PROGRESS_FIELDS = ("evals", "seconds", "best_train_nmse", "gen", "best_mse", "best_size",
                   "pop_size")
GPG_PROGRESS_SOURCE = "gpgomea-generations"


def _num(text: str):
    try:
        v = float(text)
    except ValueError:
        return None
    return v


def read_stats_generations(path: Path) -> list[dict]:
    """Phase 1bn: the rows of `stats_generations.txt` after its last header line (`gen\ttime\t
    evals\tbest_fit\tbest_size\tpop_size`; GP-GOMEA appends to the file). A row that does not
    have 6 numbers is left out (a run that stopped can leave a cut row)."""
    if not path.exists():
        return []
    lines = path.read_text(errors="replace").splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("gen\t"):
            start = i + 1
    rows = []
    for line in lines[start:]:
        f = line.split("\t")
        v = [_num(x) for x in f]
        if len(f) != 6 or any(x is None for x in (v[0], v[1], v[2], v[4], v[5])):
            continue
        rows.append({"gen": int(v[0]), "seconds": v[1], "evals": int(v[2]),
                     "best_mse": v[3], "best_size": int(v[4]), "pop_size": int(v[5])})
    return rows


def progress_records(stats: Path, var_train: float) -> list[dict]:
    """Phase 1bn: the rows of `progress.csv` (see the module docstring)."""
    out = []
    for r in read_stats_generations(stats):
        mse = r["best_mse"]
        nmse = None if mse is None or not math.isfinite(mse) else 100.0 * mse / var_train
        out.append({**r, "best_train_nmse": nmse})
    return out


PRINT_TOL = 2e-6  # two values printed with 6 decimals (`std::to_string`)


def gpgomea_progress_check(rows: list[dict], parsed: dict, var_train: float) -> dict:
    """Phase 1bn: the `progress_check` record of a GP-GOMEA run (see the module docstring)."""
    evals = [r["evals"] for r in rows]
    best = [r["best_mse"] for r in rows]
    end = best[-1] if best else None
    train = parsed.get("train_mse")
    stdout = parsed.get("evaluations")
    tol = None if train is None else PRINT_TOL + 1e-9 * abs(train)
    diff = None if end is None or train is None else end - train
    check = {
        "source": GPG_PROGRESS_SOURCE,
        "rule": "100 * best_fit / var(y of the --train file)",
        "var_train_file": var_train,
        "rows": len(rows),
        "evals_monotone": all(a <= b for a, b in zip(evals, evals[1:], strict=False)),
        "best_monotone": all(a is not None and b is not None and b <= a
                             for a, b in zip(best, best[1:], strict=False)),
        "log_evals_total": evals[-1] if evals else None,
        "stdout_evals": None if stdout is None else int(stdout),
        "stdout_minus_log_evals": (None if stdout is None or not evals
                                   else int(stdout) - evals[-1]),
        "end_best_mse": end,
        "end_train_nmse": None if end is None else 100.0 * end / var_train,
        "summary_train_mse": train,
        "end_minus_summary_mse": diff,
        "tolerance_mse": tol,
        "end_not_worse_than_summary": diff is not None and diff <= tol,
        "end_equals_summary": diff is not None and abs(diff) <= tol,
    }
    check["pass"] = bool(
        rows and check["evals_monotone"] and check["best_monotone"]
        and check["stdout_minus_log_evals"] == 1 and check["end_not_worse_than_summary"])
    return check


def file_sha256(path) -> str:
    """Amendment A1: the SHA-256 of a file (the GP-GOMEA binary)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _run_one(job: dict) -> dict:
    """One run. Server round 20 (RV16 F2): an exception of the run (for example a missing
    binary) gives a summary with status "error" and the reason, so it does not stop the pool and
    the other runs of the manifest. `subprocess.run` kills the child on an exception, and the
    child dies with its worker (`_die_with_parent`)."""
    try:
        return _run_one_inner(job)
    except Exception as exc:  # noqa: BLE001 - every error of one run is recorded, not raised
        summary = {"run_id": job.get("run_id"), "task": job.get("task"), "arm": job.get("arm"),
                   "seed": job.get("seed"), "argv": job.get("argv"), "status": "error",
                   "error": f"{type(exc).__name__}: {exc}", "train_nmse": None,
                   "val_nmse": None, "test_nmse": None}
        try:
            run_dir = Path(job["run_dir"])
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        except Exception:  # noqa: BLE001 - the summary is still returned to the pool
            pass
        return summary


def _run_one_inner(job: dict) -> dict:
    run_dir = Path(job["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    (run_dir / "config.json").write_text(json.dumps(job, indent=2))
    if job.get("binary_sha256"):
        # amendment A1: the binary must be the one that the manifest names
        got = file_sha256(job["argv"][0])
        if got != job["binary_sha256"]:
            summary = {"run_id": job["run_id"], "task": job["task"], "arm": job["arm"],
                       "seed": job["seed"], "argv": job["argv"], "status": "error",
                       "error": f"binary SHA-256 {got} is not {job['binary_sha256']}",
                       "binary_sha256": got, "train_nmse": None, "val_nmse": None,
                       "test_nmse": None}
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
            return summary
    std = standardize(job) if job.get("standardize_target") else None  # Phase 1bn (opt-in)
    mem = job.get("mem_limit_mb")  # Phase 1bn: only when the manifest has the key
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.monotonic()
    status, exit_code = "ok", None
    try:
        proc = subprocess.run(
            job["argv"],
            capture_output=True,
            text=True,
            timeout=job["wall_cap_s"],
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            cwd=run_dir,
            preexec_fn=_preexec(mem),
        )
        out, exit_code = proc.stdout, proc.returncode
        (run_dir / "stderr.txt").write_text(proc.stderr)
        if exit_code != 0:
            status = "error"
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        status = "timeout"
    wall = time.monotonic() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    (run_dir / "stdout.txt").write_text(out)
    parsed = parse_stdout(out)
    if status == "ok" and parsed["test_mse"] is None:
        status = "error"
    var_train, var_test = _var(Path(job["train_file"])), _var(Path(job["test_file"]))

    def nmse(mse, var):
        return None if mse is None else 100.0 * mse / var

    summary = {
        "run_id": job["run_id"],
        "task": job["task"],
        "arm": job["arm"],
        "seed": job["seed"],
        "argv": job["argv"],
        "status": status,
        "exit_code": exit_code,
        "wall_s": wall,
        "cpu_s": (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime),
        "ru_maxrss_kb": after.ru_maxrss,
        **parsed,
        "train_nmse": nmse(parsed["train_mse"], var_train),
        "val_nmse": nmse(parsed["val_mse"], var_train),
        "test_nmse": nmse(parsed["test_mse"], var_test),
    }
    if std is not None:
        summary["target_standardization"] = std  # Phase 1bn
    if job.get("binary_sha256"):
        summary["binary_sha256"] = job["binary_sha256"]  # amendment A1 (checked above)
    if job.get("moses_size"):
        summary.update(moses_size_fields(parsed["final_program"], job["argv"]))  # round 20
    if job.get("progress"):
        # Phase 1bn: the per-generation progress from stats_generations.txt and its check
        rows = progress_records(run_dir / "stats_generations.txt", var_train)
        _tools().write_progress_csv(run_dir / "progress.csv", rows, PROGRESS_FIELDS)
        check = gpgomea_progress_check(rows, parsed, var_train)
        summary["actual_evals"] = check["log_evals_total"]
        summary["progress_points"] = len(rows)
        summary["progress_check"] = check
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(tmp, summary_path)
    return summary


ARM_FLAGS = ("standardize_target", "progress", "moses_size")  # opt-in arm keys (1bn, round 20)


# ---- server round 20: a size that compares with the MOSES node count

_OPS = ("p/", "aq", "+", "-", "*", "/")
_LEAF = re.compile(r"x\d+|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def parse_infix(text: str):
    """GP-GOMEA's printed program (`GetSubtreeHumanExpression`: `(a OP b)` for each binary node;
    a leaf is `x<k>` or a number) as a tree: a leaf is ("x",) or ("c",), a node (op, left,
    right). Raises ValueError for any other text."""
    pos = 0

    def expr():
        nonlocal pos
        if pos < len(text) and text[pos] == "(":
            pos += 1
            left = expr()
            for op in _OPS:
                if text.startswith(op, pos):
                    pos += len(op)
                    break
            else:
                raise ValueError(f"no operator at {pos} in {text!r}")
            right = expr()
            if pos >= len(text) or text[pos] != ")":
                raise ValueError(f"no ')' at {pos} in {text!r}")
            pos += 1
            return (op, left, right)
        m = _LEAF.match(text, pos)
        if not m:
            raise ValueError(f"no leaf at {pos} in {text!r}")
        pos = m.end()
        return ("x",) if m.group(0).startswith("x") else ("c",)

    tree = expr()
    if pos != len(text):
        raise ValueError(f"text after the program at {pos} in {text!r}")
    return tree


def _has_var(t) -> bool:
    return t[0] == "x" or (len(t) == 3 and (_has_var(t[1]) or _has_var(t[2])))


def _moses_form(t):
    """The n-ary tree of the rule of `moses_style_nodes`: (op, [children]) or a leaf."""
    if len(t) == 1:
        return t
    if not _has_var(t):
        return ("c",)
    op, a, b = t[0], _moses_form(t[1]), _moses_form(t[2])
    if op == "-":
        neg = ("c",) if b == ("c",) else (("*", [("c",), *b[1]]) if b[0] == "*"
                                          else ("*", [("c",), b]))
        op, b = "+", neg
    if op in ("+", "*"):
        kids = []
        for k in (a, b):
            kids += k[1] if k[0] == op else [k]
        return (op, kids)
    return (op, [a, b])


def _count(t) -> int:
    return 1 if len(t) == 1 else 2 + sum(_count(k) for k in t[1])


def moses_style_nodes(program: str) -> int:
    """The node count of GP-GOMEA's printed program by the MOSES rule (see the module
    docstring, server round 20). Raises ValueError when the program does not parse."""
    return _count(_moses_form(parse_infix(program.strip())))


def moses_size_fields(program, argv) -> dict:
    """Server round 20: the summary fields of the arm key `"moses_size"`."""
    params = 2 if "--linearscaling" in argv else 0
    try:
        n = None if program is None else moses_style_nodes(program)
        err = None if program is not None else "no program"
    except ValueError as exc:
        n, err = None, str(exc)
    out = {"moses_style_nodes": n, "scaling_params": params,
           "moses_style_size": None if n is None else n + params}
    if err is not None:
        out["moses_style_error"] = err
    return out


def _argv_by_dataset(arm: str, a: dict, datasets) -> None:
    """Server round 20: refuse a malformed `argv_by_dataset`."""
    v = a["argv_by_dataset"]
    if not isinstance(v, dict) or not all(
            isinstance(x, list) and all(isinstance(t, str) for t in x) for x in v.values()):
        raise ValueError(f"arm {arm}: argv_by_dataset must map datasets to lists of strings")
    missing = [d for d in datasets if d not in v]
    if missing:
        raise ValueError(f"arm {arm}: argv_by_dataset has no entry for {missing}")


def expand(manifest: dict, out_root: Path, repo: Path) -> list[dict]:
    ddir = (repo / manifest["datasets_dir"]).resolve()
    for arm, a in manifest["arms"].items():
        for k in ARM_FLAGS:
            if k in a and not isinstance(a[k], bool):
                raise ValueError(f"arm {arm}: {k} must be true or false, got {a[k]!r}")
        if "binary_sha256" in a:
            # amendment A1: refuse the manifest before any run when the binary differs
            b = a["binary"] if os.path.isabs(a["binary"]) else str(repo / a["binary"])
            got = file_sha256(b) if os.path.isfile(b) else None
            if got != a["binary_sha256"]:
                raise ValueError(f"arm {arm}: the binary {b} has SHA-256 {got}, not "
                                 f"{a['binary_sha256']!r}")
        if "argv_by_dataset" in a:
            _argv_by_dataset(arm, a, manifest["datasets"])  # server round 20
    mem = manifest.get("mem_limit_mb")
    if mem is not None and (isinstance(mem, bool) or not isinstance(mem, int) or mem <= 0):
        raise ValueError(f"mem_limit_mb must be a positive integer, got {mem!r}")
    jobs = []
    for ds in manifest["datasets"]:
        meta = json.loads((ddir / ds / "splits" / "splits.json").read_text())
        for arm, a in manifest["arms"].items():
            binary = a["binary"] if os.path.isabs(a["binary"]) else str(repo / a["binary"])
            for seed in manifest["splits"]:
                sdir = ddir / ds / "splits" / f"s{seed}"
                run_id = f"{ds}__{arm}__s{seed}"
                run_dir = out_root / manifest["name"] / "runs" / run_id
                train = sdir / f"{a.get('train', 'train')}.dat"
                test = sdir / "test.dat"
                extra = {}
                if a.get("standardize_target"):
                    # Phase 1bn: GP-GOMEA reads the standardized copies in the run directory
                    extra = {"standardize_target": True, "split_dir": str(sdir),
                             "src_train_file": str(train), "src_test_file": str(test)}
                    train = run_dir / f"{a.get('train', 'train')}_std.dat"
                    test = run_dir / "test_std.dat"
                if a.get("progress"):
                    extra["progress"] = True
                if a.get("moses_size"):
                    extra["moses_size"] = True  # server round 20
                if mem is not None:
                    extra["mem_limit_mb"] = mem
                if "binary_sha256" in a:
                    extra["binary_sha256"] = a["binary_sha256"]
                argv = [str(Path(binary).resolve()), "--prob", "symbreg", "--train", str(train)]
                argv += ["--test", str(test), "--seed", str(seed)]
                argv += ["--parallel", "1", *a["argv"]]
                argv += a.get("argv_by_dataset", {}).get(ds, [])  # server round 20
                if a.get("train") == "trainval":
                    argv += ["--validation", repr(meta["gpgomea_validation_fraction"])]
                jobs.append(
                    {
                        "run_id": run_id,
                        "task": ds,
                        "arm": arm,
                        "seed": seed,
                        "argv": argv,
                        "train_file": str(train),
                        "test_file": str(test),
                        "wall_cap_s": manifest["wall_cap_s"],
                        "run_dir": str(run_dir),
                        **extra,
                    }
                )
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("output_root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default=None, help="run only run ids matching this regex")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    manifest = json.loads(Path(args.manifest).read_text())
    out_root = Path(args.output_root).resolve()
    jobs = expand(manifest, out_root, repo)
    if args.only:
        jobs = [j for j in jobs if re.search(args.only, j["run_id"])]
    (out_root / manifest["name"]).mkdir(parents=True, exist_ok=True)
    (out_root / manifest["name"] / "manifest.json").write_text(json.dumps(manifest, indent=2))
    done = 0
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for s in pool.imap_unordered(_run_one, jobs):
            done += 1
            print(
                f"[{done}/{len(jobs)}] {s['run_id']}: {s['status']} "
                f"train={s['train_nmse']} test={s['test_nmse']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
