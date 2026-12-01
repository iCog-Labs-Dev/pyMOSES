"""Phase 1bn (``PHASE1BN-PREREGISTRATION.md``): the runner additions for C++ MOSES and C++
GP-GOMEA at 20,000 evaluations.

* ``moses_sr_runner.py``, the manifest key ``"cpp_progress"``: the log level INFO, the parse of
  the "Stats:" rows, ``progress.csv``, the values without the a + b*f fit and the end check.
* ``gpgomea_sr_runner.py``, the arm keys ``"standardize_target"`` and ``"progress"`` and the
  manifest key ``mem_limit_mb``: the standardized files, the NMSE invariance (an affine map of
  the target does not change an NMSE), ``progress.csv`` and its end check.
* Amendment A1, ``"select_raw"``: the selection and the values without the a + b*f fit (a case
  where the two rules select different candidates), and the fitted values as secondary values.
* Byte identity against 417a968 (the commit before this change, from git): without the new
  keys, both runners give the same command line, candidates and summary.

The binaries are fakes (Python scripts). No data rows of a real dataset.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpgomea_sr_runner as gpg  # noqa: E402
import moses_sr_runner as msr  # noqa: E402
import sr_eval  # noqa: E402
from round16_data import splits  # noqa: E402

OLD = "417a968"  # the commit before the Phase 1bn runner changes
VOLATILE = ("wall_s", "cpu_s", "ru_maxrss_kb")


# ---- a fake C++ MOSES


# The programs of the fake (inputs x1 and x2).
CPP_PROGRAMS = ["+($1 $2)", "$1", "*(0.5 $2)"]

FAKE_MOSES = r'''#!{python}
"""A fake C++ MOSES: it scores the programs of the test on -i (raw score = the float32 sum of
-(p - y)^2, as contin_bscore), prints them with their raw scores and n_evals, and writes a log
to -f. At -l INFO the log has two expansions with "Stats:" rows, as local_moses.cc writes them."""
import csv, struct, sys
a = sys.argv[1:]
opt = {{a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("-")}}
rows = list(csv.reader(open(opt["-i"])))
k = rows[0].index("y")
data = [([float(v) for j, v in enumerate(r) if j != k], float(r[k])) for r in rows[1:]]
progs = {programs}
def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]
def score(fn):
    return f32(sum(-f32((fn(x) - y) ** 2) for x, y in data))
def fn(prog):
    """The programs of the tests: $j, +($i $j) and *(k $j)."""
    import re
    m = re.fullmatch(r"\$(\d+)", prog)
    if m:
        return lambda x: x[int(m.group(1)) - 1]
    m = re.fullmatch(r"\+\(\$(\d+) \$(\d+)\)", prog)
    if m:
        return lambda x: x[int(m.group(1)) - 1] + x[int(m.group(2)) - 1]
    m = re.fullmatch(r"\*\(([-0-9.e]+) \$(\d+)\)", prog)
    return lambda x: float(m.group(1)) * x[int(m.group(2)) - 1]
scored = sorted(((score(fn(p)), p) for p in progs), reverse=True)
m = int(opt["-m"])
log = ['[2026-12-01 13:20:56:301] [INFO] moses version "3"."7"."0"',
       "[2026-12-01 13:20:56:301] [WARN] WARNING: This version of MOSES does NOT have MPI support!"]
if opt["-l"] == "INFO":
    first = scored[-1]  # expansion 1: the worst program is the best so far
    best = scored[0]
    log += [
        "[2026-12-01 13:20:56:302] [INFO] MOSES starts, max_evals=%d max_gens=-1" % m,
        "[2026-12-01 13:20:56:302] [INFO] Stats: # ",
        "Stats: # gen\tnum_evals\telapsed\tmetapop_size\tbest_score\tcomplexity",
        "[2026-12-01 13:20:56:383] [INFO] Expansion 1 done",
        "[2026-12-01 13:20:56:383] [INFO] Total number of evaluations so far: 511",
        "[2026-12-01 13:20:56:383] [INFO] The following candidate(s) have the best score "
        "[score=%r, penalized score=-1, complexity=9, complexity penalty=2.5, "
        "uniformity penalty=0]" % first[0],
        "[2026-12-01 13:20:56:383] [INFO] %.6g %s" % first,
        "[2026-12-01 13:20:56:383] [INFO] Stats: 1\t511\t0\t59\t%.6g\t9\t0\t12\t0" % first[0],
        "[2026-12-01 13:20:57:000] [WARN] The following instance could not be evaluated: [|1|0]",
        "Unreduced tree: +(/($1 0) 0)",
        "reduced tree: /($1 0)",
        "[2026-12-01 13:20:58:302] [INFO] Expansion 2 done",
        "[2026-12-01 13:20:58:302] [INFO] The following candidate(s) have the best score "
        "[score=%r, penalized score=-1, complexity=3, complexity penalty=1, "
        "uniformity penalty=0]" % best[0],
        "[2026-12-01 13:20:58:302] [INFO] %.6g %s" % best,
        "[2026-12-01 13:20:58:302] [INFO] Stats: 2\t%d\t2\t70\t%.6g\t3\t0\t22\t1" % (m, best[0]),
    ]
open(opt["-f"], "w").write("\n".join(log) + "\n")
for s, p in scored:
    print(repr(s), p, "")
print("n_evals: %d" % m)
'''


def fake_cpp_moses(work: Path, programs=None) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    p = work / "moses-cpp"
    progs = CPP_PROGRAMS if programs is None else programs
    p.write_text(FAKE_MOSES.format(python=sys.executable, programs=repr(progs)))
    p.chmod(0o755)
    return p


def cpp_job(work: Path, programs=None, split_dir=None, **kw) -> dict:
    return {
        "run_id": "T__MOSES-CPP-20K__s1", "task": "T", "arm": "MOSES-CPP-20K", "seed": 1,
        "binary": str(fake_cpp_moses(work, programs)), "argv": [], "budget": {"evals": 2000},
        "seed_spec": None,
        "split_dir": str(split_dir or splits(work / "splits" / "s1")),
        "wall_cap_s": 60, "mem_limit_mb": None, "run_dir": str(work / "run"), **kw,
    }  # fmt: skip


def lin_split(dst: Path, n: int = 40) -> Path:
    """A made-up split (train, val, test as `.csv`): y = 500 + 37 x1 + noise; x2 is noise."""
    rng = random.Random(11)
    rows = [[rng.uniform(-3, 3), rng.uniform(0, 2)] for _ in range(n)]
    rows = [[a, b, 500.0 + 37.0 * a + rng.gauss(0, 9.0)] for a, b in rows]
    q = n // 4
    parts = {"train": rows[: n - 2 * q], "val": rows[n - 2 * q: n - q], "test": rows[n - q:]}
    dst.mkdir(parents=True)
    for name, rs in parts.items():
        (dst / f"{name}.csv").write_text("x1,x2,y\n" + "".join(
            ",".join(map(repr, r)) + "\n" for r in rs))
    return dst


# Raw: *(100 $1) is far off the scale of y' (bad); *(0.001 $2) is about 0 = the mean (NMSE about
# 100). With the a + b*f fit, *(100 $1) is the linear model (good) and *(0.001 $2) is noise.
SELECT = ["*(100 $1)", "*(0.001 $2)"]


# ---- the "Stats:" rows


LOG = "\n".join([
    "[2026-12-01 13:20:56:301] [INFO] moses version 3",
    "[2026-12-01 13:20:56:302] [INFO] MOSES starts, max_evals=3000 max_gens=-1",
    "[2026-12-01 13:20:56:302] [INFO] Stats: # ",
    "Stats: # gen\tnum_evals\telapsed",
    "[2026-12-01 13:20:56:383] [INFO] The following candidate(s) have the best score "
    "[score=-8713.51171875, penalized score=-8716.08, complexity=9, complexity penalty=2.57, "
    "uniformity penalty=0]",
    "[2026-12-01 13:20:56:383] [INFO] -8713.51 +(-7 $6)",
    "[2026-12-01 13:20:56:383] [INFO] Stats: 1\t511\t0\t59\t-8713.51\t9\t0\t12\t0",
    "[2026-12-01 13:20:57:100] [WARN] The following instance could not be evaluated: [|1|0]",
    "Unreduced tree: +(/($1 0) 0)",
    "[2026-12-01 13:21:02:238] [INFO] The following candidate(s) have the best score "
    "[score=-1774.91650390625, penalized score=-1780, complexity=26, complexity penalty=5, "
    "uniformity penalty=0]",
    "[2026-12-01 13:21:02:238] [INFO] Stats: 2\t3000\t5\t945\t-1774.92\t26\t0\t22\t1",
    "[2026-12-01 13:21:03:000] [INFO] Stats: 3\t3100\t6\t950\t-1774.92\t26\t0\t22\t1",
]) + "\n"


def test_parse_moses_stats_pairs_each_row_with_the_best_line_of_its_expansion():
    t0, rows = msr.parse_moses_stats(LOG)
    assert [r["expansion"] for r in rows] == [1, 2, 3]
    assert [r["evals"] for r in rows] == [511, 3000, 3100]
    assert [r["elapsed_s"] for r in rows] == [0, 5, 6]
    assert [r["best_full"] for r in rows] == ["-8713.51171875", "-1774.91650390625", None]
    assert [r["best_raw_stats"] for r in rows] == ["-8713.51", "-1774.92", "-1774.92"]
    assert rows[1]["time"] - t0 == pytest.approx(5.936)


def test_progress_records_take_the_full_precision_score_when_it_prints_as_the_row(tmp_path):
    log = tmp_path / "moses.log"
    log.write_text(LOG)
    rows = msr.cpp_progress_records(log, 154, 100.0)
    assert [r["best_raw"] for r in rows] == [-8713.51171875, -1774.91650390625, -1774.92]
    assert [r["full_precision"] for r in rows] == [True, True, False]
    assert [r["seconds"] for r in rows] == [0.081, 5.936, 6.698]
    assert rows[1]["best_train_nmse"] == pytest.approx(100.0 * (1774.91650390625 / 154) / 100.0)
    # a full-precision score that does not print as the row: the row's own value
    bad = tmp_path / "bad.log"
    bad.write_text(LOG.replace("score=-1774.91650390625", "score=-1774.5"))
    assert msr.cpp_progress_records(bad, 154, 100.0)[1]["best_raw"] == -1774.92
    assert msr.cpp_progress_records(tmp_path / "missing.log", 154, 100.0) == []


def _rows(*raws, evals=None):
    evals = evals or [100 * (i + 1) for i in range(len(raws))]
    return [{"evals": e, "best_raw": r, "full_precision": True}
            for e, r in zip(evals, raws, strict=True)]


def _cands(*raws):
    return [(r, f"p{i}") for i, r in enumerate(raws)]


def _scored(*raws, n=10, var=100.0, err=0.0):
    return [{"raw_train_nmse": 100.0 * (-r / n) / var * (1 + err)} for r in raws]


def test_the_end_check():
    # the end is the best printed candidate: equal, pass
    c = msr.cpp_progress_check(_rows(-50.0, -20.0), _cands(-20.0, -30.0), _scored(-20.0, -30.0),
                               200, 10, 100.0)
    assert c["pass"] and c["end_is_cand_best"] and c["end_vs_cand_rel_diff"] == 0.0
    assert c["conversion_ok"] and c["cand_best_index"] == 0
    # the raw-best program is not printed (penalized order): the end is better, still a pass
    c = msr.cpp_progress_check(_rows(-50.0, -10.0), _cands(-30.0, -20.0), _scored(-30.0, -20.0),
                               200, 10, 100.0)
    assert c["pass"] and not c["end_is_cand_best"] and c["cand_best_index"] == 1
    # the end is worse than a printed candidate: fail
    c = msr.cpp_progress_check(_rows(-50.0, -25.0), _cands(-20.0), _scored(-20.0), 200, 10, 100.0)
    assert not c["end_not_worse_than_candidates"] and not c["pass"]
    # the evaluations of the last row are not n_evals: fail
    c = msr.cpp_progress_check(_rows(-50.0, -20.0), _cands(-20.0), _scored(-20.0), 201, 10, 100.0)
    assert c["log_evals_match_n_evals"] is False and not c["pass"]
    # the conversion does not agree with sr_eval: fail
    c = msr.cpp_progress_check(_rows(-20.0), _cands(-20.0), _scored(-20.0, err=1e-3), 100, 10,
                               100.0)
    assert not c["conversion_ok"] and not c["pass"]
    # the best score gets worse: fail
    c = msr.cpp_progress_check(_rows(-10.0, -20.0), _cands(-20.0), _scored(-20.0), 200, 10, 100.0)
    assert not c["best_monotone"] and not c["pass"]
    # no rows, no candidates
    c = msr.cpp_progress_check([], [], [], None, 10, 100.0)
    assert not c["pass"] and c["log_evals_total"] is None


# ---- the command line and expand


def test_the_log_level_is_info_only_with_the_key(tmp_path):
    j = cpp_job(tmp_path)
    old = msr.moses_argv(j, tmp_path, 40)
    new = msr.moses_argv({**j, "cpp_progress": True}, tmp_path, 40)
    assert old[old.index("-l") + 1] == "WARN" and new[new.index("-l") + 1] == "INFO"
    assert [x if x != "INFO" else "WARN" for x in new] == old
    assert new[-2:] == ["-m", "2000"] and "--max-time" not in new
    # the time budget of part B does not change
    t = msr.moses_argv({**j, "budget": {"time_s": 1000}}, tmp_path, 40)
    assert t[-4:] == ["--max-time", "1000", "-m", "1000000000"]


def _manifest(arms: dict, **kw) -> dict:
    return {"name": "m", "datasets_dir": "d", "datasets": ["Con"], "splits": [1, 2],
            "wall_cap_s": 10, "arms": arms, **kw}


def test_expand_carries_the_key_and_refuses_a_wrong_one(tmp_path):
    cpp = {"binary": "/x/build/moses/moses/main/moses", "budget": {"evals": 20000}}
    jobs = msr.expand(_manifest({"A": cpp, "L": {"linear": "ols"}}, cpp_progress=True),
                      tmp_path, REPO)
    assert [j.get("cpp_progress") for j in jobs if "binary" in j] == [True, True]
    assert all("cpp_progress" not in j for j in jobs if "linear" in j)
    assert all("cpp_progress" not in j for j in msr.expand(_manifest({"A": cpp}), tmp_path, REPO))
    with pytest.raises(ValueError, match="cpp_progress must be true or false"):
        msr.expand(_manifest({"A": cpp}, cpp_progress="yes"), tmp_path, REPO)
    with pytest.raises(ValueError, match="cpp_progress needs a C\\+\\+ MOSES binary"):
        msr.expand(_manifest({"A": cpp, "B": {**cpp, "binary": ".venv/bin/moses"}},
                             cpp_progress=True), tmp_path, REPO)
    # amendment A1: select_raw
    jobs = msr.expand(_manifest({"A": cpp}, select_raw=True), tmp_path, REPO)
    assert [j.get("select_raw") for j in jobs] == [True, True]
    with pytest.raises(ValueError, match="select_raw must be true or false"):
        msr.expand(_manifest({"A": cpp}, select_raw=1), tmp_path, REPO)
    with pytest.raises(ValueError, match="select_raw needs a C\\+\\+ MOSES binary"):
        msr.expand(_manifest({"B": {**cpp, "binary": ".venv/bin/moses"}}, select_raw=True),
                   tmp_path, REPO)


def _independent_scores(split: Path, mean: float, sd: float, program: str) -> dict:
    """The raw and the fitted NMSE of `program`, computed here from the original rows: the
    program predicts y' = 10 (y - mean) / sd, so its prediction of y is mean + sd * p / 10."""
    tabs = {k: sr_eval.read_table(str(split / f"{k}.csv")) for k in ("train", "val", "test")}
    tr = tabs["train"]
    out = {}
    for k, t in tabs.items():
        back = [mean + sd * v / 10.0
                for v in sr_eval.predict(program, t.X, t.labels, tr.bool_cols)]
        out[f"raw_{k}"] = sr_eval.nmse(t.y, back)
        lo, hi = sr_eval.clip_range(tr.y)
        out[f"raw_{k}_clipped"] = sr_eval.nmse_clipped(t.y, back, lo, hi)
        out[f"fit_{k}"] = sr_eval.evaluate(program, tr, t)["test"]["nmse_scaled"]
    return out


def test_select_raw_selects_on_the_program_own_output(tmp_path):
    split = lin_split(tmp_path / "split")
    j = cpp_job(tmp_path / "a", programs=SELECT, split_dir=split, select_raw=True,
                clip_test_nmse=True)
    s = msr._run_one(j)
    assert s["status"] == "ok" and s["selection"] == "raw"
    ind = {p: _independent_scores(split, s["target_mean"], s["target_sd"], p) for p in SELECT}
    raw_pick = min(SELECT, key=lambda p: ind[p]["raw_val"])
    fit_pick = min(SELECT, key=lambda p: ind[p]["fit_val"])
    assert (raw_pick, fit_pick) == ("*(0.001 $2)", "*(100 $1)")  # the two rules differ
    assert s["final_program"] == raw_pick
    for k in ("train", "val", "test"):
        assert s[f"{k}_nmse"] == pytest.approx(ind[raw_pick][f"raw_{k}"], rel=1e-9)
        assert s[f"fit_{k}_nmse"] == pytest.approx(ind[raw_pick][f"fit_{k}"], rel=1e-9)
    assert s["test_nmse_clipped"] == pytest.approx(ind[raw_pick]["raw_test_clipped"], rel=1e-9)
    f = s["fit_selection"]
    assert f["program"] == fit_pick and f["same_as_raw"] is False
    assert f["test_nmse"] == pytest.approx(ind[fit_pick]["fit_test"], rel=1e-9)
    cands = json.loads((tmp_path / "a" / "run" / "candidates.json").read_text())
    assert s["selected_index"] == [c["program"] for c in cands].index(raw_pick)
    assert all({"fit_train_nmse", "fit_val_nmse", "fit_test_nmse",
                "fit_test_nmse_clipped"} <= set(c) for c in cands)
    # without the key: the part B rule (the a + b*f fit), as before
    s = msr._run_one(cpp_job(tmp_path / "b", programs=SELECT, split_dir=split))
    assert s["final_program"] == fit_pick
    assert s["test_nmse"] == pytest.approx(ind[fit_pick]["fit_test"], rel=1e-9)
    assert not {"selection", "fit_selection", "fit_test_nmse"} & set(s)


def test_select_raw_with_cpp_progress(tmp_path):
    s = msr._run_one(cpp_job(tmp_path, select_raw=True, cpp_progress=True))
    assert s["progress_check"]["pass"] and s["raw_train_nmse"] == s["train_nmse"]
    assert s["raw_test_nmse"] == pytest.approx(s["test_nmse"], rel=1e-12)


def test_the_phase1bn_manifests():
    m = json.loads((REPO / "configs/gomea/phase1bn/phase1bn-moses.json").read_text())
    g = json.loads((REPO / "configs/gomea/phase1bn/phase1bn-gpgomea.json").read_text())
    for x in (m, g):
        assert x["datasets"] == ["Air", "Con", "EnC", "EnH", "Tow", "Yac", "Dow"]
        assert x["splits"] == list(range(81, 91))
        assert x["datasets_dir"] == "../gomea-results/phase1bn/datasets"
        assert x["mem_limit_mb"] == 4096 and x["wall_cap_s"] == 7200
    assert m["cpp_progress"] is True and m["select_raw"] is True
    assert m["arms"] == {"MOSES-CPP-20K": {
        "binary": "../OpenCog/Moses/build/moses/moses/main/moses", "budget": {"evals": 20000}}}
    part_b = json.loads((REPO / "configs/gomea/phase1f/partB-gpgomea.json").read_text())
    old = part_b["arms"]["GPG-IMS4"]["argv"]
    arm = g["arms"]["GPG-NOLS-20K"]
    # part B without --linearscaling, with population 64 and 20,000 evaluations, no time limit
    want = [x for x in old if x != "--linearscaling"]
    want[want.index("--popsize") + 1] = "64"
    i = want.index("--time")
    want[i:i + 2] = ["--evaluations", "20000"]
    assert arm["argv"] == want
    assert arm["train"] == "trainval" and arm["standardize_target"] and arm["progress"]
    # amendment A1: the patched binary with the exact evaluation limit, named by its SHA-256
    # (docs/gomea/phase1bn-results/GPGOMEA-EVALLIMIT.md)
    assert arm["binary"] == "../gomea-results/phase1bn/gpgomea-build/gpgomea"
    assert arm["binary_sha256"] == (
        "96d5c8cc572e0d235c0444c80352c11f477117bfe03d2759c15daf9015eb323d")


# ---- _run_one with the fake C++ MOSES


def test_run_one_with_the_key_writes_the_progress_and_passes_the_check(tmp_path):
    j = cpp_job(tmp_path, cpp_progress=True)
    s = msr._run_one(j)
    rd = tmp_path / "run"
    assert s["status"] == "ok" and s["argv"][s["argv"].index("-l") + 1] == "INFO"
    assert s["actual_evals"] == s["n_evals"] == 2000 and s["progress_points"] == 2
    c = s["progress_check"]
    assert c["pass"] and c["end_is_cand_best"] and c["stats_6g_match"]
    assert c["conversion_rel_diff"] < 1e-6
    lines = (rd / "progress.csv").read_text().splitlines()
    assert lines[0] == ",".join(msr.CPP_PROGRESS_FIELDS) and len(lines) == 3
    # the end of the curve is the plain training NMSE of the best program on train_scaled.csv
    ts = sr_eval.read_table(str(rd / "train_scaled.csv"))
    plain = sr_eval.evaluate("+($1 $2)", ts)["train"]["nmse_raw"]
    assert c["end_train_nmse"] == pytest.approx(plain, rel=1e-6)
    # the values without the a + b*f fit, and the summary values with it, do not change
    cands = json.loads((rd / "candidates.json").read_text())
    assert all("raw_train_nmse" in x for x in cands)
    best = min(cands, key=lambda x: x["val_nmse"])
    assert s["raw_train_nmse"] == best["raw_train_nmse"]
    assert s["train_nmse"] == best["train_nmse"] and s["test_nmse"] == best["test_nmse"]
    for part in ("val", "test"):
        assert math.isfinite(s[f"raw_{part}_nmse"])
    # raw NMSE on the scaled rows = the NMSE of the program mapped back on the original rows
    test = sr_eval.read_table(str(Path(j["split_dir"]) / "test.csv"))
    p = sr_eval.predict(best["program"], test.X, test.labels, test.bool_cols)
    back = [s["target_mean"] + s["target_sd"] * v / 10.0 for v in p]
    assert s["raw_test_nmse"] == pytest.approx(sr_eval.nmse(test.y, back), rel=1e-9)


def test_run_one_without_the_key_has_no_new_fields(tmp_path):
    s = msr._run_one(cpp_job(tmp_path))
    new = {"actual_evals", "progress_points", "progress_check", "raw_train_nmse",
           "raw_val_nmse", "raw_test_nmse"}
    assert not new & set(s) and not (tmp_path / "run" / "progress.csv").exists()
    cands = json.loads((tmp_path / "run" / "candidates.json").read_text())
    assert all("raw_train_nmse" not in x for x in cands)


# ---- byte identity against 417a968 (git)


def _git_show(path: str) -> bytes:
    r = subprocess.run(["git", "show", f"{OLD}:{path}"], cwd=REPO, capture_output=True)
    if r.returncode != 0:
        pytest.fail(f"git show {OLD}:{path} failed: {r.stderr.decode().strip()!r}. The "
                    f"byte-identity tests need the reference commit {OLD}; use a clone with the "
                    f"full history.")
    return r.stdout


def _old_tools(tmp_path: Path) -> Path:
    d = tmp_path / f"old-{OLD}"
    d.mkdir()
    for n in ("moses_sr_runner.py", "gpgomea_sr_runner.py", "sr_eval.py", "sr_linear.py",
              "hc_progress.py"):
        (d / n).write_bytes(_git_show(f"tools/gomea/{n}"))
    return d


def _run_in(tool_dir: Path, module: str, job: dict) -> dict:
    code = (f"import json, sys; sys.path.insert(0, sys.argv[1]); import {module} as r; "
            "r._run_one(json.loads(sys.argv[2]))")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, "-c", code, str(tool_dir), json.dumps(job)], env=env,
                   check=True, cwd=job["run_dir"].rsplit("/", 1)[0])
    return json.loads((Path(job["run_dir"]) / "summary.json").read_text())


def _text(s: dict, work: Path) -> str:
    s = {k: v for k, v in s.items() if k not in VOLATILE}
    return json.dumps(s, indent=2, sort_keys=True).replace(str(work), "W")


@pytest.mark.parametrize("clip", [False, True])
def test_a_cpp_moses_run_without_the_keys_is_byte_identical(tmp_path, clip):
    old = _old_tools(tmp_path)
    kw = {"clip_test_nmse": True} if clip else {}
    jo, jn = cpp_job(tmp_path / "o", **kw), cpp_job(tmp_path / "n", **kw)
    for j in (jo, jn):
        Path(j["run_dir"]).parent.mkdir(parents=True, exist_ok=True)
    so, sn = _run_in(old, "moses_sr_runner", jo), _run_in(TOOLS, "moses_sr_runner", jn)
    co, cn = (Path(j["run_dir"]) / "candidates.json" for j in (jo, jn))
    assert cn.read_bytes() == co.read_bytes()
    assert _text(sn, tmp_path / "n") == _text(so, tmp_path / "o")


CPP_NEW = {"actual_evals", "progress_points", "progress_check", "raw_train_nmse", "raw_val_nmse",
           "raw_test_nmse"}


def test_cpp_progress_without_select_raw_keeps_the_part_b_values(tmp_path):
    """With only "cpp_progress": the selection and every value of 417a968 do not change; only
    the new fields are added (and the log level, in the command line)."""
    old = _old_tools(tmp_path)
    split = lin_split(tmp_path / "split")
    jo = cpp_job(tmp_path / "o", programs=SELECT, split_dir=split)
    jn = cpp_job(tmp_path / "n", programs=SELECT, split_dir=split, cpp_progress=True)
    for j in (jo, jn):
        Path(j["run_dir"]).parent.mkdir(parents=True, exist_ok=True)
    so, sn = _run_in(old, "moses_sr_runner", jo), _run_in(TOOLS, "moses_sr_runner", jn)
    assert set(sn) - set(so) == CPP_NEW
    for k in so:
        if k not in VOLATILE and k != "argv":
            assert sn[k] == so[k], k
    co = json.loads((Path(jo["run_dir"]) / "candidates.json").read_text())
    cn = json.loads((Path(jn["run_dir"]) / "candidates.json").read_text())
    assert [{k: v for k, v in c.items() if k != "raw_train_nmse"} for c in cn] == co


# ---- the GP-GOMEA runner: a fake GP-GOMEA

FAKE_GPG = r'''#!{python}
"""A fake GP-GOMEA: an affine model p = a + b * x1, fitted by least squares on the --train rows
(OLS is affine equivariant: a fit on c (y - m) gives c (p - m)). It prints the plain MSE of p
on --train and --test at full precision, writes stats_generations.txt (appended, as the real
one) and its RLIMIT_AS to rlimit.txt."""
import resource, sys
a = sys.argv[1:]
opt = {{a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}}
def load(path):
    rows = [list(map(float, ln.split())) for ln in open(path) if ln.strip()]
    return [r[0] for r in rows], [r[-1] for r in rows]
x, y = load(opt["--train"])
mx, my = sum(x) / len(x), sum(y) / len(y)
b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sum((u - mx) ** 2 for u in x)
c = my - b * mx
def mse(path):
    u, v = load(path)
    return sum((c + b * p - q) ** 2 for p, q in zip(u, v)) / len(v)
tr, te = mse(opt["--train"]), mse(opt["--test"])
n = 5000
with open("stats_generations.txt", "a") as fh:
    fh.write("gen\ttime\tevals\tbest_fit\tbest_size\tpop_size\n")
    fh.write("1\t0.010000\t%d\t%f\t7\t64\n" % (n // 2, 2.0 * tr))
    fh.write("2\t0.020000\t%d\t%f\t5\t64\n" % (n, tr))
open("rlimit.txt", "w").write(str(resource.getrlimit(resource.RLIMIT_AS)[0]))
print("Best solution found:\t(x0*%r)" % b)
print("Number of nodes:\t3")
print("Train fit:\t%r" % tr)
print("Test fit:\t%r" % te)
print("Running time:\t0.020000")
print("Evaluations:\t%d" % (n + 1))
'''


def fake_gpgomea(work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    p = work / "gpgomea"
    p.write_text(FAKE_GPG.format(python=sys.executable))
    p.chmod(0o755)
    return p


def gpg_data(root: Path, n: int = 40) -> Path:
    """A made-up dataset folder with one split (s1) in the format of `sr_datasets.py`: y is an
    affine function of x1 plus noise, with a large offset and scale."""
    rng = random.Random(7)
    rows = []
    for _ in range(n):
        x1, x2 = rng.uniform(-3, 3), rng.uniform(0, 2)
        rows.append([x1, x2, 500.0 + 37.0 * x1 + rng.gauss(0, 9.0)])
    q = n // 4
    parts = {"train": rows[: n - 2 * q], "val": rows[n - 2 * q: n - q], "test": rows[n - q:]}
    parts["trainval"] = parts["train"] + parts["val"]
    sd = root / "D" / "splits" / "s1"
    sd.mkdir(parents=True)
    for name, rs in parts.items():
        (sd / f"{name}.csv").write_text("x1,x2,y\n" + "".join(
            ",".join(map(repr, r)) + "\n" for r in rs))
        (sd / f"{name}.dat").write_text("".join(" ".join(map(repr, r)) + "\n" for r in rs))
    (root / "D" / "splits" / "splits.json").write_text(json.dumps(
        {"gpgomea_validation_fraction": (q + 0.5) / (n - q)}))
    return root


def gpg_manifest(work: Path, **arm) -> dict:
    return {"name": "g", "datasets_dir": str(gpg_data(work / "data")), "datasets": ["D"],
            "splits": [1], "wall_cap_s": 60,
            "arms": {"A": {"binary": str(fake_gpgomea(work / "bin")), "train": "train",
                           "argv": ["--popsize", "64"], **arm}}}


def _gpg_job(work: Path, manifest_kw=None, **arm) -> dict:
    m = gpg_manifest(work, **arm)
    m.update(manifest_kw or {})
    (job,) = gpg.expand(m, work / "out", REPO)
    return job


def test_scale_dat_replaces_only_the_target_as_the_moses_arm_does(tmp_path):
    job = _gpg_job(tmp_path, standardize_target=True)
    rd = Path(job["run_dir"])
    rd.mkdir(parents=True)
    gpg.standardize(job)
    src = Path(job["src_train_file"]).read_text().splitlines()
    dst = Path(job["train_file"]).read_text().splitlines()
    assert len(src) == len(dst) == 20
    assert all(a.split()[:-1] == b.split()[:-1] for a, b in zip(src, dst, strict=True))
    # the same y' values as the MOSES arm's train_scaled.csv, as text
    moses = [r.split(",")[-1] for r in (rd / "train_scaled.csv").read_text().splitlines()[1:]]
    assert [r.split()[-1] for r in dst] == moses
    ys = [float(r.split()[-1]) for r in dst]
    assert sum(ys) / len(ys) == pytest.approx(0.0, abs=1e-12)
    assert sum(v * v for v in ys) / len(ys) == pytest.approx(100.0, rel=1e-12)


def test_nmse_does_not_change_under_the_affine_rescale():
    rng = random.Random(3)
    y = [rng.gauss(300, 40) for _ in range(50)]
    p = [v + rng.gauss(5, 20) for v in y]
    m, sd = 290.0, 37.5

    def f(v):
        return 10.0 * (v - m) / sd

    assert sr_eval.nmse([f(v) for v in y], [f(v) for v in p]) == pytest.approx(
        sr_eval.nmse(y, p), rel=1e-12)


def test_the_summary_nmse_values_do_not_change_with_the_standardized_target(tmp_path):
    plain = gpg._run_one(_gpg_job(tmp_path / "p", progress=True))
    std = gpg._run_one(_gpg_job(tmp_path / "s", progress=True, standardize_target=True))
    assert plain["status"] == std["status"] == "ok"
    rec = std["target_standardization"]
    assert rec["rule"] == "10 * (y - mean) / sd" and rec["stats_rows"] == 20
    # the MSEs change by (10 / sd)^2; the NMSE values do not
    assert std["train_mse"] == pytest.approx(plain["train_mse"] * (10.0 / rec["sd"]) ** 2,
                                             rel=1e-9)
    assert std["train_mse"] != pytest.approx(plain["train_mse"], rel=1e-3)
    for k in ("train_nmse", "test_nmse"):
        assert std[k] == pytest.approx(plain[k], rel=1e-9)
    assert "target_standardization" not in plain
    # GP-GOMEA read the files of the run directory
    argv = std["argv"]
    assert argv[argv.index("--train") + 1] == rec["train_file"]
    assert Path(argv[argv.index("--test") + 1]).name == "test_std.dat"


def test_the_progress_and_its_end_check(tmp_path):
    s = gpg._run_one(_gpg_job(tmp_path, progress=True, standardize_target=True))
    c = s["progress_check"]
    assert c["pass"] and c["end_equals_summary"] and c["stdout_minus_log_evals"] == 1
    assert s["actual_evals"] == 5000 and s["evaluations"] == 5001 and s["progress_points"] == 2
    lines = (Path(s["argv"][s["argv"].index("--train") + 1]).parent
             / "progress.csv").read_text().splitlines()
    assert lines[0] == ",".join(gpg.PROGRESS_FIELDS) and len(lines) == 3
    assert c["end_train_nmse"] == pytest.approx(s["train_nmse"], abs=1e-4)


def test_read_stats_generations_takes_the_rows_after_the_last_header(tmp_path):
    p = tmp_path / "stats_generations.txt"
    head = "gen\ttime\tevals\tbest_fit\tbest_size\tpop_size\n"
    p.write_text(head + "1\t0.1\t100\t9.000000\t3\t64\n" + head
                 + "1\t0.2\t200\t5.000000\t7\t64\n2\t0.3\t400\tinf\t7\t128\n3\t0.4\t5")
    rows = gpg.read_stats_generations(p)
    assert [r["evals"] for r in rows] == [200, 400]
    assert rows[1]["best_mse"] == math.inf
    assert gpg.progress_records(p, 50.0)[0]["best_train_nmse"] == pytest.approx(10.0)
    assert gpg.progress_records(p, 50.0)[1]["best_train_nmse"] is None
    assert gpg.read_stats_generations(tmp_path / "none.txt") == []


def _grows(*mses):
    return [{"evals": 100 * (i + 1), "best_mse": m} for i, m in enumerate(mses)]


def test_the_gpgomea_end_check():
    parsed = {"train_mse": 2.0, "evaluations": 201.0}
    c = gpg.gpgomea_progress_check(_grows(3.0, 2.0), parsed, 50.0)
    assert c["pass"] and c["end_equals_summary"] and c["end_train_nmse"] == 4.0
    # the validation choice has a higher training MSE than the best of all runs: a pass
    c = gpg.gpgomea_progress_check(_grows(3.0, 1.5), parsed, 50.0)
    assert c["pass"] and not c["end_equals_summary"]
    # the end is worse than the summary: fail
    c = gpg.gpgomea_progress_check(_grows(3.0, 2.1), parsed, 50.0)
    assert not c["pass"]
    # the print tolerance: 6 decimals on each value
    c = gpg.gpgomea_progress_check(_grows(3.0, 2.0000015), parsed, 50.0)
    assert c["pass"] and c["end_equals_summary"]
    # the stdout count is not the last row plus 1: fail
    c = gpg.gpgomea_progress_check(_grows(3.0, 2.0), {**parsed, "evaluations": 200.0}, 50.0)
    assert c["stdout_minus_log_evals"] == 0 and not c["pass"]
    # the best gets worse: fail
    c = gpg.gpgomea_progress_check(_grows(1.0, 2.0), parsed, 50.0)
    assert not c["best_monotone"] and not c["pass"]


def test_gpg_expand_and_the_memory_limit(tmp_path):
    j = _gpg_job(tmp_path / "a", manifest_kw={"mem_limit_mb": 2048})
    assert j["mem_limit_mb"] == 2048
    s = gpg._run_one(j)
    assert s["status"] == "ok"
    assert int((Path(j["run_dir"]) / "rlimit.txt").read_text()) == 2048 * 2**20
    j = _gpg_job(tmp_path / "b")
    assert not {"mem_limit_mb", "standardize_target", "progress", "split_dir"} & set(j)
    gpg._run_one(j)  # no key: the limit of this process, unchanged
    import resource

    assert int((Path(j["run_dir"]) / "rlimit.txt").read_text()) == resource.getrlimit(
        resource.RLIMIT_AS)[0]
    for i, bad in enumerate(({"standardize_target": "yes"}, {"progress": 1})):
        with pytest.raises(ValueError, match="must be true or false"):
            gpg.expand(gpg_manifest(tmp_path / f"c{i}", **bad), tmp_path, REPO)
    for mem in (0, "4096", True):
        with pytest.raises(ValueError, match="mem_limit_mb must be a positive integer"):
            gpg.expand({**gpg_manifest(tmp_path / f"d{mem}"), "mem_limit_mb": mem}, tmp_path,
                       REPO)


def test_binary_sha256_is_checked_and_recorded(tmp_path):
    m = gpg_manifest(tmp_path / "a")
    b = m["arms"]["A"]["binary"]
    sha = gpg.file_sha256(b)
    m["arms"]["A"]["binary_sha256"] = sha
    (job,) = gpg.expand(m, tmp_path / "out", REPO)
    s = gpg._run_one(job)
    assert s["status"] == "ok" and s["binary_sha256"] == sha
    with pytest.raises(ValueError, match="has SHA-256"):
        gpg.expand({**m, "arms": {"A": {**m["arms"]["A"], "binary_sha256": "0" * 64}}},
                   tmp_path / "out2", REPO)
    # a binary that changes after expand: no run
    (job,) = gpg.expand(m, tmp_path / "out3", REPO)
    Path(b).write_text(Path(b).read_text() + "\n# changed\n")
    s = gpg._run_one(job)
    assert s["status"] == "error" and "SHA-256" in s["error"]
    assert not (Path(job["run_dir"]) / "stdout.txt").exists()


def test_a_gpgomea_run_without_the_keys_is_byte_identical(tmp_path):
    old = _old_tools(tmp_path)
    m = gpg_manifest(tmp_path / "w")
    (jo,) = gpg.expand(m, tmp_path / "o", REPO)
    (jn,) = gpg.expand(m, tmp_path / "n", REPO)
    # the old expand gives the same job
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import gpgomea_sr_runner as r; "
            "from pathlib import Path; print(json.dumps(r.expand(json.loads(sys.argv[2]), "
            "Path(sys.argv[3]), Path(sys.argv[4]))))")
    out = subprocess.run([sys.executable, "-c", code, str(old), json.dumps(m),
                          str(tmp_path / "o"), str(REPO)], capture_output=True, text=True,
                         check=True).stdout
    assert json.loads(out) == [jo]
    for j in (jo, jn):
        Path(j["run_dir"]).parent.mkdir(parents=True, exist_ok=True)
    so, sn = _run_in(old, "gpgomea_sr_runner", jo), _run_in(TOOLS, "gpgomea_sr_runner", jn)
    assert _text(sn, tmp_path / "n") == _text(so, tmp_path / "o")
    files = sorted(p.name for p in Path(jn["run_dir"]).iterdir())
    assert files == sorted(p.name for p in Path(jo["run_dir"]).iterdir())
    assert "progress.csv" not in files and "train_scaled.csv" not in files
