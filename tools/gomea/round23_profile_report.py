"""Server round 23 (phase 1bt): the report of the CPU profile of BASE-TLS at 100K
(SERVER-ROUND23-PREREGISTRATION.md, section 7). Descriptive only; no hypothesis test.

    .venv/bin/python tools/gomea/round23_profile_report.py --results ../gomea-results \\
        --state ../gomea-results/server-run23 --out OUT [--buckets round23_buckets.json]

It reads the runs of RESULTS/phase1bt/phase1bt-sr (PROF-SPY), phase1bt-sr-cprof (PROF-CPROF)
and phase1bt-sr-plain (REF-PLAIN): from each summary.json only the keys in `SUMMARY_KEYS`
(never an NMSE), and the profile file that the summary's `profiler.file` names
(RUN.speedscope.json.gz from py-spy, RUN.pstats.gz from cProfile). STATE/profiler.json gives
the py-spy fallback of S0.

Buckets (section 7.1; the rules are in round23_buckets.json): each sample goes into one
bucket. The frames are walked from the leaf to the root; the first frame that matches a rule
decides. A sample without such a frame is "other". The inclusive share of a bucket is the
share of samples with that bucket at any frame of the stack (or as the exclusive bucket).

Each run has the same weight: the shares are computed per run, then the mean, the min and the
max are taken over the runs. Only runs with status "ok" and a profile file count; the others
are listed in verdict.json.

Outputs in OUT (section 7.2):

1. main.csv: per bucket the mean, min and max exclusive share over the PROF-SPY runs, the
   mean share without the harness bucket (each run's share divided by 1 - its harness share),
   and the mean, min and max inclusive share.
2. per_dataset.csv: the exclusive shares per dataset (2 runs each).
3. per_third.csv: the exclusive shares per third of the samples of each run (early, middle,
   late). The speedscope file keeps the order of the samples of each thread; each thread's
   samples are cut into thirds by their index.
4. top_functions.csv: the top 25 functions (the leaf frame) by mean exclusive share.
5. eval_cost.csv: per dataset, the CPU s of the eval bucket per evaluation per training row:
   the eval share times the run's CPU s, divided by n_evals and n_train, mean over the runs.
   The CPU s is `profiler.run_cpu_s` (the run without py-spy) when it exists, else `cpu_s`.
6. cprof_top.csv: from PROF-CPROF, per run the top 25 functions by own time, with the call
   counts and the time per call.
7. identity.csv: PROF-SPY and REF-PLAIN on the same dataset and split: the evaluation count
   and the final program string. A difference shows non-determinism, not a py-spy effect.
8. overhead.csv (amendment R1, I3): the main check is the CPU ratio, `profiler.run_cpu_s` of
   PROF-SPY (the run without py-spy; `cpu_s` when it is missing) / `cpu_s` of REF-PLAIN on the
   same dataset and split; a ratio above 1.10 is flagged. The wall ratio is secondary and has
   no flag: REF-PLAIN runs after PROF-SPY, on a machine with less load (a bias).

Also report.md (the tables as text and the notes) and verdict.json (the plan's record): the
run counts, the fallback, the targets of section 7.3 (each algorithm bucket with a mean
exclusive share of at least 30 %, else the two largest algorithm buckets; amendment R1, N2:
harness and other are reported but never targets), the buckets whose shares per dataset or per
third differ by more than 20 percentage points, the identity and the overhead checks.

The py-spy fallback (section 4): when S0's self-check failed, PROF-SPY ran with cProfile. The
report then reads pstats files for PROF-SPY too and states "cProfile fallback: functions with
many calls are inflated". From a pstats file the exclusive bucket shares come from the own
time of each function; the own time of a function without a rule goes to its callers, in
proportion to the time of each call edge, up to a function with a rule. A pstats file has no
stacks and no sample order, so the inclusive shares and the thirds are not available then.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import marshal
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_BUCKETS = HERE / "round23_buckets.json"
PHASE = "phase1bt"
DIRS = {"PROF-SPY": "phase1bt-sr", "PROF-CPROF": "phase1bt-sr-cprof",
        "REF-PLAIN": "phase1bt-sr-plain"}
# The only summary keys that the report reads (never an NMSE).
SUMMARY_KEYS = ("run_id", "task", "arm", "seed", "status", "error", "exit_code", "n_evals",
                "n_train", "cpu_s", "wall_s", "final_program", "profiler")
THIRDS = ("early", "middle", "late")
TOP_N = 25
TARGET_SHARE = 0.30
ALGORITHM_BUCKETS = ("eval", "tls", "reduct", "knobs", "gomea", "score")  # 7.3 (R1, N2)
SPREAD_PP = 0.20
OVERHEAD_FLAG = 1.10
FALLBACK_NOTE = "cProfile fallback: functions with many calls are inflated"
CYCLE_NOTE = ("cProfile bucket split: with call cycles (recursion) the split of the own time "
              "over the callers is an approximation")
WALL_NOTE = ("overhead: the CPU ratio is the check; the wall ratio is biased, as REF-PLAIN "
             "runs after PROF-SPY on a machine with less load")


# ---- the rules


class Buckets:
    def __init__(self, spec: dict):
        self.names = list(spec["buckets"])
        if "other" not in self.names or "harness" not in self.names:
            raise ValueError("the buckets must include 'other' and 'harness'")
        self.rules = []
        for r in spec["rules"]:
            if r["bucket"] not in self.names:
                raise ValueError(f"rule {r} names an unknown bucket")
            fn = re.compile(r["function"]) if r.get("function") else None
            self.rules.append((r["path"], fn, r["bucket"]))
        self._cache: dict = {}

    @classmethod
    def load(cls, path: Path) -> Buckets:
        return cls(json.loads(Path(path).read_text()))

    def frame(self, file: str, name: str) -> str | None:
        """The bucket of one frame, or None when no rule matches."""
        key = (file, name)
        if key in self._cache:
            return self._cache[key]
        f = (file or "").replace("\\", "/")
        parts = [name] + name.split(".") if name else []
        out = None
        for path, fn, bucket in self.rules:
            if not (f == path or f.startswith(path) or ("/" + path) in f):
                continue
            if fn is not None and not any(fn.fullmatch(x) for x in parts):
                continue
            out = bucket
            break
        self._cache[key] = out
        return out

    def stack(self, frames: list[str | None]) -> tuple[str, set]:
        """(exclusive bucket, inclusive set) of a stack of frame buckets, root to leaf."""
        excl = next((b for b in reversed(frames) if b is not None), "other")
        return excl, {b for b in frames if b is not None} | {excl}


def short_name(file: str, name: str) -> str:
    f = (file or "").replace("\\", "/")
    for mark in ("/pymoses/", "/tools/"):
        if mark in f:
            f = f[f.index(mark) + 1:]
            break
    else:
        if f.startswith("/"):
            f = f.rsplit("/", 1)[-1]
    return f"{f}:{name}" if f else name


# ---- one profile


def _empty(names) -> dict:
    return dict.fromkeys(names, 0.0)


def speedscope_profile(path: Path, bk: Buckets) -> dict:
    """Per-run weights from a py-spy speedscope file (gzip): `total`, `excl`, `incl`,
    `thirds` (3 dicts), `funcs` ({leaf function: weight}) and `samples`."""
    with gzip.open(path, "rt") as fh:
        d = json.load(fh)
    frames = d["shared"]["frames"]
    fb = [bk.frame(f.get("file", ""), f.get("name", "")) for f in frames]
    fname = [short_name(f.get("file", ""), f.get("name", "")) for f in frames]
    names = bk.names
    excl, incl = _empty(names), _empty(names)
    thirds = [_empty(names) for _ in THIRDS]
    funcs: dict[str, float] = {}
    total, n_samples = 0.0, 0
    memo: dict = {}
    for prof in d.get("profiles", []):
        samples = prof.get("samples", [])
        weights = prof.get("weights")
        if not isinstance(weights, list) or len(weights) != len(samples):
            weights = [1.0] * len(samples)
        n = len(samples)
        for i, (st, w) in enumerate(zip(samples, weights, strict=True)):
            key = tuple(st)
            r = memo.get(key)
            if r is None:
                e, inc = bk.stack([fb[k] for k in key])
                leaf = fname[key[-1]] if key else "<empty>"
                r = memo[key] = (e, inc, leaf)
            e, inc, leaf = r
            w = float(w)
            total += w
            n_samples += 1
            excl[e] += w
            for b in inc:
                incl[b] += w
            thirds[min(2, i * 3 // n)][e] += w
            funcs[leaf] = funcs.get(leaf, 0.0) + w
    return {"total": total, "excl": excl, "incl": incl, "thirds": thirds, "funcs": funcs,
            "samples": n_samples, "source": "py-spy"}


def load_pstats(path: Path) -> dict:
    """The raw stats dict of a gzip'ed cProfile dump: {(file, line, name): (cc, nc, tt, ct,
    callers)}."""
    with gzip.open(path, "rb") as fh:
        return marshal.loads(fh.read())


def pstats_profile(path: Path, bk: Buckets) -> dict:
    """Per-run weights from a cProfile dump (see the module text): `total`, `excl`, `funcs`;
    `incl` and `thirds` are None."""
    stats = load_pstats(path)
    names = bk.names
    own = {k: bk.frame(k[0], k[2]) for k in stats}
    memo: dict = {}

    # Amendment R1, N5: with call cycles (recursion) this split is an approximation: a
    # function in a cycle is cut off from the callers already on the walk (`seen`), and `memo`
    # keeps the first result whatever `seen` was. No exact split exists without the stacks.
    def dist(f, seen=frozenset()) -> dict:
        """The bucket shares of time spent in `f` (own rule, else its callers by `ct`)."""
        if own.get(f) is not None:
            return {own[f]: 1.0}
        if f in memo:
            return memo[f]
        callers = stats.get(f, (0, 0, 0, 0, {}))[4]
        out = _caller_mix(callers, 3, seen | {f})
        memo[f] = out
        return out

    def _caller_mix(callers: dict, idx: int, seen) -> dict:
        w = {c: max(float(e[idx]), 0.0) for c, e in callers.items() if c not in seen}
        tot = sum(w.values())
        if tot <= 0:
            return {"other": 1.0}
        out: dict = {}
        for c, x in w.items():
            for b, s in dist(c, seen).items():
                out[b] = out.get(b, 0.0) + s * x / tot
        return out

    excl, funcs = _empty(names), {}
    total = 0.0
    for f, (cc, nc, tt, ct, callers) in stats.items():
        tt = float(tt)
        if tt <= 0:
            continue
        total += tt
        funcs[short_name(f[0], f[2])] = funcs.get(short_name(f[0], f[2]), 0.0) + tt
        mix = {own[f]: 1.0} if own[f] is not None else _caller_mix(callers, 2, frozenset({f}))
        for b, s in mix.items():
            excl[b] += tt * s
    return {"total": total, "excl": excl, "incl": None, "thirds": None, "funcs": funcs,
            "samples": None, "source": "cprofile"}


def shares(prof: dict) -> dict:
    """The per-run shares (fractions of the run's total) of a profile."""
    t = prof["total"] or 0.0

    def frac(d):
        return {k: (v / t if t > 0 else None) for k, v in d.items()} if d is not None else None

    out = {"excl": frac(prof["excl"]), "incl": frac(prof["incl"]), "funcs": frac(prof["funcs"])}
    if prof["thirds"] is not None:
        out["thirds"] = []
        for th in prof["thirds"]:
            s = sum(th.values())
            out["thirds"].append({k: (v / s if s > 0 else None) for k, v in th.items()})
    else:
        out["thirds"] = None
    h = out["excl"].get("harness")
    out["excl_no_harness"] = (
        {k: v / (1 - h) for k, v in out["excl"].items() if k != "harness"}
        if h is not None and h < 1 else None)
    return out


# ---- the runs


def load_runs(results: Path) -> dict:
    """{arm: [summary dict with only SUMMARY_KEYS, plus `_dir`]}."""
    out: dict = {arm: [] for arm in DIRS}
    for arm, name in DIRS.items():
        d = results / PHASE / name / "runs"
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*/summary.json")):
            try:
                raw = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            s = {k: raw[k] for k in SUMMARY_KEYS if k in raw}
            s["_dir"] = f.parent
            out[arm].append(s)
    return out


def profile_of(s: dict, bk: Buckets) -> dict | None:
    p = s.get("profiler") or {}
    if not p.get("file"):
        return None
    path = s["_dir"] / p["file"]
    if not path.exists():
        return None
    if p.get("tool") == "py-spy":
        return speedscope_profile(path, bk)
    if p.get("tool") == "cprofile":
        return pstats_profile(path, bk)
    return None


def _stat(vals) -> tuple:
    v = [x for x in vals if x is not None]
    if not v:
        return None, None, None, 0
    return sum(v) / len(v), min(v), max(v), len(v)


def _r(x, nd=6):
    return None if x is None else round(x, nd)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def bucket_table(runs: list[dict], names, key="excl", extra=None) -> list[dict]:
    rows = []
    for b in names:
        mean, lo, hi, n = _stat(r["shares"][key][b] if r["shares"][key] else None for r in runs)
        row = {"bucket": b, "mean": _r(mean), "min": _r(lo), "max": _r(hi), "runs": n}
        if extra:
            row.update(extra)
        rows.append(row)
    return rows


def fallback_used(state: Path | None, spy: list[dict]) -> bool:
    if state is not None:
        try:
            if json.loads((state / "profiler.json").read_text()).get("profiler_fallback"):
                return True
        except (OSError, ValueError, AttributeError):
            pass
    return any((s.get("profiler") or {}).get("fallback") for s in spy)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round 23 CPU profile report (no NMSE).")
    ap.add_argument("--results", required=True)
    ap.add_argument("--state", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--buckets", default=str(DEFAULT_BUCKETS))
    a = ap.parse_args(argv)
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))  # the pstats caller walk
    bk = Buckets.load(Path(a.buckets))
    names = bk.names
    runs = load_runs(Path(a.results))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spy_all = runs["PROF-SPY"]
    if not spy_all:
        print(f"no PROF-SPY runs under {Path(a.results) / PHASE}", file=sys.stderr)
        return 1
    fb = fallback_used(Path(a.state) if a.state else None, spy_all)
    used, skipped = [], []
    for s in spy_all:
        prof = profile_of(s, bk) if s.get("status") == "ok" else None
        if prof is None or not prof["total"]:
            skipped.append({"run_id": s.get("run_id"), "status": s.get("status"),
                            "reason": "status not ok" if s.get("status") != "ok"
                            else "no profile file or an empty profile"})
            continue
        used.append({**s, "prof": prof, "shares": shares(prof)})

    # 1. the main table
    main_rows = []
    for b in names:
        e = _stat(r["shares"]["excl"][b] for r in used)
        nh = _stat((r["shares"]["excl_no_harness"] or {}).get(b) for r in used) \
            if b != "harness" else (None, None, None, 0)
        inc = _stat((r["shares"]["incl"] or {}).get(b) for r in used)
        main_rows.append({"bucket": b, "mean_excl": _r(e[0]), "min_excl": _r(e[1]),
                          "max_excl": _r(e[2]), "mean_excl_without_harness": _r(nh[0]),
                          "mean_incl": _r(inc[0]), "min_incl": _r(inc[1]),
                          "max_incl": _r(inc[2]), "runs": e[3]})
    _write_csv(out / "main.csv", main_rows,
               ["bucket", "mean_excl", "min_excl", "max_excl", "mean_excl_without_harness",
                "mean_incl", "min_incl", "max_incl", "runs"])

    # 2. per dataset
    ds_rows = []
    for ds in sorted({r["task"] for r in used}):
        ds_rows += bucket_table([r for r in used if r["task"] == ds], names,
                                extra={"dataset": ds})
    _write_csv(out / "per_dataset.csv", ds_rows,
               ["dataset", "bucket", "mean", "min", "max", "runs"])

    # 3. per third
    th_rows = []
    with_thirds = [r for r in used if r["shares"]["thirds"] is not None]
    for i, t in enumerate(THIRDS):
        for b in names:
            m = _stat(r["shares"]["thirds"][i][b] for r in with_thirds)
            th_rows.append({"third": t, "bucket": b, "mean": _r(m[0]), "min": _r(m[1]),
                            "max": _r(m[2]), "runs": m[3]})
    _write_csv(out / "per_third.csv", th_rows, ["third", "bucket", "mean", "min", "max", "runs"])

    # 4. the top functions (each run the same weight; a run without the function counts 0)
    allf = {f for r in used for f in r["shares"]["funcs"]}
    fmean = {f: sum(r["shares"]["funcs"].get(f, 0.0) for r in used) / len(used) for f in allf} \
        if used else {}
    top = sorted(fmean.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]
    top_rows = [{"rank": i + 1, "function": f, "mean_excl": _r(v),
                 "runs_with_it": sum(f in r["shares"]["funcs"] for r in used)}
                for i, (f, v) in enumerate(top)]
    _write_csv(out / "top_functions.csv", top_rows,
               ["rank", "function", "mean_excl", "runs_with_it"])

    # 5. the eval cost per evaluation per training row
    ev_rows = []
    for ds in sorted({r["task"] for r in used}):
        vals, src = [], set()
        for r in (x for x in used if x["task"] == ds):
            cpu = (r.get("profiler") or {}).get("run_cpu_s")
            src.add("run_cpu_s" if cpu is not None else "cpu_s")
            cpu = cpu if cpu is not None else r.get("cpu_s")
            if cpu is None or not r.get("n_evals") or not r.get("n_train"):
                continue
            vals.append(r["shares"]["excl"]["eval"] * cpu / r["n_evals"] / r["n_train"])
        m = _stat(vals)
        ev_rows.append({"dataset": ds, "runs": m[3], "eval_cpu_s_per_eval_per_row": m[0],
                        "min": m[1], "max": m[2], "cpu_source": ",".join(sorted(src))})
    _write_csv(out / "eval_cost.csv", ev_rows,
               ["dataset", "runs", "eval_cpu_s_per_eval_per_row", "min", "max", "cpu_source"])

    # 6. PROF-CPROF: call counts and time per call
    cp_rows = []
    for s in runs["PROF-CPROF"]:
        p = s.get("profiler") or {}
        path = s["_dir"] / p["file"] if p.get("file") else None
        if s.get("status") != "ok" or path is None or not path.exists():
            continue
        st = load_pstats(path)
        tot = sum(float(v[2]) for v in st.values()) or 1.0
        best = sorted(st.items(), key=lambda kv: -float(kv[1][2]))[:TOP_N]
        for i, (f, (cc, nc, tt, ct, _)) in enumerate(best):
            cp_rows.append({"run_id": s["run_id"], "rank": i + 1,
                            "function": short_name(f[0], f[2]), "bucket": bk.frame(f[0], f[2]),
                            "ncalls": nc, "primitive_calls": cc, "tottime_s": _r(tt),
                            "tottime_share": _r(tt / tot),
                            "tottime_per_call_us": _r(1e6 * tt / nc if nc else None, 3),
                            "cumtime_s": _r(ct),
                            "cumtime_per_call_us": _r(1e6 * ct / nc if nc else None, 3)})
    _write_csv(out / "cprof_top.csv", cp_rows,
               ["run_id", "rank", "function", "bucket", "ncalls", "primitive_calls", "tottime_s",
                "tottime_share", "tottime_per_call_us", "cumtime_s", "cumtime_per_call_us"])

    # 7 and 8. identity and overhead: PROF-SPY against REF-PLAIN, same dataset and split
    plain = {(s.get("task"), s.get("seed")): s for s in runs["REF-PLAIN"]}
    id_rows, oh_rows = [], []
    for s in sorted(spy_all, key=lambda x: (x.get("task"), x.get("seed"))):
        q = plain.get((s.get("task"), s.get("seed")))
        if q is None:
            continue
        same_e = s.get("n_evals") == q.get("n_evals") and s.get("n_evals") is not None
        same_p = s.get("final_program") == q.get("final_program") \
            and s.get("final_program") is not None
        id_rows.append({"dataset": s["task"], "split": s["seed"], "spy_status": s.get("status"),
                        "plain_status": q.get("status"), "spy_n_evals": s.get("n_evals"),
                        "plain_n_evals": q.get("n_evals"), "same_n_evals": same_e,
                        "same_final_program": same_p,
                        "spy_profiler": (s.get("profiler") or {}).get("tool")})
        sp = s.get("profiler") or {}
        cs = sp.get("run_cpu_s") if sp.get("run_cpu_s") is not None else s.get("cpu_s")
        cp = q.get("cpu_s")
        cpu_ratio = cs / cp if cs and cp else None
        ws, wp = s.get("wall_s"), q.get("wall_s")
        wall_ratio = ws / wp if ws and wp else None
        oh_rows.append({"dataset": s["task"], "split": s["seed"], "spy_cpu_s": _r(cs, 1),
                        "spy_cpu_source": "run_cpu_s" if sp.get("run_cpu_s") is not None
                        else "cpu_s", "plain_cpu_s": _r(cp, 1),
                        "cpu_ratio": _r(cpu_ratio, 4),
                        "flagged": cpu_ratio is not None and cpu_ratio > OVERHEAD_FLAG,
                        "spy_wall_s": _r(ws, 1), "plain_wall_s": _r(wp, 1),
                        "wall_ratio": _r(wall_ratio, 4),
                        "wall_above_1_10": wall_ratio is not None and wall_ratio > OVERHEAD_FLAG,
                        "spy_profiler": sp.get("tool")})
    _write_csv(out / "identity.csv", id_rows,
               ["dataset", "split", "spy_status", "plain_status", "spy_n_evals", "plain_n_evals",
                "same_n_evals", "same_final_program", "spy_profiler"])
    _write_csv(out / "overhead.csv", oh_rows,
               ["dataset", "split", "spy_cpu_s", "spy_cpu_source", "plain_cpu_s", "cpu_ratio",
                "flagged", "spy_wall_s", "plain_wall_s", "wall_ratio", "wall_above_1_10",
                "spy_profiler"])

    # section 7.3: the targets and the spread flags (fixed before the run)
    # (amendment R1, N2: only the algorithm buckets; harness and other are never targets)
    means = {r["bucket"]: r["mean_excl"] for r in main_rows
             if r["mean_excl"] is not None and r["bucket"] in ALGORITHM_BUCKETS}
    targets = sorted((b for b, v in means.items() if v >= TARGET_SHARE), key=lambda b: -means[b])
    rule = "algorithm bucket share >= 30 %"
    if not targets:
        targets = sorted(means, key=lambda b: (-means[b], b))[:2]
        rule = "no algorithm bucket reaches 30 %: the two largest algorithm buckets"

    def spread(rows):
        flag = {}
        for b in names:
            vals = [r["mean"] for r in rows if r["bucket"] == b and r["mean"] is not None]
            if len(vals) >= 2 and max(vals) - min(vals) > SPREAD_PP:
                flag[b] = _r(max(vals) - min(vals), 4)
        return flag

    notes = []
    if fb:
        notes.append(FALLBACK_NOTE)
    if not with_thirds:
        notes.append("no speedscope profile: the thirds and the inclusive shares are not "
                     "available")
    if fb or cp_rows:
        notes.append(CYCLE_NOTE)  # amendment R1, N5
    if oh_rows:
        notes.append(WALL_NOTE)  # amendment R1, I3
    verdict = {
        "phase": PHASE,
        "runs": {arm: len(v) for arm, v in runs.items()},
        "prof_spy_runs_used": len(used),
        "prof_spy_runs_skipped": skipped,
        "profiler_fallback": "cprofile" if fb else None,
        "profile_sources": sorted({r["prof"]["source"] for r in used}),
        "pyspy_errors": sum(((r.get("profiler") or {}).get("errors") or 0) for r in used),
        "targets": targets,
        "target_rule": rule,
        "spread_over_20pp": {"per_dataset": spread(ds_rows), "per_third": spread(th_rows)},
        "identity_all_same": bool(id_rows) and all(r["same_n_evals"] and r["same_final_program"]
                                                   for r in id_rows),
        "identity_pairs": len(id_rows),
        "overhead_check": "cpu_ratio",
        "overhead_flagged": [f"{r['dataset']}:s{r['split']}" for r in oh_rows if r["flagged"]],
        "overhead_wall_above_1_10": [f"{r['dataset']}:s{r['split']}" for r in oh_rows
                                     if r["wall_above_1_10"]],
        "notes": notes,
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")

    def table(rows, fields):
        L = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
        L += ["| " + " | ".join("" if r.get(f) is None else str(r.get(f)) for f in fields) + " |"
              for r in rows]
        return L

    md = ["# Round 23: CPU profile of BASE-TLS at 100K (phase 1bt)", ""]
    md += [f"* {n}" for n in notes] + ([""] if notes else [])
    md += [f"PROF-SPY runs used: {len(used)} of {len(spy_all)}. Targets ({rule}): "
           f"{', '.join(targets)}.", "", "## 1. Exclusive and inclusive shares", ""]
    md += table(main_rows, ["bucket", "mean_excl", "min_excl", "max_excl",
                            "mean_excl_without_harness", "mean_incl", "runs"])
    md += ["", "## 2. Per dataset", ""] + table(ds_rows, ["dataset", "bucket", "mean", "min",
                                                          "max", "runs"])
    md += ["", "## 3. Per third", ""] + table(th_rows, ["third", "bucket", "mean", "min", "max",
                                                        "runs"])
    md += ["", "## 4. Top functions", ""] + table(top_rows, ["rank", "function", "mean_excl",
                                                             "runs_with_it"])
    md += ["", "## 5. Eval CPU s per evaluation per row", ""] + table(
        ev_rows, ["dataset", "runs", "eval_cpu_s_per_eval_per_row", "cpu_source"])
    md += ["", "## 6. PROF-CPROF top functions", ""] + table(
        cp_rows, ["run_id", "rank", "function", "ncalls", "tottime_s", "tottime_per_call_us"])
    md += ["", "## 7. Identity check", ""] + table(
        id_rows, ["dataset", "split", "spy_n_evals", "plain_n_evals", "same_n_evals",
                  "same_final_program"])
    md += ["", "## 8. Overhead check (CPU ratio, flag above 1.10)", "", WALL_NOTE + ".", ""]
    md += table(oh_rows, ["dataset", "split", "spy_cpu_s", "plain_cpu_s", "cpu_ratio", "flagged",
                          "spy_wall_s", "plain_wall_s", "wall_ratio"])
    (out / "report.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: verdict[k] for k in ("prof_spy_runs_used", "targets",
                                              "profiler_fallback", "identity_all_same",
                                              "overhead_flagged")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
