"""Server round 21 (phase 1bq, level A): the report of `SERVER-ROUND21-PREREGISTRATION.md`.

Usage (from the repository root; the plan's choice steps `report1` and `report2`)::

    .venv/bin/python tools/gomea/round21_report.py --stage {1,2} --state STATE --out OUT
        [--results RES] [--ext-out DIR]

It reads the configurations that `round21_fixtures.py` wrote (STATE/phase1bq and, at stage 2,
STATE/phase1bq-ext), finds each manifest's runs (Boolean: RES/1/<name>-<hash>; regression:
RES/<phase>/<name>) and writes into OUT:

* `aggregate.csv`: the exact values of each problem and arm: runs, failures, mean and median
  error, solved runs, median and mean size, median and mean CPU, median and mean charged
  evaluations, the median evaluations to target, restarts, generations, the improvement rate
  (all generations, and generation 0 of the first run), memo hits; Con also the test NMSE,
  the training NMSE of the reported program and the train-test gap.
* `per_fixture.csv`: mean error and solved runs of each fixture and arm.
* `primary.csv`: the interaction d = log(e~(LTB-N1024) / e~(RT-N1024)) - log(e~(LTB-N16) /
  e~(RT-N16)) per pair (e~ = wrong rows + 1 for Boolean, the training NMSE of the best
  training-score program, `first_train_nmse`, for Con); the paired Wilcoxon signed-rank test
  (`benchmarks.gomea.stats`), Holm across the 3 problems, G = exp(mean d) over the finished
  pairs (amendment A1), the verdict ("grows": Holm p < 0.025, G <= 0.9 and the signed-rank
  statistic also points down; "shrinks": Holm p < 0.025, G >= 1.111 and the statistic points
  up; "undecided" when more than 25 % of the pairs have a failed run or no pair finished;
  "extend" at stage 1 when 0.025 <= Holm p < 0.25; else "tie"), the failed runs of each arm and
  the number of finished pairs.
* `secondary.csv`: S1 (LT-B against RT at each N, log(e~_LTB / e~_RT), one Holm family of 9,
  the same verdict rule (A1) with "LT-B better" and "LT-B worse") and S2 (the improvement rate,
  LT-B minus RT, one Holm family of 9, no verdict).
* `descriptive.csv`: S3, N = 1,024 against N = 16 within each FOS (raw p, G = exp(mean d) over
  the finished pairs).
* `pairing.csv`: for each pair and N, whether LT-B and RT had the same initial population
  (the `genotypes_sha256` of the "init" event) and the same population at each restart both
  made (the "restart" events).
* `runs.csv`: one row for each run.
* `verdict.json`: the verdicts, the extension, the pairing totals and the level B rule.

A failed run (status not `ok`) counts as infinitely bad: a log ratio with one failed side is
+1e12 or -1e12, with two failed sides 0. The signed-rank test ranks these values. G uses only
the finished pairs (all runs of the pair ok, d finite); no exp is applied to a failed-run value.
When more than 25 % of the pairs have a failed run, or no pair finished, the verdict is
"undecided" (amendment A1, 2026-12-11). A pair with a missing run is left out and counted.
At stage 2 only the problems that were "extend" at stage 1 get a new verdict (all pairs);
the Holm family stays the 3 problems. `--ext-out` (stage 1): for the problems with "extend",
write the extension configuration (`round21_fixtures.write_config`, stage 2).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO.parent / "gomea-results"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "gomea"))

from benchmarks.gomea.manifest import manifest_hash  # noqa: E402
from benchmarks.gomea.stats import _midranks, holm, wilcoxon_signed_rank  # noqa: E402

ALPHA = 0.025
EXTEND_BELOW = 0.25
BIG = 1e12
MAX_FAILED_SHARE = 0.25  # more pairs with a failed run than this: "undecided" (amendment A1)
WORSE_AT = 1.111  # the "worse" band of G (amendment A1)
PROBLEMS = ("maj5", "mux11", "Con")
BOOLEAN = ("maj5", "mux11")
NS = (16, 256, 1024)
FOS = ("LTB", "RT")


# ---- loading


def _events(path: Path) -> dict:
    out = {"init": None, "restarts": [], "imp": 0, "evaluated": 0, "imp0": 0, "evaluated0": 0,
           "restart_count": None, "generations": None, "memo_hits": None}
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        t = e.get("type")
        if t == "init" and out["init"] is None:
            out["init"] = e.get("genotypes_sha256")
        elif t == "restart":
            out["restarts"].append(e.get("genotypes_sha256"))
        elif t == "generation":
            st = e.get("stats") or {}
            out["imp"] += st.get("accepted_improving", 0)
            out["evaluated"] += st.get("evaluated", 0)
            if e.get("generation") == 0 and e.get("restart", 0) == 0:
                out["imp0"] += st.get("accepted_improving", 0)
                out["evaluated0"] += st.get("evaluated", 0)
        elif t == "end":
            r = e.get("restarts")
            out["restart_count"] = (r or {}).get("count") if isinstance(r, dict) else None
            out["generations"] = e.get("generations")
            out["memo_hits"] = (e.get("ledger") or {}).get("memo_hits")
    return out


def _size_con(s: dict) -> float | None:
    import phase_report
    import run_table

    n = phase_report._nodes(s)
    return None if n is None else n + run_table.terms_size(s)


def run_record(s: dict, events: dict, ext: bool) -> dict:
    """One run's values. `ext`: a Con run of the extension (its own fixture)."""
    task, arm = s["task"], s["arm"]
    problem = task.split("-x", 1)[0]
    fos, n = arm.split("-N")
    ok = s.get("status") == "ok"
    rec = {"problem": problem, "fixture": f"{task}-ext" if ext and problem == "Con" else task,
           "seed": s["seed"], "arm": arm, "fos": fos, "n": int(n), "status": s.get("status"),
           "cpu": s.get("cpu_s") if ok else None}
    if problem in BOOLEAN:
        e = -float(s["best_raw"]) if ok and s.get("best_raw") is not None else math.inf
        rec.update(error=e, size=s.get("best_cpx") if ok else None,
                   evals=s.get("n_calls") if ok else None,
                   evals_to_target=(s.get("evals_to_target") if ok and s.get("success")
                                    else math.inf),
                   solved=ok and e == 0)
    else:
        e = s.get("first_train_nmse") if ok else None
        rec.update(error=math.inf if e is None else float(e),
                   size=_size_con(s) if ok else None, evals=s.get("n_evals") if ok else None,
                   evals_to_target=None, solved=None,
                   test_nmse=s.get("test_nmse") if ok else None,
                   train_nmse_reported=s.get("train_nmse") if ok else None)
        if ok and s.get("test_nmse") is not None and s.get("train_nmse") is not None:
            rec["gap"] = s["test_nmse"] - s["train_nmse"]
    ev = events
    rec.update(init_sha=ev["init"], restart_shas=ev["restarts"],
               restarts=ev["restart_count"], generations=ev["generations"],
               memo_hits=ev["memo_hits"],
               imp_rate=ev["imp"] / ev["evaluated"] if ev["evaluated"] else None,
               imp_rate0=ev["imp0"] / ev["evaluated0"] if ev["evaluated0"] else None)
    return rec


def result_dirs(state: Path, results: Path, stage: int) -> list[tuple[Path, bool]]:
    """(result directory, is the extension) of each manifest of the configurations."""
    out = []
    for phase, ext in (("phase1bq", False), ("phase1bq-ext", True)):
        if ext and stage < 2:
            continue
        q = state / phase
        if not q.is_dir():
            continue
        for f in sorted(q.glob("*.json")):
            if f.name == "spec.json":
                continue
            m = json.loads(f.read_text())
            if f.name.startswith("bool"):
                out.append((results / str(m["phase"]) / f"{m['name']}-{manifest_hash(m)}", ext))
            elif f.name.startswith("sr"):
                out.append((results / phase / m["name"], ext))
    return out


def load_runs(dirs: list[tuple[Path, bool]]) -> list[dict]:
    runs = []
    for d, ext in dirs:
        for f in sorted(d.glob("runs/*/summary.json")):
            s = json.loads(f.read_text())
            runs.append(run_record(s, _events(f.with_name("events.jsonl")), ext))
    return runs


# ---- statistics


def tilde(problem: str, e: float) -> float:
    return e + 1 if problem in BOOLEAN else e


def log_ratio(a: float, b: float) -> float:
    if math.isinf(a) and math.isinf(b):
        return 0.0
    if math.isinf(a):
        return BIG
    if math.isinf(b):
        return -BIG
    return math.log(a / b)


def effect(ds: list[float], fin: list[bool]) -> dict:
    """The effect size of amendment A1 (2026-12-11). `fin[i]`: all runs of pair i finished.

    G = exp(mean d) over the finished pairs only; no exp is applied to a failed-run value.
    "undecided" (a note) when no pair finished, or when more than 25 % of the pairs have a
    failed run on at least one side."""
    n = len(ds)
    dfin = [d for d, f in zip(ds, fin, strict=True) if f]
    failed = n - len(dfin)
    mean = statistics.fmean(dfin) if dfin else math.nan
    # a finite d is a log ratio of finite errors; the clamp only stops an overflow
    g = math.exp(max(-700.0, min(700.0, mean))) if dfin else math.nan
    if not n:
        note = "no pairs"
    elif not dfin:
        note = f"no pair finished on both sides ({failed} of {n} pairs have a failed run)"
    elif failed > MAX_FAILED_SHARE * n:
        note = (f"{failed} of {n} pairs ({100 * failed / n:.1f} %) have a failed run; "
                "more than 25 %")
    else:
        note = ""
    return {"finished_pairs": len(dfin), "failed_pairs": failed, "mean_d_finished": mean,
            "G": g, "note": note}


def direction(ds: list[float]) -> int:
    """The sign of W+ - W- of the signed-rank test (zeros dropped, midranks)."""
    nz = [d for d in ds if d != 0]
    ranks = _midranks([abs(d) for d in nz])
    w = sum(r if d > 0 else -r for r, d in zip(ranks, nz, strict=True))
    return (w > 0) - (w < 0)


def failed_of(pairs: dict, arms: tuple[str, ...]) -> dict:
    """The failed runs (status not ok) of each arm."""
    return {a: sum(1 for rs in pairs.values() if a in rs and rs[a]["status"] != "ok")
            for a in arms}


def _failed_text(f: dict) -> str:
    return " ".join(f"{a}:{n}" for a, n in f.items())


def index(runs: list[dict]) -> dict:
    """{problem: {(fixture, seed): {arm: run}}}"""
    out: dict = {}
    for r in runs:
        out.setdefault(r["problem"], {}).setdefault((r["fixture"], r["seed"]), {})[r["arm"]] = r
    return out


def interaction(problem: str, pairs: dict) -> tuple[list[float], list[bool], int]:
    """(d of each pair, whether all 4 runs of the pair finished, missing pairs)."""
    arms = ("LTB-N1024", "RT-N1024", "LTB-N16", "RT-N16")
    ds, fin, missing = [], [], 0
    for _, rs in sorted(pairs.items()):
        if not all(a in rs for a in arms):
            missing += 1
            continue
        e = {a: tilde(problem, rs[a]["error"]) for a in arms}
        ds.append(log_ratio(e["LTB-N1024"], e["RT-N1024"]) - log_ratio(e["LTB-N16"], e["RT-N16"]))
        fin.append(all(math.isfinite(v) for v in e.values()))
    return ds, fin, missing


def ratio_contrast(problem: str, pairs: dict, a: str,
                   b: str) -> tuple[list[float], list[bool], int]:
    """(d of each pair, whether both runs of the pair finished, missing pairs)."""
    ds, fin, missing = [], [], 0
    for _, rs in sorted(pairs.items()):
        if a not in rs or b not in rs:
            missing += 1
            continue
        ea, eb = tilde(problem, rs[a]["error"]), tilde(problem, rs[b]["error"])
        ds.append(log_ratio(ea, eb))
        fin.append(math.isfinite(ea) and math.isfinite(eb))
    return ds, fin, missing


def rule(holm_p: float, g: float, better: str, worse: str, extend: bool,
         sign: int | None = None, undecided: bool = False) -> str:
    """The verdict (amendment A1). `g` = exp(mean d) over the finished pairs (nan: no pair
    finished); `sign` = the direction of the signed-rank statistic (`direction`), which must
    agree with the sign of mean d; `undecided`: the note of `effect` is not empty."""
    if undecided or math.isnan(g):
        return "undecided"
    if holm_p < ALPHA and g <= 0.9 and sign in (None, -1):
        return better
    if holm_p < ALPHA and g >= WORSE_AT and sign in (None, 1):
        return worse
    if extend and ALPHA <= holm_p < EXTEND_BELOW:
        return "extend"
    return "tie"


def _p(ds: list[float]) -> float:
    return wilcoxon_signed_rank(ds)[1] if any(ds) else 1.0


def primary(idx: dict, stage: int, stage1: dict | None, can_extend: dict) -> list[dict]:
    rows = []
    arms = ("LTB-N1024", "RT-N1024", "LTB-N16", "RT-N16")
    for problem in PROBLEMS:
        pairs = idx.get(problem, {})
        ds, fin, missing = interaction(problem, pairs)
        ef = effect(ds, fin)
        rows.append({"problem": problem, "pairs": len(ds), "missing_pairs": missing,
                     "finished_pairs": ef["finished_pairs"], "failed_pairs": ef["failed_pairs"],
                     "lower": sum(d < 0 for d in ds), "ties": sum(d == 0 for d in ds),
                     "higher": sum(d > 0 for d in ds), "mean_d_finished": ef["mean_d_finished"],
                     "median_d": statistics.median(ds) if ds else math.nan,
                     "G": ef["G"], "sign": direction(ds),
                     "p": _p(ds), "failed_runs": _failed_text(failed_of(pairs, arms)),
                     "note": ef["note"]})
    for r, hp in zip(rows, holm([r["p"] for r in rows]), strict=True):
        r["holm_p"] = hp
        und = bool(r["note"])
        if stage == 1:
            r["verdict"] = rule(hp, r["G"], "grows", "shrinks", can_extend[r["problem"]],
                                r["sign"], und)
        else:
            before = (stage1 or {}).get(r["problem"])
            new = rule(hp, r["G"], "grows", "shrinks", False, r["sign"], und)
            r["verdict"] = new if before == "extend" else before or new
        r["stage"] = stage
    return rows


def secondary(idx: dict) -> list[dict]:
    s1, s2 = [], []
    for problem in PROBLEMS:
        pairs = idx.get(problem, {})
        for n in NS:
            a, b = f"LTB-N{n}", f"RT-N{n}"
            ds, fin, missing = ratio_contrast(problem, pairs, a, b)
            ef = effect(ds, fin)
            s1.append({"family": "S1", "problem": problem, "n": n, "pairs": len(ds),
                       "missing_pairs": missing, "finished_pairs": ef["finished_pairs"],
                       "failed_pairs": ef["failed_pairs"], "lower": sum(d < 0 for d in ds),
                       "ties": sum(d == 0 for d in ds), "higher": sum(d > 0 for d in ds),
                       "mean_d_finished": ef["mean_d_finished"], "G": ef["G"],
                       "sign": direction(ds),
                       "p": _p(ds), "failed_runs": _failed_text(failed_of(pairs, (a, b))),
                       "note": ef["note"]})
            diffs, ra, rb = [], [], []
            for _, rs in sorted(pairs.items()):
                if a in rs and b in rs and rs[a]["imp_rate"] is not None \
                        and rs[b]["imp_rate"] is not None:
                    diffs.append(rs[a]["imp_rate"] - rs[b]["imp_rate"])
                    ra.append(rs[a]["imp_rate"])
                    rb.append(rs[b]["imp_rate"])
            s2.append({"family": "S2", "problem": problem, "n": n, "pairs": len(diffs),
                       "median_rate_ltb": statistics.median(ra) if ra else math.nan,
                       "median_rate_rt": statistics.median(rb) if rb else math.nan,
                       "mean_diff": statistics.fmean(diffs) if diffs else math.nan,
                       "p": _p(diffs)})
    for fam in (s1, s2):
        for r, hp in zip(fam, holm([r["p"] for r in fam]), strict=True):
            r["holm_p"] = hp
            r["verdict"] = (rule(hp, r["G"], "LT-B better", "LT-B worse", False, r["sign"],
                                 bool(r["note"]))
                            if r["family"] == "S1" else "")
    return s1 + s2


def descriptive(idx: dict) -> list[dict]:
    rows = []
    for problem in PROBLEMS:
        for fos in FOS:
            pairs = idx.get(problem, {})
            ds, fin, missing = ratio_contrast(problem, pairs, f"{fos}-N1024", f"{fos}-N16")
            ef = effect(ds, fin)
            rows.append({"family": "S3", "problem": problem, "fos": fos, "pairs": len(ds),
                         "missing_pairs": missing, "finished_pairs": ef["finished_pairs"],
                         "failed_pairs": ef["failed_pairs"],
                         "mean_d_finished": ef["mean_d_finished"],
                         "G_1024_over_16": ef["G"], "p": _p(ds),
                         "failed_runs": _failed_text(failed_of(pairs, (f"{fos}-N1024",
                                                                       f"{fos}-N16"))),
                         "note": ef["note"]})
    return rows


def pairing(idx: dict) -> tuple[list[dict], dict]:
    rows, tot = [], {"compared": 0, "init_mismatch": 0, "restart_mismatch": 0, "missing": 0}
    for problem in PROBLEMS:
        for (fixture, seed), rs in sorted(idx.get(problem, {}).items()):
            for n in NS:
                a, b = rs.get(f"LTB-N{n}"), rs.get(f"RT-N{n}")
                if a is None or b is None or a["init_sha"] is None or b["init_sha"] is None:
                    tot["missing"] += 1
                    rows.append({"problem": problem, "fixture": fixture, "seed": seed, "n": n,
                                 "init_match": "", "restarts_compared": 0,
                                 "restart_mismatches": "", "status": "missing"})
                    continue
                k = min(len(a["restart_shas"]), len(b["restart_shas"]))
                mm = sum(a["restart_shas"][i] != b["restart_shas"][i] for i in range(k))
                same = a["init_sha"] == b["init_sha"]
                tot["compared"] += 1
                tot["init_mismatch"] += not same
                tot["restart_mismatch"] += mm > 0
                rows.append({"problem": problem, "fixture": fixture, "seed": seed, "n": n,
                             "init_match": same, "restarts_compared": k,
                             "restart_mismatches": mm, "status": "ok" if same and not mm
                             else "MISMATCH"})
    return rows, tot


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def aggregate(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    groups: dict = {}
    for r in runs:
        groups.setdefault((r["problem"], r["arm"]), []).append(r)
    rows = []
    order = {p: i for i, p in enumerate(PROBLEMS)}
    for (problem, arm), rs in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 9),
                                                                     int(kv[0][1].split("N")[1]),
                                                                     kv[0][1])):
        errs = [r["error"] for r in rs]
        row = {"problem": problem, "arm": arm, "runs": len(rs),
               "failed": sum(r["status"] != "ok" for r in rs),
               "mean_error": statistics.fmean(errs), "median_error": statistics.median(errs),
               "solved": sum(bool(r["solved"]) for r in rs) if problem in BOOLEAN else "",
               "median_size": _med(r["size"] for r in rs),
               "mean_size": _mean(r["size"] for r in rs),
               "median_cpu_s": _med(r["cpu"] for r in rs),
               "mean_cpu_s": _mean(r["cpu"] for r in rs),
               "median_evals": _med(r["evals"] for r in rs),
               "mean_evals": _mean(r["evals"] for r in rs),
               "median_evals_to_target": (statistics.median(r["evals_to_target"] for r in rs)
                                          if problem in BOOLEAN else ""),
               "median_restarts": _med(r["restarts"] for r in rs),
               "median_generations": _med(r["generations"] for r in rs),
               "median_improvement_rate": _med(r["imp_rate"] for r in rs),
               "mean_improvement_rate": _mean(r["imp_rate"] for r in rs),
               "median_improvement_rate_gen0": _med(r["imp_rate0"] for r in rs),
               "median_memo_hits": _med(r["memo_hits"] for r in rs)}
        if problem == "Con":
            row.update(mean_test_nmse=_mean(r["test_nmse"] for r in rs),
                       median_test_nmse=_med(r["test_nmse"] for r in rs),
                       median_train_nmse_reported=_med(r["train_nmse_reported"] for r in rs),
                       median_gap=_med(r.get("gap") for r in rs))
        rows.append(row)
    fx: dict = {}
    for r in runs:
        fx.setdefault((r["problem"], r["fixture"], r["arm"]), []).append(r)
    per = [{"problem": p, "fixture": f, "arm": a, "runs": len(rs),
            "mean_error": statistics.fmean(r["error"] for r in rs),
            "solved": sum(bool(r["solved"]) for r in rs) if p in BOOLEAN else ""}
           for (p, f, a), rs in sorted(fx.items())]
    return rows, per


def level_b(verdicts: dict, final: bool) -> str:
    grows = [p for p, v in verdicts.items() if v == "grows"]
    shrinks = [p for p, v in verdicts.items() if v == "shrinks"]
    pending = [p for p, v in verdicts.items() if v == "extend"]
    pre = "" if final and not pending else f"provisional (extension of {', '.join(pending)}): "
    if grows and not shrinks:
        return pre + f"propose level B for {', '.join(grows)}; the user decides"
    if not grows:
        return pre + "level B does not run (no problem grows)"
    return pre + (f"propose level B for {', '.join(grows)} only; not for {', '.join(shrinks)} "
                  "(shrinks; report the mechanism, S2, first)")


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("inf" if isinstance(v, float) and math.isinf(v) else v)
                        for k, v in r.items()})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RES)
    ap.add_argument("--ext-out", type=Path, default=None)
    a = ap.parse_args(argv)
    if not (a.state / "phase1bq").is_dir():
        print(f"no configuration {a.state / 'phase1bq'} (did the capture step fail?)")
        return 1
    fixtures = json.loads((a.state / "round21" / "fixtures.json").read_text())
    runs = load_runs(result_dirs(a.state, a.results, a.stage))
    idx = index(runs)
    can_extend = {"maj5": True, "mux11": True,
                  "Con": any(fixtures["Con"].get("ext_fixtures", {}).values())}
    stage1 = None
    if a.stage == 2:
        p1 = a.state / "round21-report-stage1" / "verdict.json"
        stage1 = json.loads(p1.read_text())["primary"] if p1.is_file() else None
    prim = primary(idx, a.stage, stage1, can_extend)
    sec = secondary(idx)
    desc = descriptive(idx)
    pair_rows, pair_tot = pairing(idx)
    agg, per = aggregate(runs)
    a.out.mkdir(parents=True, exist_ok=True)
    _write_csv(a.out / "primary.csv", prim)
    _write_csv(a.out / "secondary.csv", sec)
    _write_csv(a.out / "descriptive.csv", desc)
    _write_csv(a.out / "pairing.csv", pair_rows)
    _write_csv(a.out / "aggregate.csv", agg)
    _write_csv(a.out / "per_fixture.csv", per)
    _write_csv(a.out / "runs.csv", [{k: v for k, v in r.items() if k != "restart_shas"}
                                    for r in runs])
    verdicts = {r["problem"]: r["verdict"] for r in prim}
    extend = [p for p, v in verdicts.items() if v == "extend"] if a.stage == 1 else []
    written = []
    if extend and a.ext_out is not None:
        import round21_fixtures as rf

        from benchmarks.gomea.manifest import git_head

        written = rf.write_config(fixtures, a.ext_out, git_head(str(REPO)), stage=2,
                                  problems=tuple(extend))
    out = {"stage": a.stage, "runs": len(runs),
           "failed": sum(r["status"] != "ok" for r in runs),
           "primary": verdicts,
           "primary_failed_runs": {r["problem"]: r["failed_runs"] for r in prim},
           "primary_finished_pairs": {r["problem"]: f"{r['finished_pairs']} of {r['pairs']}"
                                      for r in prim},
           "primary_notes": {r["problem"]: r["note"] for r in prim if r["note"]},
           "extend": extend, "extension_manifests": written,
           "pairing": pair_tot, "level_b": level_b(verdicts, final=a.stage == 2 or not extend),
           "secondary_S1": {f"{r['problem']}:N{r['n']}": r["verdict"] for r in sec
                            if r["family"] == "S1"},
           "secondary_S1_failed_runs": {f"{r['problem']}:N{r['n']}": r["failed_runs"]
                                        for r in sec if r["family"] == "S1"},
           "secondary_S1_finished_pairs": {f"{r['problem']}:N{r['n']}":
                                           f"{r['finished_pairs']} of {r['pairs']}"
                                           for r in sec if r["family"] == "S1"}}
    (a.out / "verdict.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"round21 report stage {a.stage}: {len(runs)} runs ({out['failed']} failed); "
          f"primary {verdicts}; extend {extend}; pairing {pair_tot}; {out['level_b']}")
    for r in prim:
        print(f"  {r['problem']}: pairs {r['pairs']} (missing {r['missing_pairs']}), "
              f"lower/ties/higher {r['lower']}/{r['ties']}/{r['higher']}, G {r['G']:.3f}, "
              f"p {r['p']:.4g}, Holm p {r['holm_p']:.4g} -> {r['verdict']}; failed runs "
              f"{r['failed_runs']}; finished pairs {r['finished_pairs']} of {r['pairs']}"
              + (f" ({r['note']})" if r["note"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
