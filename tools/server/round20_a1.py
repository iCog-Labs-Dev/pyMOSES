"""Server round 20, amendment A0 (SERVER-ROUND20-PREREGISTRATION.md, "Amendment A0"): the
automatic A1. The choice step `a1` of plan20.json runs it after the probe, the D1 check and S0.

    .venv/bin/python tools/server/round20_a1.py --results RES --state STATE

It reads the probe results of phase `phase1bp-probe` (the summaries and `progress.csv` under
RES/phase1bp-probe/), STATE/rdodiag-check.json and the provisional values of
configs/gomea/phase1bp/ and tools/server/plan20c.json. It writes two files:

* STATE/a1.json: the record (every gate item, the probe numbers, each rule input, each chosen
  value and each fallback reason). It goes into the bundle of round20.
* STATE/a1-limits.json: the values for round20c (`limits_from` of plan20c.json): for each SB
  manifest its `mem_limit_mb` and `wall_cap_s`, and `manifest_per_run_mb` (the orchestrator
  takes W from resources.py with it). Only these values change; the argv, arms, seeds, budgets
  and report rules stay as in the repository.

The script changes no repository file. It reads no NMSE or MSE value: it removes every key with
"mse" in its name from each summary before it uses the summary (gate item 8 only records if
`val_nmse` is set). A gate failure is recorded, never fatal. When a value is missing, the
manifest keeps its provisional value and the record says why. When the script itself fails, it
writes a record with the error, no limits file, and exits 1; round20c then uses the provisional
values (the orchestrator logs it).

The rules (A0):

* LIMITS = 8,192; 12,288; 16,384; 20,480; 24,576; 28,672; 32,768; 49,152 MB. `pick(x)` is the
  smallest value of LIMITS that is at least x (49,152 when x is above all of them).
* The peak of an SB probe run (SB-LS on Air or Tow, split 81, 20,000 evaluations) is its
  `ru_maxrss_kb` / 1,024 MB. It is usable when the summary is "ok", or "timeout" (then it is a
  lower bound, and the record says so), and `ru_maxrss_kb` > 0.
* A probe run that failed at 24,576 MB (a summary with another status, or no peak): the
  manifest of that dataset gets 49,152 MB (W 1). No summary at all: the provisional values.
* gp-sb3-Air.json, gp-sb4-Tow.json: pick(3 x the probe peak of that dataset).
* gp-sb1-small.json: 8,192 MB when the Air peak is at most 3,500 MB, else
  max(8,192, pick(3 x the Air peak)). Without a usable Air peak: the provisional value.
* gp-sb2-small-100K.json: the value of gp-sb1-small.json; pick(1.5 x that value) when the Air
  or the Tow run "grows faster than the evaluations". progress.csv has no memory column, so the
  rule uses the elitist size `best_size`, the only size in it: with the last row (E1, S1) and
  the first row with evals >= E1 / 2 (E0, S0), the exponent k = ln(S1 / S0) / ln(E1 / E0);
  "grows faster" is k > 1. When k cannot be computed for both runs, the rule uses the run that
  has it; when neither has it, it counts as "not faster" and the record says so.
* Seconds per evaluation (spe) of a run: from progress.csv, the last row (E1, T1) and the last
  row with evals <= E1 - 5,000 (else the first row) (E0, T0): spe = (T1 - T0) / (E1 - E0).
  The expected time of the run at budget B is wall_s + max(0, B - E1) x spe (at 20,000 this is
  the probe's wall time; at 100,000 the pre-registration's estimate).
* Wall cap of each SB manifest: max(provisional cap, 3 x the longest expected run of the
  manifest, rounded up to a whole hour). gp-sb3-Air.json and gp-sb4-Tow.json: their dataset at
  100,000. gp-sb1-small.json: Air at 20,000; gp-sb2-small-100K.json: Air at 100,000 (Air has
  more rows than each small dataset). The cap is a guard: it is never below the provisional
  cap. Without the numbers (or after a failed probe run): the provisional cap.
  The ceiling (review A0-1, the user, 2026-12-11): the cap is never above 2 x the provisional
  cap (Tow 345,600 s, the other SB manifests 72,000 s). a1.json records `wall_cap_ceiling`
  (applied, the ceiling and the uncapped value). A run that reaches the cap counts as failed.
* GPG-SIZE heights: no change (decision 7), also when gate item 7 fails; the record says so.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIMITS = (8192, 12288, 16384, 20480, 24576, 28672, 32768, 49152)
PROBE_MB = 24576
FAILED_MB = 49152
SMALL_KEEP_MB = 8192
AIR_SMALL_THRESHOLD_MB = 3500
SB2_FACTOR = 1.5
PEAK_FACTOR = 3
CAP_FACTOR = 3
CAP_CEILING_FACTOR = 2  # review A0-1 (the user, 2026-12-11): cap <= 2 x provisional
SPE_WINDOW = 5000
BASE_TLS_CON_SIZE = 65  # gate item 7: the BASE-TLS median size on Con
SERVER_MEM_MB, SERVER_RESERVE_MB, SERVER_MAX_W = 65536, 6553, 11
SB_MANIFESTS = {  # manifest: (role, the dataset whose probe sets it)
    "gp-sb1-small.json": ("small-20K", "Air"),
    "gp-sb2-small-100K.json": ("small-100K", "Air"),
    "gp-sb3-Air.json": ("Air", "Air"),
    "gp-sb4-Tow.json": ("Tow", "Tow"),
}
PROBE_SB = ("phase1bp-probe-gp-sb", "SB-LS", 81)  # manifest name, arm, split


def pick(x: float) -> int:
    return next((v for v in LIMITS if v >= x), LIMITS[-1])


def server_workers(mb: int) -> int:
    """W on the server (the pre-registration's formula, round 19 environment). Only for the
    record: the orchestrator takes W from resources.py at the phase start."""
    return max(1, min(SERVER_MAX_W, (SERVER_MEM_MB - SERVER_RESERVE_MB) // mb))


def _no_mse(s: dict) -> dict:
    """The summary without any key that holds an NMSE or MSE value (the user's rule: no pilot
    NMSE). The progress check keeps only its booleans and counts."""
    out = {k: v for k, v in s.items() if "mse" not in k.lower()}
    pc = s.get("progress_check")
    if isinstance(pc, dict):
        out["progress_check"] = {k: v for k, v in pc.items() if "mse" not in k.lower()}
    out["val_nmse_set"] = s.get("val_nmse") is not None
    return out


def load_summary(path: Path) -> dict | None:
    try:
        s = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return _no_mse(s) if isinstance(s, dict) else None


def read_progress(path: Path) -> list[dict]:
    """The rows of progress.csv: evals, seconds and best_size only (no NMSE column)."""
    try:
        with path.open() as f:
            rows = []
            for r in csv.DictReader(f):
                try:
                    rows.append({"evals": int(float(r["evals"])), "seconds": float(r["seconds"]),
                                 "best_size": float(r["best_size"])})
                except (KeyError, TypeError, ValueError):
                    continue
            return rows
    except OSError:
        return []


def seconds_per_eval(rows: list[dict]) -> dict:
    if len(rows) < 2:
        return {"spe": None, "why": f"{len(rows)} progress rows"}
    e1, t1 = rows[-1]["evals"], rows[-1]["seconds"]
    r0 = next((r for r in reversed(rows) if r["evals"] <= e1 - SPE_WINDOW), rows[0])
    e0, t0 = r0["evals"], r0["seconds"]
    if e1 <= e0 or t1 < t0:
        return {"spe": None, "why": f"bad rows (evals {e0} to {e1}, seconds {t0} to {t1})"}
    return {"spe": (t1 - t0) / (e1 - e0), "from_evals": e0, "to_evals": e1,
            "from_seconds": t0, "to_seconds": t1}


def growth(rows: list[dict]) -> dict:
    """The exponent k of the elitist size against the evaluations over the second half."""
    if len(rows) < 2:
        return {"k": None, "why": f"{len(rows)} progress rows"}
    e1, s1 = rows[-1]["evals"], rows[-1]["best_size"]
    r0 = next((r for r in rows if r["evals"] >= e1 / 2), None)
    if r0 is None or r0["evals"] <= 0 or r0["evals"] >= e1 or r0["best_size"] <= 0 or s1 <= 0:
        return {"k": None, "why": "no usable half-way row"}
    k = math.log(s1 / r0["best_size"]) / math.log(e1 / r0["evals"])
    return {"k": k, "half_evals": r0["evals"], "half_size": r0["best_size"], "end_evals": e1,
            "end_size": s1, "faster": k > 1}


def budget_of(argv: list[str]) -> int | None:
    if "--evaluations" in argv:
        return int(argv[argv.index("--evaluations") + 1])
    return None


# ---- the probe runs


def probe_runs(results: Path, probe_cfg: Path) -> list[dict]:
    """Each expected run of the probe manifests, with its summary (or None)."""
    out = []
    for mf in sorted(probe_cfg.glob("gp*.json")):
        m = json.loads(mf.read_text())
        for ds in m["datasets"]:
            for arm, a in m["arms"].items():
                argv = list(a["argv"]) + list(a.get("argv_by_dataset", {}).get(ds, []))
                for seed in m["splits"]:
                    rid = f"{ds}__{arm}__s{seed}"
                    rd = results / "phase1bp-probe" / m["name"] / "runs" / rid
                    out.append({"manifest": mf.name, "name": m["name"], "dataset": ds, "arm": arm,
                                "seed": seed, "run_dir": rd, "argv": argv,
                                "mem_limit_mb": m.get("mem_limit_mb"),
                                "summary": load_summary(rd / "summary.json")})
    return out


def gate(runs: list[dict], state: Path) -> dict:
    g: dict = {}
    have = [r for r in runs if r["summary"] is not None]
    missing = [f"{r['name']}/{r['dataset']}__{r['arm']}__s{r['seed']}" for r in runs
               if r["summary"] is None]
    bad = [{"run": f"{r['name']}/{r['dataset']}__{r['arm']}__s{r['seed']}",
            "status": r["summary"].get("status"), "exit_code": r["summary"].get("exit_code"),
            "error": (r["summary"].get("error") or "")[:300] or None}
           for r in have if r["summary"].get("status") != "ok"]
    g["1"] = {"what": "every run ends ok", "pass": not missing and not bad,
              "missing": missing, "not_ok": bad}
    rows2 = []
    for r in have:
        b = budget_of(r["argv"])
        if b is None:
            continue
        s, pc = r["summary"], r["summary"].get("progress_check") or {}
        ok = (s.get("actual_evals") == b and pc.get("pass") is True
              and pc.get("stdout_minus_log_evals") == 1)
        rows2.append({"run": f"{r['dataset']}__{r['arm']}__s{r['seed']}", "budget": b,
                      "actual_evals": s.get("actual_evals"), "evaluations": s.get("evaluations"),
                      "progress_check_pass": pc.get("pass"), "ok": ok})
    g["2"] = {"what": "search count equals the budget; progress check passes",
              "pass": bool(rows2) and all(x["ok"] for x in rows2) and not missing, "runs": rows2}
    rows3 = []
    for r in have:
        if r["arm"] != "GPG-CPU" or "--time" not in r["argv"]:
            continue
        t = float(r["argv"][r["argv"].index("--time") + 1])
        w, c = r["summary"].get("wall_s"), r["summary"].get("cpu_s")
        rows3.append({"run": f"{r['dataset']}__GPG-CPU__s{r['seed']}", "T": t, "wall_s": w,
                      "cpu_s": c, "cpu_over_T": None if c is None else c / t,
                      "ok": w is not None and t <= w <= 1.2 * t})
    g["3"] = {"what": "GPG-CPU wall time in [T, 1.2 T]",
              "pass": bool(rows3) and all(x["ok"] for x in rows3), "runs": rows3}
    rows4 = []
    for r in have:
        if not r["arm"].startswith("GPG"):
            continue
        kb, lim = r["summary"].get("ru_maxrss_kb"), r["mem_limit_mb"]
        peak = None if not kb else kb / 1024
        rows4.append({"run": f"{r['dataset']}__{r['arm']}__s{r['seed']}", "peak_mb": peak,
                      "limit_mb": lim, "ok": peak is not None and lim is not None
                      and peak <= 0.5 * lim})
    g["4"] = {"what": "GP-GOMEA peak RSS at most 50 % of the limit",
              "pass": bool(rows4) and all(x["ok"] for x in rows4), "runs": rows4}
    g["5"] = {"what": "SB peak RSS of Tow and Air (a measurement)",
              "peaks_mb": {r["dataset"]: (r["summary"].get("ru_maxrss_kb") or 0) / 1024 or None
                           for r in have if r["name"] == PROBE_SB[0]}}
    no_size = [f"{r['dataset']}__{r['arm']}__s{r['seed']}" for r in have
               if r["summary"].get("moses_style_size") is None]
    g["6"] = {"what": "moses_style_size set in every run", "pass": not no_size and not missing,
              "not_set": no_size}
    size = next((r["summary"].get("moses_style_size") for r in have
                 if r["arm"] == "GPG-SIZE" and r["dataset"] == "Con"), None)
    lo, hi = 0.67 * BASE_TLS_CON_SIZE, 1.5 * BASE_TLS_CON_SIZE
    g["7"] = {"what": "GPG-SIZE on Con: size in [0.67, 1.5] x 65", "size": size,
              "range": [lo, hi], "pass": size is not None and lo <= size <= hi,
              "action": "none: the heights stay (decision 7; amendment A0)"}
    no_val = [f"{r['dataset']}__{r['arm']}__s{r['seed']}" for r in have
              if not r["summary"].get("val_nmse_set")]
    g["8"] = {"what": "--validation on in every run (val_nmse set; its value is not read)",
              "pass": not no_val and not missing, "not_set": no_val}
    try:
        d1 = json.loads((state / "rdodiag-check.json").read_text())
        g["9"] = {"what": "the D1 check passes", "pass": d1.get("ok") is True,
                  "record": "rdodiag-check.json"}
    except (OSError, ValueError) as exc:
        g["9"] = {"what": "the D1 check passes", "pass": False,
                  "why": f"no readable rdodiag-check.json ({type(exc).__name__})"}
    shares = {}
    for r in have:
        if r["arm"] != "SB-LS-DIAG":
            continue
        d = r["summary"].get("rdo_diag") or {}
        calls = d.get("rdo_calls")
        shares[r["dataset"]] = {
            "rdo_calls": calls,
            "lib_query_nonfinite_share": (d.get("lib_query_nonfinite") / calls
                                          if calls and d.get("lib_query_nonfinite") is not None
                                          else None),
            "const_inserts_after_inf_share": (d.get("const_inserts_after_inf") / calls
                                              if calls and d.get("const_inserts_after_inf")
                                              is not None else None)}
    g["10"] = {"what": "the NaN gap of the 2 D1 runs (a measurement)", "shares": shares}
    return g


# ---- the A1 values


def sb_probe(runs: list[dict], ds: str) -> dict:
    """The SB memory probe run of one dataset: its class (usable, failed, missing) and numbers."""
    name, arm, seed = PROBE_SB
    r = next((x for x in runs if x["name"] == name and x["dataset"] == ds and x["arm"] == arm
              and x["seed"] == seed), None)
    if r is None or r["summary"] is None:
        return {"class": "missing", "why": f"no summary of {name}/{ds}__{arm}__s{seed}"}
    s = r["summary"]
    kb = s.get("ru_maxrss_kb")
    out = {"status": s.get("status"), "exit_code": s.get("exit_code"), "wall_s": s.get("wall_s"),
           "ru_maxrss_kb": kb, "actual_evals": s.get("actual_evals")}
    if s.get("status") not in ("ok", "timeout") or not kb or kb <= 0:
        why = (f"status {s.get('status')!r}" if s.get("status") not in ("ok", "timeout")
               else "no peak (ru_maxrss_kb)")
        return {**out, "class": "failed", "why": f"failed at {PROBE_MB} MB: {why}"}
    rows = read_progress(r["run_dir"] / "progress.csv")
    out.update(peak_mb=kb / 1024, progress_rows=len(rows), spe=seconds_per_eval(rows),
               growth=growth(rows), lower_bound=s.get("status") == "timeout")
    return {**out, "class": "usable"}


def expected_s(p: dict, budget: int) -> float | None:
    if p.get("class") != "usable" or p["spe"].get("spe") is None or p.get("wall_s") is None:
        return None
    e1 = p["spe"]["to_evals"]
    return p["wall_s"] + max(0, budget - e1) * p["spe"]["spe"]


def decide(runs: list[dict], prov: dict) -> dict:
    """The A1 values of the 4 SB manifests. `prov` gives each manifest's provisional
    {mem_limit_mb, wall_cap_s, per_run_mb}."""
    pr = {ds: sb_probe(runs, ds) for ds in ("Air", "Tow")}
    out: dict = {"probe": pr, "manifests": {}}

    def entry(name, mb, mb_rule, cap, cap_rule, fallbacks):
        cap, ceiling = cap
        out["manifests"][name] = {"mem_limit_mb": mb, "per_run_mb": mb, "mb_rule": mb_rule,
                                  "wall_cap_s": cap, "cap_rule": cap_rule,
                                  "wall_cap_ceiling": ceiling,
                                  "server_workers": server_workers(mb),
                                  "provisional": prov[name], "fallbacks": fallbacks}

    def cap_for(name, ds, budget, fb):
        """((cap, ceiling record), rule). The ceiling (review A0-1, the user, 2026-12-11):
        cap = min(CAP_CEILING_FACTOR x provisional, max(provisional, 3 x expected, whole
        hour up)). A run that reaches the cap counts as failed; the chain goes on."""
        p = pr[ds]
        base = prov[name]["wall_cap_s"]
        top = CAP_CEILING_FACTOR * base
        t = expected_s(p, budget)
        if t is None:
            fb.append(f"wall cap: no expected time of {ds} at {budget} "
                      f"({p.get('why') or p.get('spe', {}).get('why')}); provisional cap")
            return (base, {"applied": False, "ceiling_s": top, "uncapped_s": base}), \
                f"provisional ({base} s)"
        u = max(base, int(math.ceil(CAP_FACTOR * t / 3600.0)) * 3600)
        c = min(top, u)
        rule = (f"max(provisional {base} s, 3 x {t:.0f} s ({ds} at {budget}) rounded up to a "
                f"whole hour) = {u} s")
        if u > top:
            rule += f"; above the ceiling 2 x provisional = {top} s: {c} s"
            fb.append(f"wall cap: the ceiling {top} s applied (uncapped {u} s)")
        return (c, {"applied": u > top, "ceiling_s": top, "uncapped_s": u}), rule

    for name, ds in (("gp-sb3-Air.json", "Air"), ("gp-sb4-Tow.json", "Tow")):
        p, fb = pr[ds], []
        if p["class"] == "usable":
            mb = pick(PEAK_FACTOR * p["peak_mb"])
            rule = f"pick(3 x {p['peak_mb']:.0f} MB) = {mb}"
            if PEAK_FACTOR * p["peak_mb"] > LIMITS[-1]:
                rule += " (3 x the peak is above the list: the largest value)"
            if p["lower_bound"]:
                fb.append(f"{ds} probe run timed out: the peak is a lower bound")
        elif p["class"] == "failed":
            mb, rule = FAILED_MB, f"{ds} probe {p['why']}: {FAILED_MB} MB, W 1"
            fb.append(rule)
        else:
            mb, rule = prov[name]["mem_limit_mb"], f"provisional ({p['why']})"
            fb.append(rule)
        cap, crule = cap_for(name, ds, 100000, fb)
        entry(name, mb, rule, cap, crule, fb)

    air = pr["Air"]
    fb1: list = []
    if air["class"] == "usable":
        if air["peak_mb"] <= AIR_SMALL_THRESHOLD_MB:
            mb1, r1 = SMALL_KEEP_MB, (f"Air peak {air['peak_mb']:.0f} MB <= "
                                      f"{AIR_SMALL_THRESHOLD_MB} MB: {SMALL_KEEP_MB}")
        else:
            mb1 = max(SMALL_KEEP_MB, pick(PEAK_FACTOR * air["peak_mb"]))
            r1 = (f"Air peak {air['peak_mb']:.0f} MB > {AIR_SMALL_THRESHOLD_MB} MB: "
                  f"max({SMALL_KEEP_MB}, pick(3 x the Air peak)) = {mb1}")
    else:
        mb1 = prov["gp-sb1-small.json"]["mem_limit_mb"]
        r1 = f"provisional: no usable Air peak ({air.get('why')})"
        fb1.append(r1)
    cap1, c1 = cap_for("gp-sb1-small.json", "Air", 20000, fb1)
    entry("gp-sb1-small.json", mb1, r1, cap1, c1, fb1)

    fb2: list = []
    if air["class"] == "usable":
        ks = {ds: pr[ds]["growth"] for ds in ("Air", "Tow") if pr[ds]["class"] == "usable"}
        known = {ds: g for ds, g in ks.items() if g.get("k") is not None}
        faster = any(g["faster"] for g in known.values())
        if not known:
            fb2.append("growth: k not computable for Air or Tow; counted as not faster")
        mb2 = pick(SB2_FACTOR * mb1) if faster else mb1
        r2 = (f"gp-sb1-small value {mb1}; grows faster (k > 1) on "
              f"{[ds for ds, g in known.items() if g['faster']] or 'none'} "
              f"(k: { {ds: round(g['k'], 3) for ds, g in known.items()} }): "
              + (f"pick(1.5 x {mb1}) = {mb2}" if faster else f"{mb2}"))
    else:
        mb2 = prov["gp-sb2-small-100K.json"]["mem_limit_mb"]
        r2 = f"provisional: no usable Air peak ({air.get('why')})"
        fb2.append(r2)
    cap2, c2 = cap_for("gp-sb2-small-100K.json", "Air", 100000, fb2)
    entry("gp-sb2-small-100K.json", mb2, r2, cap2, c2, fb2)
    out["estimates_s"] = {ds: {"20000": expected_s(pr[ds], 20000),
                               "100000": expected_s(pr[ds], 100000)} for ds in ("Air", "Tow")}
    return out


def provisional(repo: Path) -> dict:
    plan = json.loads((repo / "tools" / "server" / "plan20c.json").read_text())
    step = next(s for s in plan["steps"] if s["type"] == "phase")
    out = {}
    for name in SB_MANIFESTS:
        m = json.loads((repo / "configs" / "gomea" / "phase1bp" / name).read_text())
        out[name] = {"mem_limit_mb": m["mem_limit_mb"], "wall_cap_s": m["wall_cap_s"],
                     "per_run_mb": step["manifest_per_run_mb"][name]}
    return out


def _write(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--repo", default=str(REPO))
    a = ap.parse_args(argv)
    results, state, repo = Path(a.results), Path(a.state), Path(a.repo)
    state.mkdir(parents=True, exist_ok=True)
    rec_path, lim_path = state / "a1.json", state / "a1-limits.json"
    lim_path.unlink(missing_ok=True)
    try:
        prov = provisional(repo)
        runs = probe_runs(results, repo / "configs" / "gomea" / "phase1bp-probe")
        g = gate(runs, state)
        d = decide(runs, prov)
        limits = {"source": "tools/server/round20_a1.py (amendment A0)",
                  "manifests": {n: {"mem_limit_mb": v["mem_limit_mb"],
                                    "wall_cap_s": v["wall_cap_s"]}
                                for n, v in d["manifests"].items()},
                  "manifest_per_run_mb": {n: v["per_run_mb"] for n, v in d["manifests"].items()}}
        failed = sorted(k for k, v in g.items() if v.get("pass") is False)
        rec = {"amendment": "A0 (automatic A1)", "ok": True, "gate": g,
               "gate_failed": failed, "a1": d, "limits": limits,
               "note": "No NMSE or MSE value was read. Gate failures do not stop the chain."}
        _write(rec_path, rec)
        _write(lim_path, limits)
        for n, v in d["manifests"].items():
            print(f"{n}: {v['mem_limit_mb']} MB (server W {v['server_workers']}), wall cap "
                  f"{v['wall_cap_s']} s; {v['mb_rule']}; fallbacks {v['fallbacks'] or 'none'}")
        print(f"gate items failed: {failed or 'none'}")
        return 0
    except Exception as exc:  # noqa: BLE001 - the record says why; round20c uses provisional
        _write(rec_path, {"amendment": "A0 (automatic A1)", "ok": False,
                          "error": f"{type(exc).__name__}: {exc}",
                          "traceback": traceback.format_exc()[-4000:],
                          "fallback": "no a1-limits.json: round20c uses the provisional values"})
        lim_path.unlink(missing_ok=True)
        print(f"A1 failed: {type(exc).__name__}: {exc}; round20c uses the provisional values")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
