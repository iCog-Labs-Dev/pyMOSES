"""Server round 22b (phase 1bs, level B for maj5, DRAFT): the report of
`SERVER-ROUND22B-PREREGISTRATION.md`.

Usage (from the repository root; the plan's choice step `report`)::

    .venv/bin/python tools/gomea/round22b_report.py --out OUT [--results RES] [--config DIR]

It reads the manifest DIR/bool.json (default `configs/gomea/phase1bs`), finds its runs under
RES/<phase>/<name>-<hash>/runs/ and writes into OUT:

* `primary.csv`: the family P (Holm across 2, alpha = 0.025), on e~ = wrong rows + 1 of the
  best program of the run:
  * P1, the interaction of round 21: d = log(e~(LTB-N1024) / e~(RT-N1024)) -
    log(e~(LTB-N16) / e~(RT-N16)) per seed; the verdicts "grows", "shrinks", "tie",
    "undecided";
  * P2, LT-B against RT at N = 1,024: d = log(e~(LTB-N1024) / e~(RT-N1024)); the verdicts
    "LT-B better", "LT-B worse", "tie", "undecided".
* `secondary.csv`: S1, LT-B against RT at N = 16 and N = 256 (Holm across 2, the same rule).
* `descriptive.csv` (raw p, no verdict): S3, N = 1,024 against N = 16 within each FOS; and R,
  the reference arms of the current base with the dynamic population (decision D7, the user,
  2026-12-15): LTB-DYN against RT-DYN, LTB-N1024 against LTB-DYN, RT-N1024 against RT-DYN.
* `aggregate.csv`, `runs.csv` and `verdict.json`.

The statistics are those of round 21 with amendment A1 (`round21_report`: the paired Wilcoxon
signed-rank test on d, failed runs infinitely bad, G = exp(mean d) over the finished pairs, the
band 0.9 and 1.111, the sign check, "undecided" above 25 % pairs with a failed run). A pair is a
seed. There is no extension. A run's demes are its "end" events in `events.jsonl`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO.parent / "gomea-results"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "gomea"))

import round21_report as r21  # noqa: E402

from benchmarks.gomea.manifest import manifest_hash  # noqa: E402
from benchmarks.gomea.stats import holm  # noqa: E402

PROBLEM = "maj5"
# round21_report reads N from the arm name ("<FOS>-N<n>"); the dynamic-population arms get an
# alias with N = 0 inside the report only. Their rows keep the real arm name.
DYN = {"LTB-DYN": "LTB-N0", "RT-DYN": "RT-N0"}
CONFIG = REPO / "configs" / "gomea" / "phase1bs"


def result_dir(m: dict, results: Path) -> Path:
    return results / str(m["phase"]) / f"{m['name']}-{manifest_hash(m)}"


def _demes(path: Path) -> int | None:
    if not path.is_file():
        return None
    n = 0
    for line in path.read_text().splitlines():
        try:
            n += json.loads(line).get("type") == "end"
        except ValueError:
            continue
    return n


def load_runs(d: Path) -> list[dict]:
    runs = []
    for f in sorted(d.glob("runs/*/summary.json")):
        s = json.loads(f.read_text())
        ev = f.with_name("events.jsonl")
        arm = s["arm"]
        rec = r21.run_record({**s, "arm": DYN.get(arm, arm)}, r21._events(ev), False)
        rec["arm"] = arm
        if arm in DYN:
            rec["n"] = "dynamic"
        rec["demes"] = _demes(ev)
        runs.append(rec)
    return runs


def _row(name: str, ds: list[float], fin: list[bool], missing: int, failed: str) -> dict:
    ef = r21.effect(ds, fin)
    return {"contrast": name, "pairs": len(ds), "missing_pairs": missing,
            "finished_pairs": ef["finished_pairs"], "failed_pairs": ef["failed_pairs"],
            "lower": sum(d < 0 for d in ds), "ties": sum(d == 0 for d in ds),
            "higher": sum(d > 0 for d in ds), "mean_d_finished": ef["mean_d_finished"],
            "G": ef["G"], "sign": r21.direction(ds), "p": r21._p(ds), "failed_runs": failed,
            "note": ef["note"]}


def _family(rows: list[dict], words: dict) -> list[dict]:
    for r, hp in zip(rows, holm([r["p"] for r in rows]), strict=True):
        r["holm_p"] = hp
        better, worse = words[r["contrast"]]
        r["verdict"] = r21.rule(hp, r["G"], better, worse, False, r["sign"], bool(r["note"]))
    return rows


def primary(pairs: dict) -> list[dict]:
    four = ("LTB-N1024", "RT-N1024", "LTB-N16", "RT-N16")
    p1 = _row("P1-interaction", *r21.interaction(PROBLEM, pairs),
              r21._failed_text(r21.failed_of(pairs, four)))
    p2 = _row("P2-ltb-vs-rt-N1024", *r21.ratio_contrast(PROBLEM, pairs, "LTB-N1024", "RT-N1024"),
              r21._failed_text(r21.failed_of(pairs, ("LTB-N1024", "RT-N1024"))))
    return _family([p1, p2], {"P1-interaction": ("grows", "shrinks"),
                              "P2-ltb-vs-rt-N1024": ("LT-B better", "LT-B worse")})


def secondary(pairs: dict) -> list[dict]:
    rows = [_row(f"S1-ltb-vs-rt-N{n}",
                 *r21.ratio_contrast(PROBLEM, pairs, f"LTB-N{n}", f"RT-N{n}"),
                 r21._failed_text(r21.failed_of(pairs, (f"LTB-N{n}", f"RT-N{n}"))))
            for n in (16, 256)]
    return _family(rows, {r["contrast"]: ("LT-B better", "LT-B worse") for r in rows})


def descriptive(pairs: dict) -> list[dict]:
    rows = []
    for fos in r21.FOS:
        r = _row(f"S3-{fos}-N1024-vs-N16",
                 *r21.ratio_contrast(PROBLEM, pairs, f"{fos}-N1024", f"{fos}-N16"),
                 r21._failed_text(r21.failed_of(pairs, (f"{fos}-N1024", f"{fos}-N16"))))
        r["verdict"] = "descriptive"
        rows.append(r)
    for a, b in (("LTB-DYN", "RT-DYN"), ("LTB-N1024", "LTB-DYN"), ("RT-N1024", "RT-DYN")):
        r = _row(f"R-{a}-vs-{b}", *r21.ratio_contrast(PROBLEM, pairs, a, b),
                 r21._failed_text(r21.failed_of(pairs, (a, b))))
        r["verdict"] = "descriptive"
        rows.append(r)
    return rows


def aggregate(runs: list[dict]) -> list[dict]:
    back = {v: k for k, v in DYN.items()}
    rows, _ = r21.aggregate([{**r, "arm": DYN.get(r["arm"], r["arm"])} for r in runs])
    for row in rows:
        row["arm"] = back.get(row["arm"], row["arm"])
    by_arm: dict = {}
    for r in runs:
        by_arm.setdefault(r["arm"], []).append(r)
    for row in rows:
        rs = by_arm[row["arm"]]
        row["median_demes"] = r21._med(r["demes"] for r in rs)
        row["mean_demes"] = r21._mean(r["demes"] for r in rs)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RES)
    ap.add_argument("--config", type=Path, default=CONFIG)
    a = ap.parse_args(argv)
    m = json.loads((a.config / "bool.json").read_text())
    runs = load_runs(result_dir(m, a.results))
    pairs = r21.index(runs).get(PROBLEM, {})
    prim, sec, desc = primary(pairs), secondary(pairs), descriptive(pairs)
    a.out.mkdir(parents=True, exist_ok=True)
    r21._write_csv(a.out / "primary.csv", prim)
    r21._write_csv(a.out / "secondary.csv", sec)
    r21._write_csv(a.out / "descriptive.csv", desc)
    r21._write_csv(a.out / "aggregate.csv", aggregate(runs))
    r21._write_csv(a.out / "runs.csv", [{k: v for k, v in r.items() if k != "restart_shas"}
                                        for r in runs])
    expected = len(m["arms"]) * len(m["seeds"])
    out = {"runs": len(runs), "expected_runs": expected,
           "failed": sum(r["status"] != "ok" for r in runs),
           "primary": {r["contrast"]: r["verdict"] for r in prim},
           "primary_finished_pairs": {r["contrast"]: f"{r['finished_pairs']} of {r['pairs']}"
                                      for r in prim},
           "primary_failed_runs": {r["contrast"]: r["failed_runs"] for r in prim},
           "primary_notes": {r["contrast"]: r["note"] for r in prim if r["note"]},
           "secondary_S1": {r["contrast"]: r["verdict"] for r in sec},
           "solved": {arm: sum(bool(r["solved"]) for r in runs if r["arm"] == arm)
                      for arm in m["arms"]},
           "median_demes": {arm: r21._med(r["demes"] for r in runs if r["arm"] == arm)
                            for arm in m["arms"]}}
    (a.out / "verdict.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"round22b report: {len(runs)} of {expected} runs ({out['failed']} failed); "
          f"primary {out['primary']}; S1 {out['secondary_S1']}")
    for r in prim:
        print(f"  {r['contrast']}: pairs {r['pairs']}, lower/ties/higher "
              f"{r['lower']}/{r['ties']}/{r['higher']}, G {r['G']:.3f}, p {r['p']:.4g}, "
              f"Holm p {r['holm_p']:.4g} -> {r['verdict']}"
              + (f" ({r['note']})" if r["note"] else ""))
    return 0 if runs else 1


if __name__ == "__main__":
    sys.exit(main())
