"""Phase 1bn, amendment A2: rescore the part B C++ MOSES runs with the A1 rule (no a + b*f fit).

Usage (from the repository root)::

    .venv/bin/python tools/gomea/rescore_moses_raw.py PARTB_DIR DATASETS_DIR OUT_DIR \
        [--datasets Air,Con,...] [--splits 1-10]

PARTB_DIR is the part B MOSES output (`../gomea-results/phase1f/phase1f-B-moses`, manifest
`configs/gomea/phase1f/partB-moses.json`), DATASETS_DIR its datasets folder
(`../gomea-results/phase1f/datasets`). The defaults are the 7 datasets of phase 1bn and splits
1-10. For each run `PARTB_DIR/runs/<ds>__MOSES-CPP__s<k>`:

* It reads `summary.json` and `candidates.json` (JSON only) and `stdout.txt`. It writes nothing
  into PARTB_DIR, and it takes no path from these files: the split folder is
  `DATASETS_DIR/<ds>/splits/s<k>`.
* It rebuilds the scaled target as the runner does (`moses_sr_runner._scale_train` on the
  split's `train.csv`, written to the new run folder) and checks that the file is byte-equal to
  the run's own `train_scaled.csv`.
* It scores each candidate as `moses_sr_runner._run_one` does for a C++ MOSES arm: the fitted
  values (`sr_eval.evaluate` on the original rows, `nmse_scaled`: the part B rule) and the values
  of the program's own output (`moses_sr_runner.raw_scores` on `cpp_scaled_tables`: the A1 rule,
  `select_raw`). It selects by each rule as the runner does (the first candidate with the lowest
  validation NMSE).
* The check of the part B reproduction (`rescore.partb_reproduced`): the fitted rule selects the
  part B program, and its test NMSE is the part B `test_nmse` (exact float equality); also each
  candidate's fitted values are those of `candidates.json` and the programs are those of the
  stdout.

Output, in OUT_DIR (it refuses an OUT_DIR inside PARTB_DIR or with a `runs` folder that has
content; it deletes nothing):

* `runs/<ds>__MOSES-1000S__s<k>/summary.json`: a runner-style summary for the report. `arm` is
  "MOSES-1000S"; `train_nmse`, `val_nmse` and `test_nmse` are the raw values of the candidate
  selected on raw validation NMSE (`selection` "raw", `selected_index`); the fitted values of
  that candidate are `fit_train_nmse`, `fit_val_nmse` and `fit_test_nmse`, and `fit_selection` is
  the part B rule's candidate; `status`, `n_evals` (also as `actual_evals`), `cpu_s`, `wall_s`
  and `ru_maxrss_kb` are those of part B; `rescore` has the checks. Also `candidates.json` and
  `train_scaled.csv`.
* `rescore.csv`: one row per run, with the checks and the NMSE values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moses_sr_runner as msr  # noqa: E402
import sr_eval  # noqa: E402

DATASETS = ("Air", "Con", "EnC", "EnH", "Tow", "Yac", "Dow")
PARTB_ARM = "MOSES-CPP"
ARM = "MOSES-1000S"
COPIED = ("status", "n_evals", "cpu_s", "wall_s", "ru_maxrss_kb", "exit_code", "n_train")
CSV_FIELDS = ["run_id", "task", "seed", "status", "n_candidates", "programs_match_stdout",
              "train_scaled_identical", "fitted_values_match", "fitted_selection_match",
              "fitted_test_nmse_exact", "partb_reproduced", "selected_index",
              "fit_selected_index", "same_candidate", "test_nmse", "fit_test_nmse",
              "partb_test_nmse"]


def parse_splits(text: str) -> list[int]:
    lo, sep, hi = text.partition("-")
    return list(range(int(lo), int(hi) + 1)) if sep else [int(lo)]


def _fitted(program: str, train, val, test) -> dict:
    """The part B values of one candidate, as `moses_sr_runner._run_one` computes them for an arm
    without `--linear-scaling terms` (inf when the program cannot be scored)."""
    try:
        on_val = sr_eval.evaluate(program, train, val, terms=False, plain=False)
        on_test = sr_eval.evaluate(program, train, test, terms=False, plain=False, clip=False)
    except Exception:  # as the runner: an unscorable candidate gets inf
        return {"train": math.inf, "val": math.inf, "test": math.inf}
    return {"train": on_val["train"]["nmse_scaled"], "val": on_val["test"]["nmse_scaled"],
            "test": on_test["test"]["nmse_scaled"]}


def _first_min(scored: list[dict], key: str) -> int:
    """The runner's selection: the first candidate with the lowest `key`."""
    return min(range(len(scored)), key=lambda i: scored[i][key])


def rescore_run(run: Path, split: Path, out: Path) -> dict:
    """Rescore one part B run folder `run` with the split folder `split`; write the new run
    folder `out`; return the new summary."""
    sb = json.loads((run / "summary.json").read_text())
    cand_old = json.loads((run / "candidates.json").read_text())
    programs = [c["program"] for c in cand_old]
    stdout_programs = [p for _s, p in sr_eval.parse_moses_output((run / "stdout.txt").read_text())]
    out.mkdir(parents=True, exist_ok=False)
    n_train, mean, sd = msr._scale_train(split / "train.csv", out / "train_scaled.csv")
    same_scaled = (out / "train_scaled.csv").read_bytes() == (run / "train_scaled.csv").read_bytes()
    train = sr_eval.read_table(str(split / "train.csv"))
    val = sr_eval.read_table(str(split / "val.csv"))
    test = sr_eval.read_table(str(split / "test.csv"))
    scaled = msr.cpp_scaled_tables(out / "train_scaled.csv", val, test, mean, sd)
    scored = []
    for prog in programs:
        fit = _fitted(prog, train, val, test)
        raw = msr.raw_scores(prog, scaled)
        scored.append({"program": prog, "train_nmse": raw["train"], "val_nmse": raw["val"],
                       "test_nmse": raw["test"], "fit_train_nmse": fit["train"],
                       "fit_val_nmse": fit["val"], "fit_test_nmse": fit["test"]})
    (out / "candidates.json").write_text(json.dumps(scored, indent=2))
    i_raw = _first_min(scored, "val_nmse") if scored else None
    fsel = msr.fit_selection(scored, i_raw, clip=False)
    best = scored[i_raw] if scored else {}
    fit_match = len(cand_old) == len(scored) and all(
        (o["train_nmse"], o["val_nmse"], o["test_nmse"])
        == (n["fit_train_nmse"], n["fit_val_nmse"], n["fit_test_nmse"])
        for o, n in zip(cand_old, scored, strict=False))
    sel_match = fsel is not None and fsel["program"] == sb.get("final_program")
    test_exact = fsel is not None and fsel["test_nmse"] == sb.get("test_nmse")
    check = {
        "partb_run": run.name, "split_dir": str(split), "n_candidates": len(scored),
        "programs_match_stdout": programs == stdout_programs,
        "train_scaled_identical": same_scaled, "fitted_values_match": fit_match,
        "fitted_selection_match": sel_match, "fitted_test_nmse_exact": test_exact,
        "partb_test_nmse": sb.get("test_nmse"),
    }
    check["partb_reproduced"] = bool(sel_match and test_exact and fit_match
                                     and check["programs_match_stdout"] and same_scaled)
    summary = {
        "run_id": f"{sb['task']}__{ARM}__s{sb['seed']}", "task": sb["task"], "arm": ARM,
        "seed": sb["seed"], **{k: sb.get(k) for k in COPIED},
        "actual_evals": sb.get("n_evals"), "target_mean": mean, "target_sd": sd,
        "n_candidates": len(scored), "selection": "raw", "selected_index": i_raw,
        "train_nmse": best.get("train_nmse"), "val_nmse": best.get("val_nmse"),
        "test_nmse": best.get("test_nmse"), "final_program": best.get("program"),
        "fit_train_nmse": best.get("fit_train_nmse"), "fit_val_nmse": best.get("fit_val_nmse"),
        "fit_test_nmse": best.get("fit_test_nmse"), "fit_selection": fsel, "rescore": check,
    }
    if n_train != sb.get("n_train"):
        summary["rescore"]["n_train_differs"] = True
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("partb_dir")
    ap.add_argument("datasets_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--splits", default="1-10")
    a = ap.parse_args(argv)
    partb, ddir, out = Path(a.partb_dir).resolve(), Path(a.datasets_dir), Path(a.out_dir).resolve()
    if out == partb or partb in out.parents:
        print(f"refused: {out} is inside the part B folder {partb}", file=sys.stderr)
        return 2
    runs_out = out / "runs"
    if runs_out.exists() and any(runs_out.iterdir()):
        print(f"refused: {runs_out} has content; this tool does not overwrite", file=sys.stderr)
        return 2
    rows = []
    for ds in a.datasets.split(","):
        for k in parse_splits(a.splits):
            run = partb / "runs" / f"{ds}__{PARTB_ARM}__s{k}"
            s = rescore_run(run, ddir / ds / "splits" / f"s{k}",
                            runs_out / f"{ds}__{ARM}__s{k}")
            c = s["rescore"]
            fs = s["fit_selection"] or {}
            rows.append({"run_id": s["run_id"], "task": ds, "seed": k, "status": s["status"],
                         **{f: c.get(f) for f in CSV_FIELDS if f in c},
                         "selected_index": s["selected_index"],
                         "fit_selected_index": fs.get("index"),
                         "same_candidate": fs.get("same_as_raw"),
                         "test_nmse": s["test_nmse"], "fit_test_nmse": fs.get("test_nmse")})
    with (out / "rescore.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows({k: ("" if r.get(k) is None else r[k]) for k in CSV_FIELDS} for r in rows)
    n = sum(bool(r["partb_reproduced"]) for r in rows)
    print(f"rescored {len(rows)} part B runs into {out}; the fitted rule reproduces part B on "
          f"{n}/{len(rows)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
