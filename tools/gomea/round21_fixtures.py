"""Server round 21 (phase 1bq): the fixture capture and the manifests of the frozen demes.

Usage (from the repository root; the plan's choice step `capture`)::

    .venv/bin/python tools/gomea/round21_fixtures.py --state STATE [--results RES] [--workers W]

The rule is fixed in `SERVER-ROUND21-PREREGISTRATION.md` (C6) before any run of the round:

* **maj5:** phase 1's fixtures `maj5-x0` to `x3` (`configs/gomea/phase1/frozen_fixtures.json`).
* **mux11:** `benchmarks.gomea.fixtures.capture_exemplars` of stock HC (`-H mux -k 3 -a hc
  -m 20000 -l WARN`) at seeds 911, 912, ... From each capture take the exemplars at list
  indices 2 and 6 (else the last one), never index 0 (the start exemplar). Leave out an
  exemplar with 0 wrong rows and a repeat. Seeds are added in order until there are 4
  fixtures (at most seed 920).
* **Con:** for each split 81-90, one HC capture on the split's scaled training rows (the
  regression setup of `moses_sr_runner.py`, `-a hc --knob-probe-baseline reduced
  --linear-scaling terms --const-opt none -m 20000`) at seed 900 + split. The fixture is index
  2 (else the last one, never index 0). The extension fixture is index 6 when it is another
  program, else the last one that is not index 0 and not the fixture; a split without one has
  no extension pair.

The script writes STATE/round21/ (the captures and `fixtures.json`, the choice record) and
the stage-1 configuration STATE/phase1bq/ (`spec.json`, `bool.json` with maj5, `bool-mux11.json`
and `sr.json` with Con). It fails (exit 1) when a rule cannot give its fixtures; the plan then
skips the phase. A capture that exists already is not run again (a resumed step).

`write_config(..., stage=2, problems=...)` writes the extension configuration (used by
`round21_report.py --ext-out`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RES = REPO.parent / "gomea-results"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "gomea"))

BUDGET = 100_000
RESTARTS = 100_000
NS = (16, 256, 1024)
FOS = (("LTB", "lt-b"), ("RT", "rt"))
ARMS = [f"{name}-N{n}" for n in NS for name, _ in FOS]
SEEDS = {"maj5": (list(range(21001, 21011)), list(range(21011, 21021))),
         "mux11": (list(range(21001, 21004)), list(range(21004, 21007)))}
CON_SPLITS = list(range(81, 91))
MUX_SEEDS = list(range(911, 921))
MUX_FIXTURES = 4
CAPTURE_EXPANSIONS = 7  # list indices 0..6
DATASETS_DIR = "../gomea-results/phase1f/datasets"
PROBLEM_ARGV = {"maj5": ["-H", "maj", "-k", "5"], "mux11": ["-H", "mux", "-k", "3"]}
BOOL_WALL_CAP_S = 43_200
SR_WALL_CAP_S = 36_000
SR_MEM_MB = 8192
# The round 16 BASE-TLS argv (configs/gomea/phase1bk/sr.json) without the dynamic population.
BASE_TLS = ["-a", "gomea", "--gomea-skip-inactive", "0", "--gomea-genotype-memo", "1",
            "--gomea-contin", "copy", "--knob-probe-baseline", "reduced",
            "--linear-scaling", "terms", "--const-opt", "none",
            "--gomea-accept-complexity-ratio", "0.125", "--gomea-deme-store", "accepted",
            "--gomea-trace", "1"]


def bool_arm_argv(n: int, fos: str) -> list[str]:
    return ["-a", "gomea", "--gomea-pop-size", str(n), "--gomea-skip-inactive", "0",
            "--gomea-fos", fos, "--gomea-genotype-memo", "1",
            "--gomea-restarts", str(RESTARTS), "--gomea-trace", "1"]


def sr_arm_argv(n: int, fos: str) -> list[str]:
    return (BASE_TLS[:2] + ["--gomea-fos", fos, "--gomea-pop-size", str(n)] + BASE_TLS[2:]
            + ["--gomea-restarts", str(RESTARTS), "-e", "{exemplar}", "-g", "1"])


def problem_of(task: str) -> str:
    """The problem of a task: `maj5-x0` -> maj5; `Con` -> Con."""
    return task.split("-x", 1)[0]


# ---- the selection rules (pure)


def pick_indices(captured: list[str], indices: tuple[int, ...]) -> list[int]:
    """For each wanted index, that index when the capture has it, else the last index; never
    index 0 (the start exemplar). Repeats are removed, the order is kept."""
    out: list[int] = []
    for i in indices:
        j = i if i < len(captured) else len(captured) - 1
        if j >= 1 and j not in out:
            out.append(j)
    return out


def select_mux11(captures: dict[int, list[str]], wrong_rows) -> dict[str, dict]:
    """The mux11 fixtures from the captures of the seeds in order (`MUX_SEEDS`), by the rule
    above. `wrong_rows(expr)` scores one exemplar. Stops at `MUX_FIXTURES` fixtures."""
    fixtures: dict[str, dict] = {}
    seen: set[str] = set()
    for seed in MUX_SEEDS:
        if seed not in captures:
            break
        cap = captures[seed]
        for i in pick_indices(cap, (2, 6)):
            expr = cap[i]
            if expr in seen:
                continue
            seen.add(expr)
            w = wrong_rows(expr)
            if w == 0:
                continue
            fixtures[f"mux11-x{len(fixtures)}"] = {"exemplar": expr, "seed": seed, "index": i,
                                                  "wrong_rows": w}
            if len(fixtures) == MUX_FIXTURES:
                return fixtures
    return fixtures


def select_con(captured: list[str]) -> tuple[dict | None, dict | None]:
    """(the fixture, the extension fixture) of one split's capture; `None` when the rule
    gives none."""
    first = pick_indices(captured, (2,))
    if not first:
        return None, None
    fx = {"exemplar": captured[first[0]], "index": first[0]}
    ext = None
    if len(captured) > 6 and captured[6] != fx["exemplar"]:
        ext = {"exemplar": captured[6], "index": 6}
    else:
        for j in range(len(captured) - 1, 0, -1):
            if j != fx["index"] and captured[j] != fx["exemplar"]:
                ext = {"exemplar": captured[j], "index": j}
                break
    return fx, ext


def maj5_fixtures(repo: Path = REPO) -> dict[str, dict]:
    d = json.loads((repo / "configs/gomea/phase1/frozen_fixtures.json").read_text())["tasks"]
    return {k: {"exemplar": v["exemplar"]} for k, v in d.items() if k.startswith("maj5-")}


# ---- the manifests (pure)


def bool_manifest(name: str, problem: str, fixtures: dict[str, dict], seeds: list[int],
                  commit: str) -> dict:
    tasks = {t: {"argv": PROBLEM_ARGV[problem] + ["-e", f["exemplar"], "-g", "1"],
                 "target_raw": 0} for t, f in sorted(fixtures.items())}
    arms = {f"{name_}-N{n}": {"argv": bool_arm_argv(n, fos)} for n in NS for name_, fos in FOS}
    return {"schema_version": 1, "phase": 1, "name": name, "commit": commit,
            "common_argv": ["-l", "WARN"], "tasks": tasks, "arms": arms, "seeds": list(seeds),
            "budget": {"argv": ["-m", str(BUDGET)], "kind": "evaluations"},
            "wall_cap_s": BOOL_WALL_CAP_S, "workers": 11, "output_root": "../gomea-results"}


def sr_manifest(name: str, exemplars: dict[int, str]) -> dict:
    arms = {f"{name_}-N{n}": {"binary": ".venv/bin/moses", "budget": {"evals": BUDGET},
                              "argv": sr_arm_argv(n, fos)} for n in NS for name_, fos in FOS}
    return {"name": name, "datasets_dir": DATASETS_DIR, "datasets": ["Con"],
            "splits": sorted(exemplars), "wall_cap_s": SR_WALL_CAP_S, "mem_limit_mb": SR_MEM_MB,
            "exemplars": {"Con": {str(k): v for k, v in sorted(exemplars.items())}},
            "arms": arms}


def write_config(fixtures: dict, out: Path, commit: str, stage: int = 1,
                 problems: tuple[str, ...] = ("maj5", "mux11", "Con"),
                 repo: Path = REPO) -> list[str]:
    """Write the configuration of stage 1 (all problems, `phase1bq`) or of the extension
    (stage 2, `phase1bq-ext`: the extension seeds or fixtures of `problems` only) into `out`.
    Returns the manifest file names. The first Boolean manifest is `bool.json`, the next
    one `bool-<problem>.json` (phase_run.sh runs both at stage 1)."""
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads((repo / "configs/gomea/phase1bq/spec.json").read_text())
    (out / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    prefix = "phase1bq" if stage == 1 else "phase1bq-ext"
    names: list[str] = []
    bool_files = []
    for problem in ("maj5", "mux11"):
        if problem not in problems:
            continue
        seeds = SEEDS[problem][0 if stage == 1 else 1]
        m = bool_manifest(f"{prefix}-{problem}", problem, fixtures[problem]["fixtures"],
                          seeds, commit)
        fname = "bool.json" if not bool_files else f"bool-{problem}.json"
        bool_files.append(fname)
        (out / fname).write_text(json.dumps(m, indent=2) + "\n")
        names.append(fname)
    if "Con" in problems:
        key = "fixtures" if stage == 1 else "ext_fixtures"
        ex = {int(k): v["exemplar"] for k, v in fixtures["Con"][key].items() if v}
        if ex:
            (out / "sr.json").write_text(
                json.dumps(sr_manifest(f"{prefix}-sr", ex), indent=2) + "\n")
            names.append("sr.json")
    return names


# ---- the captures (run MOSES; the server only)


def wrong_rows_mux11(expr: str) -> int:
    """The wrong rows of a program on mux11 (of 2,048)."""
    from pymoses.comboreduct.combo.iostream_combo import str_to_combo_tree
    from pymoses.moses.main.demo_problems import mux_problem

    bscore = mux_problem.get_bscore(mux_problem.__new__(mux_problem), 3)
    return int(round(-sum(bscore(str_to_combo_tree(expr)))))


def _capture(argv: list[str], path: Path) -> list[str]:
    if path.is_file():
        return json.loads(path.read_text())
    from benchmarks.gomea.fixtures import capture_exemplars

    tmp = path.with_suffix(".tmp.json")
    capture_exemplars(argv, CAPTURE_EXPANSIONS, tmp)
    tmp.replace(path)
    return json.loads(path.read_text())


def mux11_capture_argv(seed: int, log: Path) -> list[str]:
    return PROBLEM_ARGV["mux11"] + ["-a", "hc", "-m", "20000", "-l", "WARN", "-r", str(seed),
                                    "-f", str(log)]


def con_capture_argv(train_scaled: Path, n_train: int, split: int, log: Path) -> list[str]:
    return ["-i", str(train_scaled), "-u", "y", "-r", str(900 + split),
            "-n", "sin", "-n", "exp", "-n", "log", "-v", str(60 * n_train), "-c", "10",
            "-V1", "-l", "WARN", "-f", str(log), "-m", "20000",
            "-a", "hc", "--knob-probe-baseline", "reduced", "--linear-scaling", "terms",
            "--const-opt", "none"]


def _git_head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True, check=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--state", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=RES)
    ap.add_argument("--workers", type=int, default=11)
    a = ap.parse_args(argv)
    import moses_sr_runner as runner

    from pymoses.comboreduct.combo.iostream_combo import str_to_combo_tree

    cap_dir = a.state / "round21" / "captures"
    cap_dir.mkdir(parents=True, exist_ok=True)
    ddir = a.results / "phase1f" / "datasets"  # DATASETS_DIR, as the runner resolves it

    def con_job(split: int) -> list[str]:
        src = ddir / "Con" / "splits" / f"s{split}" / "train.csv"
        scaled = cap_dir / f"Con-s{split}-train_scaled.csv"
        n_train, _, _ = runner._scale_train(src, scaled)
        return _capture(con_capture_argv(scaled, n_train, split, cap_dir / f"Con-s{split}.log"),
                        cap_dir / f"Con-s{split}.json")

    mux: dict[int, list[str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        con_f = {k: pool.submit(con_job, k) for k in CON_SPLITS}
        first = MUX_SEEDS[:2]
        mux_f = {s: pool.submit(_capture, mux11_capture_argv(s, cap_dir / f"mux11-s{s}.log"),
                                cap_dir / f"mux11-s{s}.json") for s in first}
        for s in first:
            mux[s] = mux_f[s].result()
        fx_mux = select_mux11(mux, wrong_rows_mux11)
        for s in MUX_SEEDS[2:]:
            if len(fx_mux) == MUX_FIXTURES:
                break
            mux[s] = _capture(mux11_capture_argv(s, cap_dir / f"mux11-s{s}.log"),
                              cap_dir / f"mux11-s{s}.json")
            fx_mux = select_mux11(mux, wrong_rows_mux11)
        con = {k: f.result() for k, f in con_f.items()}

    errors = []
    if len(fx_mux) < MUX_FIXTURES:
        errors.append(f"mux11: {len(fx_mux)} of {MUX_FIXTURES} fixtures from seeds "
                      f"{sorted(mux)}")
    con_fx, con_ext = {}, {}
    for k, cap in con.items():
        fx, ext = select_con(cap)
        if fx is None:
            errors.append(f"Con split {k}: no fixture (capture {cap!r})")
        con_fx[str(k)], con_ext[str(k)] = fx, ext
    for f in list(fx_mux.values()) + [v for v in con_fx.values() if v] + [
            v for v in con_ext.values() if v]:
        try:
            str_to_combo_tree(f["exemplar"])
        except Exception as exc:  # the frozen run would refuse it
            errors.append(f"exemplar {f['exemplar']!r} does not parse: {exc}")
    fixtures = {"rule": "SERVER-ROUND21-PREREGISTRATION.md, C6",
                "maj5": {"fixtures": maj5_fixtures()},
                "mux11": {"captures": {str(s): c for s, c in sorted(mux.items())},
                          "fixtures": fx_mux},
                "Con": {"captures": {str(k): c for k, c in sorted(con.items())},
                        "fixtures": con_fx, "ext_fixtures": con_ext},
                "errors": errors}
    rec = a.state / "round21" / "fixtures.json"
    rec.write_text(json.dumps(fixtures, indent=2) + "\n")
    if errors:
        print("round21 fixtures: FAILED:\n  " + "\n  ".join(errors))
        return 1
    names = write_config(fixtures, a.state / "phase1bq", _git_head(REPO))
    print(f"round21 fixtures: mux11 {sorted(fx_mux)} from seeds {sorted(mux)}; Con splits "
          f"{sorted(con_fx)} (extension fixtures: {sum(1 for v in con_ext.values() if v)}); "
          f"wrote {', '.join(names)} to {a.state / 'phase1bq'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
