"""Server round 20 (`SERVER-ROUND20-PREREGISTRATION.md`): smoke-run the GP-GOMEA build with the
exact evaluation limit (the patch of Phase 1bn, amendment A1:
`docs/gomea/phase1bn-results/GPGOMEA-EVALLIMIT.md`) on a tiny problem, check that the search
stops exactly at its limit, and compare the output with the local machine's patched binary
(tools/server/gpgomea_evallimit_smoke_expected.json).

    python3 tools/server/gpgomea_evallimit_smoke.py GPGOMEA DATASETS_DIR [--out JSON]
    python3 tools/server/gpgomea_evallimit_smoke.py GPGOMEA DATASETS_DIR --write-expected

The problem: Yac split 1 (train.dat, test.dat), seed 7, the GP-GOMEA setting of round 20
(linear scaling, +_*_p/, ERC, GOMEA, initial height 4, IMS 4_1, population 64) with
`--evaluations 5000 --generations -1`.

* `search_evals`: the evaluations of the last row of `stats_generations.txt`;
  `stdout_evals`: the "Evaluations:" line (one more: the "Train fit" line evaluates the final
  solution once more).
* `exact`: `search_evals` is 5000 and `stdout_evals` is 5001.
* `matches_local`: the SHA-256 of the output (stdout without the data paths and the running
  time, plus the rows of `stats_generations.txt` without the time column) equals the local one.
  A difference is a warning only (another toolchain can change the arithmetic), as in
  `gpgomea_smoke.py`.

The report keeps no fitness value of the run. Exit code 0 when the binary ran and `exact` holds.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED = Path(__file__).resolve().parent / "gpgomea_evallimit_smoke_expected.json"
LIMIT = 5000
ARGS = ["--seed", "7", "--parallel", "1", "--linearscaling", "--functions", "+_*_p/",
        "--erc", "--gomea", "--initmaxtreeheight", "4", "--ims", "4_1", "--popsize", "64",
        "--evaluations", str(LIMIT), "--generations", "-1"]


def file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _stats_rows(text: str) -> list[list[str]]:
    """The rows of `stats_generations.txt` after its last header, without the time column."""
    lines = text.splitlines()
    start = 0
    for i, ln in enumerate(lines):
        if ln.startswith("gen\t"):
            start = i + 1
    rows = []
    for ln in lines[start:]:
        f = ln.split("\t")
        if len(f) == 6:
            rows.append([f[0], *f[2:]])
    return rows


def run(binary: str, ddir: Path) -> dict:
    sdir = ddir / "Yac" / "splits" / "s1"
    argv = [str(Path(binary).absolute()), "--prob", "symbreg",
            "--train", str((sdir / "train.dat").absolute()),
            "--test", str((sdir / "test.dat").absolute()), *ARGS]
    with tempfile.TemporaryDirectory() as tmp:  # GP-GOMEA writes its files to its cwd
        try:
            p = subprocess.run(argv, cwd=tmp, capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"ok": False, "exact": False, "error": f"{type(exc).__name__}: {exc}"}
        stats = Path(tmp, "stats_generations.txt")
        rows = _stats_rows(stats.read_text()) if stats.exists() else []
    keep = [ln for ln in p.stdout.splitlines()
            if not ln.startswith(("# train:", "# test:", "Running time:"))]
    ev = next((ln for ln in keep if ln.startswith("Evaluations:")), None)
    stdout_evals = int(ev.split()[-1]) if ev else None
    search_evals = int(rows[-1][1]) if rows else None
    text = "\n".join(keep) + "\n" + "\n".join("\t".join(r) for r in rows) + "\n"
    return {
        "ok": p.returncode == 0 and ev is not None,
        "rc": p.returncode,
        "stderr_tail": p.stderr[-500:],
        "search_evals": search_evals,
        "stdout_evals": stdout_evals,
        "exact": search_evals == LIMIT and stdout_evals == LIMIT + 1,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "binary_sha256": file_sha256(binary),
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("gpgomea")
    ap.add_argument("datasets_dir")
    ap.add_argument("--out")
    ap.add_argument("--write-expected", action="store_true")
    a = ap.parse_args()
    res = run(a.gpgomea, Path(a.datasets_dir))
    if a.write_expected:
        if not (res["ok"] and res["exact"]):
            print(json.dumps(res, indent=1), file=sys.stderr)
            return 1
        EXPECTED.write_text(json.dumps(
            {"note": "output of the local machine's patched binary (gpgomea_evallimit_smoke.py)",
             "args": ARGS, **{f: res[f] for f in ("sha256", "search_evals", "stdout_evals",
                                                  "binary_sha256")}}, indent=1) + "\n")
        print(f"wrote {EXPECTED}")
        return 0
    exp = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    res["matches_local"] = bool(exp) and res.get("sha256") == exp.get("sha256")
    res["local_binary_sha256"] = exp.get("binary_sha256")
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if res["ok"] and res["exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
