"""Server round 20, the probe (SERVER-ROUND20-PREREGISTRATION.md, "D1"): check that the
diagnostic build D1 (setup.sh step 6c) does not change the search.

    .venv/bin/python tools/server/rdodiag_compare.py RESULT_DIR OUT_JSON

RESULT_DIR is the result directory of the probe manifest gp-sb-diag.json. For each task, the run
of the arm SB-LS (the build of step 6b) and the run of the arm SB-LS-DIAG (the build of step 6c)
have the same argv apart from the binary, and the same seed. The check passes when, for every
task, both runs are ok and have the same final program, the same search evaluation count
(`actual_evals`), the same stdout count (`evaluations`) and the same node count, and the D1 run
has the counters (`rdo_diag`). The report reads no NMSE. OUT_JSON gets one record per task, the counters and `ok`. Exit 0 when the
check passes, else 1 (the plan's choice step is then "failed"; the round goes on).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REF, DIAG = "SB-LS", "SB-LS-DIAG"
SAME = ("final_program", "actual_evals", "evaluations", "final_program_nodes")


def _summaries(result_dir: Path) -> dict:
    out = {}
    for f in sorted(result_dir.glob("runs/*/summary.json")):
        try:
            s = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out[(s.get("task"), s.get("arm"), s.get("seed"))] = s
    return out


def compare(result_dir: Path) -> dict:
    runs = _summaries(result_dir)
    keys = sorted({(t, seed) for t, a, seed in runs if a in (REF, DIAG)}, key=str)
    tasks = []
    for t, seed in keys:
        ref, diag = runs.get((t, REF, seed)), runs.get((t, DIAG, seed))
        rec = {"task": t, "seed": seed,
               "ref_status": ref.get("status") if ref else "missing",
               "diag_status": diag.get("status") if diag else "missing"}
        ok = bool(ref and diag and ref.get("status") == diag.get("status") == "ok")
        for k in SAME:
            same = bool(ref and diag and ref.get(k) is not None and ref.get(k) == diag.get(k))
            rec[f"same_{k}"] = same
            ok = ok and same
        rec["rdo_diag"] = diag.get("rdo_diag") if diag else None
        ok = ok and isinstance(rec["rdo_diag"], dict)
        rec["ok"] = ok
        tasks.append(rec)
    return {"result_dir": str(result_dir), "tasks": tasks,
            "ok": bool(tasks) and all(r["ok"] for r in tasks)}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    rec = compare(Path(argv[0]))
    out = Path(argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, out)
    print(json.dumps({"ok": rec["ok"], "tasks": [(r["task"], r["ok"]) for r in rec["tasks"]]}))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
