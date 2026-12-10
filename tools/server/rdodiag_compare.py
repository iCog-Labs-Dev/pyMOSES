"""Server round 20, the probe (SERVER-ROUND20-PREREGISTRATION.md, "D1"): check that the
diagnostic build D1 (setup.sh step 6c) does not change the search.

    .venv/bin/python tools/server/rdodiag_compare.py RESULT_DIR OUT_JSON \
        --manifest MANIFEST --build-record BUILD_JSON

RESULT_DIR is the result directory of the probe manifest MANIFEST (gp-sb-diag.json). For each
dataset and split of MANIFEST (RV16 F1: the expected pairs come from the manifest, not from the
summaries that exist), the run of the arm SB-LS (the build of step 6b) and the run of the arm
SB-LS-DIAG (the build of step 6c) have the same argv apart from the binary, and the same seed.
The check passes when:

* every expected pair has both summaries, both ok, with the same final program, the same search
  evaluation count (`actual_evals`), the same stdout count (`evaluations`) and the same node
  count, and the D1 run has the counters (`rdo_diag`);
* the D1 binary that MANIFEST names (a relative path is relative to the repository root, as in
  gpgomea_sr_runner.py) has the SHA-256 that BUILD_JSON (server-run/gpgomea-rdodiag-build.json) records, and that
  record says ok.

The report reads no NMSE. OUT_JSON gets one record per expected pair, the binary check, the
counters and `ok`. Exit 0 when the check passes, else 1 (the plan's choice step is then
"failed"; the round goes on).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REF, DIAG = "SB-LS", "SB-LS-DIAG"
SAME = ("final_program", "actual_evals", "evaluations", "final_program_nodes")


def _sha256(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def _summaries(result_dir: Path) -> dict:
    out = {}
    for f in sorted(result_dir.glob("runs/*/summary.json")):
        try:
            s = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out[(s.get("task"), s.get("arm"), s.get("seed"))] = s
    return out


def binary_check(manifest: dict, build_record: Path) -> dict:
    """The D1 binary of the manifest against the build record of setup.sh step 6c."""
    b = Path(manifest["arms"][DIAG]["binary"])
    b = b if b.is_absolute() else REPO / b
    got = _sha256(b)
    try:
        rec = json.loads(build_record.read_text())
    except (OSError, ValueError):
        rec = {}
    want = rec.get("binary_sha256")
    return {"binary": str(b), "binary_sha256": got, "record": str(build_record),
            "record_ok": rec.get("ok") is True, "record_binary_sha256": want,
            "ok": rec.get("ok") is True and got is not None and got == want}


def compare(result_dir: Path, manifest: dict, build_record: Path) -> dict:
    if set(manifest["arms"]) != {REF, DIAG}:
        raise ValueError(f"the manifest must have the arms {REF} and {DIAG}")
    runs = _summaries(result_dir)
    tasks = []
    for t in manifest["datasets"]:
        for seed in manifest["splits"]:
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
    binary = binary_check(manifest, build_record)
    return {"result_dir": str(result_dir), "tasks": tasks, "binary": binary,
            "ok": bool(tasks) and all(r["ok"] for r in tasks) and binary["ok"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir")
    ap.add_argument("out_json")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--build-record", required=True)
    a = ap.parse_args(argv)
    manifest = json.loads(Path(a.manifest).read_text())
    rec = compare(Path(a.result_dir), manifest, Path(a.build_record))
    out = Path(a.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    os.replace(tmp, out)
    print(json.dumps({"ok": rec["ok"], "binary_ok": rec["binary"]["ok"],
                      "tasks": [(r["task"], r["seed"], r["ok"]) for r in rec["tasks"]]}))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
