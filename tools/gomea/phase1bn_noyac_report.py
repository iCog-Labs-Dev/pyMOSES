"""Phase 1bn without Yacht: families F1-F6 and the medians, with Yac removed from every comparison.

Why: 8 of the 10 GPG-NOLS-1000S runs on Yacht went above the 4,096 MB limit (std::bad_alloc). The
user chose to remove Yacht from every comparison (2026-12-02): "Just write the findings excluding
the Yacth from every run so it's a fair comparison for all." This is a decision after the results,
not a pre-registered rule. The pre-registered outputs (phase1bn-results/ and phase1bn-results/a2/)
stay unchanged.

The script reuses the phase's own report code (phase1bn_report.py for F1-F2, phase1bn_a2_report.py
for F3-F6). First it checks that, with Yacht kept, it reproduces the committed contrasts.csv files.
Then it sets the dataset lists of both modules to the 6 datasets without Yacht: the per-dataset
families use Holm over 6, and the pooled families use the 5 datasets without Dow and Yacht.

Usage (from the repository root, with the input paths of tools/gomea/run_phase1bn_a2.sh):
  python tools/gomea/phase1bn_noyac_report.py docs/gomea/phase1bn-results/a2-noyac \
      --gpgomea ... --gpgomea-ls ... --moses ... --base-tls ... --gpgomea-1000s ... \
      --partb-gpgomea ... --partb-datasets ... --moses-1000s ...
"""
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1bn_a2_report as a2  # noqa: E402
import phase1bn_report as a1  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "docs" / "gomea" / "phase1bn-results"
POOL_WITH = "pooled6 (no Dow)"
POOL_WITHOUT = "pooled5 (no Dow, no Yac)"


def _check(rows: list[dict], committed: Path) -> None:
    ref = list(csv.DictReader(committed.open()))
    assert len(rows) == len(ref), (committed, len(rows), len(ref))
    for r, k in zip(rows, ref):
        assert (r["contrast"], r["problem"], r["verdict"]) == (k["contrast"], k["problem"],
                                                               k["verdict"]), (r, k)
        assert r["pairs"] == int(k["pairs"]), (r, k)
        if math.isfinite(r["ratio"]):
            assert abs(r["ratio"] - float(k["ratio"])) < 1e-9, (r, k)


def _set_datasets(datasets: tuple[str, ...]) -> None:
    no_dow = tuple(d for d in datasets if d != "Dow")
    a1.DATASETS, a1.NO_DOW = datasets, no_dow
    a2.DATASETS, a2.NO_DOW = datasets, no_dow


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    ap = a2.argparse.ArgumentParser()
    for k in ("--gpgomea", "--gpgomea-ls", "--moses", "--base-tls", "--gpgomea-1000s",
              "--partb-gpgomea", "--partb-datasets", "--moses-1000s"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv[1:])
    runs, _rows = a2.load(a)

    # 1. with Yacht: the committed results must come back
    _check(a1.contrasts(runs), RESULTS / "contrasts.csv")
    _check(a2.contrasts(runs), RESULTS / "a2" / "contrasts.csv")

    # 2. without Yacht
    _set_datasets(tuple(d for d in a1.DATASETS if d != "Yac"))
    con = []
    for r in a1.contrasts(runs):
        con.append({**r, "budget": "20K"})
    con += a2.contrasts(runs)
    for r in con:
        if r["problem"] in (POOL_WITH, "pooled"):
            r["problem"] = POOL_WITHOUT
    assert all("Yac" != r["problem"] for r in con)
    med = a2.medians(runs)
    for m in med:
        m["dataset"] = {"pooled6": "pooled5", "pooled7": "pooled6"}.get(m["dataset"], m["dataset"])
    assert all(m["dataset"] != "Yac" for m in med)

    out.mkdir(parents=True, exist_ok=True)
    a1._write_csv(out / "contrasts.csv", con, a2.CONTRAST_FIELDS)
    a1._write_csv(out / "medians.csv", med, a2.MEDIAN_FIELDS)
    print(f"phase1bn without Yacht: {len(con)} contrasts, {len(med)} median rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
