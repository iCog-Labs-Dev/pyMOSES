import csv, glob, json, math, statistics, sys
from pathlib import Path

ROOT = Path("/home/yab/Documents/Projects/iCog/HyperonRelated/MOSES")
sys.path.insert(0, str(ROOT / "pyMoses"))
from benchmarks.gomea.stats import wilcoxon_signed_rank  # noqa: E402

OUT = ROOT / "gomea-results/phase1bn-100k"
BASE = ROOT / "pyMoses-suite-tmp/round20/server/b20c/gomea-results/phase1bp/report-stage1/runs.csv"
DS = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]


def nodes(p):
    return None if p is None else p.count("(") + len(p.replace("(", " ").replace(")", " ").split())


rows = []
for d in DS:
    for sp in range(81, 91):
        f = OUT / f"phase1bn-moses-100k/runs/{d}__MOSES-CPP-100K__s{sp}/summary.json"
        if not f.exists():
            rows.append(dict(dataset=d, split=sp, status="missing"))
            continue
        s = json.loads(f.read_text())
        rows.append(dict(dataset=d, split=sp, status=s.get("status"),
                         test_nmse=s.get("test_nmse"), train_nmse=s.get("train_nmse"),
                         size=nodes(s.get("final_program")), evals=s.get("n_evals"),
                         cpu_s=s.get("cpu_s"), wall_s=s.get("wall_s"),
                         peak_mb=(s["ru_maxrss_kb"] / 1024 if s.get("ru_maxrss_kb") else None),
                         error=s.get("error") or s.get("reason")))
cols = ["dataset", "split", "status", "test_nmse", "train_nmse", "size", "evals", "cpu_s", "peak_mb"]
with open(OUT / "runs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

base = {}
for r in csv.DictReader(open(BASE)):
    if r["arm"] == "BASE-TLS-100K":
        base[(r["dataset"], int(r["split"]))] = r

med = lambda xs: statistics.median(xs) if xs else float("nan")
L = []
ok = [r for r in rows if r["status"] == "ok"]
bad = [r for r in rows if r["status"] != "ok"]
L.append(f"# Phase 1bn-100k: C++ MOSES at 100,000 evaluations (arm MOSES-CPP-100K)\n")
L.append(f"Runs: {len(ok)} ok, {len(bad)} not ok, of {len(rows)}.")
for r in bad:
    L.append(f"- {r['dataset']} s{r['split']}: {r['status']} {r.get('error') or ''}")
L.append("\nNMSE is in percent (x100), as the runner writes it (`test_nmse`, `train_nmse` of the summary).")
L.append("Size: node count of `final_program` (`phase_report._nodes`).\n")
L.append("## Per dataset (medians of the ok runs)\n")
L.append("| Dataset | ok | test NMSE | train NMSE | size | evals | CPU s | peak MB |")
L.append("|---|---|---|---|---|---|---|---|")
for d in DS:
    o = [r for r in ok if r["dataset"] == d]
    g = lambda k: med([r[k] for r in o if r[k] is not None])
    L.append(f"| {d} | {len(o)} | {g('test_nmse'):.2f} | {g('train_nmse'):.2f} | {g('size'):.0f} | "
             f"{g('evals'):.0f} | {g('cpu_s'):.0f} | {g('peak_mb'):.0f} |")


def paired(metric, bkey):
    out = []
    allr, alln, allb = [], 0, 0
    for d in DS + ["pooled"]:
        if d == "pooled":
            r, n, bl = allr, alln, allb
        else:
            r, bl = [], 0
            for x in ok:
                if x["dataset"] != d:
                    continue
                b = base.get((d, x["split"]))
                if not b or b["status"] != "ok":
                    continue
                bv, mv = float(b[bkey]), float(x[metric])
                lr = math.log(bv) - math.log(mv)
                r.append(lr)
                bl += bv < mv
            n = len(r)
            allr += r; alln += n; allb += bl
        p = wilcoxon_signed_rank(r)[1] if r else float("nan")
        out.append(f"| {d} | {n} | {math.exp(med(r)):.3f} | {bl}/{n} | {p:.3g} |")
    return out


L.append("\n## Paired: BASE-TLS-100K / MOSES-CPP-100K, same splits\n")
L.append("Ratio = exp(median log(BASE/MOSES)). Below 1: BASE-TLS lower. "
         "p: Wilcoxon signed-rank on the log ratios (`benchmarks.gomea.stats`, no scipy).\n")
L.append("### Test NMSE\n")
L.append("| Dataset | pairs | ratio | BASE lower | p |")
L.append("|---|---|---|---|---|")
L += paired("test_nmse", "test_nmse")
L.append("\n### Size\n")
L.append("BASE-TLS size is the `size` column of its runs.csv (nodes plus `n_terms` of the per-term fit). "
         "MOSES size is nodes only.\n")
L.append("| Dataset | pairs | ratio | BASE lower | p |")
L.append("|---|---|---|---|---|")
L += paired("size", "size")
(OUT / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
walls = [r["wall_s"] for r in ok if r.get("wall_s")]
print("max wall_s", max(walls) if walls else None, "BASE test median", med([float(b["test_nmse"]) for b in base.values()]))
