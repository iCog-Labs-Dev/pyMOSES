"""tools/gomea/round25_rt_report.py (server round 25, phase 1bv): the pairs, the CPU ratio and
its bootstrap interval, the deme and linkage facts from events.jsonl, the free checks against
rounds 22 and 24, and the outcome row of section 5 of SERVER-ROUND25-PREREGISTRATION.md (from the
verdicts of the standard phase report). Made-up runs only: no MOSES run."""

import csv
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import phase_report  # noqa: E402
import round25_rt_report as rep  # noqa: E402

PROG = "+(*(2 $1) $2)"
PAIRS = [(d, s) for d in rep.DATASETS for s in rep.SPLITS]
OLD22 = Path("phase1br") / "phase1br-sr-100K" / "runs"
OLD24 = Path("phase1bu") / "phase1bu-sr" / "runs"


def end(requests, generations, linkage_s):
    return {"type": "end", "generations": generations, "ledger": {"requests": requests},
            "timings": {"linkage_s": linkage_s, "variation_s": 1.0}}


def start(deme):
    return {"type": "invocation_start", "deme_id": str(deme)}


def events(linkage_s=1.0):
    """Two demes with evaluations (10 and 4 generations) and one deme without."""
    return [start(1), {"type": "generation", "generation": 0}, end(500, 10, linkage_s),
            start(2), end(300, 4, linkage_s), start(3), end(0, 0, 0.0)]


def summary(ds, arm, split, cpu, **kw):
    s = {"run_id": f"{ds}__{arm}__s{split}", "task": ds, "arm": arm, "seed": split,
         "status": "ok", "n_evals": 100000, "cpu_s": cpu, "wall_s": cpu + 1,
         "ru_maxrss_kb": 1024 * 500, "final_program": PROG, "test_nmse": 1.0,
         "train_nmse": 0.5}
    return {**s, **kw}


def write(run_dir, summ, evs=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summ))
    if evs is not None:
        (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))


def run_dir(res, ds, arm, split):
    return res / rep.RUNS / f"{ds}__{arm}__s{split}"


@pytest.fixture
def res(tmp_path):
    """All 60 pairs: LTB-COLS 1,000 s and RT-COLS 800 s; the old runs of rounds 22 and 24 are
    the same programs with the same evaluations."""
    for ds, s in PAIRS:
        write(run_dir(tmp_path, ds, "LTB-COLS", s), summary(ds, "LTB-COLS", s, 1000.0),
              events(2.0))
        write(run_dir(tmp_path, ds, "RT-COLS", s), summary(ds, "RT-COLS", s, 800.0),
              events(0.01))
        write(tmp_path / OLD22 / f"{ds}__BASE-TLS-RT-100K__s{s}",
              summary(ds, "BASE-TLS-RT-100K", s, 1600.0))
        if s in (81, 86):
            write(tmp_path / OLD24 / f"{ds}__COLS__s{s}", summary(ds, "COLS", s, 1100.0))
    return tmp_path


def edit(path, **kw):
    f = path / "summary.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), **kw}))


def standard(res, verdicts, ratio=0.8, p_holm=1e-6, pairs=60):
    """A made-up standard report: verdict.json and contrasts.csv with the pooled P and S rows."""
    d = res / rep.STANDARD
    d.mkdir(parents=True, exist_ok=True)
    (d / "verdict.json").write_text(json.dumps({f"pooled:{k}": v for k, v in verdicts.items()}))
    with (d / "contrasts.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["problem", "contrast", "family", "ratio", "p_holm",
                                           "pairs", "verdict"])
        w.writeheader()
        for k, v in verdicts.items():
            w.writerow({"problem": "pooled", "contrast": k,
                        "family": "primary" if k == rep.P_NAME else "secondary",
                        "ratio": ratio, "p_holm": p_holm, "pairs": pairs, "verdict": v})


def report(res):
    out = res / "out"
    assert rep.main(["--results", str(res), "--out", str(out)]) == 0
    return json.loads((out / "verdict.json").read_text())


def table(res, name):
    return list(csv.DictReader((res / "out" / f"{name}.csv").open()))


# ---- the spec and the report agree


def test_the_report_reads_the_contrasts_of_the_spec():
    spec = json.loads((REPO / "configs" / "gomea" / "phase1bv" / "spec.json").read_text())
    fam = {f["name"]: f for f in spec["contrast_families"]}
    assert fam["P"]["contrasts"] == [[rep.P_NAME, rep.ARM_A, rep.ARM_B, "cpu_s"]]
    assert [c[0] for c in fam["S"]["contrasts"]] == list(rep.S_NAMES)
    assert fam["S"]["contrasts"][0][3] == "test_nmse"
    assert (rep.ARM_A, rep.ARM_B) == ("RT-COLS", "LTB-COLS")
    m = json.loads((REPO / "configs" / "gomea" / "phase1bv" / "sr.json").read_text())
    assert set(m["arms"]) == set(rep.ARMS) and sorted(m["datasets"]) == list(rep.DATASETS)
    assert tuple(m["splits"]) == rep.SPLITS


# ---- the pairs and the CPU ratio


def test_all_pairs_give_the_pooled_and_dataset_ratio(res):
    standard(res, {rep.P_NAME: "A better", rep.S_NAMES[0]: "tie"})
    v = report(res)
    assert v["runs"] == {"LTB-COLS": 60, "RT-COLS": 60}
    assert v["pairs"] == 60 and v["pairs_with_cpu_ratio"] == 60
    c = v["cpu_ratio"]
    assert set(c) == {"pooled", *rep.DATASETS}
    for k in c:
        assert c[k]["geo_mean"] == pytest.approx(0.8)
        assert c[k]["ci_low"] == pytest.approx(0.8) and c[k]["ci_high"] == pytest.approx(0.8)
    assert c["pooled"]["pairs"] == 60 and c["Air"]["pairs"] == 10
    assert v["bootstrap"] == {"resamples": 10000, "seed": rep.SEED, "level": 0.95}
    rows = table(res, "pairs")
    assert len(rows) == 60 and float(rows[0]["cpu_ratio"]) == pytest.approx(0.8)


def test_a_missing_or_failed_run_gives_no_ratio(res):
    import shutil

    shutil.rmtree(run_dir(res, "Air", "RT-COLS", 81))
    edit(run_dir(res, "Tow", "LTB-COLS", 90), status="timeout", cpu_s=36000.0)
    v = report(res)
    assert v["runs"] == {"LTB-COLS": 60, "RT-COLS": 59}
    assert v["pairs_with_cpu_ratio"] == 58
    assert v["cpu_ratio"]["Air"]["pairs"] == 9 and v["cpu_ratio"]["Tow"]["pairs"] == 9
    assert "Air s81: no CPU ratio (LTB-COLS ok, RT-COLS missing)" in v["notes"]
    assert "Tow s90: no CPU ratio (LTB-COLS timeout, RT-COLS ok)" in v["notes"]
    row = [r for r in table(res, "pairs") if r["dataset"] == "Air" and r["split"] == "81"][0]
    assert row["rt_status"] == "missing" and row["cpu_ratio"] == ""


def test_the_geometric_mean_and_its_interval_with_a_fixed_seed():
    # two pairs: a resample is (a, a), (a, b) or (b, b), so the 2.5 % and 97.5 % quantiles of
    # the mean log ratio are log a and log b
    got = rep.geo_mean_ci([0.5, 2.0])
    assert got["pairs"] == 2 and got["geo_mean"] == pytest.approx(1.0)
    assert (got["ci_low"], got["ci_high"]) == (pytest.approx(0.5), pytest.approx(2.0))
    xs = [0.4, 0.7, 0.8, 0.9, 1.1, 1.3, 0.6, 0.75, 0.95, 1.6]
    a, b = rep.geo_mean_ci(xs), rep.geo_mean_ci(xs)
    assert a == b  # the same seed gives the same interval
    assert a["geo_mean"] == pytest.approx(math.exp(sum(map(math.log, xs)) / len(xs)))
    assert min(xs) < a["ci_low"] < a["geo_mean"] < a["ci_high"] < max(xs)
    assert rep.geo_mean_ci(xs, seed=rep.SEED + 1) != a  # the seed is used
    assert rep.N_BOOT == 10000
    assert rep.geo_mean_ci([]) == {"pairs": 0, "geo_mean": None, "ci_low": None,
                                   "ci_high": None}


# ---- demes, generations, linkage time and peak memory


def test_demes_generations_and_linkage_from_the_end_events(res):
    report(res)
    arms = {(r["dataset"], r["arm"]): r for r in table(res, "arms")}
    assert len(arms) == 14  # pooled and 6 datasets, 2 arms
    ltb, rt = arms["pooled", "LTB-COLS"], arms["pooled", "RT-COLS"]
    assert (int(ltb["runs"]), int(ltb["ok"])) == (60, 60)
    assert float(ltb["median_demes"]) == 2  # the deme without evaluations does not count
    assert float(ltb["median_generations_per_deme"]) == 7  # 10 and 4
    assert float(ltb["mean_generations_per_deme"]) == 7
    assert float(ltb["median_linkage_s"]) == pytest.approx(4.0)  # 2 x 2.0 s
    assert float(ltb["linkage_share"]) == pytest.approx(0.004)
    assert float(rt["median_linkage_s"]) == pytest.approx(0.02)
    assert float(rt["linkage_share"]) == pytest.approx(0.02 / 800)
    assert float(ltb["cpu_h"]) == pytest.approx(60 * 1000 / 3600)
    assert float(ltb["max_peak_mb"]) == pytest.approx(500.0)
    assert float(arms["Tow", "RT-COLS"]["median_cpu_s"]) == pytest.approx(800.0)


def test_only_the_last_attempt_of_a_log_counts(tmp_path):
    d = tmp_path / "run"
    first = [start(1), end(500, 10, 2.0), start(2)]  # stopped in deme 2
    write(d, summary("Air", "LTB-COLS", 81, 1000.0), [*first, *events(3.0)])
    f = rep.run_facts(d)
    assert f["demes"] == 2 and f["generations"] == [10, 4]
    assert f["linkage_s"] == pytest.approx(6.0) and f["linkage_share"] == pytest.approx(0.006)
    # a stop cut the last line; the next attempt wrote its first event on the same line
    text = "".join(json.dumps(e) + "\n" for e in first)[:-20]
    text += "".join(json.dumps(e) + "\n" for e in events(3.0))
    (d / "events.jsonl").write_text(text)
    assert rep.run_facts(d)["demes"] == 2 and rep.run_facts(d)["linkage_s"] == pytest.approx(6.0)
    (d / "events.jsonl").unlink()
    f = rep.run_facts(d)
    assert f["demes"] is None and f["linkage_s"] is None and f["peak_mb"] == pytest.approx(500)


def test_a_run_without_events_is_a_note(res):
    (run_dir(res, "Con", "RT-COLS", 83) / "events.jsonl").unlink()
    v = report(res)
    assert "Con s83: RT-COLS has no events.jsonl" in v["notes"]


# ---- the free checks


def test_the_free_checks_same(res):
    v = report(res)
    f = v["free_check"]
    assert f["r22-rt"]["text"] == "60 same, 0 different, 0 not available"
    assert f["r24-ltb"]["text"] == "12 same, 0 different, 0 not available"
    assert f["r22-rt"]["old_arm"] == "BASE-TLS-RT-100K" and f["r24-ltb"]["old_arm"] == "COLS"
    # the CPU ratio new / old: 800 / 1600 and 1000 / 1100
    assert f["r22-rt"]["cpu_ratio_new_old"]["geo_mean"] == pytest.approx(0.5)
    assert f["r24-ltb"]["cpu_ratio_new_old"]["geo_mean"] == pytest.approx(1000 / 1100)
    assert f["r24-ltb"]["cpu_ratio_new_old"]["pairs"] == 12
    rows = table(res, "free_check")
    assert len(rows) == 72
    assert {r["split"] for r in rows if r["check"] == "r24-ltb"} == {"81", "86"}


def test_the_free_checks_different_and_not_available(res):
    edit(res / OLD22 / "EnC__BASE-TLS-RT-100K__s84", final_program="+($1 $2)")
    edit(res / OLD22 / "EnH__BASE-TLS-RT-100K__s85", n_evals=99999)
    edit(res / OLD22 / "Yac__BASE-TLS-RT-100K__s87", status="error")
    edit(run_dir(res, "Air", "LTB-COLS", 86), n_evals=12, final_program="$1")
    v = report(res)
    f = v["free_check"]
    assert f["r22-rt"]["text"] == "57 same, 2 different, 1 not available"
    assert f["r24-ltb"]["text"] == "11 same, 1 different, 0 not available"
    rows = {(r["check"], r["dataset"], r["split"]): r for r in table(res, "free_check")}
    assert rows["r22-rt", "EnC", "84"]["differs"] == "final_program"
    assert rows["r22-rt", "EnH", "85"]["differs"] == "n_evals"
    assert rows["r22-rt", "Yac", "87"]["state"] == "not available"
    assert rows["r22-rt", "Yac", "87"]["old_status"] == "error"
    assert rows["r24-ltb", "Air", "86"]["differs"] == "n_evals final_program"
    assert "differs" in (res / "out" / "report.md").read_text()


def test_the_free_checks_without_the_old_runs_are_not_available(res):
    import shutil

    shutil.rmtree(res / "phase1br")
    shutil.rmtree(res / "phase1bu")
    v = report(res)
    f = v["free_check"]
    assert f["r22-rt"]["text"] == "0 same, 0 different, 60 not available"
    assert f["r24-ltb"]["text"] == "0 same, 0 different, 12 not available"
    assert f["r22-rt"]["folder_found"] is False
    assert f["r22-rt"]["cpu_ratio_new_old"]["geo_mean"] is None
    assert any(n.startswith("free check r22-rt:") for n in v["notes"])
    assert v["pairs_with_cpu_ratio"] == 60  # the round goes on


# ---- the outcome (section 5)


@pytest.mark.parametrize("p, s, row", [
    ("A better", "tie", 1), ("A better", "A better", 1), ("A better", "A worse", 2),
    ("tie", "tie", 3), ("tie", "A worse", 3), ("tie", "A better", 3), ("tie", None, 3),
    ("A worse", "tie", 4), ("A worse", "A better", 4), ("A worse", None, 4),
])
def test_the_outcome_rows(p, s, row):
    got = rep.outcome(p, s)
    assert got["row"] == row and got["p"] == p and got["s_test"] == s
    assert got["proposal"] == {1: "RT as the FOS of BASE-TLS. The user decides.",
                               2: "Keep LT-B.", 3: "Keep LT-B: no clear CPU gain.",
                               4: "Keep LT-B."}[row]


@pytest.mark.parametrize("p, s", [(None, "tie"), ("A better", None), ("extend", "tie")])
def test_the_outcome_is_not_available_without_the_verdicts(p, s):
    got = rep.outcome(p, s)
    assert got["row"] is None and got["proposal"].startswith("not available")


def test_the_outcome_from_the_standard_report_files(res):
    standard(res, {rep.P_NAME: "A better", rep.S_NAMES[0]: "A worse", rep.S_NAMES[1]: "tie",
                   rep.S_NAMES[2]: "A better"}, ratio=0.7, p_holm=0.001)
    v = report(res)
    assert v["outcome"]["row"] == 2 and v["outcome"]["proposal"] == "Keep LT-B."
    assert v["standard_report"][rep.P_NAME] == {"verdict": "A better", "ratio": 0.7,
                                                "p_holm": 0.001, "pairs": 60}
    assert set(v["standard_report"]) == {rep.P_NAME, *rep.S_NAMES}
    assert "**Outcome: row 2 of section 5.**" in (res / "out" / "report.md").read_text()


def test_without_the_standard_report_the_outcome_is_not_available(res):
    v = report(res)
    assert v["outcome"]["row"] is None and v["standard_report"] == {}
    assert "no standard report verdicts in phase1bv/report-stage1" in v["notes"]


def test_the_real_standard_report_and_this_report_together(res):
    """phase_report.py with the real spec on the made-up runs (RT-COLS 0.8 times the CPU of
    LTB-COLS on all 60 pairs, the same NMSE and program): P "A better", S test "tie", row 1."""
    spec = REPO / "configs" / "gomea" / "phase1bv" / "spec.json"
    out = res / rep.STANDARD
    assert phase_report.main(["--stage", "1", str(spec), str(out),
                              str(res / "phase1bv" / "phase1bv-sr")]) == 0
    v = report(res)
    assert v["standard_report"][rep.P_NAME]["verdict"] == "A better"
    assert v["standard_report"][rep.P_NAME]["ratio"] == pytest.approx(0.8)
    assert v["standard_report"][rep.P_NAME]["pairs"] == 60
    assert v["standard_report"][rep.S_NAMES[0]]["verdict"] == "tie"
    assert v["outcome"]["row"] == 1
    descr = [r for r in csv.DictReader((out / "contrasts.csv").open())
             if r["family"] == "descriptive"]
    assert len(descr) == 24 and {r["problem"] for r in descr} == set(rep.DATASETS)


def test_no_runs_exit_1(tmp_path):
    assert rep.main(["--results", str(tmp_path), "--out", str(tmp_path / "o")]) == 1
    assert not (tmp_path / "o").exists()
