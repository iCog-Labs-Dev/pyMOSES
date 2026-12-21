"""tools/gomea/round24_columns_report.py (server round 24, phase 1bu): the identity check of
each pair, the decision rule of section 6 of SERVER-ROUND24-PREREGISTRATION.md, the counters,
the free check against round 23, and no NMSE in any output. Made-up runs only: no MOSES run."""

import copy
import csv
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import round24_columns_report as rep  # noqa: E402

PROG = "+(*(2 $1) $2)"
CE = {"inputs_continuous": True, "calls": 1000, "columns": 990, "fallback": 10,
      "causes": {"div_zero": 7, "log": 3, "rand": 0}}
PAIRS = [(d, s) for d in rep.DATASETS for s in rep.SPLITS]


def generation(i, improved=True, **kw):
    return {"type": "generation", "generation": i, "best_improved": improved,
            "best_raw": -10.0 / (i + 1), "best_complexity": 4 + i, "linkage_s": 0.1 * i,
            "variation_s": 0.2 * i, "stats": {"evaluated": 100 * i}, **kw}


def events():
    return [{"type": "invocation_start", "deme_id": "1"}, generation(0), generation(1, False),
            {"type": "end"}, {"type": "invocation_start", "deme_id": "2"}, generation(0),
            generation(1), {"type": "end"}]


def write(run_dir, summary, evs):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary))
    if evs is not None:
        (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))


def summary(ds, arm, split, cpu, **kw):
    s = {"run_id": f"{ds}__{arm}__s{split}", "task": ds, "arm": arm, "seed": split,
         "status": "ok", "error": None, "exit_code": 0, "n_evals": 100000, "cpu_s": cpu,
         "wall_s": cpu + 1, "ru_maxrss_kb": 1024 * 500, "final_program": PROG,
         "test_nmse": 0.123456789, "train_nmse": 0.987654321,
         "anytime": [{"train_nmse": 0.5555}]}
    return {**s, **kw}


@pytest.fixture
def res(tmp_path):
    """All 12 pairs identical, with a CPU ratio of 0.6; the clock times of the events differ."""
    for ds, s in PAIRS:
        write(tmp_path / rep.RUNS / f"{ds}__ROWS__s{s}", summary(ds, "ROWS", s, 1000.0), events())
        evs = [{**e, "linkage_s": 9.0, "variation_s": 8.0} if e["type"] == "generation" else e
               for e in events()]
        write(tmp_path / rep.RUNS / f"{ds}__COLS__s{s}",
              summary(ds, "COLS", s, 600.0, contin_eval=CE), [*evs, {"type": "contin_eval", **CE}])
    return tmp_path


def run_dir(res, ds, arm, split):
    return res / rep.RUNS / f"{ds}__{arm}__s{split}"


def edit(res, ds, arm, split, **kw):
    f = run_dir(res, ds, arm, split) / "summary.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), **kw}))


def report(res):
    out = res / "out"
    assert rep.main(["--results", str(res), "--out", str(out)]) == 0
    return json.loads((out / "verdict.json").read_text())


def table(res, name):
    return list(csv.DictReader((res / "out" / f"{name}.csv").open()))


# ---- the decision rule


def test_all_identical_and_faster_proposes_columns(res):
    v = report(res)
    assert v["decision"] == "propose columns" and v["propose_columns"] is True
    assert (v["pairs"], v["identical"], v["different"], v["incomplete"]) == (12, 12, 0, 0)
    assert v["pooled_cpu_ratio"] == pytest.approx(0.6)
    assert v["pairs_not_identical"] == [] and v["ignored_event_fields"] == ["linkage_s",
                                                                            "variation_s"]
    assert "The user decides" in v["text"]


def ratios(**per_ds):
    return {(d, s): per_ds.get(d, 0.6) for d, s in PAIRS}


def test_the_pooled_limit_is_inclusive_and_geometric():
    same = ["identical"] * 12
    assert rep.POOLED_MAX == 0.80 and rep.DATASET_MAX == 1.00
    just = rep.decide(same, dict.fromkeys(PAIRS, 0.79999))
    assert just["decision"] == "propose columns"
    d = rep.decide(same, dict.fromkeys(PAIRS, 0.81))
    assert d["decision"] == "CPU limit not met" and d["propose_columns"] is False
    # 6 x 0.4 and 6 x 1.6 on the two splits: the geometric mean is 0.8, the arithmetic one 1.0
    mixed = {(d, s): 0.4 if s == 81 else 1.6 for d, s in PAIRS}
    got = rep.decide(same, mixed)
    assert got["pooled_cpu_ratio"] == pytest.approx(math.sqrt(0.4 * 1.6))
    assert got["dataset_cpu_ratio"]["Air"] == pytest.approx(1.0)


def test_one_slow_dataset_stops_the_proposal():
    d = rep.decide(["identical"] * 12, ratios(Yac=1.01))
    assert d["pooled_cpu_ratio"] < 0.8 and d["datasets_above"] == ["Yac"]
    assert d["decision"] == "CPU limit not met" and "Yac" in d["text"]
    assert rep.decide(["identical"] * 12, ratios(Yac=1.0))["decision"] == "propose columns"


def test_a_difference_goes_before_an_incomplete_pair_and_the_cpu():
    states = ["different", "incomplete", *["identical"] * 10]
    d = rep.decide(states, ratios())
    assert d["decision"] == "identity failure" and "The option stays off" in d["text"]
    d = rep.decide(["incomplete", *["identical"] * 11], ratios())
    assert d["decision"] == "incomplete" and d["propose_columns"] is False
    # an identical pair without a CPU time cannot give the pooled value over 12 pairs
    d = rep.decide(["identical"] * 12, {**ratios(), ("Air", 81): None})
    assert d["decision"] == "incomplete"


# ---- the identity check


@pytest.mark.parametrize(("change", "names"), [
    ({"n_evals": 99999}, "n_evals"), ({"final_program": "+(*(2 $1) $3)"}, "final_program"),
    ({"status": "timeout"}, "status (ROWS ok, COLS timeout)")])
def test_a_different_summary_is_an_identity_failure(res, change, names):
    edit(res, "Tow", "COLS", 86, **change)
    v = report(res)
    assert v["decision"] == "identity failure" and v["different"] == 1
    assert v["pairs_not_identical"] == [f"Tow s86: different: {names}"]


def _value(e):
    e["best_raw"] = math.nextafter(e["best_raw"], 0.0)


def _nested(e):
    e["stats"]["evaluated"] += 1


def _zero(e):
    e["best_raw"] = -0.0


@pytest.mark.parametrize(("change", "field"), [(_value, "best_raw"), (_nested, "stats"),
                                               (_zero, "best_raw")])
def test_one_different_event_value_is_found_and_only_its_field_is_named(res, change, field):
    a, b = events(), events()
    if change is _zero:
        a[5]["best_raw"] = 0.0
    change(b[5])
    write(run_dir(res, "Air", "ROWS", 81), summary("Air", "ROWS", 81, 1000.0), a)
    write(run_dir(res, "Air", "COLS", 81), summary("Air", "COLS", 81, 600.0), b)
    v = report(res)
    assert v["pairs_not_identical"] == [f"Air s81: different: best_improved event 2: {field}"]


def test_a_new_event_field_counts_as_a_difference():
    a, b = generation(0), {**generation(0), "wall_s": 3.0}
    assert rep.compare_events([a], [b]) == "best_improved event 1: wall_s"
    assert rep.compare_events([a], [a, a]) == "number of best_improved events (1 and 2)"
    nan = generation(0, best_raw=math.nan)
    assert rep.compare_events([nan], [copy.deepcopy(nan)]) is None


def test_events_that_did_not_improve_the_best_do_not_count(res):
    evs = events()
    evs[2]["best_raw"] = -77.0
    write(run_dir(res, "Air", "COLS", 81), summary("Air", "COLS", 81, 600.0), evs)
    assert report(res)["identical"] == 12


@pytest.mark.parametrize("case", ["no summary", "no log", "empty log", "both timeout", "cut log"])
def test_an_incomplete_pair(res, case):
    d = run_dir(res, "Con", "COLS", 81)
    if case == "no summary":
        (d / "summary.json").unlink()
    elif case == "no log":
        (d / "events.jsonl").unlink()
    elif case == "empty log":
        (d / "events.jsonl").write_text("")
    elif case == "cut log":
        with (d / "events.jsonl").open("a") as fh:
            fh.write('{"best_improved": tr')
    else:
        edit(res, "Con", "COLS", 81, status="timeout")
        edit(res, "Con", "ROWS", 81, status="timeout")
    v = report(res)
    assert (v["identical"], v["different"], v["incomplete"]) == (11, 0, 1)
    assert v["decision"] == "incomplete" and v["pairs_not_identical"][0].startswith("Con s81: ")


@pytest.mark.parametrize("cut", ["", '{"best_improved": true, "stats": {"eval'])
def test_only_the_last_attempt_of_a_run_counts(res, cut):
    """A stopped run starts again and appends to its log; its stop can cut a line."""
    f = run_dir(res, "EnC", "ROWS", 81) / "events.jsonl"
    first = "".join(json.dumps(e) + "\n" for e in events()[:6])
    f.write_text(first + cut + f.read_text())
    got = rep.improved_events(f)
    assert (got["attempts"], got["cut"], len(got["events"])) == (2, 0, 3)
    v = report(res)
    assert v["identical"] == 12
    assert "EnC s81: ROWS started 2 times; the last one counts" in v["notes"]


# ---- the secondary results


def test_the_tables(res):
    edit(res, "Yac", "COLS", 86, cpu_s=800.0, ru_maxrss_kb=1024 * 700)
    v = report(res)
    ds = {r["dataset"]: r for r in table(res, "per_dataset")}
    assert float(ds["Yac"]["mean_cpu_ratio"]) == pytest.approx(0.7)
    assert float(ds["Yac"]["cols_max_peak_mb"]) == 700 and float(
        ds["Yac"]["rows_max_peak_mb"]) == 500
    assert v["dataset_cpu_ratio"]["Yac"] == pytest.approx(0.7)
    c = {r["dataset"]: r for r in table(res, "counters")}["Air"]
    assert (c["runs"], c["calls"], c["columns"], c["fallback"]) == ("2", "2000", "1980", "20")
    assert float(c["fallback_share"]) == pytest.approx(0.01)
    assert [(r["cause"], r["fallbacks"]) for r in table(res, "causes") if r["dataset"] == "Air"] \
        == [("div_zero", "14"), ("log", "6")]
    assert len(table(res, "pairs")) == 12


def test_notes_on_the_counters(res):
    edit(res, "Air", "COLS", 81, contin_eval=None)
    edit(res, "Con", "COLS", 81, contin_eval={**CE, "inputs_continuous": False})
    edit(res, "Tow", "ROWS", 81, contin_eval=CE)
    notes = " | ".join(report(res)["notes"])
    assert "Air s81: COLS has no contin_eval counters" in notes
    assert "Con s81: not all inputs are continuous, so COLS used rows" in notes
    assert "Tow s81: ROWS has contin_eval counters" in notes


# ---- the free check against round 23


def test_the_free_check_is_skipped_without_round_23(res):
    assert report(res)["free_check"].startswith("skipped: phase1bt/phase1bt-sr/runs is not in")
    assert table(res, "free_check") == []


def test_the_free_check_against_round_23(res):
    for ds, s in PAIRS[:-1]:
        write(res / rep.RUNS_R23 / f"{ds}__PROF-SPY__s{s}", summary(ds, "PROF-SPY", s, 1.0), None)
    f = res / rep.RUNS_R23 / "Air__PROF-SPY__s81" / "summary.json"
    f.write_text(json.dumps(summary("Air", "PROF-SPY", 81, 1.0, n_evals=5)))
    v = report(res)
    assert v["free_check"] == "10 same, 1 different, 1 not available"
    assert table(res, "free_check")[0] == {"dataset": "Air", "split": "81", "state": "different",
                                           "differs": "n_evals"}
    assert v["decision"] == "propose columns"  # the free check does not change the decision


# ---- no NMSE


def test_no_output_has_an_nmse_or_a_score(res, capsys):
    edit(res, "Tow", "COLS", 86, final_program="$1")
    report(res)
    texts = [capsys.readouterr().out, *(f.read_text() for f in (res / "out").iterdir())]
    assert len(texts) == 8  # five tables, report.md, verdict.json and the printed text
    for t in texts:
        assert "nmse" not in t.lower()
        for value in ("0.123456789", "0.987654321", "0.5555", "-10.0", "-5.0"):
            assert value not in t
    assert not any("nmse" in k for k in rep.SUMMARY_KEYS)
    assert set(rep.load_summary(run_dir(res, "Air", "COLS", 81))) == set(rep.SUMMARY_KEYS)


def test_no_runs_is_an_error(tmp_path, capsys):
    assert rep.main(["--results", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert "no ROWS and no COLS runs" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_report_and_the_manifest_name_the_same_pairs():
    m = json.loads((REPO / "configs/gomea/phase1bu/sr.json").read_text())
    assert tuple(m["datasets"]) == rep.DATASETS and tuple(m["splits"]) == rep.SPLITS
    assert list(m["arms"]) == ["ROWS", "COLS"]
    assert str(rep.RUNS) == f"phase1bu/{m['name']}/runs"
