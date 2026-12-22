"""tools/gomea/round26_memo_report.py (server round 26, phase 1bw): the identity check of each
pair (all events and summary fields except the times, the paths and the "reduct_memo" event and
field), the decision rule of section 6 of SERVER-ROUND26-PREREGISTRATION.md, the memo
counters, the peak memory, the free checks against rounds 24 and 25, and no NMSE in any output.
Made-up runs only: no MOSES run."""

import csv
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import round26_memo_report as rep  # noqa: E402

OFF, ON = rep.ARM_OFF, rep.ARM_ON
PROG = "+(*(2 $1) $2)"
CE = {"inputs_continuous": True, "calls": 1000, "columns": 990, "fallback": 10,
      "causes": {"div_zero": 7, "log": 3}}
RM = {"capacity": 2000, "entries": 300, "hits": 800, "misses": 150, "no_key": 30,
      "not_root": 20, "not_stored": 5, "evictions": 0, "key_s": 0.5}
PAIRS = [(d, s) for d in rep.DATASETS for s in rep.SPLITS]
SECRETS = ("0.123456789", "0.987654321", "0.5555", "-12.345", "-6.789")  # NMSEs and scores


def generation(i, clock, improved=True):
    return {"type": "generation", "generation": i, "best_improved": improved,
            "best_raw": -12.345 / (i + 1), "best_complexity": 4 + i, "linkage_s": 0.1 * clock,
            "variation_s": 0.2 * clock, "stats": {"evaluated": 100 * i},
            "ledger": {"requests": 10 * i}}


def deme(i, arm, clock):
    return [{"type": "invocation_start", "deme_id": str(i), "max_evals": 100000 - i,
             "max_time": 2147483647 - clock * i,
             "params": {"fos": "lt-b", "telemetry_path": f"/r/x__{arm}__s81/events.jsonl"}},
            {"type": "init", "n": 10, "genotypes_sha256": "abc"},
            generation(0, clock), generation(1, clock, improved=False),
            {"type": "end", "best": {"raw": -6.789, "complexity": 4}, "generations": 2,
             "timings": {"eval_s": clock, "total_s": 2 * clock}}]


def events(arm, clock=None, memo=None):
    """A log of two demes; MEMO-ON ends with the "reduct_memo" event."""
    clock = (1.0 if arm == OFF else 2.0) if clock is None else clock
    memo = (arm == ON) if memo is None else memo
    return [*deme(1, arm, clock), *deme(2, arm, clock), {"type": "contin_eval", **CE},
            *([{"type": "reduct_memo", **RM}] if memo else [])]


def write(run_dir, summary, evs):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary))
    if evs is not None:
        (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))


def summary(ds, arm, split, cpu, **kw):
    s = {"run_id": f"{ds}__{arm}__s{split}", "task": ds, "arm": arm, "seed": split,
         "status": "ok", "error": None, "exit_code": 0, "n_evals": 100000, "cpu_s": cpu,
         "wall_s": cpu + 1, "ru_maxrss_kb": 1024 * 500, "final_program": PROG,
         "argv": ["python", "-i", f"/r/{ds}__{arm}__s{split}/train.csv", "--reduct-memo",
                  "on" if arm == ON else "off"],
         "test_nmse": 0.123456789, "train_nmse": 0.987654321,
         "anytime": [{"best_train_nmse": 0.5555, "evals": 1000}], "contin_eval": CE,
         "demes": {"count": 2, "requests": [10, 20]}}
    if arm == ON:
        s["reduct_memo"] = RM
    return {**s, **kw}


@pytest.fixture
def res(tmp_path):
    """All 12 pairs identical, with a CPU ratio of 0.7. The times, the paths, the names of the
    arms and the memo counters differ."""
    for ds, s in PAIRS:
        write(run_dir(tmp_path, ds, OFF, s), summary(ds, OFF, s, 1000.0), events(OFF))
        write(run_dir(tmp_path, ds, ON, s), summary(ds, ON, s, 700.0), events(ON))
    return tmp_path


def run_dir(res, ds, arm, split):
    return res / rep.RUNS / f"{ds}__{arm}__s{split}"


def edit(res, ds, which, split, **kw):
    f = run_dir(res, ds, which, split) / "summary.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), **kw}))


def report(res):
    out = res / "out"
    assert rep.main(["--results", str(res), "--out", str(out)]) == 0
    return json.loads((out / "verdict.json").read_text())


def table(res, name):
    return list(csv.DictReader((res / "out" / f"{name}.csv").open()))


# ---- the identity check


def test_all_identical_and_faster_proposes_on(res):
    v = report(res)
    assert v["decision"] == "propose on" and v["propose_on"] is True
    assert (v["pairs"], v["identical"], v["different"], v["incomplete"]) == (12, 12, 0, 0)
    assert v["pooled_cpu_ratio"] == pytest.approx(0.7)
    assert v["pairs_not_identical"] == [] and "The user decides" in v["text"]
    assert v["ignored_summary_fields"] == ["cpu_s", "wall_s", "argv", "run_id", "arm",
                                           "ru_maxrss_kb", "reduct_memo"]
    assert v["ignored_event_types"] == ["reduct_memo"]
    assert v["ignored_event_fields"] == ["linkage_s", "variation_s", "timings", "max_time",
                                         "telemetry_path"]
    assert {r["events"] for r in table(res, "pairs")} == {"11"}  # without "reduct_memo"


def test_the_reduct_memo_event_and_field_are_ignored(res):
    """Other counters, the event in both logs, or in no log: the pair stays identical."""
    other = {**RM, "hits": 1, "entries": 7}
    write(run_dir(res, "Air", ON, 81), summary("Air", ON, 81, 700.0, reduct_memo=other),
          [*events(ON, memo=False), {"type": "reduct_memo", **other}])
    write(run_dir(res, "Air", OFF, 86), summary("Air", OFF, 86, 1000.0, reduct_memo=RM),
          events(OFF, memo=True))
    bare = {k: v for k, v in summary("Con", ON, 81, 700.0).items() if k != "reduct_memo"}
    write(run_dir(res, "Con", ON, 81), bare, events(ON, memo=False))
    v = report(res)
    assert v["identical"] == 12 and v["decision"] == "propose on"
    notes = " | ".join(v["notes"])
    assert "Air s86: MEMO-OFF has reduct_memo counters (the memo was on)" in notes
    assert "Con s81: MEMO-ON has no reduct_memo counters" in notes


def test_the_strip_reaches_every_depth():
    ev = {"a": 1, "timings": {"x": 1}, "params": {"telemetry_path": "/p", "fos": "rt"},
          "list": [{"linkage_s": 3, "b": 2}], "max_time": 5}
    assert rep.strip(ev) == {"a": 1, "params": {"fos": "rt"}, "list": [{"b": 2}]}


def _value(e):
    e["best_raw"] = math.nextafter(e["best_raw"], 0.0)


def _nested(e):
    e["stats"]["evaluated"] += 1


def _new_field(e):
    e["wall_s"] = 3.0


@pytest.mark.parametrize(("change", "field"), [(_value, "best_raw"), (_nested, "stats"),
                                               (_new_field, "wall_s")])
def test_one_different_event_is_found_and_only_its_field_is_named(res, change, field):
    evs = events(ON)
    change(evs[7])  # the first generation of deme 2
    write(run_dir(res, "Air", ON, 81), summary("Air", ON, 81, 700.0), evs)
    v = report(res)
    assert v["decision"] == "identity failure" and v["different"] == 1
    assert v["pairs_not_identical"] == [f"Air s81: different: event 8 (generation): {field}"]
    assert "The option stays off" in v["text"]


def test_events_that_did_not_improve_the_best_count_too(res):
    """Unlike round 24, every event counts, not only the best_improved ones."""
    evs = events(ON)
    evs[3]["best_raw"] = -77.0  # generation 1 of deme 1: best_improved false
    write(run_dir(res, "EnC", ON, 86), summary("EnC", ON, 86, 700.0), evs)
    assert report(res)["pairs_not_identical"] == [
        "EnC s86: different: event 4 (generation): best_raw"]


def test_a_missing_or_extra_event_is_a_difference(res):
    evs = events(ON)
    del evs[1]
    assert rep.compare_events(events(OFF)[:3], events(OFF)[:2]) == "number of events (3 and 2)"
    write(run_dir(res, "Tow", ON, 81), summary("Tow", ON, 81, 700.0), evs)
    (got,) = report(res)["pairs_not_identical"]
    assert got.startswith("Tow s81: different: event 2 (init): ") and ", type" in got


def test_a_time_or_path_field_that_is_not_in_the_list_counts():
    """The lists are fixed: another clock field is a difference, and the report names it."""
    a, b = events(OFF), events(OFF)
    b[0]["elapsed_s"] = 1.0
    assert rep.compare_events([rep.strip(e) for e in a], [rep.strip(e) for e in b]) \
        == "event 1 (invocation_start): elapsed_s"


@pytest.mark.parametrize(("change", "names"), [
    ({"n_evals": 99999}, "summary: n_evals"),
    ({"final_program": "+(*(2 $1) $3)"}, "summary: final_program"),
    ({"demes": {"count": 3, "requests": [10, 20]}}, "summary: demes"),
    ({"contin_eval": {**CE, "fallback": 11}}, "summary: contin_eval"),
    ({"new_field": 1}, "summary: new_field"),
    ({"status": "timeout"}, "status (MEMO-OFF ok, MEMO-ON timeout)")])
def test_a_different_summary_field_is_an_identity_failure(res, change, names):
    edit(res, "Tow", ON, 86, **change)
    v = report(res)
    assert v["decision"] == "identity failure" and v["different"] == 1
    assert v["pairs_not_identical"] == [f"Tow s86: different: {names}"]


def test_a_different_nmse_is_named_but_its_value_is_not_printed(res, capsys):
    edit(res, "Yac", ON, 81, test_nmse=0.4242424242)
    v = report(res)
    assert v["pairs_not_identical"] == ["Yac s81: different: summary: test_nmse"]
    texts = [capsys.readouterr().out, *(f.read_text() for f in (res / "out").iterdir())]
    for t in texts:
        for value in (*SECRETS, "0.4242424242"):
            assert value not in t


def test_the_ignored_summary_fields_may_differ(res):
    edit(res, "EnH", ON, 81, cpu_s=1.0, wall_s=2.0, ru_maxrss_kb=7, argv=["x"],
         run_id="other", arm="other")
    assert report(res)["identical"] == 12


@pytest.mark.parametrize("case", ["no summary", "no log", "empty log", "both timeout", "cut log",
                                  "no final program"])
def test_an_incomplete_pair(res, case):
    d = run_dir(res, "Con", ON, 81)
    if case == "no summary":
        (d / "summary.json").unlink()
    elif case == "no log":
        (d / "events.jsonl").unlink()
    elif case == "empty log":
        (d / "events.jsonl").write_text("")
    elif case == "cut log":
        with (d / "events.jsonl").open("a") as fh:
            fh.write('{"best_improved": tr')
    elif case == "no final program":
        edit(res, "Con", ON, 81, final_program=None)
        edit(res, "Con", OFF, 81, final_program=None)
    else:
        edit(res, "Con", ON, 81, status="timeout")
        edit(res, "Con", OFF, 81, status="timeout")
    v = report(res)
    assert (v["identical"], v["different"], v["incomplete"]) == (11, 0, 1)
    assert v["decision"] == "incomplete" and v["pairs_not_identical"][0].startswith("Con s81: ")


@pytest.mark.parametrize("cut", ["", '{"type": "generation", "stats": {"eval'])
def test_only_the_last_attempt_of_a_run_counts(res, cut):
    """A stopped run starts again and appends to its log; its stop can cut a line."""
    f = run_dir(res, "EnC", OFF, 81) / "events.jsonl"
    first = "".join(json.dumps(e) + "\n" for e in events(OFF)[:7])
    f.write_text(first + cut + f.read_text())
    got = rep.log_events(f)
    assert (got["attempts"], got["cut"], len(got["events"])) == (2, 0, 11)
    v = report(res)
    assert v["identical"] == 12
    assert "EnC s81: MEMO-OFF started 2 times; the last one counts" in v["notes"]


# ---- the decision rule


def ratios(**per_ds):
    return {(d, s): per_ds.get(d, 0.6) for d, s in PAIRS}


def test_the_limits_of_the_rule():
    assert (rep.POOLED_MAX, rep.DATASET_MAX, rep.PEAK_FINDING_MB) == (0.90, 1.00, 200)


def test_the_pooled_limit_is_inclusive_and_geometric():
    same = ["identical"] * 12
    assert rep.decide(same, dict.fromkeys(PAIRS, 0.89999))["decision"] == "propose on"
    at = rep.decide(same, dict.fromkeys(PAIRS, 0.9))
    assert at["pooled_cpu_ratio"] == 0.9 and at["decision"] == "propose on"
    d = rep.decide(same, dict.fromkeys(PAIRS, 0.90001))
    assert d["decision"] == "CPU limit not met" and d["propose_on"] is False
    assert "the pooled CPU ratio is above 0.90" in d["text"]
    # 6 x 0.5 and 6 x 1.5 on the two splits: the geometric mean is 0.866 (at most 0.90), but
    # the arithmetic mean of each dataset is 1.0 (not above 1.00): a proposal
    mixed = {(d, s): 0.5 if s == 81 else 1.5 for d, s in PAIRS}
    got = rep.decide(same, mixed)
    assert got["pooled_cpu_ratio"] == pytest.approx(math.sqrt(0.75))
    assert got["dataset_cpu_ratio"]["Air"] == pytest.approx(1.0)
    assert got["decision"] == "propose on"


def test_one_slow_dataset_stops_the_proposal():
    d = rep.decide(["identical"] * 12, ratios(Yac=1.01))
    assert d["pooled_cpu_ratio"] < 0.9 and d["datasets_above"] == ["Yac"]
    assert d["decision"] == "CPU limit not met" and "on Yac" in d["text"]
    assert rep.decide(["identical"] * 12, ratios(Yac=1.0))["decision"] == "propose on"
    # the mean of a dataset is the arithmetic mean of its two splits: 0.5 and 1.52 give 1.01
    two = {**ratios(), ("Yac", 81): 0.5, ("Yac", 86): 1.52}
    d = rep.decide(["identical"] * 12, two)
    assert d["dataset_cpu_ratio"]["Yac"] == pytest.approx(1.01) and d["datasets_above"] == ["Yac"]
    # both limits fail: the text names both
    both = rep.decide(["identical"] * 12, {**dict.fromkeys(PAIRS, 0.95), ("Yac", 86): 1.2})
    assert "above 0.90 and the mean ratio is above 1.00 on Yac" in both["text"]


def test_a_difference_goes_before_an_incomplete_pair_and_the_cpu():
    d = rep.decide(["different", "incomplete", *["identical"] * 10], ratios())
    assert d["decision"] == "identity failure" and d["propose_on"] is False
    d = rep.decide(["incomplete", *["identical"] * 11], ratios())
    assert d["decision"] == "incomplete" and d["propose_on"] is False
    d = rep.decide(["identical"] * 12, {**ratios(), ("Air", 81): None})
    assert d["decision"] == "incomplete"
    # a pair that differs stops the proposal even when the CPU is far below the limit
    assert rep.decide(["different", *["identical"] * 11],
                      dict.fromkeys(PAIRS, 0.1))["decision"] == "identity failure"


def test_the_cpu_ratio_is_on_over_off(res):
    edit(res, "Air", ON, 81, cpu_s=1200.0)
    v = report(res)
    assert v["dataset_cpu_ratio"]["Air"] == pytest.approx((1.2 + 0.7) / 2)
    row = next(r for r in table(res, "pairs") if (r["dataset"], r["split"]) == ("Air", "81"))
    assert float(row["cpu_ratio"]) == pytest.approx(1.2)


# ---- the secondary results


def test_the_memo_counters(res):
    edit(res, "Yac", ON, 86, reduct_memo={**RM, "evictions": 9})
    report(res)
    c = {r["dataset"]: r for r in table(res, "counters")}
    assert (c["Air"]["runs"], c["Air"]["calls"], c["Air"]["hits"]) == ("2", "2000", "1600")
    assert float(c["Air"]["hit_rate"]) == pytest.approx(0.8)
    for k in ("no_key", "not_root", "not_stored", "evictions"):
        assert c["Air"][k] == str(2 * RM[k]), k
    assert c["Yac"]["evictions"] == "9" and float(c["Air"]["key_s"]) == pytest.approx(1.0)
    assert all(float(r["on_hit_rate"]) == pytest.approx(0.8) for r in table(res, "pairs"))


@pytest.mark.parametrize(("diff_mb", "finding"), [(200, False), (201, True), (-300, False)])
def test_a_peak_of_on_more_than_200_mb_above_off_is_a_finding(res, diff_mb, finding):
    edit(res, "Tow", ON, 86, ru_maxrss_kb=1024 * (500 + diff_mb))
    v = report(res)
    assert v["memory_findings"] == ([f"Tow s86: the MEMO-ON peak ({500 + diff_mb} MB) is "
                                     f"{diff_mb} MB above the MEMO-OFF peak (500 MB)"]
                                    if finding else [])
    ds = {r["dataset"]: r for r in table(res, "per_dataset")}["Tow"]
    assert float(ds["max_peak_diff_mb"]) == max(diff_mb, 0)
    assert float(ds["off_max_peak_mb"]) == 500
    assert v["decision"] == "propose on"  # the memory is a finding, not a part of the rule


# ---- the free checks against rounds 24 and 25


def test_the_free_checks_are_not_available_without_the_old_runs(res):
    v = report(res)
    for name in ("r24-cols", "r25-ltb-cols"):
        assert v["free_checks"][name]["text"] == "0 same, 0 different, 12 not available"
        assert v["free_checks"][name]["folder_found"] is False
    assert "free check r24-cols: phase1bu/phase1bu-sr/runs is not in the results folder" \
        in v["notes"]
    assert len(table(res, "free_check")) == 24


def test_the_free_checks_same_different_and_not_available(res):
    for ds, s in PAIRS[:-1]:
        write(res / "phase1bu/phase1bu-sr/runs" / f"{ds}__COLS__s{s}",
              summary(ds, "COLS", s, 1.0), None)
        write(res / "phase1bv/phase1bv-sr/runs" / f"{ds}__LTB-COLS__s{s}",
              summary(ds, "LTB-COLS", s, 1.0), None)
    write(res / "phase1bu/phase1bu-sr/runs/Air__COLS__s81",
          summary("Air", "COLS", 81, 1.0, n_evals=5), None)
    write(res / "phase1bv/phase1bv-sr/runs/Con__LTB-COLS__s86",
          summary("Con", "LTB-COLS", 86, 1.0, final_program="$1"), None)
    write(res / "phase1bv/phase1bv-sr/runs/EnC__LTB-COLS__s81",
          summary("EnC", "LTB-COLS", 81, 1.0, status="timeout"), None)
    v = report(res)
    assert v["free_checks"]["r24-cols"]["text"] == "10 same, 1 different, 1 not available"
    assert v["free_checks"]["r25-ltb-cols"]["text"] == "9 same, 1 different, 2 not available"
    rows = {(r["check"], r["dataset"], r["split"]): r for r in table(res, "free_check")}
    assert rows["r24-cols", "Air", "81"]["differs"] == "n_evals"
    assert rows["r25-ltb-cols", "Con", "86"]["differs"] == "final_program"
    assert rows["r25-ltb-cols", "EnC", "81"]["state"] == "not available"
    assert rows["r24-cols", "Yac", "86"]["state"] == "not available"
    assert v["decision"] == "propose on"  # the free checks do not change the decision


def test_the_free_check_needs_an_ok_memo_off_run(res):
    write(res / "phase1bu/phase1bu-sr/runs/Air__COLS__s81", summary("Air", "COLS", 81, 1.0),
          None)
    (run_dir(res, "Air", OFF, 81) / "summary.json").unlink()
    v = report(res)
    assert v["free_checks"]["r24-cols"]["text"] == "0 same, 0 different, 12 not available"
    assert v["free_checks"]["r24-cols"]["folder_found"] is True


# ---- no NMSE


def test_no_output_has_an_nmse_or_a_score(res, capsys):
    report(res)
    texts = [capsys.readouterr().out, *(f.read_text() for f in (res / "out").iterdir())]
    assert len(texts) == 7  # four tables, report.md, verdict.json and the printed text
    for t in texts:
        assert "nmse" not in t.lower()
        for value in SECRETS:
            assert value not in t


def test_no_runs_is_an_error(tmp_path, capsys):
    assert rep.main(["--results", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert "no MEMO-OFF and no MEMO-ON runs" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_report_and_the_manifest_name_the_same_pairs():
    m = json.loads((REPO / "configs/gomea/phase1bw/sr.json").read_text())
    assert tuple(m["datasets"]) == rep.DATASETS and tuple(m["splits"]) == rep.SPLITS
    assert list(m["arms"]) == [OFF, ON]
    assert str(rep.RUNS) == f"phase1bw/{m['name']}/runs"
    r24 = json.loads((REPO / "configs/gomea/phase1bu/sr.json").read_text())
    r25 = json.loads((REPO / "configs/gomea/phase1bv/sr.json").read_text())
    (n24, p24, a24), (n25, p25, a25) = rep.FREE_CHECKS
    assert (n24, str(p24), a24) == ("r24-cols", f"phase1bu/{r24['name']}/runs", "COLS")
    assert (n25, str(p25), a25) == ("r25-ltb-cols", f"phase1bv/{r25['name']}/runs", "LTB-COLS")
    assert a24 in r24["arms"] and a25 in r25["arms"]
    assert set(rep.SPLITS) <= set(r24["splits"]) and set(rep.SPLITS) <= set(r25["splits"])
