"""tools/gomea/round27_np_report.py (server round 27, phase 1bx): the deme family M (the
evaluations per deme, its definition and its verdict), the CPU ratio and its bootstrap interval,
the five metrics per dataset, the arms, the free checks against round 25 and the outcome row of
section 5 of SERVER-ROUND27-PREREGISTRATION.md (from the verdicts of the standard phase report).

Made-up runs, and the real round 25 runs when they are on this machine (read only): no MOSES
run."""

import csv
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import moses_sr_runner  # noqa: E402  (the runner that writes summary.demes)
import phase_report  # noqa: E402
import round25_rt_report  # noqa: E402
import round27_np_report as rep  # noqa: E402

PROG = "+(*(2 $1) $2)"
PAIRS = [(d, s) for d in rep.DATASETS for s in rep.SPLITS]
OLD = Path("phase1bv") / "phase1bv-sr" / "runs"
# the demes of a made-up run: (evaluations, termination_reason)
NP_DEMES = [(2000, "stagnation"), (4000, "converged"), (94000, "global_budget")]  # 3,000
RT_DEMES = [(3000, "stagnation"), (6000, "stagnation"), (91000, "global_budget")]  # 4,500
LTB_DEMES = [(1000, "stagnation"), (2000, "stagnation"), (97000, "global_budget")]  # 1,500
# the real round 25 runs (the bundle of the user; read only)
REAL = (REPO.parent / "pyMoses-suite-tmp" / "round25" / "server" / "b25" / "gomea-results")
REAL_RUNS = REAL / OLD


def end(requests, reason, generations=5, linkage_s=1.0):
    return {"type": "end", "generations": generations, "ledger": {"requests": requests},
            "termination_reason": reason,
            "timings": {"linkage_s": linkage_s, "variation_s": 1.0}}


def start(deme):
    return {"type": "invocation_start", "deme_id": str(deme)}


def events(demes, linkage_s=1.0):
    out = []
    for i, (r, why) in enumerate(demes):
        out += [start(i + 1), {"type": "generation", "generation": 0},
                end(r, why, linkage_s=linkage_s)]
    return out


def demes_record(demes):
    req = [r for r, _why in demes if r > 0]
    starts = [sum(req[:i]) for i in range(len(req))]
    return {"count": len(req), "start_evals": starts, "requests": req,
            "second_start_evals": starts[1] if len(req) > 1 else None,
            "evals_total": sum(req)}


def summary(ds, arm, split, cpu, demes, **kw):
    s = {"run_id": f"{ds}__{arm}__s{split}", "task": ds, "arm": arm, "seed": split,
         "status": "ok", "n_evals": 100000, "cpu_s": cpu, "wall_s": cpu + 1,
         "ru_maxrss_kb": 1024 * 500, "final_program": PROG, "test_nmse": 1.0,
         "train_nmse": 0.5, "terms": {"n_terms": 2, "fallback": False},
         "demes": demes_record(demes)}
    return {**s, **kw}


def write(run_dir, summ, evs=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summ))
    if evs is not None:
        (run_dir / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))


def run_dir(res, ds, arm, split):
    return res / rep.RUNS / f"{ds}__{arm}__s{split}"


def write_run(res, ds, arm, split, cpu, demes, linkage_s=1.0, **kw):
    write(run_dir(res, ds, arm, split), summary(ds, arm, split, cpu, demes, **kw),
          events(demes, linkage_s))


@pytest.fixture
def res(tmp_path):
    """All 60 pairs: NP-COLS 800 s and 3,000 evaluations per deme, RT-COLS 1,000 s and 4,500;
    the old runs of round 25: RT-COLS the same programs with the same evaluations (1,250 s),
    LTB-COLS 1,600 s with 1,500 evaluations per deme."""
    for ds, s in PAIRS:
        write_run(tmp_path, ds, "NP-COLS", s, 800.0, NP_DEMES, 0.01)
        write_run(tmp_path, ds, "RT-COLS", s, 1000.0, RT_DEMES, 0.01)
        for arm, cpu, dm in (("RT-COLS", 1250.0, RT_DEMES), ("LTB-COLS", 1600.0, LTB_DEMES)):
            write(tmp_path / OLD / f"{ds}__{arm}__s{s}", summary(ds, arm, s, cpu, dm),
                  events(dm, 2.0))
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
    q = REPO / "configs" / "gomea" / "phase1bx"
    spec = json.loads((q / "spec.json").read_text())
    fam = {f["name"]: f for f in spec["contrast_families"]}
    assert fam["P"]["contrasts"] == [[rep.P_NAME, rep.ARM_A, rep.ARM_B, "cpu_s"]]
    assert [c[0] for c in fam["S"]["contrasts"]] == list(rep.S_NAMES)
    assert fam["S"]["contrasts"][0][3] == "test_nmse"
    assert (rep.ARM_A, rep.ARM_B) == ("NP-COLS", "RT-COLS")
    m = json.loads((q / "sr.json").read_text())
    assert set(m["arms"]) == set(rep.ARMS) and sorted(m["datasets"]) == list(rep.DATASETS)
    assert tuple(m["splits"]) == rep.SPLITS
    # the free checks read the round 25 runs of the same arms and splits
    r25 = json.loads((REPO / "configs" / "gomea" / "phase1bv" / "sr.json").read_text())
    assert {c[3] for c in rep.FREE_CHECKS} == set(r25["arms"]) and r25["splits"] == m["splits"]
    assert rep.OLD_RUNS == round25_rt_report.RUNS
    assert rep.SEED == 27 and rep.N_BOOT == 10000 and phase_report.ALPHA == 0.025


# ---- the evaluations per deme of a run (section 5)


def facts(tmp_path, dm, summ_demes=None, evs=None, **kw):
    """The facts of one made-up run with the demes `dm`; `summ_demes` for the summary record."""
    d = tmp_path / "run"
    shutil.rmtree(d, ignore_errors=True)
    write(d, {**summary("Air", "NP-COLS", 81, 800.0, summ_demes or dm), **kw},
          events(dm) if evs is None else evs)
    return rep.run_facts(d)


def test_the_deme_stopped_by_the_global_budget_is_left_out(tmp_path):
    f = facts(tmp_path, NP_DEMES)
    assert f["evals_per_deme"] == 3000.0  # (2,000 + 4,000) / 2; 94,000 is left out
    assert f["epd"] == {"value": 3000.0, "fallback": False, "own": 2, "demes": 3,
                        "mismatch": False, "why": None}
    # a deme that ends on its own for any other reason counts, also a missing reason
    f = facts(tmp_path, [(10, "converged"), (20, "inner_budget"), (30, None), (40, "stagnation"),
                         (99900, "global_budget")])
    assert f["evals_per_deme"] == 25.0 and f["epd"]["own"] == 4
    # the arithmetic mean, not the median
    assert facts(tmp_path, [(100, "stagnation"), (200, "stagnation"), (900, "converged"),
                            (5, "global_budget")])["evals_per_deme"] == 400.0


def test_a_deme_without_evaluations_is_not_a_deme(tmp_path):
    evs = events(NP_DEMES) + [start(4), end(0, "global_budget")]
    f = facts(tmp_path, NP_DEMES, evs=evs)
    assert f["evals_per_deme"] == 3000.0 and f["demes"] == 3 and not f["epd"]["mismatch"]


def test_the_fallback_when_no_deme_ends_on_its_own(tmp_path):
    f = facts(tmp_path, [(100000, "global_budget")])
    assert f["evals_per_deme"] == 100000.0  # the one deme: a lower bound
    assert f["epd"]["fallback"] is True and f["epd"]["own"] == 0


def test_a_ledger_mismatch_gives_no_value_and_is_reported(tmp_path):
    other = [(2000, "stagnation"), (4001, "converged"), (94000, "global_budget")]
    f = facts(tmp_path, NP_DEMES, summ_demes=other)
    assert f["evals_per_deme"] is None and f["epd"]["mismatch"] is True
    assert f["epd"]["why"] == "deme 2: 4001 in demes.requests, 4000 in the log"
    # another number of demes: the end reasons cannot be matched to the demes
    f = facts(tmp_path, NP_DEMES, summ_demes=NP_DEMES[:2])
    assert f["evals_per_deme"] is None and f["epd"]["mismatch"] is True
    assert f["epd"]["why"] == ("demes.requests has 2 demes, the log has 3 end events with "
                               "evaluations")


def test_only_the_last_attempt_of_the_log_counts(tmp_path):
    """A restarted run (R27-1): the value comes from the last attempt, with no check against
    demes.requests (it counts the demes of all attempts), and no mismatch."""
    first = [start(1), end(7000, "stagnation"), start(2)]  # stopped in deme 2
    f = facts(tmp_path, NP_DEMES, evs=[*first, *events(NP_DEMES)])
    assert f["evals_per_deme"] == 3000.0 and not f["epd"]["mismatch"]
    assert f["attempts"] == 2 and f["demes"] == 3
    # a summary that counts the demes of both attempts: the value of the last attempt
    both = [(7000, "stagnation"), *NP_DEMES]
    f = facts(tmp_path, NP_DEMES, summ_demes=both, evs=[*first, *events(NP_DEMES)])
    assert f["evals_per_deme"] == 3000.0 and f["epd"]["mismatch"] is False
    assert f["epd"]["why"] is None and f["epd"]["demes"] == 3 and f["attempts"] == 2


def restarted_log(cut=False):
    """Attempt 1 ends deme 1 (7,000 evaluations) and stops in deme 2 after 3,000. Attempt 2:
    NP_DEMES. With `cut`, the stop cuts the last line of attempt 1, and attempt 2 writes its
    first event on that line."""
    first = [start(1), end(7000, "stagnation"), start(2),
             {"type": "generation", "generation": 0, "ledger": {"requests": 1000}}]
    last = json.dumps({"type": "generation", "generation": 1, "ledger": {"requests": 3000}})
    lines = [json.dumps(e) for e in first]
    if cut:
        lines.append(last[:30] + json.dumps(start(1)))  # the cut line, then attempt 2
    else:
        lines += [last, json.dumps(start(1))]
    lines += [json.dumps(e) for e in events(NP_DEMES)[1:]]
    return "".join(x + "\n" for x in lines)


def test_a_restarted_run_takes_the_last_attempt(tmp_path):
    """The demes record of the runner (moses_sr_runner.deme_summary) on a log with two attempts
    counts the demes of both; the value comes from attempt 2 and there is no mismatch."""
    d = tmp_path / "run"
    d.mkdir()
    (d / "events.jsonl").write_text(restarted_log())
    demes = moses_sr_runner.deme_summary(d / "events.jsonl")
    assert demes["count"] == 5  # 7,000 and the stopped deme of attempt 1, 3 demes of attempt 2
    (d / "summary.json").write_text(json.dumps(
        {**summary("Air", "NP-COLS", 81, 800.0, NP_DEMES), "demes": demes}))
    assert rep.attempts(d / "events.jsonl") == 2
    f = rep.run_facts(d)
    assert f["attempts"] == 2 and rep.restarted(f)
    assert f["evals_per_deme"] == 3000.0  # (2,000 + 4,000) / 2, from attempt 2
    assert f["epd"] == {"value": 3000.0, "fallback": False, "own": 2, "demes": 3,
                        "mismatch": False, "why": None}
    # the same log as one attempt would not match the summary
    assert rep.evals_per_deme({"demes": demes}, rep.end_events(d / "events.jsonl"), 1)[
        "mismatch"] is True
    # a last attempt without a deme with evaluations gives no value, and no mismatch
    e = rep.evals_per_deme({"demes": demes}, [end(0, "global_budget")], 2)
    assert e["value"] is None and e["mismatch"] is False
    assert e["why"] == "the last of 2 attempts has no end events with evaluations"
    # a cut line: `attempts` finds the start of attempt 2 as `end_events` does
    (d / "events.jsonl").write_text(restarted_log(cut=True))
    f = rep.run_facts(d)
    assert f["attempts"] == 2 and f["evals_per_deme"] == 3000.0 and not f["epd"]["mismatch"]


def test_a_run_with_one_attempt_and_a_mismatch_gets_no_value(tmp_path):
    other = [(2000, "stagnation"), (4001, "converged"), (94000, "global_budget")]
    f = facts(tmp_path, NP_DEMES, summ_demes=other)
    assert f["attempts"] == 1 and not rep.restarted(f)
    assert f["evals_per_deme"] is None and f["epd"]["mismatch"] is True
    # without the number of attempts the code checks as for one attempt
    ends = rep.end_events(tmp_path / "run" / "events.jsonl")
    assert rep.evals_per_deme({"demes": demes_record(other)}, ends)["mismatch"] is True
    assert rep.evals_per_deme({"demes": demes_record(NP_DEMES)}, ends)["value"] == 3000.0


def test_the_report_counts_the_restarted_runs_and_lists_the_mismatches(res):
    d = run_dir(res, "Air", "NP-COLS", 81)
    (d / "events.jsonl").write_text(restarted_log())
    edit(d, demes=demes_record([(7000, "stagnation"), (3000, "stagnation"), *NP_DEMES]))
    edit(run_dir(res, "Con", "RT-COLS", 83), demes=demes_record(
        [(3000, "stagnation"), (6001, "stagnation"), (91000, "global_budget")]))
    v = report(res)
    m = v["deme_family"]
    assert m["restarted_runs"] == {"NP-COLS": 1, "RT-COLS": 0}
    assert v["restarted_runs"] == ["Air s81 NP-COLS: 2 attempts, status ok"]
    assert v["ledger_mismatches"] == [
        "Con s83 RT-COLS: deme 2: 6001 in demes.requests, 6000 in the log"]
    assert m["pairs"] == 59 and m["left_out_no_value"] == 1 and m["left_out_failed"] == 0
    rows = {(r["dataset"], r["split"]): r for r in table(res, "pairs")}
    assert rows["Air", "81"]["m_state"] == "in"
    assert float(rows["Air", "81"]["np_evals_per_deme"]) == 3000.0
    assert rows["Con", "83"]["m_state"] == "left out: no value"
    text = (res / "out" / "report.md").read_text()
    assert "without a check against demes.requests): NP-COLS 1, RT-COLS 0." in text
    assert "- Air s81 NP-COLS: 2 attempts, status ok." in text
    assert "Mismatches between demes.requests and the log (1):" in text
    # without a mismatch the report says that the check covers the runs with one attempt
    edit(run_dir(res, "Con", "RT-COLS", 83), demes=demes_record(RT_DEMES))
    v = report(res)
    assert v["ledger_mismatches"] == [] and v["deme_family"]["pairs"] == 60
    assert "demes.requests equals the ledger of the end events in every run with one " \
           "attempt." in (res / "out" / "report.md").read_text()


def test_no_value_without_a_log_or_a_demes_record(tmp_path):
    d = tmp_path / "run"
    write(d, summary("Air", "NP-COLS", 81, 800.0, NP_DEMES))
    f = rep.run_facts(d)
    assert f["evals_per_deme"] is None and f["epd"]["why"] == "no events.jsonl"
    assert f["epd"]["mismatch"] is False
    f = facts(tmp_path, NP_DEMES, demes=None)
    assert f["evals_per_deme"] is None and f["epd"]["why"] == "no demes.requests in the summary"
    # a run that is not "ok" has no value either
    assert facts(tmp_path, NP_DEMES, status="timeout")["evals_per_deme"] is None


# ---- the M verdict


def test_the_m_test_is_the_pooled_test_of_the_standard_report():
    """The same p, ratio and verdict as phase_report._pooled_contrast and _decide_pooled on the
    same values, with the words of M."""
    a = [3000.0 * (1 + 0.03 * i) for i in range(60)]
    b = [4500.0 * (1 + 0.01 * ((7 * i) % 11)) for i in range(60)]
    runs = {"X": {"A": {i: {"status": "ok", "cpu_s": x} for i, x in enumerate(a)},
                  "B": {i: {"status": "ok", "cpu_s": y} for i, y in enumerate(b)}}}
    std = phase_report._pooled_contrast("c", "A", "B", runs, ["X"], "cpu_s")
    phase_report._decide_pooled([std])
    got = rep.deme_contrast([math.log(x / y) for x, y in zip(a, b, strict=True)])
    assert got["p"] == pytest.approx(std["p"], rel=1e-12)
    assert got["p_holm"] == pytest.approx(std["p_holm"], rel=1e-12)  # Holm over one contrast
    assert got["ratio"] == pytest.approx(std["ratio"], rel=1e-12)
    assert got["verdict"] == rep.M_WORDS[std["verdict"]]
    assert (got["a_larger"], got["ties"], got["a_smaller"]) == \
        (std["b_lower"], std["ties"], std["a_lower"])


@pytest.mark.parametrize("log_ratio, verdict", [
    (math.log(0.9), "A smaller"),  # at the limit
    (math.log(0.9) + 1e-9, "tie"),  # just above it
    (math.log(0.5), "A smaller"),
    (math.log(1 / 0.9), "A larger"),  # at the limit (1.111)
    (math.log(1 / 0.9) - 1e-9, "tie"),  # just below it
    (math.log(2.0), "A larger"),
    (0.0, "tie"),
])
def test_the_m_verdict_at_and_across_its_ratio_limits(log_ratio, verdict):
    got = rep.deme_contrast([log_ratio] * 60)
    assert got["verdict"] == verdict
    assert got["ratio"] == pytest.approx(math.exp(log_ratio))
    if log_ratio:
        assert got["p_holm"] < 0.025
    else:
        assert got["p"] == 1.0 and got["ties"] == 60


def test_the_m_verdict_at_and_across_its_p_limit():
    # the exact Wilcoxon test: 6 pairs in one direction give p = 2 / 64, 7 pairs p = 2 / 128
    six, seven = rep.deme_contrast([math.log(2.0)] * 6), rep.deme_contrast([math.log(2.0)] * 7)
    assert six["p_holm"] == pytest.approx(2 / 64) and six["verdict"] == "tie"
    assert seven["p_holm"] == pytest.approx(2 / 128) and seven["verdict"] == "A larger"
    assert rep.deme_contrast([math.log(0.5)] * 7)["verdict"] == "A smaller"
    assert rep.deme_contrast([])["verdict"] == "not available"


def test_the_m_family_of_the_report(res):
    v = report(res)
    m = v["deme_family"]
    assert m["contrast"] == rep.M_NAME and m["verdict"] == "A smaller"
    assert m["pairs"] == 60 and m["a_smaller"] == 60
    assert m["ratio"] == pytest.approx(3000 / 4500)
    assert m["median_a"] == 3000.0 and m["median_b"] == 4500.0
    assert (m["left_out_failed"], m["left_out_no_value"]) == (0, 0)
    assert m["fallback_runs"] == {"NP-COLS": 0, "RT-COLS": 0}
    assert v["ledger_mismatches"] == []
    row = table(res, "demes")[0]
    assert row["verdict"] == "A smaller" and row["pairs"] == "60"
    text = (res / "out" / "report.md").read_text()
    assert "**Deme family M (evaluations per deme, no part in the decision): A smaller.**" in text
    assert "demes.requests equals the ledger of the end events in every run." in text


def test_a_failed_run_and_a_run_without_a_value_leave_their_pairs_out_of_m(res):
    shutil.rmtree(run_dir(res, "Air", "RT-COLS", 81))
    edit(run_dir(res, "Tow", "NP-COLS", 90), status="timeout")
    edit(run_dir(res, "Con", "RT-COLS", 83), demes=demes_record(
        [(3000, "stagnation"), (6001, "stagnation"), (91000, "global_budget")]))
    (run_dir(res, "Yac", "NP-COLS", 84) / "events.jsonl").unlink()
    v = report(res)
    m = v["deme_family"]
    assert m["pairs"] == 56 and m["left_out_failed"] == 2 and m["left_out_no_value"] == 2
    assert v["ledger_mismatches"] == [
        "Con s83 RT-COLS: deme 2: 6001 in demes.requests, 6000 in the log"]
    assert "Yac s84: NP-COLS has no evaluations per deme (no events.jsonl)" in v["notes"]
    assert "Con s83: RT-COLS has no evaluations per deme (deme 2: 6001 in demes.requests, " \
           "6000 in the log)" in v["notes"]
    rows = {(r["dataset"], r["split"]): r for r in table(res, "pairs")}
    assert rows["Air", "81"]["m_state"] == "left out: a failed run"
    assert rows["Tow", "90"]["m_state"] == "left out: a failed run"
    assert rows["Con", "83"]["m_state"] == "left out: no value"
    assert rows["Yac", "84"]["m_state"] == "left out: no value"
    assert rows["EnC", "85"]["m_state"] == "in"
    assert "Mismatches between demes.requests and the log (1):" in \
        (res / "out" / "report.md").read_text()


def test_the_fallback_runs_are_counted(res):
    for s in (81, 82):
        write_run(res, "EnH", "NP-COLS", s, 800.0, [(100000, "global_budget")])
    v = report(res)
    m = v["deme_family"]
    assert m["fallback_runs"] == {"NP-COLS": 2, "RT-COLS": 0} and m["pairs"] == 60
    assert "EnH s81: NP-COLS: no deme ends on its own; the value is the mean of its 1 deme(s), " \
           "a lower bound" in v["notes"]
    arms = {(r["dataset"], r["arm"]): r for r in table(res, "arms")}
    assert arms["EnH", "NP-COLS"]["fallback_runs"] == "2"
    assert arms["pooled", "NP-COLS"]["fallback_runs"] == "2"


# ---- the CPU ratio, the five metrics and the arms


def test_the_cpu_ratio_and_its_interval_with_seed_27(res):
    v = report(res)
    assert v["runs"] == {"NP-COLS": 60, "RT-COLS": 60}
    assert v["pairs"] == 60 and v["pairs_with_cpu_ratio"] == 60
    c = v["cpu_ratio"]
    assert set(c) == {"pooled", *rep.DATASETS}
    for k in c:
        assert c[k]["geo_mean"] == pytest.approx(0.8)
        assert c[k]["ci_low"] == pytest.approx(0.8) and c[k]["ci_high"] == pytest.approx(0.8)
    assert c["pooled"]["pairs"] == 60 and c["Air"]["pairs"] == 10
    assert v["bootstrap"] == {"resamples": 10000, "seed": 27, "level": 0.95}
    xs = [0.4, 0.7, 0.8, 0.9, 1.1, 1.3, 0.6, 0.75, 0.95, 1.6]
    assert rep.ci(xs) == round25_rt_report.geo_mean_ci(xs, 10000, 27)
    assert rep.ci(xs) != round25_rt_report.geo_mean_ci(xs, 10000, 25)


def test_the_five_metrics_per_dataset(res):
    edit(run_dir(res, "Air", "NP-COLS", 81), test_nmse=2.0, train_nmse=1.0,
         terms={"n_terms": 1, "fallback": False})
    report(res)
    rows = {(r["dataset"], r["metric"]): r for r in table(res, "metrics")}
    assert len(rows) == 35  # pooled and 6 datasets, 5 metrics
    assert {m for _d, m in rows} == set(rep.METRICS)
    assert float(rows["pooled", "cpu_s"]["ratio"]) == pytest.approx(0.8)
    assert float(rows["pooled", "evals_per_deme"]["ratio"]) == pytest.approx(3000 / 4500)
    assert float(rows["Air", "evals_per_deme"]["median_a"]) == 3000.0
    assert float(rows["pooled", "test_nmse"]["ratio"]) == pytest.approx(1.0)
    assert rows["Air", "test_nmse"]["b_lower"] == "1" and rows["Air", "test_nmse"]["ties"] == "9"
    # the size is the node count plus n_terms (2 or more terms): 7 + 2 = 9 and 7 + 0 = 7
    assert float(rows["Con", "program_size"]["median_a"]) == 9.0
    assert rows["Air", "program_size"]["a_lower"] == "1"
    assert rows["pooled", "cpu_s"]["pairs"] == "60" and rows["Tow", "cpu_s"]["pairs"] == "10"


def test_the_arms_table(res):
    edit(run_dir(res, "Air", "NP-COLS", 81), test_nmse=2.0, train_nmse=1.0)
    report(res)
    arms = {(r["dataset"], r["arm"]): r for r in table(res, "arms")}
    assert len(arms) == 14  # pooled and 6 datasets, 2 arms
    np_, rt = arms["pooled", "NP-COLS"], arms["pooled", "RT-COLS"]
    assert (int(np_["runs"]), int(np_["ok"])) == (60, 60)
    assert float(np_["median_demes"]) == 3 and float(np_["median_generations_per_deme"]) == 5
    assert float(np_["median_evals_per_deme"]) == 3000.0
    assert float(rt["median_evals_per_deme"]) == 4500.0
    assert float(np_["median_linkage_s"]) == pytest.approx(0.03)  # 3 demes x 0.01 s
    assert float(np_["linkage_share"]) == pytest.approx(0.03 / 800)
    assert float(np_["cpu_h"]) == pytest.approx(60 * 800 / 3600)
    assert float(np_["max_peak_mb"]) == pytest.approx(500.0)
    assert float(np_["median_train_test_gap"]) == pytest.approx(0.5)
    assert float(arms["Air", "NP-COLS"]["median_train_test_gap"]) == pytest.approx(0.5)
    assert np_["deme_end_reasons"] == "converged=60 global_budget=60 stagnation=60"
    assert float(np_["global_budget_share"]) == pytest.approx(1 / 3)


def test_a_missing_or_failed_run_gives_no_cpu_ratio(res):
    shutil.rmtree(run_dir(res, "Air", "NP-COLS", 81))
    edit(run_dir(res, "Tow", "RT-COLS", 90), status="timeout", cpu_s=36000.0)
    v = report(res)
    assert v["runs"] == {"NP-COLS": 59, "RT-COLS": 60}
    assert v["pairs_with_cpu_ratio"] == 58
    assert "Air s81: no CPU ratio (NP-COLS missing, RT-COLS ok)" in v["notes"]
    assert "Tow s90: no CPU ratio (NP-COLS ok, RT-COLS timeout)" in v["notes"]


# ---- the free checks (section 6)


def test_the_free_checks_same_and_the_ratios(res):
    v = report(res)
    f = v["free_check"]
    assert f["r25-rt"]["text"] == "60 same, 0 different, 0 not available"
    assert f["r25-ltb"]["text"] == "60 compared, 0 not available"
    assert (f["r25-rt"]["old_arm"], f["r25-ltb"]["old_arm"]) == ("RT-COLS", "LTB-COLS")
    assert f["r25-rt"]["ratio_new_old"]["cpu_s"]["geo_mean"] == pytest.approx(0.8)
    assert set(f["r25-rt"]["ratio_new_old"]) == {"cpu_s"}
    got = {k: c["geo_mean"] for k, c in f["r25-ltb"]["ratio_new_old"].items()}
    assert got == {"cpu_s": pytest.approx(0.5), "test_nmse": pytest.approx(1.0),
                   "program_size": pytest.approx(1.0), "evals_per_deme": pytest.approx(2.0)}
    assert all(c["pairs"] == 60 for c in f["r25-ltb"]["ratio_new_old"].values())
    assert len(table(res, "free_check")) == 120


def test_the_free_checks_different_and_not_available(res):
    edit(res / OLD / "EnC__RT-COLS__s84", final_program="+($1 $2)")
    edit(res / OLD / "EnH__RT-COLS__s85", n_evals=99999)
    edit(res / OLD / "Yac__RT-COLS__s87", status="error")
    shutil.rmtree(res / OLD / "Con__LTB-COLS__s88")
    edit(run_dir(res, "Air", "NP-COLS", 86), status="timeout")
    v = report(res)
    f = v["free_check"]
    assert f["r25-rt"]["text"] == "57 same, 2 different, 1 not available"
    assert f["r25-ltb"]["text"] == "58 compared, 2 not available"
    assert f["r25-ltb"]["ratio_new_old"]["cpu_s"]["pairs"] == 58
    rows = {(r["check"], r["dataset"], r["split"]): r for r in table(res, "free_check")}
    assert rows["r25-rt", "EnC", "84"]["differs"] == "final_program"
    assert rows["r25-rt", "EnH", "85"]["differs"] == "n_evals"
    assert rows["r25-rt", "Yac", "87"]["state"] == "not available"
    assert rows["r25-rt", "Yac", "87"]["old_status"] == "error"
    assert rows["r25-ltb", "Con", "88"]["state"] == "not available"
    assert rows["r25-ltb", "Air", "86"]["new_status"] == "timeout"
    assert rows["r25-ltb", "Air", "86"]["cpu_s_ratio_new_old"] == ""


def test_the_free_checks_without_the_old_runs_are_not_available(res):
    shutil.rmtree(res / "phase1bv")
    v = report(res)
    f = v["free_check"]
    assert f["r25-rt"]["text"] == "0 same, 0 different, 60 not available"
    assert f["r25-ltb"]["text"] == "0 compared, 60 not available"
    assert f["r25-rt"]["folder_found"] is False
    assert f["r25-ltb"]["ratio_new_old"]["evals_per_deme"]["geo_mean"] is None
    assert any(n.startswith("free check r25-rt:") for n in v["notes"])
    assert v["pairs_with_cpu_ratio"] == 60 and v["deme_family"]["pairs"] == 60  # it goes on


# ---- the outcome (section 5)


@pytest.mark.parametrize("p, s, row", [
    ("A better", "tie", 1), ("A better", "A better", 1), ("A better", "A worse", 2),
    ("tie", "A better", 3), ("tie", "tie", 4), ("tie", "A worse", 4),
    ("A worse", "tie", 5), ("A worse", "A better", 5), ("A worse", "A worse", 5),
    ("A worse", None, 5),
])
def test_the_outcome_rows(p, s, row):
    got = rep.outcome(p, s)
    assert got["row"] == row and got["p"] == p and got["s_test"] == s
    fos = {1: "NP", 2: "RT", 3: "NP", 4: "RT", 5: "RT"}[row]
    assert got["proposal"].startswith(f"{fos} as the FOS of BASE-TLS")
    assert got["proposal"].endswith("The user decides.")


@pytest.mark.parametrize("p, s", [(None, "tie"), ("A better", None), ("tie", None),
                                  ("extend", "tie"), ("tie", "extend")])
def test_the_outcome_is_not_available_without_the_verdicts(p, s):
    got = rep.outcome(p, s)
    assert got["row"] is None and got["proposal"].startswith("not available")


def test_the_outcome_from_the_standard_report_files(res):
    standard(res, {rep.P_NAME: "tie", rep.S_NAMES[0]: "A better", rep.S_NAMES[1]: "tie",
                   rep.S_NAMES[2]: "A worse"}, ratio=0.95, p_holm=0.2)
    v = report(res)
    assert v["outcome"]["row"] == 3 and v["outcome"]["proposal"].startswith("NP as the FOS")
    assert v["standard_report"][rep.P_NAME] == {"verdict": "tie", "ratio": 0.95,
                                                "p_holm": 0.2, "pairs": 60}
    assert set(v["standard_report"]) == {rep.P_NAME, *rep.S_NAMES}
    assert "**Outcome: row 3 of section 5.**" in (res / "out" / "report.md").read_text()


def test_without_the_standard_report_the_outcome_is_not_available(res):
    v = report(res)
    assert v["outcome"]["row"] is None and v["standard_report"] == {}
    assert "no standard report verdicts in phase1bx/report-stage1" in v["notes"]


def test_the_real_standard_report_and_this_report_together(res):
    """phase_report.py with the real spec on the made-up runs (NP-COLS 0.8 times the CPU of
    RT-COLS on all 60 pairs, the same NMSE and program): P "A better", S test "tie", row 1."""
    spec = REPO / "configs" / "gomea" / "phase1bx" / "spec.json"
    out = res / rep.STANDARD
    assert phase_report.main(["--stage", "1", str(spec), str(out),
                              str(res / "phase1bx" / "phase1bx-sr")]) == 0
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


# ---- the real round 25 runs (read only; skipped when they are not on this machine)

real = pytest.mark.skipif(not REAL_RUNS.is_dir(), reason="no round 25 runs on this machine")


def own_mean(run: Path) -> float:
    """The mean of `ledger.requests` of the "end" events that are not "global_budget", from the
    raw log (one attempt in round 25)."""
    ends = [json.loads(x) for x in (run / "events.jsonl").read_text().splitlines()
            if '"end"' in x]
    own = [e["ledger"]["requests"] for e in ends
           if e.get("type") == "end" and e["termination_reason"] != "global_budget"]
    return sum(own) / len(own)


@real
@pytest.mark.parametrize("run", ["Air__RT-COLS__s81", "Tow__LTB-COLS__s85", "Yac__RT-COLS__s90",
                                 "EnH__LTB-COLS__s83"])
def test_real_runs_the_value_is_the_mean_of_the_demes_that_end_on_their_own(run):
    f = rep.run_facts(REAL_RUNS / run)
    assert f["status"] == "ok" and not f["epd"]["mismatch"] and not f["epd"]["fallback"]
    assert f["evals_per_deme"] == pytest.approx(own_mean(REAL_RUNS / run), rel=1e-12)
    req = json.loads((REAL_RUNS / run / "summary.json").read_text())["demes"]["requests"]
    assert f["epd"]["demes"] == len(req) == f["demes"]


@real
def test_real_runs_section_3_of_the_preregistration():
    """All 120 runs of round 25 have a value, no mismatch and no fallback; RT-COLS against
    LTB-COLS: the geometric mean ratio 1.41, RT larger in 51 of 60 pairs (section 3)."""
    v = {}
    for arm in ("LTB-COLS", "RT-COLS"):
        for ds, s in PAIRS:
            f = rep.run_facts(REAL_RUNS / f"{ds}__{arm}__s{s}")
            assert not f["epd"]["mismatch"] and not f["epd"]["fallback"], (arm, ds, s)
            v[arm, ds, s] = f["evals_per_deme"]
    r = [math.log(v["RT-COLS", d, s] / v["LTB-COLS", d, s]) for d, s in PAIRS]
    assert math.exp(sum(r) / len(r)) == pytest.approx(1.41, abs=0.005)
    assert sum(x > 0 for x in r) == 51


@real
def test_real_runs_through_the_whole_report(tmp_path):
    """A results folder of links: NP-COLS is LTB-COLS of round 25 and RT-COLS is RT-COLS; the
    round 25 folder is the old one. The free check r25-rt gives 60 same, r25-ltb the ratio 1."""
    runs = tmp_path / rep.RUNS
    runs.mkdir(parents=True)
    for ds, s in PAIRS:
        (runs / f"{ds}__NP-COLS__s{s}").symlink_to(REAL_RUNS / f"{ds}__LTB-COLS__s{s}")
        (runs / f"{ds}__RT-COLS__s{s}").symlink_to(REAL_RUNS / f"{ds}__RT-COLS__s{s}")
    (tmp_path / "phase1bv").symlink_to(REAL / "phase1bv")
    out = tmp_path / "out"
    assert rep.main(["--results", str(tmp_path), "--out", str(out)]) == 0
    v = json.loads((out / "verdict.json").read_text())
    m = v["deme_family"]
    assert m["pairs"] == 60 and v["ledger_mismatches"] == []
    assert m["fallback_runs"] == {"NP-COLS": 0, "RT-COLS": 0}
    assert m["verdict"] == "A smaller" and m["a_smaller"] == 51  # LT-B makes smaller demes
    f = v["free_check"]
    assert f["r25-rt"]["text"] == "60 same, 0 different, 0 not available"
    assert f["r25-rt"]["ratio_new_old"]["cpu_s"]["geo_mean"] == pytest.approx(1.0)
    for c in f["r25-ltb"]["ratio_new_old"].values():
        assert c["pairs"] == 60 and c["geo_mean"] == pytest.approx(1.0)
