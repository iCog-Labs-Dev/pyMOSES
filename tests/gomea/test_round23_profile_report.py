"""Server round 23 (phase 1bt): tools/gomea/round23_profile_report.py on small made-up
speedscope and pstats files (SERVER-ROUND23-PREREGISTRATION.md, section 7).

* the bucket of a sample: the first frame from the leaf to the root that matches a rule;
* each run has the same weight; the thirds of the samples; the inclusive share;
* the identity and the overhead checks against REF-PLAIN;
* the cProfile fallback (pstats for PROF-SPY, the note);
* the report never reads or prints an NMSE.
No MOSES run; no data rows."""

from __future__ import annotations

import csv
import gzip
import json
import marshal
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
import round23_profile_report as rep  # noqa: E402

P = "/srv/pyMoses/pymoses/"
F = {  # name: (file, function)
    "boot": ("<string>", "<module>"),
    "exec": (P + "moses/main/moses_exec.py", "moses_exec"),
    "driver": (P + "moses/moses/moses_main.py", "run_moses"),
    "opt": (P + "gomea/optimizer.py", "GomeaOptimizer.__call__"),
    "gom": (P + "gomea/gom.py", "gom_step"),
    "oracle": (P + "gomea/oracle.py", "EvaluationOracle.evaluate"),
    "iscorer": (P + "moses/representation/instance_scorer.py", "complexity_based_scorer.__call__"),
    "getcand": (P + "moses/representation/representation.py", "representation.get_candidate"),
    "reduct": (P + "comboreduct/reduct/reduct.py", "rule.__call__"),
    "bscore": (P + "moses/scoring/bscores.py", "contin_bscore.__call__"),
    "terms": (P + "moses/scoring/bscores.py", "contin_bscore._terms_bscore"),
    "fitterms": (P + "moses/scoring/bscores.py", "fit_program_terms"),
    "lsq": (P + "moses/scoring/least_squares.py", "fit_terms"),
    "interp": (P + "comboreduct/interpreter/interpreter.py", "interpreter_visitor.__call__"),
    "vertex": (P + "comboreduct/combo/vertex.py", "get_contin"),
    "tree": (P + "util/tree.py", "tree.begin"),
    "json": ("/usr/lib/python3.14/json/encoder.py", "encode"),
    "tele": (P + "gomea/telemetry.py", "Telemetry.emit"),
    "fos": (P + "gomea/fos.py", "build_lt"),
    "proc": ("", 'process 1:"python"'),
}
NAMES = list(F)
IDX = {n: i for i, n in enumerate(NAMES)}
BASE = ["proc", "boot", "exec", "driver"]
STACKS = {  # root to leaf
    "eval": BASE + ["opt", "oracle", "iscorer", "bscore", "terms", "fitterms", "interp",
                    "vertex"],
    "tls": BASE + ["opt", "oracle", "iscorer", "bscore", "terms", "fitterms", "lsq"],
    "reduct": BASE + ["opt", "oracle", "iscorer", "getcand", "reduct", "tree"],
    "knobs": BASE + ["opt", "oracle", "iscorer", "getcand", "tree"],
    "gomea": BASE + ["opt", "gom", "fos"],
    "score": BASE + ["opt", "oracle", "bscore", "vertex"],
    "harness": BASE + ["opt", "tele", "json"],
    "other": BASE,  # the driver itself
    "nomatch": ["proc", "json"],
}
BUCKETS = rep.Buckets.load(rep.DEFAULT_BUCKETS)


def bucket_of(stack):
    return BUCKETS.stack([BUCKETS.frame(*F[n]) for n in stack])


@pytest.mark.parametrize("want", ["eval", "tls", "reduct", "knobs", "gomea", "score", "harness",
                                  "other"])
def test_the_first_frame_from_the_leaf_decides(want):
    excl, incl = bucket_of(STACKS[want])
    assert excl == want
    assert "harness" in incl  # moses_exec and the boot string are on every stack


def test_a_stack_without_a_rule_is_other_and_generic_frames_inherit():
    assert bucket_of(STACKS["nomatch"]) == ("other", {"other"})
    assert BUCKETS.frame(*F["vertex"]) is None and BUCKETS.frame(*F["tree"]) is None
    assert BUCKETS.frame(*F["json"]) is None and BUCKETS.frame(*F["proc"]) is None
    # cProfile gives the bare method name; py-spy the qualified one: both match
    assert BUCKETS.frame(P + "moses/scoring/bscores.py", "_terms_bscore") == "tls"
    assert BUCKETS.frame(P + "moses/scoring/bscores.py", "__call__") == "score"
    excl, incl = bucket_of(STACKS["eval"])
    assert incl == {"eval", "tls", "score", "gomea", "harness", "other"}


def test_every_rule_names_a_known_bucket_and_the_spec_buckets():
    spec = json.loads(rep.DEFAULT_BUCKETS.read_text())
    assert spec["buckets"] == ["eval", "tls", "reduct", "knobs", "gomea", "score", "harness",
                               "other"]
    assert all(r["bucket"] in spec["buckets"] and r["path"] for r in spec["rules"])


def test_every_rule_path_exists_in_the_source():
    for r in json.loads(rep.DEFAULT_BUCKETS.read_text())["rules"]:
        if r["path"].startswith(("pymoses/", "tools/")):
            assert (REPO / r["path"]).exists(), r["path"]


# ---- made-up runs


def speedscope(order: list[str]) -> dict:
    frames = [{"name": F[n][1], "file": F[n][0], "line": 1, "col": None} for n in NAMES]
    samples = [[IDX[n] for n in STACKS[b]] for b in order]
    return {"$schema": "https://www.speedscope.app/file-format-schema.json",
            "shared": {"frames": frames},
            "profiles": [{"type": "sampled", "name": "Process 1 Thread 1", "unit": "seconds",
                          "startValue": 0, "endValue": len(order) * 0.02,
                          "samples": samples, "weights": [0.02] * len(samples)}]}


def pstats_dict(own: dict[str, float], edges: dict[tuple[str, str], float]) -> dict:
    """own: {function: own time}; edges: {(caller, callee): time of the callee under it}."""
    out = {}
    for n, tt in own.items():
        callers = {}
        for (c, d), t in edges.items():
            if d == n:
                callers[(F[c][0], 1, F[c][1].split(".")[-1])] = (1, 10, t, t)
        out[(F[n][0], 1, F[n][1].split(".")[-1])] = (10, 10, tt, tt, callers)
    return out


def put_run(res: Path, arm: str, ds: str, split: int, *, order=None, pst=None, status="ok",
            n_evals=100000, program="+($1 $2)", wall=1000.0, cpu=900.0, run_cpu=880.0,
            fallback=False, n_train=500):
    run_id = f"{ds}__{arm}__s{split}"
    d = res / "phase1bt" / rep.DIRS[arm] / "runs" / run_id
    d.mkdir(parents=True)
    prof = None
    if order is not None:
        with gzip.open(d / f"{run_id}.speedscope.json.gz", "wt") as fh:
            json.dump(speedscope(order), fh)
        prof = {"tool": "py-spy", "version": "py-spy 0.4.4", "file": f"{run_id}.speedscope.json.gz",
                "samples": len(order), "errors": 0, "exit_code": 0, "run_cpu_s": run_cpu,
                "argv": ["py-spy", "record"]}
    if pst is not None:
        with gzip.open(d / f"{run_id}.pstats.gz", "wb") as fh:
            fh.write(marshal.dumps(pst))
        prof = {"tool": "cprofile", "version": "cProfile (Python 3.14.0)",
                "file": f"{run_id}.pstats.gz", "exit_code": 0, "argv": ["python", "-c", "..."]}
        if fallback:
            prof.update(requested="py-spy", fallback="cprofile")
    s = {"run_id": run_id, "task": ds, "arm": arm, "seed": split, "status": status,
         "n_evals": n_evals, "n_train": n_train, "cpu_s": cpu, "wall_s": wall,
         "final_program": program, "test_nmse": 0.987654321, "train_nmse": 0.123456789,
         "val_nmse": 0.55555, "test_nmse_clipped": 0.44444,
         **({"profiler": prof} if prof else {})}
    (d / "summary.json").write_text(json.dumps(s))
    return d


DS = ["Air", "Con", "EnC", "EnH", "Tow", "Yac"]


def run_report(tmp_path, res, state=None):
    out = tmp_path / "out"
    argv = ["--results", str(res), "--out", str(out)]
    if state is not None:
        argv += ["--state", str(state)]
    assert rep.main(argv) == 0
    return out, json.loads((out / "verdict.json").read_text())


def rows(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open()))


def by(rs, *keys):
    return {tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]: r for r in rs}


def test_each_run_has_the_same_weight(tmp_path):
    res = tmp_path / "res"
    # Air s81: 300 samples, all eval; Air s86: 30 samples, all gomea
    put_run(res, "PROF-SPY", "Air", 81, order=["eval"] * 300)
    put_run(res, "PROF-SPY", "Air", 86, order=["gomea"] * 30)
    out, v = run_report(tmp_path, res)
    m = by(rows(out / "main.csv"), "bucket")
    assert float(m["eval"]["mean_excl"]) == pytest.approx(0.5)  # not 300/330
    assert float(m["gomea"]["mean_excl"]) == pytest.approx(0.5)
    assert float(m["eval"]["min_excl"]) == 0 and float(m["eval"]["max_excl"]) == 1
    assert m["eval"]["runs"] == "2"
    pd = by(rows(out / "per_dataset.csv"), "dataset", "bucket")
    assert float(pd[("Air", "eval")]["mean"]) == pytest.approx(0.5)
    assert v["prof_spy_runs_used"] == 2 and v["profile_sources"] == ["py-spy"]


def test_thirds_inclusive_harness_and_targets(tmp_path):
    res = tmp_path / "res"
    order = ["eval"] * 30 + ["gomea"] * 30 + ["reduct"] * 20 + ["harness"] * 10
    for ds in DS:
        for sp in (81, 86):
            put_run(res, "PROF-SPY", ds, sp, order=order)
    out, v = run_report(tmp_path, res)
    th = by(rows(out / "per_third.csv"), "third", "bucket")
    assert float(th[("early", "eval")]["mean"]) == pytest.approx(1.0)
    assert float(th[("middle", "gomea")]["mean"]) == pytest.approx(1.0)
    assert float(th[("late", "reduct")]["mean"]) == pytest.approx(20 / 30)
    assert float(th[("late", "harness")]["mean"]) == pytest.approx(10 / 30)
    m = by(rows(out / "main.csv"), "bucket")
    assert float(m["eval"]["mean_excl"]) == pytest.approx(30 / 90)
    assert float(m["eval"]["mean_excl_without_harness"]) == pytest.approx(30 / 80)
    assert m["harness"]["mean_excl_without_harness"] == ""
    # inclusive: the eval stack has tls, score, gomea, harness and other frames above eval
    assert float(m["harness"]["mean_incl"]) == pytest.approx(1.0)
    assert float(m["tls"]["mean_incl"]) == pytest.approx(30 / 90)
    assert float(m["gomea"]["mean_incl"]) == pytest.approx(1.0)
    assert float(m["tls"]["mean_excl"]) == 0
    assert v["targets"] == ["eval", "gomea"]
    assert v["target_rule"] == "algorithm bucket share >= 30 %"
    assert v["spread_over_20pp"]["per_third"]["eval"] == pytest.approx(1.0)
    assert v["spread_over_20pp"]["per_dataset"] == {}
    top = rows(out / "top_functions.csv")
    assert top[0]["function"] in ("pymoses/comboreduct/combo/vertex.py:get_contin",
                                  "pymoses/gomea/fos.py:build_lt")
    ev = by(rows(out / "eval_cost.csv"), "dataset")
    assert float(ev["Air"]["eval_cpu_s_per_eval_per_row"]) == pytest.approx(
        (30 / 90) * 880.0 / 100000 / 500)
    assert ev["Air"]["cpu_source"] == "run_cpu_s"
    assert v["notes"] == []


def test_without_a_bucket_of_30_percent_the_two_largest_are_the_targets(tmp_path):
    res = tmp_path / "res"
    order = (["eval"] * 25 + ["tls"] * 20 + ["score"] * 15 + ["reduct"] * 15 + ["knobs"] * 15
             + ["gomea"] * 10)
    put_run(res, "PROF-SPY", "Air", 81, order=order)
    _, v = run_report(tmp_path, res)
    assert v["targets"] == ["eval", "tls"] and "two largest" in v["target_rule"]


def test_harness_and_other_are_never_targets(tmp_path):
    """Amendment R1, N2: only eval, tls, reduct, knobs, gomea and score can be targets."""
    res = tmp_path / "res"
    order = ["harness"] * 40 + ["other"] * 35 + ["eval"] * 15 + ["gomea"] * 10
    put_run(res, "PROF-SPY", "Air", 81, order=order)
    out, v = run_report(tmp_path, res)
    m = by(rows(out / "main.csv"), "bucket")
    assert float(m["harness"]["mean_excl"]) == pytest.approx(0.40)  # reported
    assert float(m["other"]["mean_excl"]) == pytest.approx(0.35)
    assert v["targets"] == ["eval", "gomea"]
    assert v["target_rule"].startswith("no algorithm bucket reaches 30 %")


def test_identity_and_overhead_against_ref_plain(tmp_path):
    """Amendment R1, I3: the CPU ratio (run_cpu_s of PROF-SPY / cpu_s of REF-PLAIN) is the
    check with the flag; the wall ratio is secondary, without a flag."""
    res = tmp_path / "res"
    put_run(res, "PROF-SPY", "Air", 81, order=["eval"] * 10, wall=1050.0, cpu=1300.0,
            run_cpu=1150.0)
    put_run(res, "PROF-SPY", "Tow", 81, order=["eval"] * 10, wall=1210.0, n_evals=99990,
            cpu=1200.0, run_cpu=1050.0)
    put_run(res, "PROF-SPY", "Con", 81, order=["eval"] * 10)
    put_run(res, "REF-PLAIN", "Air", 81, wall=1000.0, cpu=1000.0)
    put_run(res, "REF-PLAIN", "Tow", 81, wall=1000.0, cpu=1000.0, program="+($1 $3)")
    out, v = run_report(tmp_path, res)
    ids = by(rows(out / "identity.csv"), "dataset")
    assert set(ids) == {"Air", "Tow"}  # Con has no REF-PLAIN run
    assert ids["Air"]["same_n_evals"] == "True" and ids["Air"]["same_final_program"] == "True"
    assert ids["Tow"]["same_n_evals"] == "False" and ids["Tow"]["same_final_program"] == "False"
    oh = by(rows(out / "overhead.csv"), "dataset")
    assert float(oh["Air"]["cpu_ratio"]) == pytest.approx(1.15) and oh["Air"]["flagged"] == "True"
    assert oh["Air"]["spy_cpu_source"] == "run_cpu_s"  # not cpu_s, which includes py-spy
    assert float(oh["Air"]["wall_ratio"]) == pytest.approx(1.05)
    assert float(oh["Tow"]["cpu_ratio"]) == pytest.approx(1.05) and oh["Tow"]["flagged"] == "False"
    assert float(oh["Tow"]["wall_ratio"]) == pytest.approx(1.21)
    assert oh["Tow"]["wall_above_1_10"] == "True"
    assert v["identity_all_same"] is False and v["identity_pairs"] == 2
    assert v["overhead_check"] == "cpu_ratio" and v["overhead_flagged"] == ["Air:s81"]
    assert v["overhead_wall_above_1_10"] == ["Tow:s81"]
    assert rep.WALL_NOTE in v["notes"] and rep.WALL_NOTE in (out / "report.md").read_text()


def test_runs_that_are_not_ok_do_not_count(tmp_path):
    res = tmp_path / "res"
    put_run(res, "PROF-SPY", "Air", 81, order=["eval"] * 10)
    put_run(res, "PROF-SPY", "Air", 86, order=["gomea"] * 10, status="timeout")
    put_run(res, "PROF-SPY", "Con", 81)  # no profile file
    out, v = run_report(tmp_path, res)
    assert v["prof_spy_runs_used"] == 1
    assert {s["run_id"] for s in v["prof_spy_runs_skipped"]} == {"Air__PROF-SPY__s86",
                                                                 "Con__PROF-SPY__s81"}
    assert float(by(rows(out / "main.csv"), "bucket")["eval"]["mean_excl"]) == 1.0


def _pst():
    # own time: interp 6 s (eval), vertex 2 s (generic: under interp 1.5 s, under bscore 0.5 s),
    # fos 1 s (gomea), json 1 s (generic, under telemetry: harness)
    return pstats_dict(
        {"interp": 6.0, "vertex": 2.0, "fos": 1.0, "json": 1.0, "bscore": 0.0, "tele": 0.0},
        {("interp", "vertex"): 1.5, ("bscore", "vertex"): 0.5, ("tele", "json"): 1.0,
         ("bscore", "interp"): 6.0})


def test_pstats_buckets_go_up_the_callers():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.pstats.gz"
        with gzip.open(p, "wb") as fh:
            fh.write(marshal.dumps(_pst()))
        prof = rep.pstats_profile(p, BUCKETS)
    assert prof["total"] == pytest.approx(10.0)
    assert prof["excl"]["eval"] == pytest.approx(7.5)
    assert prof["excl"]["score"] == pytest.approx(0.5)
    assert prof["excl"]["gomea"] == pytest.approx(1.0)
    assert prof["excl"]["harness"] == pytest.approx(1.0)
    assert prof["incl"] is None and prof["thirds"] is None


def test_the_cprofile_fallback_and_prof_cprof(tmp_path):
    res, state = tmp_path / "res", tmp_path / "state"
    state.mkdir()
    (state / "profiler.json").write_text(json.dumps({"profiler_fallback": "cprofile"}))
    put_run(res, "PROF-SPY", "Air", 81, pst=_pst(), fallback=True)
    put_run(res, "PROF-CPROF", "Air", 81, pst=_pst())
    out, v = run_report(tmp_path, res, state)
    assert v["profiler_fallback"] == "cprofile" and v["profile_sources"] == ["cprofile"]
    assert rep.FALLBACK_NOTE in v["notes"] and rep.CYCLE_NOTE in v["notes"]
    assert rep.FALLBACK_NOTE in (out / "report.md").read_text()
    assert rep.CYCLE_NOTE in (out / "report.md").read_text()
    m = by(rows(out / "main.csv"), "bucket")
    assert float(m["eval"]["mean_excl"]) == pytest.approx(0.75)
    assert m["eval"]["mean_incl"] == ""
    assert all(r["mean"] == "" for r in rows(out / "per_third.csv"))
    cp = rows(out / "cprof_top.csv")
    assert cp[0]["function"] == "pymoses/comboreduct/interpreter/interpreter.py:__call__"
    assert cp[0]["ncalls"] == "10" and float(cp[0]["tottime_per_call_us"]) == pytest.approx(6e5)
    assert cp[0]["bucket"] == "eval"


def test_the_fallback_note_from_the_summaries_alone(tmp_path):
    res = tmp_path / "res"
    put_run(res, "PROF-SPY", "Air", 81, pst=_pst(), fallback=True)
    _, v = run_report(tmp_path, res)
    assert v["profiler_fallback"] == "cprofile" and rep.FALLBACK_NOTE in v["notes"]


def test_the_report_never_reads_or_prints_an_nmse(tmp_path, capsys):
    res = tmp_path / "res"
    put_run(res, "PROF-SPY", "Air", 81, order=["eval"] * 10)
    put_run(res, "REF-PLAIN", "Air", 81)
    put_run(res, "PROF-CPROF", "Air", 81, pst=_pst())
    runs = rep.load_runs(res)
    assert all("nmse" not in k for v in runs.values() for s in v for k in s)
    out, _ = run_report(tmp_path, res)
    text = capsys.readouterr().out + "".join(p.read_text() for p in out.iterdir())
    assert "nmse" not in text.lower()
    for x in ("0.987654", "0.123456", "0.55555", "0.44444"):
        assert x not in text


def test_no_prof_spy_runs_is_an_error(tmp_path):
    assert rep.main(["--results", str(tmp_path), "--out", str(tmp_path / "o")]) == 1
