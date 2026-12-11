"""Server round 21 (phase 1bq, level A): the fixture rules and manifests
(`tools/gomea/round21_fixtures.py`), the exemplar of each split in the regression runner
(`moses_sr_runner.py`, `exemplars`) and the report (`tools/gomea/round21_report.py`), as
`SERVER-ROUND21-PREREGISTRATION.md` registers them. No MOSES search runs here."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "gomea"))
sys.path.insert(0, str(REPO / "tests" / "server"))
import moses_sr_runner as runner  # noqa: E402
import round21_fixtures as rf  # noqa: E402
import round21_report as rr  # noqa: E402

from benchmarks.gomea.manifest import load_manifest, manifest_hash  # noqa: E402
from benchmarks.gomea.stats import holm, wilcoxon_signed_rank  # noqa: E402

COMMIT = "0" * 40
MUX = [f"and($1 ${k})" for k in range(4, 12)]  # 8 distinct programs that do not solve mux11


def fake_fixtures(con_ext=True) -> dict:
    con = {str(k): {"exemplar": f"+(*(0.5 ${k - 80 if k < 89 else 1}) $2)", "index": 2}
           for k in rf.CON_SPLITS}
    ext = {str(k): ({"exemplar": f"*(2 ${(k % 8) + 1})", "index": 6} if con_ext else None)
           for k in rf.CON_SPLITS}
    return {"maj5": {"fixtures": rf.maj5_fixtures()},
            "mux11": {"fixtures": {f"mux11-x{i}": {"exemplar": MUX[i]} for i in range(4)}},
            "Con": {"fixtures": con, "ext_fixtures": ext}}


# ---- the selection rules


def test_pick_indices_takes_2_and_6_else_the_last_and_never_the_start():
    assert rf.pick_indices(list("abcdefgh"), (2, 6)) == [2, 6]
    assert rf.pick_indices(list("abcde"), (2, 6)) == [2, 4]
    assert rf.pick_indices(list("abc"), (2, 6)) == [2]
    assert rf.pick_indices(list("ab"), (2, 6)) == [1]
    assert rf.pick_indices(["true"], (2, 6)) == []


def test_select_mux11_drops_solved_and_repeats_and_adds_seeds_in_order():
    caps = {911: ["true", "a", "b", "c"], 912: ["true", "x", "b", "y", "z", "s", "t"],
            913: ["true", "p", "q", "r", "u", "v", "w"]}
    wrong = {"b": 5, "c": 7, "t": 0, "q": 3, "w": 9}
    fx = rf.select_mux11(caps, lambda e: wrong[e])
    # 911: indices 2 (b), 3 (c, the last); 912: index 2 is b again, index 6 is t (solved);
    # 913: q and w
    assert [(f["seed"], f["index"], f["exemplar"]) for f in fx.values()] == [
        (911, 2, "b"), (911, 3, "c"), (913, 2, "q"), (913, 6, "w")]
    assert list(fx) == ["mux11-x0", "mux11-x1", "mux11-x2", "mux11-x3"]
    assert rf.select_mux11({911: caps[911]}, lambda e: wrong[e]).keys() == {
        "mux11-x0", "mux11-x1"}


def test_select_con_index_2_and_the_extension_fixture():
    fx, ext = rf.select_con(list("abcdefgh"))
    assert (fx["index"], fx["exemplar"], ext["index"], ext["exemplar"]) == (2, "c", 6, "g")
    fx, ext = rf.select_con(list("abcd"))
    assert (fx["index"], ext["index"]) == (2, 3)
    fx, ext = rf.select_con(["0", "a"])
    assert fx["index"] == 1 and ext is None
    assert rf.select_con(["0"]) == (None, None)


def test_wrong_rows_of_mux11():
    assert rf.wrong_rows_mux11("true") == 1024


# ---- the manifests


def test_stage_1_configuration(tmp_path):
    names = rf.write_config(fake_fixtures(), tmp_path, COMMIT)
    assert names == ["bool.json", "bool-mux11.json", "sr.json"]
    assert json.loads((tmp_path / "spec.json").read_text()) == json.loads(
        (REPO / "configs/gomea/phase1bq/spec.json").read_text())
    maj = load_manifest(tmp_path / "bool.json")
    mux = load_manifest(tmp_path / "bool-mux11.json")
    assert sorted(maj["tasks"]) == [f"maj5-x{i}" for i in range(4)]
    assert maj["seeds"] == list(range(21001, 21011)) and mux["seeds"] == [21001, 21002, 21003]
    for m in (maj, mux):
        assert m["commit"] == COMMIT and m["budget"]["argv"] == ["-m", "100000"]
        assert list(m["arms"]) == rf.ARMS
        for t in m["tasks"].values():
            assert t["argv"][-2:] == ["-g", "1"] and t["argv"][-4] == "-e"
    frozen = json.loads((REPO / "configs/gomea/phase1/frozen_fixtures.json").read_text())
    assert maj["tasks"]["maj5-x2"]["argv"][-3] == frozen["tasks"]["maj5-x2"]["exemplar"]
    sr = json.loads((tmp_path / "sr.json").read_text())
    assert sr["splits"] == rf.CON_SPLITS and sr["datasets"] == ["Con"]
    assert sr["mem_limit_mb"] == 8192 and sr["wall_cap_s"] == 36000
    n = sum(len(m["tasks"]) * len(m["seeds"]) * len(m["arms"]) for m in (maj, mux))
    assert (n, len(sr["splits"]) * len(sr["arms"])) == (312, 60)  # 372 runs


@pytest.mark.parametrize("arm", rf.ARMS)
def test_every_command_line_parses_with_the_real_cli(arm, tmp_path):
    from test_plan19 import cli

    rf.write_config(fake_fixtures(), tmp_path, COMMIT)
    n = int(arm.split("-N")[1])
    fos = "lt-b" if arm.startswith("LTB") else "rt"
    for f in ("bool.json", "bool-mux11.json"):
        m = json.loads((tmp_path / f).read_text())
        for t in m["tasks"].values():
            pp, ns = cli(m["common_argv"] + t["argv"] + m["arms"][arm]["argv"]
                         + m["budget"]["argv"] + ["-r", "21001"])
            gp = pp.gomea_params
            assert ns.opt_algo == "gomea" and gp.fos == fos and gp.pop_size == n
            assert gp.restarts == 100000 and gp.genotype_memo and gp.trace
            assert gp.max_evals_per_deme is None and ns.max_evals == 100000
            assert len(pp.exemplars) == 1 and ns.max_gens == 1
    m = json.loads((tmp_path / "sr.json").read_text())
    jobs = [j for j in runner.expand(m, tmp_path / "out", REPO) if j["arm"] == arm]
    assert [j["seed"] for j in jobs] == rf.CON_SPLITS
    for j in jobs:
        assert "{exemplar}" not in j["argv"]
        assert j["argv"][j["argv"].index("-e") + 1] == m["exemplars"]["Con"][str(j["seed"])]
        pp, ns = cli(runner.moses_argv(j, tmp_path, 100)[1:])
        gp = pp.gomea_params
        assert pp.linear_scaling == "terms" and gp.fos == fos and gp.pop_size == n
        assert gp.restarts == 100000 and gp.contin == "copy" and gp.deme_store == "accepted"
        assert gp.accept_complexity_ratio == 0.125 and ns.max_evals == 100000
        assert ns.max_gens == 1 and len(pp.exemplars) == 1


def test_con_arms_are_base_tls_with_a_fixed_n_the_fos_the_restarts_and_the_exemplar():
    base = json.loads((REPO / "configs/gomea/phase1bk/sr.json").read_text())["arms"]["BASE-TLS"]
    want = [x for x in base["argv"]]
    i = want.index("--gomea-pop-size")
    del want[i:i + 4]  # --gomea-pop-size dynamic --hc-fraction-of-nn 0.05
    for arm in rf.ARMS:
        n, fos = int(arm.split("-N")[1]), "lt-b" if arm.startswith("LTB") else "rt"
        got = rf.sr_arm_argv(n, fos)
        assert got[:6] == ["-a", "gomea", "--gomea-fos", fos, "--gomea-pop-size", str(n)]
        assert got[6:-6] == [x for x in want if x not in ("-a", "gomea", "--gomea-fos", "lt-b")]
        assert got[-6:] == ["--gomea-restarts", "100000", "-e", "{exemplar}", "-g", "1"]


def test_extension_configuration(tmp_path):
    names = rf.write_config(fake_fixtures(), tmp_path, COMMIT, stage=2, problems=("mux11", "Con"))
    assert names == ["bool.json", "sr.json"]  # the first Boolean manifest is bool.json
    m = json.loads((tmp_path / "bool.json").read_text())
    assert m["name"] == "phase1bq-ext-mux11" and m["seeds"] == [21004, 21005, 21006]
    sr = json.loads((tmp_path / "sr.json").read_text())
    assert sr["name"] == "phase1bq-ext-sr" and sr["exemplars"]["Con"]["81"] == "*(2 $2)"
    names = rf.write_config(fake_fixtures(con_ext=False), tmp_path / "b", COMMIT, stage=2,
                            problems=("maj5", "Con"))
    assert names == ["bool.json"]
    assert json.loads((tmp_path / "b/bool.json").read_text())["seeds"] == list(range(21011, 21021))


# ---- the runner's exemplar of each split


def _sr(argv, exemplars=None):
    m = {"name": "t", "datasets_dir": "x", "datasets": ["Con"], "splits": [81, 82],
         "wall_cap_s": 10, "arms": {"A": {"binary": "b", "budget": {"evals": 5}, "argv": argv}}}
    if exemplars is not None:
        m["exemplars"] = exemplars
    return m


def test_the_runner_puts_the_exemplar_of_each_split(tmp_path):
    jobs = runner.expand(_sr(["-e", "{exemplar}", "-g", "1"],
                             {"Con": {"81": "$1", "82": "*(2 $3)"}}), tmp_path, REPO)
    assert [j["argv"] for j in jobs] == [["-e", "$1", "-g", "1"], ["-e", "*(2 $3)", "-g", "1"]]
    plain = runner.expand(_sr(["-g", "1"]), tmp_path, REPO)
    assert [j["argv"] for j in plain] == [["-g", "1"], ["-g", "1"]]


@pytest.mark.parametrize("argv, exemplars, message", [
    (["-e", "{exemplar}"], None,
     "arm A: the argv has {exemplar} but the manifest has no exemplars"),
    (["-e", "{exemplar}"], {"Con": {"81": "$1"}},
     "arm A: no exemplar for Con split 82 in the manifest"),
    (["-e", "{exemplar}"], {"Con": {81: "$1"}}, "exemplars must map"),
    (["-e", "{exemplar}"], {"Con": {"81": ""}}, "exemplars must map"),
])
def test_the_runner_refuses_a_bad_exemplar_map(argv, exemplars, message, tmp_path):
    with pytest.raises(ValueError) as exc:
        runner.expand(_sr(argv, exemplars), tmp_path, REPO)
    assert str(exc.value).startswith(message)


# ---- the report


def _write_run(d: Path, s: dict, init: str, restarts: list[str], rate=(10, 100)):
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps(s))
    ev = [{"type": "init", "genotypes_sha256": init}]
    ev += [{"type": "restart", "restart": i + 1, "genotypes_sha256": h}
           for i, h in enumerate(restarts)]
    ev += [{"type": "generation", "generation": 0, "restart": 0,
            "stats": {"accepted_improving": rate[0], "evaluated": rate[1]}},
           {"type": "generation", "generation": 0, "restart": 1,
            "stats": {"accepted_improving": rate[0], "evaluated": rate[1] * 3}},
           {"type": "end", "generations": 2, "ledger": {"memo_hits": 7},
            "restarts": {"count": len(restarts)}}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\n")


def error_of(problem, fos, n, fixture, seed):
    """A synthetic error: LT-B gains at N = 1,024 on maj5 only."""
    if problem == "maj5":
        return 1 if (fos == "LTB" and n == 1024) else 3
    if problem == "mux11":
        return 100 + seed % 7
    return 20.0 + (seed % 3)


def build_rig(tmp_path, *, fail=None, mismatch=None):
    state, res = tmp_path / "state", tmp_path / "res"
    fixtures = fake_fixtures()
    (state / "round21").mkdir(parents=True)
    (state / "round21/fixtures.json").write_text(json.dumps(fixtures))
    rf.write_config(fixtures, state / "phase1bq", COMMIT)
    for f in ("bool.json", "bool-mux11.json"):
        m = json.loads((state / "phase1bq" / f).read_text())
        rd = res / "1" / f"{m['name']}-{manifest_hash(m)}" / "runs"
        problem = rf.problem_of(next(iter(m["tasks"])))
        for t in m["tasks"]:
            for seed in m["seeds"]:
                for arm in m["arms"]:
                    fos, n = arm.split("-N")
                    e = error_of(problem, fos, int(n), t, seed)
                    s = {"task": t, "arm": arm, "seed": seed, "status": "ok", "best_raw": -e,
                         "best_cpx": 10 + int(n) // 256, "cpu_s": 100.0, "n_calls": 100000,
                         "success": e == 0, "evals_to_target": None}
                    if fail == (t, seed, arm):
                        s["status"] = "failed"
                    init = f"{t}-{seed}-{n}"
                    rs = [f"{init}-r{i}" for i in range(3 if fos == "LTB" else 2)]
                    if mismatch == (t, seed, arm):
                        init = "other"
                    _write_run(rd / f"{t}__{arm}__s{seed}", s, init, rs,
                               rate=(20, 100) if fos == "LTB" else (10, 100))
    m = json.loads((state / "phase1bq/sr.json").read_text())
    rd = res / "phase1bq" / m["name"] / "runs"
    for k in m["splits"]:
        for arm in m["arms"]:
            fos, n = arm.split("-N")
            e = error_of("Con", fos, int(n), "Con", k)
            s = {"task": "Con", "arm": arm, "seed": k, "status": "ok", "first_train_nmse": e,
                 "train_nmse": e + 1, "test_nmse": e + 3, "cpu_s": 50.0, "n_evals": 100000,
                 "final_program": "+($1 $2)"}
            _write_run(rd / f"Con__{arm}__s{k}", s, f"Con-{k}-{n}", [])
    return state, res


def _csv(path):
    import csv
    with path.open() as fh:
        return list(csv.DictReader(fh))


def test_the_report_gives_the_registered_tests_and_the_exact_values(tmp_path):
    state, res = build_rig(tmp_path)
    out = tmp_path / "r1"
    assert rr.main(["--stage", "1", "--state", str(state), "--results", str(res),
                    "--out", str(out), "--ext-out", str(state / "phase1bq-ext")]) == 0
    v = json.loads((out / "verdict.json").read_text())
    assert v["runs"] == 372 and v["failed"] == 0
    prim = {r["problem"]: r for r in _csv(out / "primary.csv")}
    # maj5: d = log(2/4) - log(4/4) for each of the 40 pairs
    assert prim["maj5"]["pairs"] == "40" and prim["maj5"]["lower"] == "40"
    assert math.isclose(float(prim["maj5"]["G"]), 0.5)
    p = wilcoxon_signed_rank([math.log(0.5)] * 40)[1]
    assert math.isclose(float(prim["maj5"]["p"]), p)
    assert math.isclose(float(prim["maj5"]["holm_p"]), holm([p, 1.0, 1.0])[0])
    assert v["primary"] == {"maj5": "grows", "mux11": "tie", "Con": "tie"}
    assert prim["mux11"]["pairs"] == "12" and prim["Con"]["pairs"] == "10"
    assert v["extend"] == [] and not (state / "phase1bq-ext").exists()
    assert v["level_b"] == "propose level B for maj5; the user decides"
    assert v["pairing"] == {"compared": 186, "init_mismatch": 0, "restart_mismatch": 0,
                            "missing": 0}
    agg = {(r["problem"], r["arm"]): r for r in _csv(out / "aggregate.csv")}
    a = agg[("maj5", "LTB-N1024")]
    assert (a["runs"], a["solved"]) == ("40", "0")
    assert float(a["mean_error"]) == float(a["median_error"]) == 1.0
    assert [float(a[k]) for k in ("median_size", "mean_size", "median_cpu_s", "mean_cpu_s",
                                  "median_evals")] == [14, 14, 100, 100, 100000]
    assert float(agg[("maj5", "RT-N1024")]["mean_error"]) == 3.0
    assert float(a["median_improvement_rate"]) == pytest.approx(40 / 400)
    assert float(a["median_improvement_rate_gen0"]) == pytest.approx(0.2)
    assert float(a["median_restarts"]) == 3 and float(a["median_memo_hits"]) == 7
    c = agg[("Con", "RT-N16")]
    assert float(c["median_test_nmse"]) == pytest.approx(24.0)
    assert float(c["median_gap"]) == pytest.approx(2.0)
    sec = {(r["family"], r["problem"], r["n"]): r for r in _csv(out / "secondary.csv")}
    assert sec[("S1", "maj5", "1024")]["verdict"] == "LT-B better"
    assert sec[("S1", "maj5", "16")]["verdict"] == "tie"
    assert float(sec[("S2", "maj5", "16")]["mean_diff"]) == pytest.approx(0.05)
    assert {r["problem"] for r in _csv(out / "descriptive.csv")} == {"maj5", "mux11", "Con"}
    assert len(_csv(out / "per_fixture.csv")) == 4 * 6 + 4 * 6 + 6


def test_failed_runs_and_pairing_mismatches(tmp_path):
    state, res = build_rig(tmp_path, fail=("mux11-x0", 21001, "RT-N1024"),
                           mismatch=("maj5-x1", 21004, "RT-N256"))
    out = tmp_path / "r1"
    rr.main(["--stage", "1", "--state", str(state), "--results", str(res), "--out", str(out)])
    v = json.loads((out / "verdict.json").read_text())
    assert v["failed"] == 1 and v["pairing"]["init_mismatch"] == 1
    bad = [r for r in _csv(out / "pairing.csv") if r["status"] == "MISMATCH"]
    assert [(r["fixture"], r["seed"], r["n"]) for r in bad] == [("maj5-x1", "21004", "256")]
    agg = {(r["problem"], r["arm"]): r for r in _csv(out / "aggregate.csv")}
    assert agg[("mux11", "RT-N1024")]["failed"] == "1"
    assert agg[("mux11", "RT-N1024")]["mean_error"] == "inf"


def test_log_ratio_of_failed_runs():
    assert rr.log_ratio(math.inf, math.inf) == 0
    assert rr.log_ratio(math.inf, 3) == rr.BIG and rr.log_ratio(3, math.inf) == -rr.BIG
    assert rr.tilde("maj5", 0) == 1 and rr.tilde("Con", 0.5) == 0.5


def test_verdict_rule_and_extension(tmp_path, monkeypatch):
    assert rr.rule(0.01, 0.85, "grows", "shrinks", True) == "grows"
    assert rr.rule(0.01, 0.95, "grows", "shrinks", True) == "tie"
    assert rr.rule(0.01, 1.2, "grows", "shrinks", True) == "shrinks"
    assert rr.rule(0.1, 0.5, "grows", "shrinks", True) == "extend"
    assert rr.rule(0.1, 0.5, "grows", "shrinks", False) == "tie"
    state, res = build_rig(tmp_path)
    real = rr.primary

    def forced(idx, stage, stage1, can_extend):
        rows = real(idx, stage, stage1, can_extend)
        if stage == 1:
            for r in rows:
                if r["problem"] in ("mux11", "Con"):
                    r["verdict"] = "extend"
        return rows

    monkeypatch.setattr(rr, "primary", forced)
    out = state / "round21-report-stage1"
    rr.main(["--stage", "1", "--state", str(state), "--results", str(res), "--out", str(out),
             "--ext-out", str(state / "phase1bq-ext")])
    v = json.loads((out / "verdict.json").read_text())
    assert v["extend"] == ["mux11", "Con"] and v["extension_manifests"] == ["bool.json", "sr.json"]
    assert v["level_b"].startswith("provisional (extension of mux11, Con)")
    monkeypatch.setattr(rr, "primary", real)
    # stage 2 reads the extension runs too: a Con extension run is its own pair
    m = json.loads((state / "phase1bq-ext/sr.json").read_text())
    for k in m["splits"]:
        for arm in m["arms"]:
            _write_run(res / "phase1bq-ext" / m["name"] / "runs" / f"Con__{arm}__s{k}",
                       {"task": "Con", "arm": arm, "seed": k, "status": "ok",
                        "first_train_nmse": 5.0, "train_nmse": 5.0, "test_nmse": 6.0,
                        "cpu_s": 1.0, "n_evals": 100000, "final_program": "$1"}, "h", [])
    out2 = tmp_path / "r2"
    rr.main(["--stage", "2", "--state", str(state), "--results", str(res), "--out", str(out2)])
    v2 = json.loads((out2 / "verdict.json").read_text())
    prim = {r["problem"]: r for r in _csv(out2 / "primary.csv")}
    assert prim["Con"]["pairs"] == "20" and prim["maj5"]["pairs"] == "40"
    assert v2["primary"]["maj5"] == "grows"  # kept from stage 1
    assert v2["primary"]["Con"] in ("tie", "grows", "shrinks")  # a new verdict, never extend
    assert v2["extend"] == []


# ---- amendment A1 (2026-12-11; reviews F1, R1, R2): G = exp(mean d) over the finished pairs,
# the sign check, "undecided" above 25 % pairs with a failed run, failed runs per arm


def _idx(problem, errors):
    """{problem: {(fixture, seed): {arm: run}}} from a list of {arm: error} (inf = failed)."""
    return {problem: {("f", i): {a: {"error": e, "imp_rate": None,
                                     "status": "ok" if math.isfinite(e) else "timeout"}
                                 for a, e in es.items()}
                      for i, es in enumerate(errors)}}


GROW = {"LTB-N1024": 1, "RT-N1024": 3, "LTB-N16": 3, "RT-N16": 3}  # d = log(2/4) on maj5
CAN = {"maj5": True, "mux11": True, "Con": False}


def _con(d):
    """Con errors (e~ = e) with d = d; d = +-inf: LT-B or RT at N = 1,024 failed."""
    if d == math.inf:
        return {"LTB-N1024": math.inf, "RT-N1024": 1.0, "LTB-N16": 1.0, "RT-N16": 1.0}
    if d == -math.inf:
        return {"LTB-N1024": 1.0, "RT-N1024": math.inf, "LTB-N16": 1.0, "RT-N16": 1.0}
    return {"LTB-N1024": math.exp(d), "RT-N1024": 1.0, "LTB-N16": 1.0, "RT-N16": 1.0}


def _prim(problem, errors):
    rows = rr.primary(_idx(problem, errors), 1, None, CAN)
    return {x["problem"]: x for x in rows}[problem]


def test_effect_equals_a_hand_computation():
    e = rr.effect([1.0, 2.0, 3.0, rr.BIG], [True, True, True, False])  # 1 of 4 = 25 %
    assert e["mean_d_finished"] == 2.0 and math.isclose(e["G"], math.exp(2.0))
    assert (e["finished_pairs"], e["failed_pairs"], e["note"]) == (3, 1, "")
    e = rr.effect([1.0, 2.0, -rr.BIG], [True, True, False])  # 1 of 3 > 25 %
    assert math.isclose(e["G"], math.exp(1.5))
    assert e["note"] == "1 of 3 pairs (33.3 %) have a failed run; more than 25 %"
    e = rr.effect([], [])
    assert math.isnan(e["G"]) and e["note"] == "no pairs"


def test_one_failed_run_of_40_does_not_invert_the_verdict():
    """Review F1: 39 pairs grow, LT-B at N = 1,024 fails in one pair. Before A1: G = 1e304,
    "shrinks". After A1: G = exp(mean d of the 39 finished pairs) = 0.5, "grows"."""
    errors = [dict(GROW) for _ in range(40)]
    errors[7]["LTB-N1024"] = math.inf
    r = _prim("maj5", errors)
    assert (r["lower"], r["higher"]) == (39, 1)
    assert (r["finished_pairs"], r["failed_pairs"]) == (39, 1)
    assert math.isclose(r["mean_d_finished"], math.log(0.5)) and math.isclose(r["G"], 0.5)
    assert r["sign"] == -1 and r["holm_p"] < rr.ALPHA
    assert r["verdict"] == "grows"
    assert r["failed_runs"] == "LTB-N1024:1 RT-N1024:0 LTB-N16:0 RT-N16:0"
    assert r["note"] == ""


def test_the_full_report_with_one_failed_run_gives_grows(tmp_path):
    state, res = build_rig(tmp_path, fail=("maj5-x0", 21001, "LTB-N1024"))
    out = tmp_path / "r1"
    assert rr.main(["--stage", "1", "--state", str(state), "--results", str(res),
                    "--out", str(out)]) == 0
    v = json.loads((out / "verdict.json").read_text())
    assert v["failed"] == 1 and v["primary"]["maj5"] == "grows"
    assert v["primary_failed_runs"]["maj5"] == "LTB-N1024:1 RT-N1024:0 LTB-N16:0 RT-N16:0"
    assert v["primary_finished_pairs"]["maj5"] == "39 of 40"
    assert v["secondary_S1_finished_pairs"]["maj5:N1024"] == "39 of 40"
    prim = {r["problem"]: r for r in _csv(out / "primary.csv")}
    assert math.isclose(float(prim["maj5"]["G"]), 0.5)
    assert (prim["maj5"]["lower"], prim["maj5"]["higher"]) == ("39", "1")
    assert prim["maj5"]["finished_pairs"] == "39"
    assert "HL" not in prim["maj5"]


@pytest.mark.parametrize("failed_side", [math.inf, -math.inf])
def test_review_r1_6_of_20_failed_gives_undecided_and_no_crash(failed_side):
    """Review R1: n = 20, k = 6 pairs with a failed run on one side (both signs). The HL rule
    crashed (OverflowError). Now: G from the 14 finished pairs, 30 % failed: "undecided"."""
    errors = [_con(math.log(0.5)) for _ in range(14)] + [_con(failed_side) for _ in range(6)]
    r = _prim("Con", errors)
    assert (r["finished_pairs"], r["failed_pairs"]) == (14, 6)
    assert math.isclose(r["G"], 0.5)
    assert r["verdict"] == "undecided"
    assert r["note"] == "6 of 20 pairs (30.0 %) have a failed run; more than 25 %"


def test_review_r1_verdict_does_not_come_from_failed_runs():
    """Review R1: d = [-1]*13 + [3] + [-BIG]*6 gave HL = -2.5e11, G = 0.0 and "grows"."""
    errors = [_con(-1.0) for _ in range(13)] + [_con(3.0)] + [_con(-math.inf) for _ in range(6)]
    r = _prim("Con", errors)
    assert math.isclose(r["mean_d_finished"], (-13 + 3) / 14)
    assert 0 < r["G"] < 1 and r["verdict"] == "undecided"
    ds = [-1.0] * 13 + [3.0] + [-rr.BIG] * 6
    e = rr.effect(ds, [True] * 14 + [False] * 6)
    assert math.isclose(e["G"], math.exp(-10 / 14)) and e["note"]
    # S1 at N = 1,024 and S3 (RT) have the same 6 failed runs: also undecided / a note
    s1 = {(x["problem"], x["n"]): x for x in rr.secondary(_idx("Con", errors))
          if x["family"] == "S1"}
    assert s1[("Con", 1024)]["verdict"] == "undecided"
    s3 = {(x["problem"], x["fos"]): x for x in rr.descriptive(_idx("Con", errors))}
    assert s3[("Con", "RT")]["note"] and s3[("Con", "LTB")]["note"] == ""


def test_review_r2_many_ties_still_allow_a_verdict():
    """Review R2: 40 pairs, 29 ties, the 11 others all d = log 0.5. HL was 0 (forced "tie").
    Now G = exp(11 log 0.5 / 40) = 0.826 and the verdict is "grows"."""
    tie = {"LTB-N1024": 3, "RT-N1024": 3, "LTB-N16": 3, "RT-N16": 3}
    errors = [dict(tie) for _ in range(29)] + [dict(GROW) for _ in range(11)]
    r = _prim("maj5", errors)
    assert (r["ties"], r["lower"], r["median_d"]) == (29, 11, 0.0)
    assert math.isclose(r["G"], 0.5 ** (11 / 40)) and r["G"] <= 0.9
    assert r["holm_p"] < rr.ALPHA and r["sign"] == -1
    assert r["verdict"] == "grows"


def test_exactly_25_percent_failed_is_not_undecided():
    errors = [dict(GROW) for _ in range(40)]
    for i in range(10):  # RT at N = 1,024 fails: d = -BIG, the same direction as the others
        errors[i]["RT-N1024"] = math.inf
    r = _prim("maj5", errors)
    assert r["failed_pairs"] == 10 and r["note"] == "" and r["verdict"] == "grows"
    errors[10]["RT-N1024"] = math.inf  # 11 of 40 = 27.5 %
    r = _prim("maj5", errors)
    assert r["failed_pairs"] == 11 and r["verdict"] == "undecided"
    assert r["note"] == "11 of 40 pairs (27.5 %) have a failed run; more than 25 %"


def test_most_runs_failed_gives_undecided():
    errors = [dict(GROW) for _ in range(40)]
    for i in range(30):
        errors[i]["LTB-N1024"] = math.inf
    r = _prim("maj5", errors)
    assert math.isclose(r["G"], 0.5) and r["verdict"] == "undecided"
    assert r["note"] == "30 of 40 pairs (75.0 %) have a failed run; more than 25 %"
    assert r["failed_runs"].startswith("LTB-N1024:30 ")
    # S1 at N = 1,024 has the same failed runs: also undecided
    s1 = {(x["problem"], x["n"]): x for x in rr.secondary(_idx("maj5", errors))
          if x["family"] == "S1"}
    assert s1[("maj5", 1024)]["verdict"] == "undecided"
    s3 = {(x["problem"], x["fos"]): x for x in rr.descriptive(_idx("maj5", errors))}
    assert s3[("maj5", "LTB")]["note"] and s3[("maj5", "LTB")]["failed_pairs"] == 30


def test_no_pair_finished_gives_undecided():
    errors = [dict(GROW, **{"LTB-N1024": math.inf}) for _ in range(40)]
    r = _prim("maj5", errors)
    assert r["finished_pairs"] == 0 and math.isnan(r["G"]) and r["verdict"] == "undecided"
    assert r["note"] == "no pair finished on both sides (40 of 40 pairs have a failed run)"
    # both N = 1,024 arms failed: d = 0, but the pair did not finish (review R4 gave "tie")
    errors = [dict(GROW, **{"LTB-N1024": math.inf, "RT-N1024": math.inf}) for _ in range(40)]
    r = _prim("maj5", errors)
    assert r["ties"] == 40 and r["finished_pairs"] == 0 and r["verdict"] == "undecided"


def test_sign_mismatch_gives_tie():
    """mean d of the finished pairs < 0 (G = 0.80), but the signed-rank statistic points up."""
    errors = [_con(0.1) for _ in range(30)] + [_con(-5.0) for _ in range(2)]
    r = _prim("Con", errors)
    assert r["G"] <= 0.9 and r["sign"] == 1 and r["holm_p"] < rr.ALPHA
    assert r["note"] == "" and r["verdict"] == "tie"


def test_the_band_and_the_sign_check():
    assert rr.rule(0.01, 1.105, "grows", "shrinks", False, 1) == "tie"  # 1.1 <= G < 1.111
    assert rr.rule(0.01, 1.111, "grows", "shrinks", False, 1) == "shrinks"
    assert rr.rule(0.01, 0.9, "grows", "shrinks", False, -1) == "grows"
    # mean d and the signed-rank statistic point in different directions: no verdict
    assert rr.rule(0.01, 0.5, "grows", "shrinks", False, 1) == "tie"
    assert rr.rule(0.01, 2.0, "grows", "shrinks", False, -1) == "tie"
    assert rr.rule(0.01, math.nan, "grows", "shrinks", True, -1) == "undecided"
    assert rr.rule(0.01, 0.5, "grows", "shrinks", True, -1, undecided=True) == "undecided"
    assert rr.direction([-1.0, 2.0, 3.0]) == 1 and rr.direction([0.0, -1.0]) == -1
    assert rr.direction([-1.0, -2.0, 3.0]) == 0 and rr.direction([]) == 0
