"""Server round 20, amendment A0: the automatic A1 (tools/server/round20_a1.py) on fake probe
results. No GP-GOMEA, SB or MOSES process runs."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "server"))
import round20_a1 as a1  # noqa: E402

PROBE = REPO / "configs" / "gomea" / "phase1bp-probe"
NMSE_SENTINEL = 987.654321  # every NMSE or MSE value of the fake summaries


def _write_run(res, name, rid, summary, progress=None):
    d = res / "phase1bp-probe" / name / "runs" / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(summary))
    if progress is not None:
        with (d / "progress.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, ["evals", "seconds", "best_train_nmse", "gen", "best_mse",
                                   "best_size", "pop_size"])
            w.writeheader()
            for i, (e, t, s) in enumerate(progress):
                w.writerow({"evals": e, "seconds": t, "best_train_nmse": NMSE_SENTINEL,
                            "gen": i, "best_mse": NMSE_SENTINEL, "best_size": s,
                            "pop_size": 500})


def _linear(evals=20000, seconds=1000.0, size0=20, size1=40, n=21):
    """Rows from 0 to `evals`: time linear in evals, size linear from size0 to size1."""
    return [(round(evals * i / (n - 1)), seconds * i / (n - 1),
             size0 + (size1 - size0) * i / (n - 1)) for i in range(n)]


def fake_probe(res, peaks=None, sb_status=None, progress=None, skip=(), wall=None):
    """Every probe run, ok, with the sentinel NMSE values. `peaks` {dataset: MB} for the SB
    probe; `sb_status` {dataset: status}; `progress` {dataset: rows}; `skip` run ids left out."""
    peaks = {"Air": 2000, "Tow": 6000, **(peaks or {})}
    for mf in sorted(PROBE.glob("gp*.json")):
        m = json.loads(mf.read_text())
        for ds in m["datasets"]:
            for arm, a in m["arms"].items():
                argv = list(a["argv"]) + list(a.get("argv_by_dataset", {}).get(ds, []))
                for seed in m["splits"]:
                    rid = f"{ds}__{arm}__s{seed}"
                    if rid in skip or f"{m['name']}/{rid}" in skip:
                        continue
                    b = a1.budget_of(argv)
                    s = {"run_id": rid, "task": ds, "arm": arm, "seed": seed, "status": "ok",
                         "exit_code": 0, "wall_s": 100.0, "cpu_s": 99.0,
                         "ru_maxrss_kb": 30 * 1024, "moses_style_size": 60,
                         "train_nmse": NMSE_SENTINEL, "val_nmse": NMSE_SENTINEL,
                         "test_nmse": NMSE_SENTINEL, "train_mse": NMSE_SENTINEL,
                         "test_mse": NMSE_SENTINEL, "val_mse": NMSE_SENTINEL,
                         "actual_evals": b, "evaluations": None if b is None else b + 1,
                         "progress_check": {"pass": True, "stdout_minus_log_evals": 1,
                                            "end_best_mse": NMSE_SENTINEL,
                                            "end_train_nmse": NMSE_SENTINEL}}
                    if "--time" in argv:
                        t = float(argv[argv.index("--time") + 1])
                        s.update(wall_s=1.05 * t, cpu_s=1.04 * t)
                    if arm == "SB-LS-DIAG":
                        s["rdo_diag"] = {"rdo_calls": 1000, "lib_query_nonfinite": 100,
                                         "const_inserts_after_inf": 50}
                    rows = None
                    if m["name"] == a1.PROBE_SB[0]:
                        s["ru_maxrss_kb"] = int(peaks[ds] * 1024)
                        s["status"] = (sb_status or {}).get(ds, "ok")
                        s["wall_s"] = (wall or {}).get(ds, 1000.0)
                        rows = (progress or {}).get(ds, _linear(seconds=s["wall_s"]))
                    _write_run(res, m["name"], rid, s, rows)


def run_a1(tmp_path, **kw):
    res, state = tmp_path / "res", tmp_path / "state"
    res.mkdir(exist_ok=True)
    state.mkdir(exist_ok=True)
    if kw.pop("d1", True):
        (state / "rdodiag-check.json").write_text(json.dumps({"ok": True}))
    if kw.pop("probe", True):
        fake_probe(res, **kw)
    rc = a1.main(["--results", str(res), "--state", str(state)])
    rec = json.loads((state / "a1.json").read_text())
    lim = (json.loads((state / "a1-limits.json").read_text())
           if (state / "a1-limits.json").exists() else None)
    return rc, rec, lim, state


PROV = {"gp-sb1-small.json": (8192, 36000), "gp-sb2-small-100K.json": (8192, 36000),
        "gp-sb3-Air.json": (16384, 36000), "gp-sb4-Tow.json": (24576, 172800)}


def test_the_provisional_values_are_the_configs_and_plan20c():
    p = a1.provisional(REPO)
    assert {n: (v["mem_limit_mb"], v["wall_cap_s"]) for n, v in p.items()} == PROV
    assert all(v["per_run_mb"] == v["mem_limit_mb"] for v in p.values())
    assert set(a1.SB_MANIFESTS) == set(PROV)


@pytest.mark.parametrize("x, want", [(1, 8192), (8192, 8192), (8193, 12288), (24577, 28672),
                                     (32769, 49152), (60000, 49152)])
def test_pick_is_the_smallest_list_value_at_least_x(x, want):
    assert a1.pick(x) == want


def test_air_and_tow_get_the_smallest_list_value_at_least_3_x_the_peak(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, peaks={"Air": 3000, "Tow": 7000})
    assert rc == 0 and rec["ok"]
    m = lim["manifests"]
    assert m["gp-sb3-Air.json"]["mem_limit_mb"] == 12288  # 9,000
    assert m["gp-sb4-Tow.json"]["mem_limit_mb"] == 24576  # 21,000
    assert lim["manifest_per_run_mb"] == {n: v["mem_limit_mb"] for n, v in m.items()}
    w = {n: v["server_workers"] for n, v in rec["a1"]["manifests"].items()}
    assert w["gp-sb3-Air.json"] == 4 and w["gp-sb4-Tow.json"] == 2
    assert w["gp-sb1-small.json"] == 7


def test_a_peak_above_the_list_gets_the_largest_value(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, peaks={"Tow": 20000})
    assert lim["manifests"]["gp-sb4-Tow.json"]["mem_limit_mb"] == 49152
    assert "above the list" in rec["a1"]["manifests"]["gp-sb4-Tow.json"]["mb_rule"]


@pytest.mark.parametrize("air, want", [(3500, 8192), (3501, 12288), (2000, 8192),
                                       (6000, 20480)])
def test_sb1_keeps_8192_unless_the_air_peak_is_above_3500(tmp_path, air, want):
    rc, rec, lim, _ = run_a1(tmp_path, peaks={"Air": air})
    assert lim["manifests"]["gp-sb1-small.json"]["mem_limit_mb"] == want
    assert lim["manifests"]["gp-sb2-small-100K.json"]["mem_limit_mb"] == want  # linear growth


def test_sb2_is_sb1_times_1_5_when_the_size_grows_faster_than_the_evaluations(tmp_path):
    # Tow: size 10 at 10,000 and 40 at 20,000: k = ln 4 / ln 2 = 2 > 1
    fast = [(e, e / 20.0, 10 if e <= 10000 else 40) for e in range(0, 20001, 1000)]
    rc, rec, lim, _ = run_a1(tmp_path, progress={"Tow": fast})
    assert lim["manifests"]["gp-sb1-small.json"]["mem_limit_mb"] == 8192
    assert lim["manifests"]["gp-sb2-small-100K.json"]["mem_limit_mb"] == 12288
    assert "Tow" in rec["a1"]["manifests"]["gp-sb2-small-100K.json"]["mb_rule"]
    g = rec["a1"]["probe"]["Tow"]["growth"]
    assert g["k"] == pytest.approx(2.0) and g["faster"] is True


def test_the_growth_rule_without_progress_counts_as_not_faster_and_says_so(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, progress={"Air": [], "Tow": []})
    assert lim["manifests"]["gp-sb2-small-100K.json"]["mem_limit_mb"] == 8192
    assert any("not computable" in f
               for f in rec["a1"]["manifests"]["gp-sb2-small-100K.json"]["fallbacks"])


def test_the_wall_cap_is_3_x_the_longest_expected_run_never_below_the_provisional(tmp_path):
    # Air: 20,000 in 4,000 s at 0.2 s per evaluation: 100,000 in 4,000 + 80,000 x 0.2 = 20,000 s
    # Tow: 20,000 in 20,000 s at 1 s per evaluation: 100,000 in 100,000 s
    rc, rec, lim, _ = run_a1(tmp_path, wall={"Air": 4000.0, "Tow": 20000.0})
    m = lim["manifests"]
    assert m["gp-sb3-Air.json"]["wall_cap_s"] == 61200  # 3 x 20,000 = 60,000, a whole hour up
    assert m["gp-sb4-Tow.json"]["wall_cap_s"] == 300000 + 2400  # 3 x 100,000 rounded up
    assert m["gp-sb2-small-100K.json"]["wall_cap_s"] == 61200  # Air at 100,000
    assert m["gp-sb1-small.json"]["wall_cap_s"] == 36000  # 3 x 4,000 < the provisional cap
    est = rec["a1"]["estimates_s"]
    assert est["Air"]["100000"] == pytest.approx(20000) and est["Tow"]["20000"] == 20000


def test_the_wall_cap_ceiling_is_2_x_the_provisional_for_a_timed_out_tow_probe(tmp_path):
    # Tow timed out at 36,000 s: 3 x 180,000 s = 540,000 s, above 2 x 172,800 = 345,600 s
    rc, rec, lim, _ = run_a1(tmp_path, peaks={"Air": 3000, "Tow": 9000},
                             sb_status={"Tow": "timeout"}, wall={"Air": 2000.0, "Tow": 36000.0})
    t = rec["a1"]["manifests"]["gp-sb4-Tow.json"]
    assert lim["manifests"]["gp-sb4-Tow.json"]["wall_cap_s"] == 345600
    assert t["wall_cap_ceiling"] == {"applied": True, "ceiling_s": 345600, "uncapped_s": 540000}
    assert any("ceiling" in f and "540000" in f for f in t["fallbacks"])


def test_the_wall_cap_ceiling_applies_to_a_tow_peak_of_17000_mb(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, peaks={"Air": 3000, "Tow": 17000},
                             wall={"Air": 3000.0, "Tow": 30000.0})
    t = rec["a1"]["manifests"]["gp-sb4-Tow.json"]
    assert (t["mem_limit_mb"], t["server_workers"]) == (49152, 1)
    assert t["wall_cap_s"] == 345600
    assert t["wall_cap_ceiling"] == {"applied": True, "ceiling_s": 345600, "uncapped_s": 450000}
    # Air at 100,000: 3,000 + 80,000 x 0.15 = 15,000 s; 3 x = 45,000 s, a whole hour up 46,800 s < 72,000 s: unchanged
    a = rec["a1"]["manifests"]["gp-sb3-Air.json"]
    assert a["wall_cap_s"] == 46800 and a["wall_cap_ceiling"]["applied"] is False


def test_a_wall_cap_under_the_ceiling_is_unchanged(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, wall={"Air": 4000.0, "Tow": 20000.0})
    for n, want in (("gp-sb3-Air.json", 61200), ("gp-sb4-Tow.json", 302400)):
        m = rec["a1"]["manifests"][n]
        assert m["wall_cap_s"] == want
        assert m["wall_cap_ceiling"] == {"applied": False, "ceiling_s": 2 * PROV[n][1],
                                         "uncapped_s": want}
        assert not any("ceiling" in f for f in m["fallbacks"])


def test_seconds_per_evaluation_uses_the_last_5000_evaluations():
    rows = [{"evals": e, "seconds": (e / 10 if e <= 15000 else 1500 + (e - 15000)),
             "best_size": 1} for e in range(0, 20001, 1000)]
    s = a1.seconds_per_eval(rows)
    assert (s["from_evals"], s["to_evals"]) == (15000, 20000) and s["spe"] == pytest.approx(1.0)


def test_a_probe_run_that_failed_at_24576_gets_49152_and_w_1(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, sb_status={"Tow": "error"})
    t = rec["a1"]["manifests"]["gp-sb4-Tow.json"]
    assert t["mem_limit_mb"] == 49152 and t["server_workers"] == 1
    assert t["wall_cap_s"] == 172800  # no time numbers: the provisional cap
    assert any("failed at 24576 MB" in f for f in t["fallbacks"])
    assert lim["manifests"]["gp-sb3-Air.json"]["mem_limit_mb"] == 8192  # Air is not touched


def test_a_probe_run_without_a_peak_gets_49152(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, peaks={"Air": 0})
    assert lim["manifests"]["gp-sb3-Air.json"]["mem_limit_mb"] == 49152
    # no usable Air peak: sb1 and sb2 keep the provisional values, and the record says why
    for n in ("gp-sb1-small.json", "gp-sb2-small-100K.json"):
        assert lim["manifests"][n] == {"mem_limit_mb": 8192, "wall_cap_s": 36000}
        assert any("provisional" in f for f in rec["a1"]["manifests"][n]["fallbacks"])


def test_a_missing_probe_run_keeps_the_provisional_values(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, skip=("Tow__SB-LS__s81",))
    assert rc == 0
    t = rec["a1"]["manifests"]["gp-sb4-Tow.json"]
    assert (t["mem_limit_mb"], t["wall_cap_s"]) == PROV["gp-sb4-Tow.json"]
    assert any("provisional" in f and "no summary" in f for f in t["fallbacks"])
    assert rec["gate"]["1"]["pass"] is False and "1" in rec["gate_failed"]


def test_no_probe_at_all_gives_the_provisional_values_and_failed_gates(tmp_path):
    rc, rec, lim, _ = run_a1(tmp_path, probe=False, d1=False)
    assert rc == 0
    assert {n: (v["mem_limit_mb"], v["wall_cap_s"]) for n, v in lim["manifests"].items()} == PROV
    assert {"1", "2", "9"} <= set(rec["gate_failed"])


def test_a_crash_writes_the_reason_and_no_limits_file(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("fake crash")

    monkeypatch.setattr(a1, "decide", boom)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "a1-limits.json").write_text("{}")  # an old file goes away
    rc, rec, lim, _ = run_a1(tmp_path)
    assert rc == 1 and rec["ok"] is False and "fake crash" in rec["error"]
    assert lim is None and "provisional" in rec["fallback"]


def test_the_record_has_every_gate_item_and_no_nmse(tmp_path):
    rc, rec, lim, state = run_a1(tmp_path)
    assert set(rec["gate"]) == {str(i) for i in range(1, 11)}
    g = rec["gate"]
    for i in ("1", "2", "3", "4", "6", "8", "9"):
        assert g[i]["pass"] is True, (i, g[i])
    assert g["7"]["pass"] is True and g["7"]["size"] == 60  # 60 in [43.55, 97.5]
    assert g["5"]["peaks_mb"] == {"Tow": 6000, "Air": 2000}
    assert g["10"]["shares"]["Con"]["lib_query_nonfinite_share"] == pytest.approx(0.1)
    for v in rec["a1"]["manifests"].values():
        assert {"mem_limit_mb", "per_run_mb", "mb_rule", "wall_cap_s", "cap_rule",
                "server_workers", "provisional", "fallbacks"} <= set(v)
    for f in ("a1.json", "a1-limits.json"):
        text = (state / f).read_text()
        assert "987.65" not in text and "nmse" not in text.replace("val_nmse", ""), f


def test_gate_item_3_fails_when_gpg_cpu_runs_too_long(tmp_path):
    res = tmp_path / "res"
    fake_probe(res)
    f = res / "phase1bp-probe" / "phase1bp-probe-gp-CPU" / "runs" / "Tow__GPG-CPU__s1" / \
        "summary.json"
    s = json.loads(f.read_text())
    s["wall_s"] = 1.3 * 1896
    f.write_text(json.dumps(s))
    rc, rec, lim, _ = run_a1(tmp_path, probe=False)
    assert rec["gate"]["3"]["pass"] is False and "3" in rec["gate_failed"]
    assert rc == 0 and lim is not None  # a gate failure is recorded, not fatal


def test_gate_item_7_fails_and_the_heights_stay(tmp_path):
    res = tmp_path / "res"
    fake_probe(res)
    f = res / "phase1bp-probe" / "phase1bp-probe-gp" / "runs" / "Con__GPG-SIZE__s1" / \
        "summary.json"
    s = json.loads(f.read_text())
    s["moses_style_size"] = 120
    f.write_text(json.dumps(s))
    rc, rec, lim, _ = run_a1(tmp_path, probe=False)
    g = rec["gate"]["7"]
    assert g["pass"] is False and "7" in rec["gate_failed"]
    assert "the heights stay" in g["action"] and rc == 0


def test_the_script_changes_no_repository_file(tmp_path):
    before = {p: p.read_bytes() for p in (REPO / "configs" / "gomea" / "phase1bp").iterdir()}
    plan = (REPO / "tools" / "server" / "plan20c.json").read_bytes()
    run_a1(tmp_path, peaks={"Air": 5000, "Tow": 9000})
    assert {p: p.read_bytes() for p in before} == before
    assert (REPO / "tools" / "server" / "plan20c.json").read_bytes() == plan


def test_plan20_runs_the_a1_step_after_s0_and_round20c_reads_its_file():
    p = json.loads((REPO / "tools" / "server" / "plan20.json").read_text())
    assert [s["id"] for s in p["steps"]] == ["probe", "rdodiag-check", "S0", "a1"]
    step = p["steps"][-1]
    assert step["type"] == "choice" and step["record"] == "{state}/a1.json"
    assert step["argv"][1] == "tools/server/round20_a1.py" and "timeout_s" not in step
    c = json.loads((REPO / "tools" / "server" / "plan20c.json").read_text())
    assert c["steps"][0]["limits_from"] == "{results}/" + p["state_dir"] + "/a1-limits.json"
