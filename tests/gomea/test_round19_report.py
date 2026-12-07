"""Server round 19 (``SERVER-ROUND19-PREREGISTRATION.md``, "Contrasts"): the report of phase 1bo
(``configs/gomea/phase1bo/spec.json``), which reads the round 16 BASE-TLS runs as partners.

* Made-up runs: the runs of 1bo (each with a ``const_opt_moves`` record) and the round 16 runs
  (BASE-TLS, BASE-TLS-100K, and TLS-RV, which 1bo does not pair; BASE-TLS-100K on Dow failed in
  round 16).
* The families P (Holm across 4), T (Holm across 2), S, D and DD, the pairs, the Dow rule, two
  contrasts by hand, the partner check and moves.csv.
* The interim report of plan19 (only the STEP arms exist): the report runs, the STEP contrasts
  have the same values as in the final report, and the MUT contrasts have 0 pairs.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
CFG = REPO / "configs" / "gomea"
sys.path.insert(0, str(TOOLS))
import phase_report  # noqa: E402
import round19_design as design  # noqa: E402
from test_round17_report import _put, templates  # noqa: E402, F401  (the fixture of round 17)

SPEC = CFG / "phase1bo" / "spec.json"
OWN = {"sr": design.DS6, "sr-100K": design.DS6, "sr-Dow": ["Dow"]}
R16_ARMS = {"sr": ["BASE-TLS", "TLS-RV"], "sr-100K": ["BASE-TLS-100K", "TLS-RV-100K"],
            "sr-Dow": ["BASE-TLS", "BASE-TLS-100K", "TLS-RV"]}
FACTOR = {"BASE-TLS": 1.0, "BASE-TLS-100K": 0.8, "TLS-RV": 0.5, "TLS-RV-100K": 0.5,
          "TLS-STEP": 0.9, "TLS-STEP-100K": 0.75, "TLS-MUT": 1.1, "TLS-MUT-100K": 0.85,
          "TLS-STEP-TOL": 0.95, "TLS-MUT-TOL": 1.05}


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def _rows(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open()))


def _value(arm: str, d: str, k: int) -> float:
    """The made-up metric scale of a run. Dow gets extreme values, so a pooled family that took
    Dow would show it."""
    f = FACTOR[arm] * (1 + k / 100 + design.DS7.index(d) / 50) * (1 + (k % 3) / 7)
    if d == "Dow" and arm in design.ARMS:
        f *= 1000.0
    return f


def _moves(arm: str, k: int) -> dict:
    step = "STEP" in arm
    r = {"mode": "step" if step else "mutate", "tolerance": 1e-4 if arm.endswith("-TOL") else 0.0,
         "share": 0.1, "demes": 3, "calls": 4 + k % 3, "attempts": 20, "kept": 5, "evals": 20,
         "improved": 2, "capped": 1, "budget": 0, "move_share": 0.02 + (k % 5) / 100,
         "max_deme_share": 0.09}
    if step:
        r.update(path_lengths={"1": 3, "2": 2}, path_length_mean=1.4)
    return r


def _summary(tpl: dict, arm: str, d: str, k: int) -> dict:
    s = copy.deepcopy(tpl["gomea"])
    f = _value(arm, d, k)
    s.update(run_id=f"{d}__{arm}__s{k}", task=d, arm=arm, seed=k)
    for m in ("train_nmse", "val_nmse", "test_nmse", "test_nmse_clipped", "first_train_nmse",
              "first_test_nmse"):
        s[m] = s[m] * f
    s["cpu_s"] = 100.0 * f
    for p in s["anytime"]:
        if p["best_train_nmse"] is not None:
            p["best_train_nmse"] *= f
    if arm in design.ARMS:
        s["const_opt_moves"] = _moves(arm, k)
    return s


def _make(root: Path, tpl: dict, arms=tuple(design.ARMS)) -> tuple[list, list]:
    """The own result directories of 1bo (the runs of `arms`) and the round 16 directories."""
    own, partners = [], []
    for name, dsets in OWN.items():
        od = root / "phase1bo" / f"phase1bo-{name}"
        own.append(str(od))
        big = name == "sr-100K"
        for d in dsets:
            for a in arms:
                if a.endswith("-100K") != big:
                    continue
                for k in design.SPLITS:
                    _put(od, _summary(tpl, a, d, k))
    for name, arms16 in R16_ARMS.items():
        rd = root / "phase1bk" / f"phase1bk-{name}"
        partners.append(str(rd))
        for d in (design.DS6 if name != "sr-Dow" else ["Dow"]):
            for a in arms16:
                for k in design.SPLITS:
                    s = _summary(tpl, a, d, k)
                    if d == "Dow" and a == "BASE-TLS-100K":  # out of memory in round 16
                        s = {**s, "status": "error", "test_nmse": None, "train_nmse": None}
                    _put(rd, s)
    return own, partners


def _spec(tmp_path: Path, partners: list) -> Path:
    s = _load(SPEC)
    s["partners"]["dirs"] = partners
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(s))
    return p


def _report(tmp_path: Path, tpl: dict, arms=tuple(design.ARMS), out="out") -> Path:
    own, partners = _make(tmp_path / "res", tpl, arms)
    o = tmp_path / out
    assert phase_report.main(["--stage", "1", str(_spec(tmp_path, partners)), str(o),
                              ",".join(own)]) == 0
    return o


def _by_family(out: Path) -> dict:
    by: dict = {}
    for r in _rows(out / "contrasts.csv"):
        by.setdefault(r["holm_family"], []).append(r)
    return by


@pytest.fixture(scope="module")
def tpl(request) -> dict:
    return request.getfixturevalue("templates")


@pytest.fixture(scope="module")
def final(tpl, tmp_path_factory) -> Path:
    return _report(tmp_path_factory.mktemp("r19"), tpl)


def test_the_families_and_the_dow_rule(final):
    by = _by_family(final)
    assert {k: len(v) for k, v in by.items()} == {"P": 4, "T": 2, "S": 26, "D": 36, "DD": 4}
    for k in ("P", "T", "S"):
        assert all(r["problem"] == "pooled" and r["pairs"] == "60" for r in by[k]), k
    assert [(r["a"], r["b"]) for r in by["P"]] == [
        ("TLS-STEP", "BASE-TLS"), ("TLS-STEP-100K", "BASE-TLS-100K"),
        ("TLS-MUT", "BASE-TLS"), ("TLS-MUT-100K", "BASE-TLS-100K")]
    assert {r["problem"] for r in by["D"]} == set(design.DS6)
    assert all(r["pairs"] == "10" for r in by["D"] + by["DD"])
    assert {r["problem"] for r in by["DD"]} == {"Dow"}
    assert {r["verdict"] for r in by["D"] + by["DD"]} == {"descriptive"}


def test_holm_is_within_each_family(final):
    """P has Holm across its 4 contrasts and T across its 2: T cannot change a P verdict."""
    by = _by_family(final)
    for k, n in (("P", 4), ("T", 2)):
        ps = sorted(float(r["p"]) for r in by[k])
        holm = sorted(float(r["p_holm"]) for r in by[k])
        assert holm[0] == pytest.approx(min(1.0, ps[0] * n)), k


def test_two_contrasts_by_hand(final, tpl):
    rows = {(r["holm_family"], r["contrast"], r["problem"]): r
            for r in _rows(final / "contrasts.csv")}
    t = tpl["gomea"]["test_nmse"]
    for fam, c, a, b in (("P", "mut100k-vs-basetls100k", "TLS-MUT-100K", "BASE-TLS-100K"),
                         ("T", "steptol-vs-basetls", "TLS-STEP-TOL", "BASE-TLS")):
        r = [math.log(_value(a, d, k) * t) - math.log(_value(b, d, k) * t)
             for d in design.DS6 for k in design.SPLITS]
        p = rows[(fam, c, "pooled")]
        assert (p["a"], p["b"]) == (a, b)
        assert float(p["median_log_ratio"]) == pytest.approx(statistics.median(r))


def test_only_the_partners_of_the_own_runs_are_loaded(final):
    agg = {(r["problem"], r["arm"]): r for r in _rows(final / "aggregate.csv")}
    assert {a for _, a in agg} == set(design.ARMS) | {"BASE-TLS", "BASE-TLS-100K"}
    assert ("Dow", "BASE-TLS-100K") not in agg
    assert all(r["runs"] == "10" for r in agg.values())
    # one partner run for each (partner arm, dataset, split): 60 + 60 + 10
    assert _load(final / "partners.json") == {"expected": 130, "found": 130, "missing": 0,
                                               "not_ok": 0, "missing_runs": []}


def test_the_moves_table(final):
    rows = {(r["problem"], r["arm"]): r for r in _rows(final / "moves.csv")}
    assert {a for _, a in rows} == set(design.ARMS)  # no row for BASE-TLS (no record)
    r = rows[("Con", "TLS-STEP")]
    assert r["runs"] == r["with_moves"] == "10"
    assert int(r["attempts"]) == 200 and int(r["kept"]) == 50
    assert float(r["kept_share"]) == 0.25 and float(r["path_length_mean"]) == pytest.approx(1.4)
    assert rows[("Con", "TLS-MUT")]["path_length_mean"] == ""
    assert float(r["max_deme_share"]) == 0.09


def test_the_interim_report_of_plan19(final, tpl, tmp_path):
    """plan19 has only the STEP arms: the report runs, and each STEP contrast has the values of
    the final report."""
    out = _report(tmp_path, tpl, arms=tuple(design.STEP_ARMS), out="interim")
    rows = {(r["holm_family"], r["contrast"], r["problem"]): r
            for r in _rows(out / "contrasts.csv")}
    full = {(r["holm_family"], r["contrast"], r["problem"]): r
            for r in _rows(final / "contrasts.csv")}
    for c in ("step-vs-basetls", "step100k-vs-basetls100k"):
        assert rows[("P", c, "pooled")]["pairs"] == "60"
        assert rows[("P", c, "pooled")]["median_log_ratio"] == \
            full[("P", c, "pooled")]["median_log_ratio"]
    assert _load(out / "partners.json")["found"] == 130
    mut = [r for r in _rows(out / "contrasts.csv") if "MUT" in r["a"] + r["b"]]
    assert mut and all(r["pairs"] == "0" for r in mut)  # no MUT runs yet
