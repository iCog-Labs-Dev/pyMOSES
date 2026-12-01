"""Server round 18 (``SERVER-ROUND18-PREREGISTRATION.md``, "Rules", "Contrasts", amendment A1):
the reports of phase 1bm (Part A, HC-TLS-PEN) and phase 1bm-b (Part B, BASE-TLS-ALL), which read
three rounds.

* The spec key ``"partners"`` takes a list of partner arms for one arm
  (``partner_report.py``): HC-TLS-PEN pairs with BASE-TLS of round 16 and HC-TLS of round 17,
  HC-TLS-PEN-100K with BASE-TLS-100K and HC-TLS-100K. ``check_spec`` refuses a bad list.
* Made-up runs in three sets of directories: the HC-TLS-PEN runs of 1bm, the round 16 runs
  (BASE-TLS, BASE-TLS-100K, and arms that 1bm does not pair: TLS-RV, the failed BASE-TLS-100K on
  Dow) and the round 17 runs (HC-TLS, HC-TLS-100K, and HC-LM, which 1bm does not pair). The
  families, the pairs, two contrasts by hand, the Dow rule, the first half (splits 81-85),
  missing partners of each round, the anytime and deme tables.
* Part B (amendment A1): BASE-TLS-ALL pairs with BASE-TLS of round 16 and HC-TLS-PEN of Part A
  (``../gomea-results/phase1bm/``). Its own families (BP, BS, BD, BDD), two contrasts by hand,
  and the Part A report does not change when the Part B results exist.
* The real specs from the repository root: their relative partner directories are those of the
  server (``../gomea-results/phase1bk/...``, ``phase1bl/...`` and ``phase1bm/...``).
* Byte identity: the round 17 spec (``configs/gomea/phase1bl/spec.json``, partners as strings) on
  the made-up runs of round 17 gives the same report files and stdout at 48d3648 (the commit
  before the list form) and now, at stage 1 and stage 2.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
CFG = REPO / "configs" / "gomea"
sys.path.insert(0, str(TOOLS))
import budget_report as br  # noqa: E402
import linkage_report  # noqa: E402
import partner_report  # noqa: E402
import phase_report  # noqa: E402
import round18_design as design  # noqa: E402
from test_round17_report import (  # noqa: E402, F401  (templates: the fixture of round 17)
    DRIVER,
    _make,
    _old_tools,
    _put,
    templates,
)
from test_round17_report import _spec as _spec17  # noqa: E402

OLD = "48d3648"  # the commit before the list form of "pairs"
SPEC = CFG / "phase1bm" / "spec.json"
SPEC_B = CFG / "phase1bm-b" / "spec.json"
OWN = {"sr": design.DS6, "sr-100K": design.DS6, "sr-Dow": ["Dow"]}
R16_ARMS = {"sr": ["BASE-TLS", "TLS-RV"], "sr-100K": ["BASE-TLS-100K", "TLS-RV-100K"],
            "sr-Dow": ["BASE-TLS", "BASE-TLS-100K", "TLS-RV"]}
R17_ARMS = {"sr": ["HC-LM", "HC-TLS"], "sr-100K": ["HC-LM-100K", "HC-TLS-100K"],
            "sr-Dow": ["HC-LM", "HC-TLS"]}
FACTOR = {"BASE-TLS": 1.0, "BASE-TLS-100K": 0.8, "HC-TLS": 1.2, "HC-TLS-100K": 1.1,
          "HC-LM": 1.05, "HC-LM-100K": 1.0, "TLS-RV": 0.5, "TLS-RV-100K": 0.5,
          "HC-TLS-PEN": 1.3, "HC-TLS-PEN-100K": 0.9, "BASE-TLS-ALL": 1.15,
          "BASE-TLS-ALL-100K": 0.95}
# the partner rounds of each part: (result directory prefix, {manifest: arms})
PEN_ARMS = {"sr": ["HC-TLS-PEN"], "sr-100K": ["HC-TLS-PEN-100K"], "sr-Dow": ["HC-TLS-PEN"]}
PARTS = {"A": ("phase1bm", design.ARMS, (("phase1bk", R16_ARMS), ("phase1bl", R17_ARMS))),
         "B": ("phase1bm-b", design.ARMS_B, (("phase1bk", R16_ARMS), ("phase1bm", PEN_ARMS)))}


@pytest.fixture(scope="module")
def tpl(request) -> dict:
    """The runner summaries of round 17 (the fixture `templates` of test_round17_report.py)."""
    return request.getfixturevalue("templates")


def _load(p: Path) -> dict:
    return json.loads(p.read_text())


def _rows(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open()))


def _value(arm: str, d: str, k: int) -> float:
    """The made-up metric scale of a run. Dow gets extreme values, so a family that took Dow
    would show it."""
    f = FACTOR[arm] * (1 + k / 100 + design.DS7.index(d) / 50) * (1 + (k % 3) / 7)
    if d == "Dow":
        f *= 1000.0 if arm.startswith(("HC-TLS-PEN", "BASE-TLS-ALL")) else 1.0
    return f


def _summary(tpl: dict, arm: str, d: str, k: int) -> dict:
    t = tpl["HC-LM" if arm.startswith("HC-LM") else
                  "HC-TLS" if arm.startswith("HC-TLS") else "gomea"]
    s = copy.deepcopy(t)
    f = _value(arm, d, k)
    s.update(run_id=f"{d}__{arm}__s{k}", task=d, arm=arm, seed=k)
    for m in ("train_nmse", "val_nmse", "test_nmse", "test_nmse_clipped", "first_train_nmse",
              "first_test_nmse"):
        s[m] = s[m] * f
    s["cpu_s"] = 100.0 * f
    for p in s["anytime"]:
        if p["best_train_nmse"] is not None:
            p["best_train_nmse"] *= f
    return s


def _make18(root: Path, tpl: dict, splits=design.SPLITS, part: str = "A",
            partners_too: bool = True) -> tuple[list, list]:
    """The own result directories of `part` (A: 1bm, B: 1bm-b) and its partner directories (A:
    rounds 16 and 17; B: round 16 and Part A)."""
    phase, arms_of_part, rounds = PARTS[part]
    own, partners = [], []
    for name, dsets in OWN.items():
        od = root / phase / f"{phase}-{name}"
        own.append(str(od))
        big = name == "sr-100K"
        for d in dsets:
            for a in arms_of_part:
                if a.endswith("-100K") != big:
                    continue
                for k in splits:
                    _put(od, _summary(tpl, a, d, k))
    for rnd, arms_of in rounds:
        for name, arms in arms_of.items():
            rd = root / rnd / f"{rnd}-{name}"
            partners.append(str(rd))
            if not partners_too:
                continue
            for d in (design.DS6 if name != "sr-Dow" else ["Dow"]):
                for a in arms:
                    for k in design.SPLITS:  # the partner rounds have every split
                        s = _summary(tpl, a, d, k)
                        if d == "Dow" and a == "BASE-TLS-100K":  # out of memory in round 16
                            s = {**s, "status": "error", "test_nmse": None, "train_nmse": None}
                        _put(rd, s)
    return own, partners


def _spec(tmp_path: Path, partners: list, base: dict | None = None, name="spec.json") -> Path:
    s = copy.deepcopy(base or _load(SPEC))
    s["partners"]["dirs"] = partners
    p = tmp_path / name
    p.write_text(json.dumps(s))
    return p


def _report(spec: Path, out: Path, own: list) -> int:
    return phase_report.main(["--stage", "1", str(spec), str(out), ",".join(own)])


def _by_family(out: Path) -> dict:
    by: dict = {}
    for r in _rows(out / "contrasts.csv"):
        by.setdefault(r["holm_family"], []).append(r)
    return by


# ---- the spec key: a list of partner arms


def test_the_spec_keys_pass_their_checks():
    s = _load(SPEC)
    assert s == design.spec("1bm", design.REAL_PARTNER_DIRS)
    assert linkage_report.check_spec(s, phase_report.METRICS) is None
    assert br.check_spec(s) is None and partner_report.check_spec(s) is None
    assert s["partners"]["pairs"] == {"HC-TLS-PEN": ["BASE-TLS", "HC-TLS"],
                                      "HC-TLS-PEN-100K": ["BASE-TLS-100K", "HC-TLS-100K"]}
    fam = {f["name"]: f for f in s["contrast_families"]}
    assert fam["DD"]["problems"] == ["Dow"] and fam["DD"]["role"] == "descriptive"
    assert all("problems" not in f for n, f in fam.items() if n != "DD")


def test_partner_arms():
    assert partner_report.partner_arms("BASE-TLS") == ["BASE-TLS"]
    assert partner_report.partner_arms(["BASE-TLS", "HC-TLS"]) == ["BASE-TLS", "HC-TLS"]


@pytest.mark.parametrize("pairs", [
    {"A": []},
    {"A": ["B", "B"]},
    {"A": ["B", "A"]},
    {"A": ["B", 3]},
    {"A": ("B", "C")},
    {"A": ["B"], "B": "C"},  # a partner arm (in a list) cannot have a partner
    {"A": "B", "C": ["D", "A"]},
])
def test_a_bad_list_is_refused(pairs):
    err = partner_report.check_spec({"partners": {"dirs": ["x"], "pairs": pairs}})
    assert err is not None and err.startswith("bad partners pairs")


@pytest.mark.parametrize("pairs", [{"A": "B"}, {"A": ["B"]}, {"A": ["B", "C"], "D": "B"}])
def test_a_good_value_passes(pairs):
    assert partner_report.check_spec({"partners": {"dirs": ["x"], "pairs": pairs}}) is None


# ---- the report on three rounds


def test_the_report_reads_three_rounds(tpl, tmp_path, capsys):
    own, partners = _make18(tmp_path / "res", tpl)
    out = tmp_path / "out"
    assert _report(_spec(tmp_path, partners), out, own) == 0
    by = _by_family(out)
    assert {k: len(v) for k, v in by.items()} == {"P": 4, "S": 10, "D": 24, "DD": 2}
    # the Dow rule: every pooled family has the 60 pairs of the 6 datasets without Dow
    for k in ("P", "S"):
        assert all(r["problem"] == "pooled" and r["pairs"] == "60" for r in by[k]), k
    assert [r["metric"] for r in by["P"]] == ["log_ratio:test_nmse"] * 2 + [
        "log_ratio:program_size"] * 2
    assert {r["problem"] for r in by["D"]} == set(design.DS6)
    assert all(r["pairs"] == "10" for r in by["D"] + by["DD"])
    assert {r["problem"] for r in by["DD"]} == {"Dow"}
    assert {(r["a"], r["b"]) for r in by["DD"]} == {("BASE-TLS", "HC-TLS-PEN"),
                                                     ("HC-TLS-PEN", "HC-TLS")}
    assert {r["verdict"] for r in by["D"] + by["DD"]} == {"descriptive"}
    # only the partners of the own runs are loaded (no HC-LM, no TLS-RV, no BASE-TLS-100K on
    # Dow)
    agg = {(r["problem"], r["arm"]): r for r in _rows(out / "aggregate.csv")}
    assert {a for _, a in agg} == set(design.ARMS) | {"BASE-TLS", "BASE-TLS-100K", "HC-TLS",
                                                      "HC-TLS-100K"}
    assert ("Dow", "BASE-TLS-100K") not in agg and ("Dow", "HC-TLS-100K") not in agg
    assert agg[("Dow", "BASE-TLS")]["runs"] == agg[("Dow", "HC-TLS")]["runs"] == "10"
    assert all(agg[(d, a)]["runs"] == "10" for d in design.DS6
               for a in ("BASE-TLS-100K", "HC-TLS-100K"))
    p = _load(out / "partners.json")
    assert p == {"expected": 260, "found": 260, "missing": 0, "not_ok": 0, "missing_runs": []}
    rows = _rows(out / "partners.csv")
    assert len(rows) == 260 and {r["partner_status"] for r in rows} == {"ok"}
    assert {r["partner_dir"] for r in rows} == set(partners)
    # one row for each partner arm, in the order of the list
    con = [(r["arm"], r["partner_arm"]) for r in rows if r["task"] == "Con" and r["seed"] == "81"]
    assert con == [("HC-TLS-PEN", "BASE-TLS"), ("HC-TLS-PEN", "HC-TLS"),
                   ("HC-TLS-PEN-100K", "BASE-TLS-100K"), ("HC-TLS-PEN-100K", "HC-TLS-100K")]
    for r in rows:
        rnd = "phase1bk" if r["partner_arm"].startswith("BASE") else "phase1bl"
        assert f"/{rnd}/" in r["partner_dir"], r
    assert '"partners": {"expected": 260, "found": 260, "missing": 0, "not_ok": 0}' in \
        capsys.readouterr().out


def test_two_contrasts_by_hand(tpl, tmp_path):
    own, partners = _make18(tmp_path / "res", tpl)
    out = tmp_path / "out"
    assert _report(_spec(tmp_path, partners), out, own) == 0
    rows = {(r["holm_family"], r["contrast"], r["problem"]): r
            for r in _rows(out / "contrasts.csv")}
    t = tpl["gomea"]["test_nmse"], tpl["HC-TLS"]["test_nmse"]
    # P: BASE-TLS-100K vs HC-TLS-PEN-100K (round 16 against round 18), r = log(A / B) per pair
    r = [math.log(_value("BASE-TLS-100K", d, k) * t[0])
         - math.log(_value("HC-TLS-PEN-100K", d, k) * t[1])
         for d in design.DS6 for k in design.SPLITS]
    p = rows[("P", design.B100[0], "pooled")]
    assert (p["a"], p["b"]) == ("BASE-TLS-100K", "HC-TLS-PEN-100K")
    assert float(p["median_log_ratio"]) == pytest.approx(statistics.median(r))
    # S: HC-TLS-PEN vs HC-TLS (round 18 against round 17); the HC template values cancel
    r = [math.log(_value("HC-TLS-PEN", d, k) / _value("HC-TLS", d, k))
         for d in design.DS6 for k in design.SPLITS]
    s = rows[("S", design.H20[0], "pooled")]
    assert (s["a"], s["b"]) == ("HC-TLS-PEN", "HC-TLS") and s["pairs"] == "60"
    assert float(s["median_log_ratio"]) == pytest.approx(statistics.median(r))
    # CPU: cpu_s = 100 * the factor
    c = rows[("S", design.H100[0] + "-cpu", "pooled")]
    r = [math.log(_value("HC-TLS-PEN-100K", d, k) / _value("HC-TLS-100K", d, k))
         for d in design.DS6 for k in design.SPLITS]
    assert c["metric"] == "log_ratio:cpu_s"
    assert float(c["median_log_ratio"]) == pytest.approx(statistics.median(r))
    # verdict.json has the primary and secondary rows only
    v = _load(out / "verdict.json")
    assert len(v) == 14 and not any(k.startswith("Dow:") for k in v)


def test_the_first_half_loads_only_the_partners_of_its_splits(tpl, tmp_path):
    own, partners = _make18(tmp_path / "res", tpl, splits=design.SPLITS[:5])
    out = tmp_path / "out"
    assert _report(_spec(tmp_path, partners), out, own) == 0
    by = _by_family(out)
    assert all(r["pairs"] == "30" for r in by["P"]) and all(r["pairs"] == "5" for r in by["DD"])
    assert _load(out / "partners.json")["expected"] == 130
    agg = {(r["problem"], r["arm"]): r for r in _rows(out / "aggregate.csv")}
    assert agg[("Con", "BASE-TLS")]["runs"] == agg[("Con", "HC-TLS")]["runs"] == "5"


def test_missing_partners_of_each_round_are_listed_and_the_report_goes_on(tpl, tmp_path,
                                                                          capsys):
    own, partners = _make18(tmp_path / "res", tpl)
    (Path(partners[0]) / "runs" / "Con__BASE-TLS__s83" / "summary.json").unlink()
    (Path(partners[3]) / "runs" / "Yac__HC-TLS__s84" / "summary.json").unlink()
    f = Path(partners[4]) / "runs" / "Air__HC-TLS-100K__s90" / "summary.json"
    f.write_text(json.dumps({**_load(f), "status": "timeout", "test_nmse": None}))
    out = tmp_path / "out"
    assert _report(_spec(tmp_path, partners), out, own) == 0
    cap = capsys.readouterr()
    p = _load(out / "partners.json")
    assert p == {"expected": 260, "found": 258, "missing": 2, "not_ok": 1,
                 "missing_runs": ["Con/BASE-TLS/83", "Yac/HC-TLS/84"]}
    assert "WARNING: 2 of 260 partner runs are missing" in cap.err
    rows = {(r["task"], r["partner_arm"], r["seed"]): r for r in _rows(out / "partners.csv")}
    assert rows[("Con", "BASE-TLS", "83")]["partner_status"] == "missing"
    assert rows[("Con", "HC-TLS", "83")]["partner_status"] == "ok"
    assert rows[("Air", "HC-TLS-100K", "90")]["partner_status"] == "timeout"
    by = {r["contrast"]: r for r in _by_family(out)["P"] + _by_family(out)["S"]}
    assert by[design.B20[0]]["pairs"] == "59" and by[design.H20[0]]["pairs"] == "59"
    assert by[design.B100[0]]["pairs"] == "60" and by[design.H100[0]]["pairs"] == "60"
    # the failed partner counts as infinitely bad: HC-TLS-PEN-100K is lower on that pair
    assert int(by[design.H100[0]]["a_lower"]) >= 1


def test_the_anytime_and_deme_tables_pool_the_6_datasets(tpl, tmp_path):
    own, partners = _make18(tmp_path / "res", tpl)
    out = tmp_path / "out"
    assert _report(_spec(tmp_path, partners), out, own) == 0
    at = _rows(out / "anytime_ratios.csv")
    last = {(r["problem"], r["arm"]): r for r in at if r["frac"] == "1.0"}
    assert last[("pooled", "HC-TLS-PEN")]["pairs"] == "60"
    assert last[("Dow", "HC-TLS-PEN")]["pairs"] == "10"
    assert last[("pooled", "HC-TLS-PEN-100K")]["pairs"] == "60"
    assert ("Dow", "HC-TLS-PEN-100K") not in last
    dm = {(r["problem"], r["arm"]): r for r in _rows(out / "demes.csv")}
    assert dm[("pooled", "HC-TLS-PEN")]["runs"] == "60"
    assert dm[("Dow", "HC-TLS-PEN")]["runs"] == "10"
    assert float(dm[("Con", "HC-TLS-PEN")]["median_demes"]) == 3


# ---- the real spec from the repository root (the paths of the server)


def test_the_real_spec_reads_the_partner_directories_from_the_repository_root(tpl,
                                                                              tmp_path):
    """phase_run.sh runs the report from the repository root with its own directories as
    ../gomea-results/phase1bm/<name>; the spec's partner directories are
    ../gomea-results/phase1bk/<name> and ../gomea-results/phase1bl/<name>, so they resolve on
    the server as they do here."""
    res = tmp_path / "gomea-results"
    _make18(res, tpl)
    repo = tmp_path / "pyMoses"
    repo.mkdir()
    own = ",".join(f"../gomea-results/phase1bm/phase1bm-{x}" for x in OWN)
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    r = subprocess.run([sys.executable, str(TOOLS / "phase_report.py"), "--stage", "1",
                        str(SPEC), "../gomea-results/phase1bm/report-stage1", own],
                       cwd=repo, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    p = _load(res / "phase1bm" / "report-stage1" / "partners.json")
    assert p["found"] == 260 and p["missing"] == 0


# ---- Part B (amendment A1): BASE-TLS-ALL against BASE-TLS (round 16) and HC-TLS-PEN (Part A)


def test_the_part_b_spec_passes_its_checks():
    s = _load(SPEC_B)
    assert s == design.spec_b("1bm-b", design.REAL_PARTNER_DIRS_B)
    assert linkage_report.check_spec(s, phase_report.METRICS) is None
    assert br.check_spec(s) is None and partner_report.check_spec(s) is None
    assert s["partners"]["pairs"] == {"BASE-TLS-ALL": ["BASE-TLS", "HC-TLS-PEN"],
                                      "BASE-TLS-ALL-100K": ["BASE-TLS-100K", "HC-TLS-PEN-100K"]}
    assert s["partners"]["dirs"][3:] == [f"../gomea-results/phase1bm/phase1bm-{x}"
                                         for x in ("sr", "sr-100K", "sr-Dow")]
    # Part B has families and contrasts of its own; Part A does not name the Part B arms
    a = _load(SPEC)
    fa, fb = ({f["name"] for f in x["contrast_families"]} for x in (a, s))
    assert fb == {"BP", "BS", "BD", "BDD"} and not fa & fb
    names = [{c[0] for f in x["contrast_families"] for c in f["contrasts"]} for x in (a, s)]
    assert not names[0] & names[1]
    assert "BASE-TLS-ALL" not in json.dumps(a)


def test_the_part_b_report(tpl, tmp_path, capsys):
    own, partners = _make18(tmp_path / "res", tpl, part="B")
    out = tmp_path / "out"
    assert _report(_spec(tmp_path, partners, base=_load(SPEC_B)), out, own) == 0
    by = _by_family(out)
    assert {k: len(v) for k, v in by.items()} == {"BP": 6, "BS": 8, "BD": 36, "BDD": 2}
    for k in ("BP", "BS"):
        assert all(r["problem"] == "pooled" and r["pairs"] == "60" for r in by[k]), k
    assert {r["problem"] for r in by["BD"]} == set(design.DS6)
    assert all(r["pairs"] == "10" for r in by["BD"] + by["BDD"])
    assert {r["problem"] for r in by["BDD"]} == {"Dow"}
    assert {r["verdict"] for r in by["BD"] + by["BDD"]} == {"descriptive"}
    agg = {(r["problem"], r["arm"]): r for r in _rows(out / "aggregate.csv")}
    assert {a for _, a in agg} == set(design.ARMS_B) | {"BASE-TLS", "BASE-TLS-100K",
                                                        "HC-TLS-PEN", "HC-TLS-PEN-100K"}
    p = _load(out / "partners.json")
    assert p == {"expected": 260, "found": 260, "missing": 0, "not_ok": 0, "missing_runs": []}
    for r in _rows(out / "partners.csv"):
        rnd = "phase1bk" if r["partner_arm"].startswith("BASE") else "phase1bm"
        assert f"/{rnd}/{rnd}-" in r["partner_dir"], r
    rows = {(r["holm_family"], r["contrast"]): r for r in _rows(out / "contrasts.csv")
            if r["problem"] == "pooled"}
    # BP: BASE-TLS-ALL-100K vs BASE-TLS-100K (both GOMEA: the template values cancel)
    r = [math.log(_value("BASE-TLS-ALL-100K", d, k) / _value("BASE-TLS-100K", d, k))
         for d in design.DS6 for k in design.SPLITS]
    bp = rows[("BP", design.A100[0])]
    assert (bp["a"], bp["b"]) == ("BASE-TLS-ALL-100K", "BASE-TLS-100K")
    assert float(bp["median_log_ratio"]) == pytest.approx(statistics.median(r))
    # BS: HC-TLS-PEN (Part A) vs BASE-TLS-ALL, on test NMSE
    t = tpl["HC-TLS"]["test_nmse"], tpl["gomea"]["test_nmse"]
    r = [math.log(_value("HC-TLS-PEN", d, k) * t[0]) - math.log(_value("BASE-TLS-ALL", d, k) * t[1])
         for d in design.DS6 for k in design.SPLITS]
    bs = rows[("BS", design.HA20[0])]
    assert (bs["a"], bs["b"]) == ("HC-TLS-PEN", "BASE-TLS-ALL")
    assert float(bs["median_log_ratio"]) == pytest.approx(statistics.median(r))
    assert len(_load(out / "verdict.json")) == 14
    last = {(r["problem"], r["arm"]): r for r in _rows(out / "anytime_ratios.csv")
            if r["frac"] == "1.0"}
    assert last[("pooled", "BASE-TLS-ALL")]["pairs"] == "60"
    assert last[("pooled", "BASE-TLS-ALL-100K")]["pairs"] == "60"
    assert '"partners": {"expected": 260, "found": 260, "missing": 0, "not_ok": 0}' in \
        capsys.readouterr().out


def _files(d: Path) -> dict:
    return {f.name: f.read_bytes() for f in sorted(d.iterdir())}


def test_part_b_does_not_change_the_part_a_report(tpl, tmp_path):
    """The Part A report reads only its own directories and those of rounds 16 and 17, so the
    Part B runs and the Part B report do not change it (the same files)."""
    res = tmp_path / "res"
    own_a, partners_a = _make18(res, tpl, part="A")
    spec_a = _spec(tmp_path, partners_a)
    assert _report(spec_a, tmp_path / "a0", own_a) == 0
    own_b, partners_b = _make18(res, tpl, part="B", partners_too=False)
    assert _report(spec_a, tmp_path / "a1", own_a) == 0
    spec_b = _spec(tmp_path, partners_b, base=_load(SPEC_B), name="spec-b.json")
    assert _report(spec_b, tmp_path / "b", own_b) == 0
    assert _report(spec_a, tmp_path / "a2", own_a) == 0
    a0 = _files(tmp_path / "a0")
    assert _files(tmp_path / "a1") == a0 and _files(tmp_path / "a2") == a0
    # the Part B report pairs with the very runs of Part A
    assert _load(tmp_path / "b" / "partners.json")["found"] == 260
    assert not set(_load(tmp_path / "b" / "verdict.json")) & set(_load(tmp_path / "a0" /
                                                                     "verdict.json"))


def test_the_real_part_b_spec_reads_part_a_from_the_repository_root(tpl, tmp_path):
    res = tmp_path / "gomea-results"
    _make18(res, tpl, part="A")
    _make18(res, tpl, part="B", partners_too=False)
    repo = tmp_path / "pyMoses"
    repo.mkdir()
    own = ",".join(f"../gomea-results/phase1bm-b/phase1bm-b-{x}" for x in OWN)
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    r = subprocess.run([sys.executable, str(TOOLS / "phase_report.py"), "--stage", "1",
                        str(SPEC_B), "../gomea-results/phase1bm-b/report-stage1", own],
                       cwd=repo, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    p = _load(res / "phase1bm-b" / "report-stage1" / "partners.json")
    assert p["found"] == 260 and p["missing"] == 0


# ---- byte identity of the round 17 report against 48d3648 (git)


def test_the_round17_report_is_byte_identical_to_48d3648(tpl, tmp_path):
    """The round 17 spec (partners as strings) on the made-up runs of rounds 16 and 17: the
    files and the stdout of the report at 48d3648 and now are the same, at stage 1 and
    stage 2."""
    own, r16 = _make(tmp_path / "res", tpl)
    spec = _spec17(tmp_path, r16)
    old = _old_tools(tmp_path, OLD, ("phase_report.py", "run_table.py", "linkage_report.py",
                                     "budget_report.py", "partner_report.py"))
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    for tag, tool in (("old", old), ("new", TOOLS)):
        jf = tmp_path / f"{tag}-jobs.json"
        jf.write_text(json.dumps([[str(spec), str(tmp_path / tag / "out"), ",".join(own),
                                   str(tmp_path / f"{tag}.log")]]))
        (tmp_path / tag).mkdir()
        subprocess.run([sys.executable, "-c", DRIVER, str(tool), str(jf)], env=env, check=True,
                       cwd=tmp_path)
    compared = 0
    for stage in ("1", "2"):
        lo = json.loads((tmp_path / f"old.log-stage{stage}").read_text())
        ln = json.loads((tmp_path / f"new.log-stage{stage}").read_text())
        assert ln == lo and lo["rc"] == 0, lo["stderr"]
        od, nd = tmp_path / "old" / f"out-stage{stage}", tmp_path / "new" / f"out-stage{stage}"
        files = sorted(p.name for p in od.iterdir())
        assert sorted(p.name for p in nd.iterdir()) == files
        assert {"partners.csv", "partners.json", "anytime_ratios.csv"} <= set(files)
        for name in files:
            assert (nd / name).read_bytes() == (od / name).read_bytes(), (stage, name)
            compared += 1
    assert compared == 2 * 9  # contrasts, aggregate, verdict, runs, nmse_above_100, anytime
    # ratios, demes, partners.csv and partners.json
