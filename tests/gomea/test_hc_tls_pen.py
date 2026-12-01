"""Server round 18: the HC-TLS-PEN arm (``SERVER-ROUND18-PREREGISTRATION.md``, "The penalty in
HC", "Arm", "Implementation").

HC-TLS-PEN is HC-TLS (round 17) with the complexity penalty of BASE-TLS in HC's step choice::

    -a hc-capped --knob-probe-baseline reduced --linear-scaling terms --const-opt none
    --gomea-accept-complexity-ratio 0.125

with no ``--gomea-max-evals-per-deme`` and no ``--gomea-deme-share`` (no deme cap).

* The identity test: ``-a hc-capped`` with no cap and no penalty gives the output of ``-a hc``
  with the HC-TLS flags. Through the runner (``expand``, ``_run_one``) on Yac old split 1 (built
  from ``data/gomea-sr``), 2,000 evaluations: the same stdout, candidates and summary (the
  final program, its score and NMSE, the evaluations), and the same hook lines with the
  manifest key ``"hc_anytime"``.
* The HC-TLS-PEN argv passes the runner's checks (``expand`` with ``"hc_anytime"``), the run ends
  ok with its full budget, the final model uses the per-term fit, and the hook gives the fields.
  The penalty changes the search (the probe of the pre-registration: the final programs differ).
* The argv sets the penalty key of the hill climber (``hill_climbing.accept_key``) and no cap.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from pymoses.gomea import capped_hc

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "tools" / "gomea"
sys.path.insert(0, str(TOOLS))
import moses_sr_runner as runner  # noqa: E402
import round18_design as design  # noqa: E402
import sr_eval  # noqa: E402
from test_hc_tls import (  # noqa: E402
    REL,
    _pymoses_bin,
    _recompute,
    _reg,
    _rel,
    _run,
    _table,
    _yac_split_1,
)

HC_TLS = design.HC_TLS_ARGV
HC_CAPPED_TLS = ["-a", "hc-capped", *HC_TLS[2:]]  # no cap, no penalty
PEN = design.HC_TLS_PEN_ARGV
NEW = {"demes", "anytime", "anytime_source", "anytime_check"}
VOLATILE = ("argv", "wall_s", "cpu_s", "ru_maxrss_kb")
EVALS = 2000


@pytest.fixture(scope="module")
def yac(tmp_path_factory) -> tuple[Path, Path]:
    """(datasets dir, the pyMoses binary) for the runner runs of this module."""
    w = tmp_path_factory.mktemp("yac")
    _yac_split_1(w / "datasets")
    return w / "datasets", _pymoses_bin(w)


def _run_arm(yac, out: Path, argv: list[str], hc_anytime: bool) -> tuple[dict, Path]:
    datasets, moses = yac
    manifest = {
        "name": "hctlspen-check", "datasets_dir": str(datasets), "datasets": ["Yac"],
        "splits": [1], "wall_cap_s": 3600, "mem_limit_mb": 5120, "clip_test_nmse": True,
        "plain_nmse": True, **({"hc_anytime": True} if hc_anytime else {}),
        "arms": {"A": {"binary": str(moses), "budget": {"evals": EVALS}, "argv": argv}},
    }  # fmt: skip
    (job,) = runner.expand(manifest, out, REPO)
    assert bool(job.get("hc_anytime")) == hc_anytime == runner._wants_hc_anytime(job)
    return runner._run_one(job), Path(job["run_dir"])


@pytest.fixture(scope="module")
def runs(yac, tmp_path_factory) -> dict:
    """The runs of the module: HC-TLS (-a hc) and -a hc-capped with no cap and no penalty, each
    with the key; HC-TLS-PEN with the key."""
    w = tmp_path_factory.mktemp("runs")
    return {name: _run_arm(yac, w / name, argv, True)
            for name, argv in (("hc", HC_TLS), ("capped", HC_CAPPED_TLS), ("pen", PEN))}


# ---- the identity test


def test_hc_capped_with_no_cap_and_no_penalty_gives_the_output_of_hc(runs):
    (sh, rh), (sc, rc) = runs["hc"], runs["capped"]
    assert sh["status"] == sc["status"] == "ok", (sh.get("error"), sc.get("error"))
    assert (rc / "stdout.txt").read_bytes() == (rh / "stdout.txt").read_bytes()
    assert (rc / "candidates.json").read_bytes() == (rh / "candidates.json").read_bytes()
    # the final program, its score and NMSE, the evaluations
    for k in ("final_program", "n_evals", "train_nmse", "val_nmse", "test_nmse", "terms"):
        assert sc[k] == sh[k], k
    assert sh["n_evals"] == EVALS
    # every other summary value too (the command line differs in -a and the run directory only)
    assert ({k: v for k, v in sc.items() if k not in VOLATILE}
            == {k: v for k, v in sh.items() if k not in VOLATILE})
    assert ([x.replace(str(rc), "R") for x in sc["argv"] if x != "hc-capped"]
            == [x.replace(str(rh), "R") for x in sh["argv"] if x != "hc"])
    # the hook writes the same lines for both
    assert (rc / "hc_progress.jsonl").read_bytes() == (rh / "hc_progress.jsonl").read_bytes()


# ---- HC-TLS-PEN through the runner


def test_hc_tls_pen_ends_ok_with_its_budget_and_the_per_term_fit(runs):
    s, run = runs["pen"]
    assert s["status"] == "ok", s.get("error")
    assert s["n_evals"] == EVALS and s["n_candidates"] == 10
    assert s["n_candidates_unscorable"] == 0
    # the reported model uses the per-term fit
    assert s["terms"]["n_terms"] >= 2 and s["terms"]["fallback"] is False
    assert s["terms"]["reason"] is None
    assert len(s["terms"]["weights"]) == s["terms"]["n_terms"] + 1
    # the printed score of each candidate is its per-term-fit score (the raw score: the penalty
    # acts only in HC's step choice)
    cands = sr_eval.parse_moses_output((run / "stdout.txt").read_text())
    scaled = sr_eval.read_table(str(run / "train_scaled.csv"))
    for score, prog in cands:
        assert score is not None and math.isfinite(score), prog
        assert _rel(score, _recompute(prog, scaled)[2]) <= REL, prog
    # the command line: the flags of the arm, no GOMEA log, no --const-opt-val
    i = s["argv"].index("-m")
    assert s["argv"][i + 1] == str(EVALS) and s["argv"][i + 2:] == PEN


def test_hc_tls_pen_gets_the_fields_of_the_hook(runs):
    s, run = runs["pen"]
    assert NEW <= set(s) and s["anytime_source"] == "hc-demes"
    chk = s["anytime_check"]
    assert chk["log_evals_match_n_evals"] is True and chk["log_evals_total"] == EVALS
    assert chk["best_raw_monotone"] is True and s["demes"]["count"] == chk["expansions"]
    assert chk["search_rel_diff"] is not None and chk["search_rel_diff"] < 1e-5
    assert "hc_end_events" not in chk and not (run / "events.jsonl").exists()
    lines = [json.loads(x) for x in (run / "hc_progress.jsonl").read_text().splitlines()]
    assert [x["expansion"] for x in lines] == list(range(1, len(lines) + 1))
    assert lines[-1]["n_evals"] == EVALS


def test_the_penalty_changes_the_search(runs):
    (sc, rc), (sp, rp) = runs["capped"], runs["pen"]
    assert (rp / "stdout.txt").read_bytes() != (rc / "stdout.txt").read_bytes()
    assert sp["final_program"] != sc["final_program"]


# ---- the argv sets the penalty key and no cap


def test_the_argv_sets_the_penalty_key_and_no_cap(tmp_path, monkeypatch):
    """In process, on a small table: the HC-TLS-PEN flags build `hc_capped_optimization` with no
    cap and with `hill_climbing.accept_key` = raw - complexity / 0.125; the flags without the
    ratio leave the key unset."""
    built: list = []
    orig = capped_hc.hc_capped_optimization.__init__

    def spy(self, *a, **kw):
        orig(self, *a, **kw)
        built.append(self)

    monkeypatch.setattr(capped_hc.hc_capped_optimization, "__init__", spy)
    train = _table(tmp_path / "train.csv")
    out = _run(_reg(train, tmp_path / "moses.log", m="300") + PEN, tmp_path)
    assert int(out.rsplit("n_evals:", 1)[1]) == 300
    (opt,) = built
    assert not opt.cap and opt.hc.accept_key is not None

    class _CS:
        def get_score(self):
            return -2.0

        def get_complexity(self):
            return 3

    assert opt.hc.accept_key(_CS()) == pytest.approx(-2.0 - 3 / 0.125)
    built.clear()
    _run(_reg(train, tmp_path / "moses2.log", m="300") + HC_CAPPED_TLS, tmp_path)
    (opt,) = built
    assert not opt.cap and opt.hc.accept_key is None
