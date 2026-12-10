"""NOT A PORT, server round 21: ``--gomea-restarts R`` (``gomea_parameters.restarts``).

* Off (0, the default): ``as_dict`` has no ``restarts`` key, ``last_result`` has no
  ``restarts`` record and the run is the run without the argument. The identity tests of
  earlier rounds (for example ``test_rv_step_identity.py``) also cover the default path.
* On: a deme draws a new population after stagnation or convergence while budget is left,
  so it uses the full budget; the first engine run is the run without restarts; each
  restart's population is the same for every FOS; a reached target and the limit R stop the
  restarts; a restart that charges nothing ends the deme.
* The refusals of ``gomea_parameters`` and of the CLI.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from pymoses.gomea import gomea_optimization, gomea_parameters
from pymoses.gomea import optimizer as optmod
from pymoses.gomea.population import InitResult
from pymoses.gomea.schema import FrozenSchema
from pymoses.moses.moses.optimization.optimization import optim_parameters
from pymoses.moses.representation.instance_set import instance_set
from pymoses.util.rng import randGen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_optimizer import _deme_contents, _iscorer, _run  # noqa: E402


@pytest.fixture
def pa3(make_boolean_rep):
    """The ``pa`` -3 problem of ``test_optimizer.py``: (representation, iscorer, empty deme)."""

    def _make(exemplar: str = "and", arity: int = 3):
        rep = make_boolean_rep(exemplar, arity)
        return rep, _iscorer(rep, arity), instance_set(rep.fields())

    return _make


def _events(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def test_off_by_default_and_left_out_of_the_records(pa3, tmp_path):
    assert gomea_parameters().restarts == 0
    assert "restarts" not in gomea_parameters().as_dict()
    assert gomea_parameters(restarts=5).as_dict()["restarts"] == 5
    log = tmp_path / "e.jsonl"
    a_opt, a_deme = _run(pa3, 11, gomea_parameters(pop_size=16), max_evals=3000)
    b_opt, b_deme = _run(
        pa3,
        11,
        gomea_parameters(pop_size=16, restarts=0, telemetry_path=str(log)),
        max_evals=3000,
    )
    assert _deme_contents(a_deme) == _deme_contents(b_deme)
    assert "restarts" not in b_opt.last_result
    events = _events(log)
    assert not [e for e in events if e["type"] == "restart"]
    assert all("restart" not in e for e in events if e["type"] == "generation")


def test_restarts_use_the_full_budget_and_extend_the_run_without_them(pa3, tmp_path):
    budget = 3000
    one_opt, one_deme = _run(pa3, 11, gomea_parameters(pop_size=16), max_evals=budget)
    assert one_opt.last_result["termination_reason"] in optmod.RESTART_REASONS
    assert one_deme.n_evals < budget

    log = tmp_path / "e.jsonl"
    gp = gomea_parameters(pop_size=16, restarts=10_000, telemetry_path=str(log))
    opt, deme = _run(pa3, 11, gp, max_evals=budget)
    res = opt.last_result
    assert res["termination_reason"] == "global_budget"
    assert deme.n_evals == budget
    rec = res["restarts"]
    assert rec["count"] >= 1 and rec["stop"] == "global_budget" and rec["limit"] == 10_000
    assert len(rec["runs"]) == rec["count"] + 1
    assert rec["runs"][0]["start_requests"] == 0
    starts = [r["start_requests"] for r in rec["runs"]]
    assert starts == sorted(starts)
    assert sum(r["generations"] for r in rec["runs"]) == res["generations"]
    # The first engine run is the run without restarts.
    assert _deme_contents(deme)[: len(one_deme)] == _deme_contents(one_deme)
    assert rec["runs"][1]["start_requests"] == one_deme.n_evals

    events = _events(log)
    restarts = [e for e in events if e["type"] == "restart"]
    assert [e["restart"] for e in restarts] == list(range(1, rec["count"] + 1))
    assert all(e["n"] == 16 for e in restarts)
    gens = [e for e in events if e["type"] == "generation"]
    assert len(gens) == res["generations"]
    assert {e["restart"] for e in gens} <= set(range(rec["count"] + 1))
    assert gens[0]["restart"] == 0
    assert [e for e in events if e["type"] == "end"][0]["restarts"] == rec


def test_each_restart_population_is_the_same_for_every_fos(pa3, tmp_path):
    digests = {}
    for fos in ("lt-b", "rt"):
        log = tmp_path / f"{fos}.jsonl"
        gp = gomea_parameters(
            pop_size=16, fos=fos, restarts=10_000, trace=True, telemetry_path=str(log)
        )
        _run(pa3, 23, gp, max_evals=4000)
        events = _events(log)
        init = [e["genotypes_sha256"] for e in events if e["type"] == "init"]
        digests[fos] = init + [e["genotypes_sha256"] for e in events if e["type"] == "restart"]
    k = min(len(digests["lt-b"]), len(digests["rt"]))
    assert k >= 3
    assert digests["lt-b"][:k] == digests["rt"][:k]
    assert len(set(digests["lt-b"][:k])) == k  # each restart draws a new population


def test_a_reached_target_ends_the_deme(pa3):
    rep, isc, deme = pa3()
    schema = FrozenSchema(rep)
    exemplar_raw = isc(schema.to_instance(schema.default_genotype())).get_score()
    randGen().seed(7)
    opt = gomea_optimization(
        optim_parameters(terminate_if_gte=exemplar_raw),
        gomea_parameters(pop_size=16, restarts=100),
    )
    opt(deme, isc, 5000, 10**6)
    assert opt.last_result["termination_reason"] == "target_reached"
    assert opt.last_result["restarts"]["count"] == 0
    assert opt.last_result["restarts"]["stop"] == "target_reached"


def test_the_limit_ends_the_restarts(pa3):
    opt, deme = _run(pa3, 11, gomea_parameters(pop_size=16, restarts=2), max_evals=10**6)
    rec = opt.last_result["restarts"]
    assert rec["count"] == 2 and rec["stop"] == "limit"
    assert opt.last_result["termination_reason"] in optmod.RESTART_REASONS
    assert deme.n_evals < 10**6


def test_a_restart_that_charges_nothing_ends_the_deme(pa3, monkeypatch):
    """Every draw gives N copies of the exemplar: with the memo, the first population
    charges one evaluation and has no search field; the restart charges nothing."""

    def same(schema, n, *args, **kwargs):
        g = schema.default_genotype()
        diag = {"constant_fields_after_coverage": list(range(schema.dim)), "radius_histogram": {}}
        return InitResult([g] * n, [0] * n, n, 0, 0, False, diag)

    monkeypatch.setattr(optmod, "build_population", same)
    gp = gomea_parameters(pop_size=4, restarts=50, genotype_memo=True, dedupe=False)
    opt, deme = _run(pa3, 5, gp, max_evals=1000)
    rec = opt.last_result["restarts"]
    assert rec["count"] == 1 and rec["stop"] == "no_progress"
    assert opt.last_result["termination_reason"] == "no_search_fields"
    assert deme.n_evals == 1


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"restarts": -1}, "restarts must be an integer >= 0 (0 = off), got -1"),
        ({"restarts": True}, "restarts must be an integer >= 0 (0 = off), got True"),
        (
            {"restarts": 2, "rv_step": "rvg", "contin": "copy"},
            "restarts > 0 needs rv_step 'off', got 'rvg'",
        ),
        ({"restarts": 2, "knob_cap": 4}, "restarts > 0 needs knob_cap 0, got 4"),
    ],
)
def test_gomea_parameters_refusals(kwargs, message):
    with pytest.raises(ValueError) as exc:
        gomea_parameters(**kwargs)
    assert str(exc.value) == message


def test_the_cli_refuses_restarts_without_gomea(tmp_path):
    from pymoses.moses.main.moses_exec import moses_exec

    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        for algo in ("hc", "hc-gomea"):
            argv = ["-H", "pa", "-k", "3", "-a", algo, "--gomea-restarts", "3", "-m", "10"]
            with pytest.raises(ValueError) as exc:
                moses_exec(["moses", *argv])
            assert str(exc.value) == f"--gomea-restarts needs -a gomea, got -a {algo}"
        with pytest.raises(ValueError) as exc:
            moses_exec(
                [
                    "moses",
                    "-H",
                    "pa",
                    "-k",
                    "3",
                    "-a",
                    "gomea",
                    "--gomea-restarts",
                    "-1",
                    "-m",
                    "10",
                ]
            )
        assert str(exc.value) == "--gomea-restarts must be >= 0 (0 = off), got -1"
    finally:
        os.chdir(old)
