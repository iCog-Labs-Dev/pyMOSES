"""NOT A PORT, server round 19 (``docs/gomea/SERVER-ROUND19-PREREGISTRATION.md``): the contin
moves ``--const-opt-during step`` (TLS-STEP) and ``--const-opt-during mutate`` (TLS-MUT), with
``--const-opt-tolerance`` and ``--const-opt-move-share``.

* ``contin_neighbours`` gives exactly the codes that the classic
  ``generate_contin_neighbor(..., dist=1)`` makes, and each one is a legal path.
* STEP (with a stub oracle): each trial changes one active contin gene whose value is not 0
  to one of its distance-1 neighbours whose value is not 0; a gene at code 0 with a value that
  is not 0 (the exemplar's constant) is moved; a move is kept only if it is strictly better
  under the deme's comparator; after a kept move the walk starts again; genes with the value 0
  and inactive genes never change; no genotype is visited twice; the walk ends after a full
  pass without a kept move.
* The tolerance rule (both moves): a move that loses at most ``tol * |f|`` is kept, a larger
  loss is not, and the returned genotype is never worse than the start.
* The cap: after each move evaluation, the move evaluations of the deme are at most the share
  of all its evaluations; a call that the cap stops is counted.
* The trigger: only a new deme best starts a move.
* MUT: one Gaussian change to each active contin gene whose value is not 0, in gene order,
  kept if not worse; a gene with the value 0 never changes.
* Full runs: the GOM streams and ``randGen()`` do not change during a move; the per-term
  weights of ``--linear-scaling terms`` are fitted again for each MUT trial; the cap and the
  deme cap hold in each deme; the evaluations never pass ``-m``.
* The default run is unchanged: the references of ``test_rv_step_identity.py`` with the new
  options at their off values.
* The command line and ``gomea_parameters`` refuse the wrong combinations.
* ``moses_sr_runner.moves_summary`` and ``budget_report.moves_rows`` sum the records.
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

from pymoses.comboreduct.combo.iostream_combo import str_to_combo_tree
from pymoses.comboreduct.type_checker.type_signature import gen_signature, type_node
from pymoses.gomea import const_moves as cm
from pymoses.gomea import optimizer as optmod
from pymoses.gomea.const_moves import ContinMover, MoveStreams, contin_neighbours, path_length
from pymoses.gomea.gom import GomInterrupted, Individual
from pymoses.gomea.optimizer import accept_worse, gomea_parameters
from pymoses.gomea.oracle import BudgetExhausted
from pymoses.gomea.schema import FrozenSchema
from pymoses.moses.moses.neighborhood_sampling import generate_contin_neighbor
from pymoses.moses.moses.types import composite_score
from pymoses.moses.representation.representation import representation
from pymoses.moses.scoring.behave_cscore import _cache_key
from pymoses.util.rng import MT19937RandGen, randGen

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import test_rv_step_identity as ident  # noqa: E402

TRAIN = ident.TRAIN


# ---- the neighbours


def _contin_schema() -> FrozenSchema:
    """27 contin genes of depth 5 (``$1``, two contin inputs, linear contin knobs)."""
    randGen().seed(1)
    rep = representation(
        lambda _t: None,
        lambda _t: None,
        str_to_combo_tree("$1"),
        gen_signature(type_node.contin_type, 2),
        linear_contin=True,
    )
    return FrozenSchema(rep, contin="copy")


def _legal_codes(depth: int) -> list[int]:
    """Every legal path code of a contin gene of depth ``depth``."""
    out = [0]
    for length in range(1, depth + 1):
        for bits in range(1 << length):
            code = 0
            for k in range(length):
                code |= (2 if (bits >> k) & 1 else 1) << (2 * k)
            out.append(code)
    return out


def _is_legal(code: int, depth: int) -> bool:
    n = path_length(code, depth)
    steps = [(code >> (2 * k)) & 3 for k in range(depth)]
    return all(s in (1, 2) for s in steps[:n]) and all(s == 0 for s in steps[n:])


def test_the_neighbours_are_those_of_the_classic_neighbourhood():
    schema = _contin_schema()
    p, depth = 0, schema.contin_depths[0]
    codes = _legal_codes(depth)
    assert len(codes) == 2 ** (depth + 1) - 1
    base = schema.default_genotype()
    for code in codes:
        g = base[:p] + (code,) + base[p + 1 :]
        seen = set()
        for seed in range(80):
            inst = schema.to_instance(g)
            generate_contin_neighbor(schema.fields, inst, p, 1, MT19937RandGen(seed))
            seen.add(schema.to_genotype(inst)[p])
        got = contin_neighbours(code, depth)
        assert set(got) == seen, code
        assert len(got) == len(set(got)) and code not in got
        n = path_length(code, depth)
        assert len(got) == (2 if n == 0 else depth + 1 if n == depth else n + 3)
        for c in got:
            assert _is_legal(c, depth)
            assert abs(path_length(c, depth) - n) <= 1


def test_a_code_that_is_not_a_legal_path_code_is_refused():
    with pytest.raises(ValueError):
        contin_neighbours(4**5, 5)


# ---- a stub deme


class _Oracle:
    """The part of ``EvaluationOracle`` that the mover uses, over a fitness function of the
    genotype. ``budget`` is the number of charged evaluations that the deme may make."""

    def __init__(self, raw, requests=0, budget=10**9, complexity=lambda g: 1):
        self.raw = raw
        self.complexity = complexity
        self.ledger = SimpleNamespace(requests=requests)
        self.budget = budget
        self.memo: dict = {}
        self.trials: list[tuple] = []
        self._best_g = None
        self._best = None
        self._at = 0

    def score(self, g):
        return composite_score(self.raw(g), self.complexity(g), 0.0, 0.0)

    def evaluate(self, g):
        if g in self.memo:
            return self.memo[g]
        if self.ledger.requests >= self.budget:
            raise BudgetExhausted("inner_budget")
        self.ledger.requests += 1
        s = self.score(g)
        self.memo[g] = s
        self.trials.append(g)
        if self._best is None or self._best < s:
            self._best, self._best_g, self._at = s, g, self.ledger.requests
        return s

    def evals_at_best(self):
        return self._at

    def best_genotype(self):
        return self._best_g


class _Ev:
    def __init__(self, oracle, ratio=0.0):
        self.oracle = oracle
        self.ratio = ratio

    def evaluate(self, g):
        return self.oracle.evaluate(g)

    def worse(self, a, b):
        return accept_worse(a, b, self.ratio) if self.ratio > 0 else a < b

    def phenotype_key(self, g):
        return None


def _mover(mode, schema, oracle, tol=0.0, share=1.0, seed=7, ratio=0.0, keep=None):
    return ContinMover(
        mode, schema, oracle, _Ev(oracle, ratio), MT19937RandGen(seed), keep, tol, share, ratio
    )


def _start(schema, oracle, codes: dict):
    """A start genotype with ``codes`` at its contin genes, scored as a new deme best."""
    g = list(schema.default_genotype())
    for p, c in codes.items():
        g[p] = c
    g = tuple(g)
    return Individual(g, oracle.evaluate(g), None)


def _target_raw(schema, target: dict):
    """A raw score that is highest when each gene of ``target`` has its target value: minus
    the sum of the squared distances of the decoded constants."""

    def raw(g):
        return -sum((schema.contin_value(p, g[p]) - v) ** 2 for p, v in target.items())

    return raw


def test_step_keeps_only_strict_improvements_with_legal_codes(monkeypatch):
    schema = _contin_schema()
    active = schema.active_contin(schema.default_genotype())
    assert len(active) >= 4
    # genes 0-2 decode to 1.0 at code 0 (present constants of the exemplar); the others to 0
    p1, p2, z0, z = active[0], active[1], active[2], active[3]
    assert schema.contin_value(p1, 0) == 1.0 and schema.contin_value(z, 0) == 0.0
    assert schema.contin_value(z0, 1) == 0.0
    target = {p1: 3.3, p2: -2.6, z0: 5.0, z: 5.0}
    oracle = _Oracle(_target_raw(schema, target))
    keeps: list = []
    mover = _mover("step", schema, oracle, keep=keeps.append)
    # p1 starts at code 0 (value 1.0: it is moved); p2 one step from the center; z0 (code 1)
    # and z (code 0) have the value 0 and stay out, although moving them would raise the score
    ind = _start(schema, oracle, {p2: 2, z0: 1})
    walk: list[tuple] = []
    orig = mover._trial

    def spy(g):
        walk.append(g)
        return orig(g)

    monkeypatch.setattr(mover, "_trial", spy)
    out = mover(ind)
    rec = mover.record
    assert rec["calls"] == 1 and rec["kept"] > 0 and rec["attempts"] == len(walk)
    assert rec["evals"] == len(walk) and rec["capped"] == 0
    assert len(set(walk)) == len(walk)  # no genotype twice
    cur = ind
    kept = 0
    for g in walk:
        diff = [p for p in range(schema.dim) if g[p] != cur.genotype[p]]
        assert len(diff) == 1
        p = diff[0]
        assert p in (p1, p2) and p in schema.active_contin(cur.genotype)
        assert schema.contin_value(p, cur.genotype[p]) != 0  # a constant, not a zero gene
        assert schema.contin_value(p, g[p]) != 0  # no neighbour with the value 0 is tried
        assert g[p] in contin_neighbours(cur.genotype[p], schema.contin_depths[p])
        assert g[p] < 4 ** schema.contin_depths[p]  # a legal path code, no free code
        s = oracle.memo[g]
        if cur.score < s:  # strictly better: the walk moves (first improvement)
            cur = Individual(g, s, None)
            kept += 1
    assert kept == rec["kept"]
    assert out.genotype == cur.genotype and out.score.get_score() > ind.score.get_score()
    assert out.genotype[p1] != 0  # the present constant at code 0 was stepped
    assert any(g[p1] != 0 for g in walk)
    assert (
        out.genotype[z0] == 1
        and out.genotype[z] == 0
        and all(out.genotype[p] == ind.genotype[p] for p in range(schema.dim) if p not in (p1, p2))
    )
    assert keeps == [out.genotype] and rec["improved"] == 1
    assert sum(rec["path_lengths"].values()) == rec["kept"]
    # the last full pass kept nothing: every neighbour of the end point was tried and is not
    # better
    for p in (p1, p2):
        for c in contin_neighbours(out.genotype[p], schema.contin_depths[p]):
            g = out.genotype[:p] + (c,) + out.genotype[p + 1 :]
            if schema.contin_value(p, c) == 0:
                assert g not in oracle.memo  # never tried
                continue
            assert g in oracle.memo and not out.score < oracle.memo[g]


def test_step_uses_the_deme_comparator_with_the_complexity_ratio():
    """With R > 0 a move that raises the raw score but loses more by complexity / R is not
    kept."""
    schema = _contin_schema()
    p = schema.active_contin(schema.default_genotype())[0]
    oracle = _Oracle(
        lambda g: 0.001 * path_length(g[p], 5), complexity=lambda g: 1 + path_length(g[p], 5)
    )
    mover = _mover("step", schema, oracle, ratio=0.125)
    ind = _start(schema, oracle, {p: 21})
    out = mover(ind)
    # only the move to the shorter path; the next shorter path (code 1) has the value 0, so it
    # is not tried
    assert mover.record["kept"] == 1
    assert out.genotype[p] == 5 and path_length(out.genotype[p], 5) == 2


def test_only_a_new_deme_best_starts_a_move():
    """The trigger of ``elite``: the deme's best strictly improved since the previous call of
    the hook, and the offspring is that best."""
    schema = _contin_schema()
    p = schema.active_contin(schema.default_genotype())[0]
    value = {1: -5.0, 5: -9.0, 2: -3.0, 6: -1.0}
    oracle = _Oracle(lambda g: value.get(g[p], -10.0))
    mover = _mover("step", schema, oracle)
    moved: list = []
    mover._move = lambda ind: moved.append(ind.genotype) or ind
    a = _start(schema, oracle, {p: 1})
    assert mover(a) is a and moved == [a.genotype]  # a new best
    mover(a)
    assert len(moved) == 1  # no new best since the previous call
    c = _start(schema, oracle, {p: 5})  # worse: not a new best
    mover(c)
    d = _start(schema, oracle, {p: 2})  # a new best, but the hook gets c first
    mover(c)
    mover(d)  # the best did not change since the previous call
    assert len(moved) == 1
    e = _start(schema, oracle, {p: 6})
    mover(e)
    assert moved == [a.genotype, e.genotype]


@pytest.mark.parametrize("mode", ["step", "mutate"])
def test_the_tolerance_keeps_a_small_loss_and_never_returns_a_worse_genotype(mode):
    """A fitness with a small loss for each gene that differs from the start: with tol = 1e-4
    a loss of 5e-5 of |f| is kept (and the walk goes on: STEP visits no genotype twice); the
    returned genotype is the start (the best so far). With a loss of 2e-4 of |f| nothing is
    kept."""
    schema = _contin_schema()
    p = schema.active_contin(schema.default_genotype())[0]
    for loss, kept in ((5e-5, True), (2e-4, False)):
        ref = schema.default_genotype()[:p] + (2,) + schema.default_genotype()[p + 1 :]

        def raw(g, loss=loss, ref=ref):
            return -1.0 - loss * sum(a != b for a, b in zip(g, ref, strict=True))

        oracle = _Oracle(raw)
        mover = _mover(mode, schema, oracle, tol=1e-4)
        ind = _start(schema, oracle, {p: 2})
        walk: list = []
        orig = oracle.evaluate

        def spy(g, orig=orig, walk=walk):
            walk.append(g)
            return orig(g)

        oracle.evaluate = spy
        out = mover(ind)
        assert (mover.record["kept"] > 0) is kept
        assert out.genotype == ind.genotype and not out.score < ind.score
        if mode == "step":
            assert len(set(walk)) == len(walk)
            if kept:
                assert mover.record["kept"] >= 2  # it moved on from the first kept move


@pytest.mark.parametrize("mode", ["step", "mutate"])
def test_the_tolerance_returns_the_best_genotype_it_saw(mode):
    """A random fitness: the returned genotype is the best of all genotypes that the call
    scored (start included), under the deme's comparator."""
    schema = _contin_schema()
    rng = MT19937RandGen(3)
    table: dict = {}

    def raw(g):
        if g not in table:
            table[g] = -1.0 - 1e-4 * rng.randdouble()
        return table[g]

    for seed in range(5):
        # every move is in the tolerance band, so the STEP walk ends at the cap (as in a deme)
        oracle = _Oracle(raw, requests=200)
        mover = _mover(mode, schema, oracle, tol=1e-4, seed=seed, share=0.5)
        codes = {p: 2 + 4 * (p % 2) for p in schema.active_contin(schema.default_genotype())}
        ind = _start(schema, oracle, codes)
        n0 = len(oracle.trials)
        out = mover(ind)
        seen = [ind.genotype, *oracle.trials[n0:]]
        best = max(oracle.memo[g].get_score() for g in seen)
        assert out.score.get_score() == best
        assert mover.record["kept"] > 0


@pytest.mark.parametrize("mode", ["step", "mutate"])
@pytest.mark.parametrize("share", [0.1, 0.05])
def test_the_cap_holds_after_each_move_evaluation(mode, share):
    schema = _contin_schema()
    active = schema.active_contin(schema.default_genotype())
    rng = MT19937RandGen(5)
    oracle = _Oracle(lambda g: rng.randdouble(), requests=200)
    mover = _mover(mode, schema, oracle, share=share, tol=0.5)
    ind = _start(schema, oracle, {p: 2 for p in active})  # every value is not 0
    shares = []
    orig = oracle.evaluate

    def spy(g):
        before = oracle.ledger.requests
        s = orig(g)
        if oracle.ledger.requests > before:
            m = mover.record["evals"] + (oracle.ledger.requests - mover._before)
            shares.append(m / oracle.ledger.requests)
        return s

    oracle.evaluate = spy
    mover(ind)
    assert shares and max(shares) <= share
    assert mover.record["capped"] == 1
    m = mover.record["evals"]
    assert m == math.floor(share * (oracle.ledger.requests))  # the cap is used up
    # a second call in the same deme: the cap counts the move evaluations of both calls, so
    # the share stays at most `share` after each move evaluation of the second call too
    ind2 = _start(schema, oracle, {p: 6 for p in active})
    mover._at = -1
    oracle._best_g = ind2.genotype
    n_before = len(shares)
    mover(ind2)
    assert max(shares[n_before:], default=0.0) <= share
    assert mover.record["evals"] <= share * oracle.ledger.requests


@pytest.mark.parametrize("mode", ["step", "mutate"])
def test_a_budget_stop_gives_the_best_so_far(mode):
    schema = _contin_schema()
    active = schema.active_contin(schema.default_genotype())
    p = active[0]
    oracle = _Oracle(_target_raw(schema, {p: 4.0}), budget=4)
    keeps: list = []
    mover = _mover(mode, schema, oracle, keep=keeps.append)
    ind = _start(schema, oracle, {q: 2 for q in active})
    with pytest.raises(GomInterrupted) as exc:
        mover(ind)
    got = exc.value.offspring
    assert not got.score < ind.score
    assert exc.value.reason == "inner_budget"
    assert mover.record["budget"] == 1 and mover.record["evals"] == 3
    if got.genotype != ind.genotype:
        assert keeps == [got.genotype]


def test_mutate_changes_each_active_gene_in_order_and_keeps_not_worse():
    schema = _contin_schema()
    active = schema.active_contin(schema.default_genotype())
    # genes 0-2 decode to 1.0 at code 0; the others decode to 0 (no term)
    nonzero = [p for p in active if schema.contin_value(p, 0) != 0]
    assert nonzero == active[:3]
    flat = _Oracle(lambda g: -1.0)  # every change is "not worse": each one is kept
    mover = _mover("mutate", schema, flat)
    ind = _start(schema, flat, {})
    out = mover(ind)
    changed = [p for p in range(schema.dim) if out.genotype[p] != ind.genotype[p]]
    # each active gene whose value is not 0 got a free value, in gene order; the genes with
    # the value 0 never change
    assert changed == nonzero
    active = nonzero
    assert all(out.genotype[p] >= 4 ** schema.contin_depths[p] for p in changed)
    assert mover.record["kept"] == mover.record["attempts"] == len(active)
    order, prev = [], ind.genotype
    for g in flat.trials[1:]:
        order.append(next(p for p in range(schema.dim) if g[p] != prev[p]))
        prev = g
    assert order == active
    # the same stream gives the same values; another seed gives others
    again = _mover("mutate", schema, _Oracle(lambda g: -1.0))
    assert again(_start(schema, again.oracle, {})).genotype == out.genotype
    worse = _Oracle(lambda g: -1.0 - len(schema.free_values(g)))
    m2 = _mover("mutate", schema, worse, seed=8)
    out2 = m2(_start(schema, worse, {}))
    assert m2.record["kept"] == 0 and out2.genotype == schema.default_genotype()


def test_mutate_never_changes_a_gene_with_the_value_0():
    """A fitness that would reward a change of the value-0 genes: MUT does not try one (LM with
    ``elite`` also tunes only the constants that are not 0)."""
    schema = _contin_schema()
    active = schema.active_contin(schema.default_genotype())
    zero = [p for p in active if schema.contin_value(p, 0) == 0]
    oracle = _Oracle(lambda g: sum(abs(schema.contin_value(p, g[p])) for p in zero))
    mover = _mover("mutate", schema, oracle)
    ind = _start(schema, oracle, {active[0]: 1})  # gene 0 at code 1 also has the value 0
    assert schema.contin_value(active[0], 1) == 0
    out = mover(ind)
    for g in oracle.trials[1:]:
        assert all(g[p] == ind.genotype[p] for p in [*zero, active[0]])
    assert all(out.genotype[p] == ind.genotype[p] for p in [*zero, active[0]])
    assert mover.record["attempts"] == 2  # genes 1 and 2 only


def test_the_move_streams_do_not_use_the_global_generator():
    randGen().seed(11)
    before = randGen().randint()
    randGen().seed(11)
    a, b = MoveStreams(5), MoveStreams(5)
    xs = [a.next().randint() for _ in range(3)]
    assert xs == [b.next().randint() for _ in range(3)] and len(set(xs)) == 3
    assert MoveStreams(6).next().randint() != xs[0]
    assert randGen().randint() == before
    assert a.demes == 3


# ---- the parameters and the command line


def test_the_parameters_refuse_the_wrong_combinations():
    ok = gomea_parameters(contin="copy", const_opt_during="step")
    assert ok.moves() and ok.as_dict()["const_opt_move_share"] == 0.1
    assert ok.as_dict()["const_opt_tolerance"] == 0.0
    off = gomea_parameters(contin="copy")
    assert not off.moves()
    assert not {
        "const_opt_tolerance",
        "const_opt_move_share",
        "const_opt_move_seed",
        "const_opt_during",
    } & set(off.as_dict())
    for kw, msg in (
        (
            {"contin": "copy", "const_opt": "lm", "const_opt_during": "step"},
            "needs const_opt 'none'",
        ),
        (
            {"contin": "copy", "const_opt": "mutate", "const_opt_during": "mutate"},
            "needs const_opt 'none'",
        ),
        ({"const_opt_during": "mutate"}, "needs contin 'copy'"),
        ({"contin": "copy", "const_opt_tolerance": 1e-4}, "const_opt_tolerance needs"),
        ({"contin": "copy", "const_opt_move_share": 0.2}, "const_opt_move_share needs"),
        (
            {"contin": "copy", "const_opt_during": "step", "const_opt_tolerance": -1e-4},
            "const_opt_tolerance must be",
        ),
        (
            {"contin": "copy", "const_opt_during": "step", "const_opt_tolerance": 1.0},
            "const_opt_tolerance must be",
        ),
        (
            {"contin": "copy", "const_opt_during": "step", "const_opt_move_share": 0.0},
            "const_opt_move_share must be",
        ),
        (
            {"contin": "copy", "const_opt_during": "step", "const_opt_move_share": 1.5},
            "const_opt_move_share must be",
        ),
    ):
        with pytest.raises(ValueError, match=msg):
            gomea_parameters(**kw)


def test_the_hybrid_and_hc_lm_refuse_the_moves():
    from pymoses.gomea.hc_lm import hc_lm_optimization
    from pymoses.gomea.hybrid import hc_gomea_optimization

    for mode in ("step", "mutate"):
        gp = gomea_parameters(contin="copy", const_opt_during=mode)
        with pytest.raises(ValueError, match="const_opt_during needs -a gomea"):
            hc_gomea_optimization(gp=gp)
        with pytest.raises(ValueError, match="const_opt_during needs -a gomea|needs const_opt"):
            hc_lm_optimization(gp=gp)


# The round 16 BASE-TLS argv (configs/gomea/phase1bk/sr.json) without the trace.
_TLS = ident._BASE_TLS
_STEP = ["--const-opt-during", "step"]
_MUT = ["--const-opt-during", "mutate"]


def _reg(m: str) -> list[str]:
    return ident._reg(m)


def _run_error(argv, tmp_path, capsys):
    from pymoses.moses.main.moses_exec import moses_exec

    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        try:
            rc = moses_exec(["moses", *argv])
        except (ValueError, SystemExit) as exc:
            text = str(exc)
        else:
            assert rc != 0
            text = ""
    finally:
        os.chdir(old)
    cap = capsys.readouterr()
    return text + cap.out + cap.err


def _with(argv: list[str], flag: str, value: str) -> list[str]:
    i = argv.index(flag)
    return argv[: i + 1] + [value] + argv[i + 2 :]


_NO_CONTIN = [x for x in _TLS if x not in ("--gomea-contin", "copy")]


@pytest.mark.parametrize(
    "extra, message",
    [
        (
            _with(_TLS, "--const-opt", "lm") + _STEP,
            "--const-opt-during step needs --const-opt none",
        ),
        (
            _with(_TLS, "--linear-scaling", "1") + ["--const-opt", "mutate"] + _MUT,
            "--const-opt-during mutate needs --const-opt none",
        ),
        (_with(_TLS, "-a", "hc-gomea") + _STEP, "--const-opt-during step needs -a gomea"),
        (
            ["-a", "hc", "--linear-scaling", "terms"] + _MUT,
            "--const-opt-during mutate needs -a gomea",
        ),
        (_NO_CONTIN + _STEP, "--const-opt-during step needs --gomea-contin copy"),
        (
            _TLS + ["--const-opt-tolerance", "1e-4"],
            "--const-opt-tolerance needs --const-opt-during step or mutate",
        ),
        (
            _TLS + ["--const-opt-move-share", "0.2"],
            "--const-opt-move-share needs --const-opt-during step or mutate",
        ),
        (_TLS + _STEP + ["--const-opt-tolerance", "-0.1"], "--const-opt-tolerance must be in"),
        (_TLS + _STEP + ["--const-opt-tolerance", "1"], "--const-opt-tolerance must be in"),
        (_TLS + _STEP + ["--const-opt-tolerance", "nan"], "--const-opt-tolerance must be in"),
        (_TLS + _MUT + ["--const-opt-move-share", "0"], "--const-opt-move-share must be in"),
        (_TLS + _MUT + ["--const-opt-move-share", "1.5"], "--const-opt-move-share must be in"),
        (
            _with(_TLS, "--const-opt", "lm") + ["--const-opt-during", "elite"],
            "--linear-scaling terms does not support --const-opt-during elite",
        ),
    ],
    ids=[
        "step-lm",
        "mutate-mutate",
        "hc-gomea",
        "hc",
        "no-contin",
        "tol-off",
        "share-off",
        "tol-neg",
        "tol-one",
        "tol-nan",
        "share-zero",
        "share-big",
        "elite-terms",
    ],
)
def test_the_command_line_refuses_the_wrong_combinations(extra, message, tmp_path, capsys):
    assert message in _run_error(_reg("300") + extra, tmp_path, capsys)


# ---- full runs


def _run(argv, tmp_path):
    """(stdout, events of --gomea-log) of one in-process run."""
    from pymoses.moses.main.moses_exec import moses_exec

    log = tmp_path / "events.jsonl"
    log.unlink(missing_ok=True)
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = moses_exec(["moses", *argv, "--gomea-log", str(log)])
    finally:
        os.chdir(old)
    assert rc == 0
    return buf.getvalue(), [json.loads(x) for x in log.read_text().splitlines()]


def _ends(events):
    return [e for e in events if e["type"] == "end"]


def _n_evals(out):
    return int(out.rsplit("n_evals:", 1)[1])


def _state(rng):
    return rng._mti, tuple(rng._mt)


def test_a_move_draws_nothing_from_the_gom_streams_or_the_global_generator(monkeypatch, tmp_path):
    streams: list = []
    orig_draw = optmod._draw_streams

    def draw():
        s = orig_draw()
        streams.append(s)
        return s

    monkeypatch.setattr(optmod, "_draw_streams", draw)
    orig_call = ContinMover.__call__
    checked = []

    def call(self, ind):
        before = [_state(r) for r in streams[-1]] + [_state(randGen())]
        n = self.record["calls"]
        try:
            return orig_call(self, ind)
        finally:
            after = [_state(r) for r in streams[-1]] + [_state(randGen())]
            assert after == before
            if self.record["calls"] > n:
                checked.append(self.record["attempts"])

    monkeypatch.setattr(ContinMover, "__call__", call)
    for mode in (_STEP, _MUT):
        _run(_reg("1500") + _TLS + mode, tmp_path)
    assert checked and sum(checked) > 0


def test_the_first_deme_starts_as_the_base_run(tmp_path):
    """The moves change nothing before the first new deme best of a deme: the first "init"
    event (with the digest of the initial genotypes) is that of BASE-TLS."""
    trace = ["--gomea-trace", "1"]
    _, base = _run(_reg("1500") + _TLS + trace, tmp_path)
    for mode in (_STEP, _MUT):
        _, ev = _run(_reg("1500") + _TLS + trace + mode, tmp_path)
        a = next(e for e in base if e["type"] == "init")
        b = next(e for e in ev if e["type"] == "init")
        assert a["genotypes_sha256"] == b["genotypes_sha256"]


def test_mutate_with_per_term_weights_fits_the_weights_again_for_each_trial(monkeypatch, tmp_path):
    from pymoses.moses.scoring import bscores

    # The per-term fit of the scorer. Since 2026-12-22 the default `--contin-eval auto`
    # evaluates the terms by columns: that path calls `fit_terms` and not `fit_program_terms`,
    # so the probe is `_term_fit`, which both paths (columns and rows) go through.
    fits: list = []
    orig_fit = bscores.contin_bscore._term_fit

    def fit(self, tr, iv):
        out = orig_fit(self, tr, iv)
        fits.append((_cache_key(tr), out))
        return out

    monkeypatch.setattr(bscores.contin_bscore, "_term_fit", fit)
    trials: list = []
    orig_trial = ContinMover._trial

    def trial(self, g):
        n0, r0 = len(fits), self.oracle.ledger.requests
        score = orig_trial(self, g)
        if self.oracle.ledger.requests > r0:
            key = _cache_key(self.schema.candidate(g, True))
            mine = [f for k, f in fits[n0:] if k == key]
            before = any(k == key for k, _ in fits[:n0])
            trials.append((bool(self.schema.free_values(g)), mine, before))
        return score

    monkeypatch.setattr(ContinMover, "_trial", trial)
    _run(_reg("2000") + _TLS + _MUT, tmp_path)
    assert trials
    for free, mine, before in trials:
        assert free  # a MUT trial has a free contin value
        # the scorer fitted the terms of this program once, or the program (after the
        # reduction) was fitted before and the score cache gave its score
        assert len(mine) == 1 or (not mine and before)
    assert sum(len(m) == 1 for _, m, _ in trials) > len(trials) / 2
    fitted = [
        m[0][1] for _, m, _ in trials if m and m[0][1] is not None and m[0][1].weights is not None
    ]
    assert fitted, "no MUT trial with two or more fitted terms"


@pytest.mark.parametrize("mode", ["step", "mutate"])
@pytest.mark.parametrize("share", ["0.1", "0.02"])
def test_the_cap_and_the_budget_hold_in_each_deme(mode, share, tmp_path):
    argv = (
        _reg("3000")
        + _TLS
        + [
            "--const-opt-during",
            mode,
            "--const-opt-move-share",
            share,
            "--gomea-max-evals-per-deme",
            "1200",
        ]
    )
    out, events = _run(argv, tmp_path)
    ends = _ends(events)
    n = _n_evals(out)
    assert n <= 3000 and n == sum(e["ledger"]["requests"] for e in ends)
    calls = 0
    for e in ends:
        rec = e["const_opt_moves"]
        assert rec["mode"] == mode and rec["share"] == float(share)
        assert e["ledger"]["requests"] <= 1200
        assert rec["evals"] <= float(share) * e["ledger"]["requests"]
        calls += rec["calls"]
    assert calls > 0
    starts = [e for e in events if e["type"] == "invocation_start"]
    assert all(e["params"]["const_opt_during"] == mode for e in starts)
    assert all(e["params"]["const_opt_move_seed"] == 1 for e in starts)


@pytest.mark.parametrize("mode", ["step", "mutate"])
def test_the_tolerance_arm_runs(mode, tmp_path):
    out, events = _run(
        _reg("2000") + _TLS + ["--const-opt-during", mode, "--const-opt-tolerance", "1e-4"],
        tmp_path,
    )
    assert _n_evals(out) <= 2000
    recs = [e["const_opt_moves"] for e in _ends(events)]
    assert all(r["tolerance"] == 1e-4 for r in recs)
    assert sum(r["calls"] for r in recs) > 0


# ---- the default run does not change


OFF = ["--const-opt-during", "none", "--const-opt-tolerance", "0", "--const-opt-move-share", "0.1"]


@pytest.mark.parametrize("case", ["base-tls-info", "base-tls-m3000-r2"])
def test_the_options_at_their_off_values_give_the_references(case, tmp_path):
    """The round 14 BASE-TLS runs of ``test_rv_step_identity.py`` (the round 16 BASE-TLS argv
    without the trace) with the new options at their off values: stdout, the MOSES log
    (without the command line) and the GOMEA log are the references of commit 2d407b2."""
    stdout, log, events = ident.run_case(ident.CASES[case] + OFF, tmp_path)
    assert stdout == (ident.REF / f"{case}.out").read_text()
    assert log.replace(" " + " ".join(OFF), "") == (ident.REF / f"{case}.log").read_text()
    assert events == (ident.REF / f"{case}.events.jsonl").read_text()


def test_the_round16_base_tls_argv_with_the_trace_gives_the_references(tmp_path):
    """BASE-TLS exactly as round 16 ran it (with ``--gomea-trace 1``), off values given: the
    references after the trace fields are removed."""
    trace = ["--gomea-trace", "1"]
    case = "base-tls-m3000-r2"
    stdout, log, events = ident.run_case(ident.CASES[case] + trace + OFF, tmp_path)
    assert stdout == (ident.REF / f"{case}.out").read_text()
    assert log.replace(" " + " ".join(trace + OFF), "") == (ident.REF / f"{case}.log").read_text()
    assert ident.strip_trace(events) == (ident.REF / f"{case}.events.jsonl").read_text()


# ---- the runner and the report


def _load(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REPO = TESTS.parents[1]


def test_the_runner_sums_the_move_records(tmp_path):
    runner = _load(REPO / "tools" / "gomea" / "moses_sr_runner.py", "moses_sr_runner_r19")
    ev = tmp_path / "events.jsonl"
    recs = [
        {
            "mode": "step",
            "tolerance": 0.0,
            "share": 0.1,
            "calls": 2,
            "attempts": 10,
            "kept": 3,
            "evals": 8,
            "improved": 1,
            "capped": 1,
            "budget": 0,
            "path_lengths": {"2": 2, "3": 1},
        },
        {
            "mode": "step",
            "tolerance": 0.0,
            "share": 0.1,
            "calls": 1,
            "attempts": 4,
            "kept": 1,
            "evals": 4,
            "improved": 1,
            "capped": 0,
            "budget": 1,
            "path_lengths": {"1": 1},
        },
    ]
    lines = [
        {"type": "end", "ledger": {"requests": 100}, "const_opt_moves": recs[0]},
        {"type": "generation"},
        {"type": "end", "ledger": {"requests": 50}, "const_opt_moves": recs[1]},
    ]
    ev.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    s = runner.moves_summary(ev, 150)
    assert s["demes"] == 2 and s["calls"] == 3 and s["attempts"] == 14 and s["evals"] == 12
    assert s["kept"] == 4 and s["improved"] == 2 and s["capped"] == 1 and s["budget"] == 1
    assert s["move_share"] == 12 / 150 and s["max_deme_share"] == 0.08
    assert s["path_lengths"] == {"1": 1, "2": 2, "3": 1} and s["path_length_mean"] == 2.0
    off = tmp_path / "off.jsonl"
    off.write_text(json.dumps({"type": "end", "ledger": {"requests": 5}}) + "\n")
    assert runner.moves_summary(off, 5) is None
    assert runner.moves_summary(tmp_path / "none.jsonl", 5) is None


def test_the_report_table_of_the_moves():
    budget = _load(REPO / "tools" / "gomea" / "budget_report.py", "budget_report_r19")
    run = {
        "status": "ok",
        "const_opt_moves": {
            "mode": "step",
            "calls": 2,
            "attempts": 10,
            "kept": 4,
            "evals": 8,
            "improved": 1,
            "capped": 0,
            "budget": 0,
            "move_share": 0.04,
            "max_deme_share": 0.07,
            "path_lengths": {"1": 2, "3": 2},
        },
    }
    runs = {"Con": {"TLS-STEP": {81: run, 82: dict(run)}, "BASE-TLS": {81: {"status": "ok"}}}}
    rows = budget.moves_rows(runs, ["Con"])
    assert [(r["problem"], r["arm"]) for r in rows] == [("Con", "TLS-STEP"), ("pooled", "TLS-STEP")]
    r = rows[0]
    assert r["runs"] == 2 and r["with_moves"] == 2 and r["calls"] == 4 and r["kept"] == 8
    assert r["kept_share"] == 0.4 and r["improved_share"] == 0.5
    assert r["max_deme_share"] == 0.07 and r["path_length_mean"] == 2.0
    assert set(r) == set(budget.MOVE_FIELDS)
    assert budget.check_spec({"moves_table": 1}) is not None
    assert budget.check_spec({"moves_table": True}) is None


def test_cm_exports():
    assert cm.MOVE_MODES == ("step", "mutate") and cm.MOVE_SHARE_DEFAULT == 0.1
