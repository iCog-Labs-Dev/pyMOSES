"""`--contin-eval columns` (server round 24; pyMoses extension, not in classic MOSES).

With the option on, `contin_bscore` evaluates a program one node at a time on all rows
(`contin_columns`). The oracle of these tests is the row interpreter (`interpreter_visitor`):
each value must have the same 64 bits, and each error must have the same type.

* the evaluator against the row interpreter, on fixed programs and on random programs;
* the scorer in its three paths (plain, `--linear-scaling 1`, `--linear-scaling terms`): the
  same score, the same `_terms_stats` and the same random state with rows and with columns;
* the fallback, its causes and the counters;
* the CLI option, the "contin_eval" event of the GOMEA log and its copy in the run summary.
"""

from __future__ import annotations

import collections
import contextlib
import io
import json
import math
import random
import struct
import sys
from pathlib import Path

import pytest

from pymoses.comboreduct.combo.argument import argument
from pymoses.comboreduct.combo.iostream_combo import str_to_combo_tree
from pymoses.comboreduct.combo.vertex import builtin, combo_tree, get_contin
from pymoses.comboreduct.crutil.exception import OverflowException
from pymoses.comboreduct.interpreter.interpreter import interpreter_visitor
from pymoses.comboreduct.table.table import ITable, OTable
from pymoses.moses.main.moses_exec import moses_exec
from pymoses.moses.scoring import bscores, contin_columns
from pymoses.moses.scoring.bscores import contin_bscore, top_level_terms
from pymoses.moses.scoring.contin_columns import (
    FALLBACK_CAUSES,
    MAX_DEPTH,
    ColumnEvaluator,
    input_columns,
)
from pymoses.util.rng import randGen

_REPO = Path(__file__).resolve().parents[3]
_TRAIN = _REPO / "tests" / "gomea" / "data" / "const_opt_none" / "train.csv"
INF, NAN = math.inf, math.nan
PLUS, TIMES, DIV = builtin.plus, builtin.times, builtin.div
LOG, EXP, SIN, RAND = builtin.log, builtin.exp, builtin.sin, builtin.rand


def build(spec) -> combo_tree:
    """A program from nested tuples: (operator, child, ...); "$i" is an argument; a number is
    a numeric leaf. (The parser cannot write inf, NaN or a childless operator.)"""

    def data(s):
        s = s[0] if isinstance(s, tuple) else s
        if isinstance(s, str):
            return argument(int(s[1:]))
        return s if isinstance(s, builtin) else float(s)

    def grow(node, s):
        for c in s[1:] if isinstance(s, tuple) else ():
            grow(tr.append_child(node, data(c)), c)

    tr = combo_tree(data(spec))
    grow(tr.begin(), spec)
    return tr


def bits(values) -> list[str]:
    return [struct.pack(">d", v).hex() for v in values]


def outcome(fn):
    """("ok", the bits of the values) or ("error", the exception type)."""
    try:
        return "ok", bits(fn())
    except Exception as exc:
        return "error", type(exc)


def by_rows(tr, rows):
    iv = interpreter_visitor(tr)
    return [get_contin(iv(list(r))) for r in rows]


# ------------------------------------------------------------ fixed programs

# $1: zeros of both signs and large values; $2: ordinary values, no zero; $3: never negative
ROWS = [(0.0, 1.5, 0.0), (-0.0, -2.0, 1.0), (1.0, 0.25, 2.0), (-3.5, 3.0, 0.5),
        (1e200, -1e-3, 4.0), (-1e200, 7.0, 1e-320)]  # fmt: skip
BIG = (TIMES, 1e200, 1e200)  # inf without an error (no overflow check in *)

COLUMN_PROGRAMS = {  # evaluated with columns, no fallback
    "argument": "$1",
    "number": 2.5,
    "minus-zero": -0.0,
    "plus-one-child-drops-minus-zero": (PLUS, "$1"),
    "plus-three": (PLUS, "$1", "$2", "$3"),
    "times-one-child-keeps-minus-zero": (TIMES, "$1"),
    "times-stops-at-zero": (TIMES, "$1", "$2", -1.0),
    "times-zero-then-inf": (TIMES, "$1", BIG),  # 0 * inf is NaN; the interpreter stops at 0
    "times-minus-zero-then-negative": (TIMES, -0.0, "$2"),
    "times-to-inf": (TIMES, "$1", "$1"),
    "inf-minus-inf": (PLUS, BIG, (TIMES, -1.0, BIG)),
    "nan-times": (TIMES, (PLUS, BIG, (TIMES, -1.0, BIG)), "$1"),
    "subnormal": (TIMES, "$3", 0.5),
    "div": (DIV, "$2", (PLUS, "$3", 1.0)),
    "div-zero-numerator-keeps-its-sign": (DIV, "$1", "$2"),
    "zero-over-zero-keeps-the-numerator": (DIV, "$1", "$1"),
    "div-by-inf": (DIV, "$2", BIG),
    "log": (LOG, (PLUS, "$3", 1.0)),
    "exp": (EXP, "$2"),
    "exp-of-minus-inf": (EXP, (TIMES, -1.0, BIG)),
    "exp-of-nan": (EXP, (PLUS, BIG, (TIMES, -1.0, BIG))),  # only inf raises in exp
    "sin": (SIN, "$1"),
    "sin-of-nan": (SIN, (PLUS, BIG, (TIMES, -1.0, BIG))),
    "integral-numbers-are-not-operators": (PLUS, 6.0, 7.0, (TIMES, 8.0, "$1")),
}
FALLBACK_PROGRAMS = {  # (program, cause, the outcome of the row interpreter)
    "zero-times-error": ((TIMES, 0.0, (DIV, 1.0, 0.0)), "div_zero", 0.0),
    "zero-over-error": ((DIV, 0.0, (LOG, 0.0)), "log", 0.0),
    "zero-times-rand": ((TIMES, 0.0, RAND), "rand", 0.0),
    "zero-times-inf-leaf": ((TIMES, 0.0, INF), "number", 0.0),
    "childless-plus": ((PLUS,), "children", 6.0),  # the ordinal of +
    "childless-times": ((TIMES,), "children", 7.0),
    "plus-childless-plus": ((PLUS, 1.0, (PLUS,)), "children", 7.0),
    "div-by-zero": ((DIV, 1.0, "$1"), "div_zero", OverflowException),
    "div-overflow": ((DIV, 1e200, 1e-200), "div_nonfinite", OverflowException),
    "inf-over-one": ((DIV, BIG, 1.0), "div_nonfinite", OverflowException),
    "div-one-child": ((DIV, 1.0), "children", AttributeError),
    "div-one-zero-child": ((DIV, 0.0), "children", 0.0),
    "div-three-children": ((DIV, 6.0, 3.0, 0.0), "children", 2.0),
    "log-of-zero": ((LOG, "$1"), "log", OverflowException),
    "log-of-negative": ((LOG, -1.0), "log", OverflowException),
    "log-of-inf": ((LOG, BIG), "log", OverflowException),
    "log-of-nan": ((LOG, (PLUS, BIG, (TIMES, -1.0, BIG))), "log", OverflowException),
    "log-no-child": ((LOG,), "children", AttributeError),
    "exp-overflow": ((EXP, 1000.0), "exp", OverflowException),
    "exp-of-inf": ((EXP, BIG), "exp", OverflowException),
    "sin-of-inf": ((SIN, BIG), "sin", NAN),  # silently NaN in the interpreter
    "sin-two-children": ((SIN, 0.0, 1.0), "children", 0.0),
    "inf-leaf": ((PLUS, INF, "$1"), "number", OverflowException),
    "nan-leaf": (NAN, "number", OverflowException),
    "argument-out-of-range": ((PLUS, "$1", "$4"), "argument", IndexError),
    "greater-than-zero": ((builtin.impulse, (builtin.greater_than_zero, 1.0)), "vertex", 1.0),
    "cond": ((builtin.contin_if, (builtin.greater_than_zero, 0.0), 2.0, 3.0), "vertex", 3.0),
    "boolean-root": ((builtin.greater_than_zero, 1.0), "vertex", TypeError),
    "boolean-child": ((PLUS, builtin.logical_true, 1.0), "vertex", TypeError),
}


@pytest.mark.parametrize("name", COLUMN_PROGRAMS)
def test_a_usual_program_has_the_bits_of_the_row_interpreter(name):
    tr = build(COLUMN_PROGRAMS[name])
    ce = ColumnEvaluator(ROWS)
    ce.start_call()
    (col,) = ce.columns([tr.begin()])
    assert bits(col) == bits(by_rows(tr, ROWS))
    assert (ce.report()["columns"], ce.report()["fallback"]) == (1, 0)


@pytest.mark.parametrize("name", FALLBACK_PROGRAMS)
def test_an_unusual_program_falls_back_with_its_cause(name):
    spec, cause, want = FALLBACK_PROGRAMS[name]
    tr = build(spec)
    ce = ColumnEvaluator(ROWS)
    ce.start_call()
    assert ce.columns([tr.begin()]) is None
    r = ce.report()
    assert r["causes"] == {**dict.fromkeys(FALLBACK_CAUSES, 0), cause: 1}
    assert (r["calls"], r["columns"], r["fallback"]) == (1, 0, 1)
    # the expected outcome of `--contin-eval rows`, written by hand
    if isinstance(want, type):
        assert outcome(lambda: by_rows(tr, ROWS)) == ("error", want)
    else:
        assert outcome(lambda: by_rows(tr, ROWS)) == ("ok", bits([want] * len(ROWS)))


# ------------------------------------------------------------ random programs

LEAVES = (0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -3.0, 6.0, 7.0, 8.0)
HARD_LEAVES = (*LEAVES, 1e200, -1e200, 1e308, 1e-308, 5e-324, 710.0, -745.2)
ARITY = {PLUS: (1, 4), TIMES: (1, 4), DIV: (2, 2), LOG: (1, 1), EXP: (1, 1), SIN: (1, 1)}


def random_spec(rng, depth, *, hard, odd):
    """A random program over + * / log exp sin, numbers and $1 .. $3. With `hard`, the numbers
    can be very large or very small. With `odd`, the program can also have a childless + or *,
    rand, an infinite or NaN leaf and an argument out of range."""
    x = rng.random()
    if odd and x < 0.03:
        return rng.choice([(PLUS,), (TIMES,), RAND, INF, -INF, NAN, "$4"])
    if depth == 0 or x < 0.25:
        numbers = HARD_LEAVES if hard else LEAVES
        return f"${rng.randint(1, 3)}" if rng.random() < 0.6 else rng.choice(numbers)
    op = rng.choices([PLUS, TIMES, DIV, LOG, EXP, SIN], [5, 5, 3, 1, 1, 2])[0]
    n = rng.randint(*ARITY[op])
    return (op, *(random_spec(rng, depth - 1, hard=hard, odd=odd) for _ in range(n)))


def random_rows(rng, hard, n=8):
    if hard:  # zeros of both signs, very large and very small values, inf and NaN
        pool = (*HARD_LEAVES, INF, -INF, NAN)
        return [tuple(rng.choice(pool) for _ in range(3)) for _ in range(n)]
    return [tuple(rng.uniform(0.1, 3.0) for _ in range(3)) for _ in range(n)]


CASES = [(hard, odd) for hard in (False, True) for odd in (False, True)]


@pytest.mark.parametrize(("hard", "odd"), CASES)
def test_random_programs_against_the_row_interpreter(hard, odd):
    rng = random.Random(f"round24:{hard}:{odd}")
    seen = collections.Counter()
    for _ in range(4000):
        rows = random_rows(rng, hard)
        spec = random_spec(rng, rng.randint(1, 5), hard=hard, odd=odd)
        tr = build(spec)
        randGen().seed(1)
        want = outcome(lambda tr=tr, rows=rows: by_rows(tr, rows))
        ce = ColumnEvaluator(rows)
        ce.start_call()
        cols = ce.columns([tr.begin()])
        if cols is not None:
            # no fallback: no error, and the same bits (the sign of zero and of NaN too)
            assert want == ("ok", bits(cols[0])), spec
            seen["columns"] += 1
            seen["columns with NaN or inf"] += not all(map(math.isfinite, cols[0]))
            seen["columns with -0.0"] += struct.pack(">d", -0.0).hex() in want[1]
        else:
            # an error of the row interpreter always gives a fallback; a fallback can also
            # give a value (the interpreter stops early, a childless operator, ...)
            seen[f"fallback, {want[0]}"] += 1
    # the sample covers each kind of case (the test is not empty)
    assert seen["columns"] > 500 and seen["fallback, error"] > 100, seen
    assert seen["fallback, ok"] > 20, seen
    if hard:
        assert seen["columns with NaN or inf"] > 100 and seen["columns with -0.0"] > 50, seen


# ------------------------------------------------------------ the scorer

MODES = ["plain", "abs-err", "linear-scaling-1", "terms"]


def scorer(mode, rows, ys, columns):
    it = ITable()
    for r in rows:
        it.push_back(tuple(r))
    eft = contin_bscore.abs_error if mode == "abs-err" else contin_bscore.squared_error
    b = contin_bscore(OTable(list(ys)), it, eft)
    if mode == "linear-scaling-1":
        b.set_linear_scaling(True)
    if mode == "terms":
        b.set_linear_scaling_terms(True)
    if columns:
        b.set_contin_eval_columns(True)
    return b


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("hard", [False, True])
def test_the_scorer_gives_the_same_score_the_same_error_and_the_same_random_state(mode, hard):
    rng = random.Random(f"round24:scorer:{hard}")
    rows = random_rows(rng, hard, n=20)
    ys = [rng.gauss(0, 3) for _ in rows]
    a, b = scorer(mode, rows, ys, False), scorer(mode, rows, ys, True)
    inputs = [bits(c) for c in b._column_eval.inputs]
    kinds = collections.Counter()
    for k in range(400):
        # half of the programs have several top-level terms
        n, odd = rng.randint(2, 4) if k % 2 else 0, k % 4 < 2
        terms = [random_spec(rng, 3, hard=hard, odd=odd) for _ in range(n)]
        spec = (PLUS, *terms) if terms else random_spec(rng, 4, hard=hard, odd=odd)
        tr = build(spec)
        randGen().seed(k)
        want = outcome(lambda tr=tr: a(tr))
        state = (list(randGen()._mt), randGen()._mti)
        randGen().seed(k)
        assert outcome(lambda tr=tr: b(tr)) == want, spec
        assert (randGen()._mt, randGen()._mti) == state, spec
        kinds[want[0]] += 1
    assert a._terms_stats == b._terms_stats
    assert (a._terms_stats is not None) == (mode == "terms")
    r = b._column_eval.report()
    assert r["calls"] == 400 == r["columns"] + r["fallback"]
    assert r["fallback"] == sum(r["causes"].values()) and min(r["columns"], r["fallback"]) > 20
    assert min(kinds["ok"], kinds["error"]) > 20
    if mode == "terms" and not hard:  # with 1e200 and inf almost no fit is finite
        assert b._terms_stats["fitted"] > 50 and b._terms_stats["fallback_error"] > 20
    assert [bits(c) for c in b._column_eval.inputs] == inputs  # no call changed an input column


@pytest.mark.parametrize("mode", MODES)
def test_rand_draws_nothing_before_the_fallback(mode, monkeypatch):
    rows = [(0.1 * i, 1.0 + i, 2.0) for i in range(6)]
    ys = [float(i % 3) for i in range(6)]
    tr = build((PLUS, (TIMES, "$1", RAND), "$2", (SIN, RAND)))
    a, b = scorer(mode, rows, ys, False), scorer(mode, rows, ys, True)
    randGen().seed(7)
    want = bits(a(tr))
    state = (list(randGen()._mt), randGen()._mti)
    n_draws = randGen()._mti
    randGen().seed(7)
    fresh = (list(randGen()._mt), randGen()._mti)
    assert b._column_eval.columns([tr.begin()]) is None  # the evaluator alone draws nothing
    assert (randGen()._mt, randGen()._mti) == fresh
    assert bits(b(tr)) == want
    assert (randGen()._mt, randGen()._mti) == state and n_draws != fresh[1]


def test_term_fit_is_the_same_with_rows_and_with_columns():
    rows = [(0.3 * i - 2.0, float(i % 5) - 1.5) for i in range(20)]
    ys = [1.0 + 2.0 * math.sin(a) - 0.5 * b * b for a, b in rows]
    a, b = scorer("terms", rows, ys, False), scorer("terms", rows, ys, True)
    for prog in ["+(sin($1) *($2 $2))", "+($1 *(2 $1))", "+(0.25 sin($1) $2)", "+($1 $1)",
                 "+(sin(3) $1)", "+(log($1) $2)", "$1", "*(2 +($1 $2))", "+($1 $2)"]:
        tr = str_to_combo_tree(prog)
        (n, f), (m, g) = a.term_fit(tr), b.term_fit(tr)
        assert n == m and (f is None) == (g is None), prog
        if f is not None:
            assert f == g, prog


def test_the_input_columns_are_made_one_time(monkeypatch):
    made = []
    orig = contin_columns.input_columns
    monkeypatch.setattr(contin_columns, "input_columns", lambda r: made.append(1) or orig(r))
    b = scorer("terms", [r[1:] for r in ROWS], [1.0, 2.0, 0.0, 4.0, 5.0, 1.0], True)
    for _ in range(5):
        b(build((PLUS, "$1", "$2")))
    assert made == [1]


def test_off_by_default_and_the_default_never_reaches_the_columns(monkeypatch):
    def fail(*_a, **_k):
        raise AssertionError("column code with --contin-eval rows")

    ys = [1.0, 2.0, 0.0, 4.0, 5.0, 1.0]
    want = {m: bits(scorer(m, ROWS, ys, False)(build((PLUS, "$2", "$3")))) for m in MODES}
    monkeypatch.setattr(contin_columns, "node_column", fail)
    monkeypatch.setattr(bscores, "ColumnEvaluator", fail)
    for m in MODES:
        b = scorer(m, ROWS, ys, False)
        assert b._column_eval is None
        b.set_contin_eval_columns(False)
        assert bits(b(build((PLUS, "$2", "$3")))) == want[m]


@pytest.mark.parametrize("mode", MODES)
def test_a_table_with_a_boolean_input_uses_the_rows(mode):
    rows = [(0.5 * i - 3.0, builtin.logical_true if i % 3 else builtin.logical_false)
            for i in range(15)]  # fmt: skip
    ys = [float(i % 4) for i in range(15)]
    a, b = scorer(mode, rows, ys, False), scorer(mode, rows, ys, True)
    for spec in [(PLUS, "$1", (builtin.impulse, "$2")), (TIMES, "$1", "$1")]:
        assert bits(a(build(spec))) == bits(b(build(spec)))
    assert a._terms_stats == b._terms_stats
    r = b._column_eval.report()
    assert r["inputs_continuous"] is False
    assert (r["calls"], r["columns"], r["causes"]["inputs"]) == (2, 0, 2)


def test_input_columns():
    assert input_columns([(1.0, 2.0), [3.0, 4.0]]) == [[1.0, 3.0], [2.0, 4.0]]
    for rows in ([], [()], [(1.0, 1)], [(1.0,), (builtin.logical_true,)], [(1.0,), (1.0, 2.0)]):
        assert input_columns(rows) is None


def test_a_fallback_of_the_terms_counts_as_one_call():
    b = scorer("terms", ROWS, [1.0, 2.0, 0.0, 4.0, 5.0, 1.0], True)
    with pytest.raises(OverflowException):
        b(build((PLUS, (LOG, "$1"), "$2")))
    r = b._column_eval.report()
    assert (r["calls"], r["fallback"], r["causes"]["log"]) == (1, 1, 1)
    b(build((PLUS, "$2", "$3")))  # the next call starts with columns again
    assert b._column_eval.report()["columns"] == 1


def _nest(levels):
    spec = "$2"
    for _ in range(levels - 1):
        spec = (PLUS, spec)
    return build(spec)


def test_a_very_deep_program_uses_the_rows():
    """Only the row interpreter would raise RecursionError on it (3 frames for each level)."""
    ce = ColumnEvaluator(ROWS)
    ce.start_call()
    assert bits(ce.columns([_nest(MAX_DEPTH).begin()])[0]) == bits(by_rows(_nest(MAX_DEPTH), ROWS))
    ce.start_call()
    assert ce.columns([_nest(MAX_DEPTH + 1).begin()]) is None
    assert ce.report()["causes"]["depth"] == 1
    ys = [1.0] * len(ROWS)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)
    try:
        tr = _nest(500)
        for mode in MODES:
            for columns in (False, True):
                assert outcome(lambda m=mode, c=columns: scorer(m, ROWS, ys, c)(tr)) == (
                    "error", RecursionError)  # fmt: skip
    finally:
        sys.setrecursionlimit(limit)


def test_a_column_error_near_the_stack_limit_is_a_fallback(monkeypatch):
    def full(*_a, **_k):
        raise RecursionError

    monkeypatch.setattr(contin_columns, "node_column", full)
    ce = ColumnEvaluator(ROWS)
    ce.start_call()
    assert ce.columns([_nest(2).begin()]) is None and ce.report()["causes"]["depth"] == 1


def test_an_empty_program_has_the_outcome_of_the_rows():
    ys = [1.0] * len(ROWS)
    a, b = scorer("terms", ROWS, ys, False), scorer("terms", ROWS, ys, True)
    want = outcome(lambda: a(combo_tree()))
    assert want[0] == "error" and outcome(lambda: b(combo_tree())) == want
    assert top_level_terms(combo_tree()) == []


# ------------------------------------------------------------ the CLI, the log, the summary


def _run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = moses_exec(argv)
    return rc, buf.getvalue()


# the size of the CLI tests of test_linear_scaling_terms.py, with the BASE-TLS flags
_REG = ["moses", "-i", str(_TRAIN), "-uy", "-r1", "-n", "sin", "-n", "exp", "-n", "log",
        "-v", "2400", "-c3", "-m400"]  # fmt: skip
_TLS = ["-a", "gomea", "--gomea-pop-size", "dynamic", "--hc-fraction-of-nn", "0.05",
        "--gomea-contin", "copy", "--gomea-deme-store", "accepted", "--knob-probe-baseline",
        "reduced", "--linear-scaling", "terms", "--const-opt", "none", "--gomea-trace",
        "1"]  # fmt: skip


def _sr_runner():
    sys.path.insert(0, str(_REPO / "tools" / "gomea"))
    import moses_sr_runner

    return moses_sr_runner


def test_cli_columns_gives_the_output_and_the_log_of_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out, logs = {}, {}
    for name, extra in (("default", []), ("rows", ["--contin-eval", "rows"]),
                        ("columns", ["--contin-eval", "columns"])):  # fmt: skip
        log = tmp_path / f"{name}.jsonl"
        out[name] = _run([*_REG, *_TLS, *extra, "--gomea-log", str(log)])
        logs[name] = [json.loads(x) for x in log.read_text().splitlines()]
    assert out["default"][0] == 0 and out["default"][1].strip()
    assert out["default"] == out["rows"] == out["columns"]

    def canonical(evs):
        clock = {"linkage_s", "variation_s", "timings", "telemetry_path"}

        def strip(x):
            if isinstance(x, dict):
                return {k: strip(v) for k, v in x.items() if k not in clock}
            return x

        return [json.dumps(strip(e), sort_keys=True) for e in evs]

    # the default (auto) is columns on regression since 2026-12-22: the same log, counters too
    assert canonical(logs["default"]) == canonical(logs["columns"])
    assert canonical(logs["rows"]) == canonical(logs["columns"][:-1])
    # only columns writes the counters, as the last event; the runner copies them
    runner = _sr_runner()
    assert runner.contin_eval_summary(tmp_path / "rows.jsonl") is None
    assert runner.contin_eval_summary(tmp_path / "missing.jsonl") is None
    ce = runner.contin_eval_summary(tmp_path / "columns.jsonl")
    assert logs["columns"][-1] == {"type": "contin_eval", **ce}
    assert ce["inputs_continuous"] is True and ce["columns"] > 100
    assert ce["calls"] == ce["columns"] + ce["fallback"]
    assert ce["fallback"] == sum(ce["causes"].values())
    assert set(ce["causes"]) == set(FALLBACK_CAUSES)


def test_the_run_summary_has_the_counters_of_the_log(tmp_path, monkeypatch):
    """`_run_one` with the fake pyMoses of test_round23_profiler.py and a log made here."""
    runner = _sr_runner()
    sys.path.insert(0, str(_REPO / "tests" / "gomea"))
    from test_round23_profiler import job

    monkeypatch.setenv("FAKE_S", "0.1")
    ce = {"inputs_continuous": True, "calls": 9, "columns": 8, "fallback": 1, "causes": {"log": 1}}
    got = {}
    for name, events in (("rows", []), ("columns", [{"type": "contin_eval", **ce}])):
        j = job(tmp_path / name, with_pyspy=False)
        Path(j["run_dir"]).mkdir(parents=True)
        (Path(j["run_dir"]) / "events.jsonl").write_text("".join(map(json.dumps, events)))
        got[name] = runner._run_one(j)
        assert got[name]["status"] == "ok"
    assert "contin_eval" not in got["rows"] and got["columns"]["contin_eval"] == ce
    assert {*got["columns"]} - {*got["rows"]} == {"contin_eval"}


def test_cli_refuses_another_value():
    with pytest.raises(
        ValueError, match="--contin-eval must be one of auto, rows, columns, got cols"
    ):
        _run([*_REG, "--contin-eval", "cols"])


def test_cli_refuses_a_problem_that_is_not_regression(tmp_path):
    with pytest.raises(ValueError, match="--contin-eval columns applies to regression only"):
        _run(["moses", "-Hpa", "-k3", "-m50", "--contin-eval", "columns"])
    p = tmp_path / "b.csv"
    p.write_text("y,x1\n0,0\n1,1\n")
    with pytest.raises(ValueError, match="--contin-eval columns applies to regression only"):
        _run(["moses", f"-i{p}", "-uy", "-m50", "--contin-eval", "columns"])


# ------------------------------------------- the default auto (2026-12-22, after round 24)


def _parse(argv):
    """`argv` (without the program name) through the parser of `moses_exec`, with the checks
    of `problem_params.parse_options`; the parameters."""
    import argparse

    from pymoses.moses.main.demo_problems import register_demo_problems
    from pymoses.moses.main.moses_exec import _add_demo_options
    from pymoses.moses.main.problem import problem_manager
    from pymoses.moses.main.problem_params import problem_params
    from pymoses.moses.main.table_problems import ip_problem_params, register_table_problems

    pmr = problem_manager()
    ippp = ip_problem_params()
    tpp = register_table_problems(pmr, ippp)
    register_demo_problems(pmr)
    pp = problem_params()
    p = argparse.ArgumentParser(prog="moses", add_help=False)
    for add in (pp.add_options, tpp.add_options, ippp.add_options, _add_demo_options,
                pp.add_gomea_options):  # fmt: skip
        add(p)
    pp.parse_options(p.parse_args(argv))
    return pp


def test_the_parser_accepts_auto_rows_and_columns_and_the_default_is_auto():
    assert contin_columns.CONTIN_EVAL_CHOICES == ("auto", "rows", "columns")
    assert _parse(["-i", str(_TRAIN), "-uy"]).contin_eval == "auto"
    for value in ("auto", "rows", "columns"):
        assert _parse(["-i", str(_TRAIN), "-uy", "--contin-eval", value]).contin_eval == value
    for value in ("cols", "", "Auto", "ROWS", "column", "none"):
        with pytest.raises(ValueError, match="--contin-eval must be one of auto, rows, columns"):
            _parse(["-i", str(_TRAIN), "-uy", "--contin-eval", value])


@pytest.fixture
def column_switch(monkeypatch):
    """Each call of `contin_bscore.set_contin_eval_columns` (its `on` value)."""
    calls = []
    real = contin_bscore.set_contin_eval_columns

    def spy(self, on=True):
        calls.append(on)
        real(self, on)

    monkeypatch.setattr(contin_bscore, "set_contin_eval_columns", spy)
    return calls


def test_auto_selects_columns_for_table_regression(tmp_path, monkeypatch, column_switch):
    monkeypatch.chdir(tmp_path)
    for extra in ([], ["--contin-eval", "auto"], ["--contin-eval", "columns"]):
        assert _run([*_REG, *extra])[0] == 0
    assert _run([*_REG, "--contin-eval", "rows"])[0] == 0
    assert column_switch == [True, True, True]


def _not_regression(tmp_path):
    """Problems where columns does not apply: demo parity, a Boolean table (`-H it` with
    `ctruth_table_bscore`) and demo regression (`-H sr`: `contin_bscore`, not a table)."""
    p = tmp_path / "b.csv"
    p.write_text("y,x1\n0,0\n1,1\n")
    return {"pa": ["moses", "-Hpa", "-k3", "-m50"],
            "bool-table": ["moses", f"-i{p}", "-uy", "-m50"],
            "sr": ["moses", "-Hsr", "-k2", "-m50"]}  # fmt: skip


def test_auto_selects_rows_for_other_problems_without_an_error(
    tmp_path, monkeypatch, column_switch
):
    monkeypatch.chdir(tmp_path)
    for name, argv in _not_regression(tmp_path).items():
        default = _run(argv)
        assert default[0] == 0 and default[1].strip(), name
        assert _run([*argv, "--contin-eval", "auto"]) == default, name
        assert _run([*argv, "--contin-eval", "rows"]) == default, name
    assert column_switch == []


def test_explicit_columns_still_refuses_other_problems(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for argv in _not_regression(tmp_path).values():
        with pytest.raises(ValueError, match="--contin-eval columns applies to regression only"):
            _run([*argv, "--contin-eval", "columns"])


def test_auto_gives_no_contin_eval_event_in_a_boolean_gomea_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out, logs = {}, {}
    for name, extra in (("default", []), ("rows", ["--contin-eval", "rows"])):
        log = tmp_path / f"{name}.jsonl"
        out[name] = _run(["moses", "-Hpa", "-k3", "-m200", "-a", "gomea", *extra,
                          "--gomea-log", str(log)])  # fmt: skip
        logs[name] = _canonical_log(log)
    assert out["default"][0] == 0 and out["default"] == out["rows"]
    assert logs["default"] and logs["default"] == logs["rows"]
    assert all(json.loads(e)["type"] != "contin_eval" for e in logs["default"])


# Regression arms for the end-to-end check of the default: the default optimizer (HC), HC with
# absolute error, with linear scaling 1 and terms, and with LM; GOMEA with the BASE-TLS argv of
# round 24 (configs/gomea/phase1bu/sr.json), with linear scaling off and plain, and with each
# other --const-opt value; and the hybrid.
_GOMEA_LTB = ["-a", "gomea", "--gomea-fos", "lt-b", "--gomea-contin", "copy",
              "--knob-probe-baseline", "reduced"]  # fmt: skip
_VAL = ["--const-opt-val", str(_TRAIN)]
_E2E = {
    "hc": [],
    "hc-abs-err": ["--it-abs-err", "1"],
    "hc-ls1": ["--linear-scaling", "1"],
    "hc-ls-terms": ["--linear-scaling", "terms"],
    "hc-lm": ["-a", "hc", "--const-opt", "lm"],
    "gomea-base-tls": [*_TLS, "--gomea-fos", "lt-b", "--gomea-skip-inactive", "0",
                       "--gomea-genotype-memo", "1", "--gomea-accept-complexity-ratio", "0.125"],
    "gomea-ls0": [*_GOMEA_LTB, "--linear-scaling", "0"],
    "gomea-ls1": [*_GOMEA_LTB, "--linear-scaling", "1"],
    "gomea-lm": [*_GOMEA_LTB, "--linear-scaling", "terms", "--const-opt", "lm",
                 "--const-opt-guard", "val", *_VAL],
    "gomea-mutate": [*_GOMEA_LTB, "--const-opt", "mutate"],
    "gomea-polish": [*_GOMEA_LTB, "--linear-scaling", "1", "--const-opt", "polish", *_VAL],
    "hc-gomea": ["-a", "hc-gomea", "--gomea-contin", "copy", "--linear-scaling", "1"],
}  # fmt: skip
# the clock fields of the GOMEA log, and its path
_LOG_CLOCK = frozenset({"linkage_s", "variation_s", "timings", "max_time", "telemetry_path"})


def _canonical_log(path):
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in _LOG_CLOCK}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    if not path.exists():
        return []
    return [json.dumps(strip(json.loads(x)), sort_keys=True) for x in path.read_text().splitlines()]


@pytest.mark.parametrize("arm", list(_E2E))
def test_the_default_gives_the_candidates_and_scores_of_rows(arm, tmp_path, monkeypatch):
    """Through the real CLI: the default (auto, so columns) and `--contin-eval rows` print the
    same final candidates with the same scores, and write the same GOMEA log, except one
    "contin_eval" event at its end."""
    monkeypatch.chdir(tmp_path)
    out, logs = {}, {}
    for name, extra in (("default", []), ("rows", ["--contin-eval", "rows"])):
        log = tmp_path / f"{name}.jsonl"
        out[name] = _run([*_REG, *_E2E[arm], *extra, "--gomea-log", str(log)])
        logs[name] = _canonical_log(log)
    assert out["default"][0] == 0 and len(out["default"][1].splitlines()) == 3
    assert out["default"] == out["rows"]
    if not logs["rows"]:  # HC without --const-opt writes no GOMEA log
        assert arm in ("hc", "hc-abs-err", "hc-ls1", "hc-ls-terms") and not logs["default"]
        return
    assert logs["default"][:-1] == logs["rows"]
    last = json.loads(logs["default"][-1])
    assert last["type"] == "contin_eval" and last["inputs_continuous"] is True
    assert last["columns"] > 0 and last["calls"] == last["columns"] + last["fallback"]
