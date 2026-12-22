"""Column evaluation of regression programs (``--contin-eval columns``, server round 24,
``docs/gomea/SERVER-ROUND24-PREREGISTRATION.md``).

NOT A PORT (pyMoses extension; no C++ counterpart). Pure Python: no NumPy, and no cache of
columns.

The row interpreter (``contin_interpreter.contin_eval`` through ``mixed_interpreter``) walks
the program tree again for each data row. ``node_column`` walks the tree one time. Each node
gives a list with one value for each row, made by the float operations of ``contin_eval`` in
the same order. So each value is bit-identical to the value of the row interpreter, the sign
of zero, NaN and the infinities included.

**The fallback.** An unusual case raises ``ColumnFallback`` with a cause (``FALLBACK_CAUSES``).
The caller then evaluates the program again with the row interpreter, which gives the result
or the error of ``--contin-eval rows``. This is safe:

* a column evaluates each child on each row, so it meets each error that the row interpreter
  meets. It can also meet an error in a row where the interpreter stops early (``*`` after a
  zero, ``/`` with a zero numerator). Then the row interpreter gives the correct result;
* this module draws no random number, so ``rand`` falls back before the first draw;
* the row interpreter uses 3 Python frames for each level of the tree and ``node_column`` uses
  1, so only the row interpreter would raise ``RecursionError`` on a very deep program. A
  program deeper than ``MAX_DEPTH`` falls back, so that error does not change.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from pymoses.comboreduct.combo.argument import argument
from pymoses.comboreduct.combo.vertex import builtin

# The values of `--contin-eval`. `auto` (the default since 2026-12-22, after server round 24)
# selects columns where `contin_bscore` scores a table regression problem, and rows in all
# other cases (`table_problems._regression`).
CONTIN_EVAL_AUTO = "auto"
CONTIN_EVAL_ROWS = "rows"
CONTIN_EVAL_COLUMNS = "columns"
CONTIN_EVAL_CHOICES = (CONTIN_EVAL_AUTO, CONTIN_EVAL_ROWS, CONTIN_EVAL_COLUMNS)

# 100 levels use 300 frames in the row interpreter, below Python's default limit of 1,000. The
# deepest final program of server round 23 has 10 levels.
MAX_DEPTH = 100

FALLBACK_CAUSES = (
    "inputs",  # the table has an input that is not continuous: each call falls back
    "argument",  # an argument index outside 1 .. number of inputs
    "number",  # a numeric leaf that is not finite
    "children",  # + or * with no child, / without 2 children, log, exp or sin without 1
    "rand",
    "vertex",  # any other vertex (Boolean operators, conditions, ...)
    "div_zero",  # / with a zero divisor
    "div_nonfinite",  # / with a result that is not finite
    "log",  # log with an error or a result that is not finite
    "exp",  # exp with an infinite result
    "sin",  # sin of an infinite value
    "depth",  # deeper than MAX_DEPTH
)


class ColumnFallback(Exception):
    """An unusual case: the caller must use the row interpreter. ``cause`` is one of
    ``FALLBACK_CAUSES``."""

    def __init__(self, cause: str) -> None:
        super().__init__(cause)
        self.cause = cause


def input_columns(rows: Iterable[Sequence]) -> list[list[float]] | None:
    """The input columns of a table (``columns[j][r]``), or ``None`` when the table has no
    row, no input, or an input that is not continuous."""
    table = [list(r) for r in rows]
    if not table or not table[0] or any(len(r) != len(table[0]) for r in table):
        return None
    if any(type(x) is not float for r in table for x in r):
        return None
    return [list(c) for c in zip(*table, strict=True)]


def node_column(node, inputs: Sequence[list[float]], n_rows: int, depth: int = 1) -> list[float]:
    """The values of the subtree at ``node`` on each row, or ``ColumnFallback``. The result
    can be a list of ``inputs`` itself (an argument): do not change it."""
    if depth > MAX_DEPTH:
        raise ColumnFallback("depth")
    v = node.data
    t = type(v)
    if t is argument:
        if not 1 <= v.idx <= len(inputs):
            raise ColumnFallback("argument")
        return inputs[v.idx - 1]
    if t is float:
        if not math.isfinite(v):
            raise ColumnFallback("number")
        return [v] * n_rows
    if v is builtin.rand:
        raise ColumnFallback("rand")
    column = _OPERATORS.get(v) if t is builtin else None
    if column is None:
        raise ColumnFallback("vertex")
    cols = []
    child = node.first_child
    while child is not None:
        cols.append(node_column(child, inputs, n_rows, depth + 1))
        child = child.next_sibling
    return column(cols)


# Each operator below is one case of `contin_interpreter.contin_eval`, on columns.


def _plus(cols: list[list[float]]) -> list[float]:
    if not cols:
        raise ColumnFallback("children")
    if len(cols) == 1:
        return [0.0 + a for a in cols[0]]
    out = [0.0 + a + b for a, b in zip(cols[0], cols[1], strict=True)]
    for c in cols[2:]:
        out = [s + a for s, a in zip(out, c, strict=True)]
    return out


def _times(cols: list[list[float]]) -> list[float]:
    if not cols:
        raise ColumnFallback("children")
    out = [1.0 * a for a in cols[0]]
    for c in cols[1:]:
        # the interpreter stops at a zero product: the row keeps its value (and its sign)
        out = [p * a if p != 0.0 else p for p, a in zip(out, c, strict=True)]
    return out


def _div(cols: list[list[float]]) -> list[float]:
    if len(cols) != 2:
        raise ColumnFallback("children")
    try:
        # the interpreter returns a zero numerator before it evaluates the divisor
        out = [x / y if x != 0.0 else x for x, y in zip(cols[0], cols[1], strict=True)]
    except ZeroDivisionError:
        raise ColumnFallback("div_zero") from None
    if not all(map(math.isfinite, out)):
        raise ColumnFallback("div_nonfinite")
    return out


def _log(cols: list[list[float]]) -> list[float]:
    if len(cols) != 1:
        raise ColumnFallback("children")
    try:
        out = list(map(math.log, cols[0]))
    except ValueError:
        raise ColumnFallback("log") from None
    if not all(map(math.isfinite, out)):
        raise ColumnFallback("log")
    return out


def _exp(cols: list[list[float]]) -> list[float]:
    if len(cols) != 1:
        raise ColumnFallback("children")
    try:
        out = list(map(math.exp, cols[0]))
    except OverflowError:
        raise ColumnFallback("exp") from None
    if any(map(math.isinf, out)):  # NaN passes, as in the interpreter
        raise ColumnFallback("exp")
    return out


def _sin(cols: list[list[float]]) -> list[float]:
    if len(cols) != 1:
        raise ColumnFallback("children")
    try:
        return list(map(math.sin, cols[0]))
    except ValueError:
        raise ColumnFallback("sin") from None


_OPERATORS = {
    builtin.plus: _plus,
    builtin.times: _times,
    builtin.div: _div,
    builtin.log: _log,
    builtin.exp: _exp,
    builtin.sin: _sin,
}


class ColumnEvaluator:
    """The column evaluation of one ``contin_bscore``: its input columns, made one time, and
    the counters of the run.

    The scorer calls ``start_call`` one time for each program that it scores, then ``columns``
    for each evaluation in that call. After a fallback, the other evaluations of the same call
    also use the row interpreter (they evaluate the same nodes), and the call counts as one
    fallback, with the first cause."""

    def __init__(self, rows: Sequence[Sequence]) -> None:
        self.inputs = input_columns(rows)
        self.n_rows = len(rows)
        self.calls = 0
        self.causes = dict.fromkeys(FALLBACK_CAUSES, 0)
        self._fell_back = False

    def start_call(self) -> None:
        self.calls += 1
        self._fell_back = False

    def columns(self, nodes: Sequence) -> list[list[float]] | None:
        """The column of each node of ``nodes``, or ``None``: use the row interpreter."""
        if self._fell_back:
            return None
        try:
            if self.inputs is None:
                raise ColumnFallback("inputs")
            if any(n is None for n in nodes):  # the root of an empty tree
                raise ColumnFallback("vertex")
            return [node_column(n, self.inputs, self.n_rows) for n in nodes]
        except ColumnFallback as exc:
            cause = exc.cause
        except RecursionError:  # the stack was almost full before this call
            cause = "depth"
        self._fell_back = True
        self.causes[cause] += 1
        return None

    def report(self) -> dict:
        """The counters: ``calls`` = ``columns`` (each evaluation of the call used columns) +
        ``fallback``, and ``causes`` (the fallbacks by cause)."""
        fallback = sum(self.causes.values())
        return {
            "inputs_continuous": self.inputs is not None,
            "calls": self.calls,
            "columns": self.calls - fallback,
            "fallback": fallback,
            "causes": dict(self.causes),
        }
