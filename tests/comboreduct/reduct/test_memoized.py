"""`--reduct-memo` (server round 26; pyMoses extension, no C++ counterpart).

* `exact_subtree_key` and `memoized` (meta_rules.py): the key, the root rule, the rule that adds
  assumptions, a hit, the LRU and the counters;
* the memo of the inner reduction of `reduce_distribute` (contin_reduction.py): the switch in
  any order with the first build, and a differential test: memo off and memo on, cold and warm,
  give the same reduced trees.

The CLI option, the "reduct_memo" event and the summary field are in
tests/moses/main/test_reduct_memo_cli.py.
"""

from __future__ import annotations

import json
import math
import random
import signal
import struct
from pathlib import Path

import pytest

from pymoses.comboreduct.combo.argument import argument
from pymoses.comboreduct.combo.assumption import insert_assumption
from pymoses.comboreduct.combo.iostream_combo import combo_tree_to_str, str_to_combo_tree
from pymoses.comboreduct.combo.vertex import builtin, combo_tree, enum_t
from pymoses.comboreduct.reduct import contin_reduction as cr
from pymoses.comboreduct.reduct.meta_rules import exact_subtree_key, memo_state, memoized
from pymoses.comboreduct.reduct.reduct import rule
from tests.moses.scoring.test_contin_columns import build, random_spec

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
CONTIN_CORPUS = json.loads((FIXTURES / "contin_mixed_reduction.json").read_text())
CONTIN_CORPUS = CONTIN_CORPUS["contin_effort_2"]
RULE_CORPUS = json.loads((FIXTURES / "contin_branch_rules.json").read_text())["cases"]
REPORT_KEYS = {"capacity", "entries", "hits", "misses", "no_key", "not_root", "not_stored",
               "evictions", "key_s"}  # fmt: skip


@pytest.fixture(autouse=True)
def _fresh_reducer():
    """Each test starts and ends with a new continuous reducer and the memo off (the state of
    a new process)."""
    cr.set_reduct_memo(False)
    cr._reset_cache_for_testing()
    yield
    cr.set_reduct_memo(False)
    cr._reset_cache_for_testing()


class _counting(rule):
    """The contin reducer; counts its calls."""

    def __init__(self, inner: rule) -> None:
        super().__init__("counting")
        self.inner = inner
        self.calls = 0

    def apply(self, tr, it) -> None:
        self.calls += 1
        self.inner(tr, it)


def _reducer():
    return cr.contin_reduction(2, set())


def _key(text: str):
    return exact_subtree_key(str_to_combo_tree(text).begin())


def _leaf_key(value):
    tr = combo_tree(builtin.plus)
    tr.append_child(tr.begin(), value)
    return exact_subtree_key(tr.begin())


# ------------------------------------------------------------ the key


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("1", "true"),
        ("$1", "!$1"),
        ("$1", "$2"),
        ("*(+($1 $2) $3)", "*(+($1) $2 $3)"),
        ("+($1 1)", "+($1 1.0000000001)"),
        ("+($1 $2)", "+($2 $1)"),
        ("log($1)", "exp($1)"),
    ],
)
def test_the_key_separates_trees_that_differ(a, b):
    assert _key(a) is not None and _key(b) is not None
    assert _key(a) != _key(b)
    assert _key(a) == _key(a)


def test_the_key_keeps_the_vertex_class():
    # the same int value in three classes: a builtin, a contin and a string
    b = builtin.plus
    keys = {_leaf_key(b), _leaf_key(float(int(b))), _leaf_key(str(int(b)))}
    assert len(keys) == 3 and None not in keys
    # an enum_t and a plain string with the same text
    assert _leaf_key(enum_t("a")) != _leaf_key("a")


def test_the_key_separates_signed_zero_and_signed_nan():
    assert _leaf_key(0.0) != _leaf_key(-0.0)
    nan = float("nan")
    assert _leaf_key(nan) != _leaf_key(-nan)
    assert _leaf_key(nan) == _leaf_key(math.nan)
    # a NaN with another payload: the raw bits differ, so the key differs
    other = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    assert math.isnan(other) and _leaf_key(other) != _leaf_key(nan)
    assert _leaf_key(math.inf) != _leaf_key(-math.inf)


def test_the_key_of_an_argument_is_its_signed_index_and_holds_no_object():
    tr = str_to_combo_tree("+($1 !$2)")
    key = exact_subtree_key(tr.begin())
    assert key == _key("+($1 !$2)")
    for node in tr:
        if isinstance(node.data, argument):
            node.data.negate()
    # the old key does not change with the tree; the new tree has the key of its new text
    assert key == _key("+($1 !$2)")
    assert exact_subtree_key(tr.begin()) == _key("+(!$1 $2)") != key


@pytest.mark.parametrize("text", ["rand", "+($1 rand)", "*(+($1 2) sin(rand))"])
def test_a_tree_with_rand_has_no_key(text):
    assert _key(text) is None


def test_an_unknown_payload_has_no_key():
    assert _leaf_key(object()) is None
    assert _leaf_key(1) is None  # a plain int is not a vertex type
    tr = combo_tree(builtin.plus)
    child = tr.append_child(tr.begin(), builtin.times)
    tr.append_child(child, None)
    assert exact_subtree_key(tr.begin()) is None


def test_the_key_of_a_subtree_covers_that_subtree_only():
    tr = str_to_combo_tree("+(*($1 2) $3)")
    assert exact_subtree_key(tr.begin().first_child) == _key("*($1 2)")


# ------------------------------------------------------------ memoized


def test_a_hit_gives_the_tree_of_a_fresh_reduction_and_keeps_the_root():
    inner = _counting(_reducer())
    m = memoized(inner, 10)
    text = "*(+($1 2) +($2 3) $3)"
    fresh = str_to_combo_tree(text)
    _reducer()(fresh)
    first = str_to_combo_tree(text)
    m(first)
    second = str_to_combo_tree(text)
    root = second.begin()
    m(second)
    assert m.r.calls == 1  # `memoized` calls a clone of its rule
    assert m.state.hits == 1 and m.state.misses == 1
    assert second.begin() is root
    assert combo_tree_to_str(first) == combo_tree_to_str(second) == combo_tree_to_str(fresh)
    assert exact_subtree_key(second.begin()) == exact_subtree_key(fresh.begin())
    # a hit gives a copy: a change of the result does not reach the stored tree
    for node in second:
        if isinstance(node.data, argument):
            node.data.negate()
        elif type(node.data) is float:
            node.data = 99.0
    third = str_to_combo_tree(text)
    m(third)
    assert combo_tree_to_str(third) == combo_tree_to_str(fresh)
    assert m.state.hits == 2 and m.r.calls == 1


def test_a_call_that_is_not_at_the_root_goes_to_the_rule():
    inner = _counting(_reducer())
    m = memoized(inner, 10)
    tr = str_to_combo_tree("+(*(+($1 2) $3) $4)")
    want = str_to_combo_tree("+(*(+($1 2) $3) $4)")
    _reducer()(want, want.begin().first_child)
    m(tr, tr.begin().first_child)
    assert combo_tree_to_str(tr) == combo_tree_to_str(want)
    assert m.state.not_root == 1 and m.r.calls == 1
    assert m.state.hits + m.state.misses == 0 and not m.state.cache


def test_a_tree_with_assumptions_goes_to_the_rule():
    inner = _counting(_reducer())
    m = memoized(inner, 10)
    for _ in range(2):
        tr = str_to_combo_tree("*(+($1 2) $3)")
        insert_assumption(tr, str_to_combo_tree("0<($1)").begin())
        m(tr)
    assert m.state.not_root == 2 and m.r.calls == 2 and not m.state.cache


class _adds_an_assumption(rule):
    def __init__(self) -> None:
        super().__init__("adds_an_assumption")
        self.calls = 0

    def apply(self, tr, it) -> None:
        self.calls += 1
        insert_assumption(tr, str_to_combo_tree("0<($1)").begin())


class _replaces_the_root(rule):
    def __init__(self) -> None:
        super().__init__("replaces_the_root")
        self.calls = 0

    def apply(self, tr, it) -> None:
        self.calls += 1
        tr.insert_above(it, builtin.plus)


@pytest.mark.parametrize("make", [_adds_an_assumption, _replaces_the_root])
def test_no_entry_when_the_rule_adds_assumptions_or_replaces_the_root(make):
    r = make()
    m = memoized(r, 10)
    for _ in range(2):
        m(str_to_combo_tree("*($1 2)"))
    assert m.r.calls == 2
    assert m.state.misses == 2 and m.state.not_stored == 2
    assert m.state.hits == 0 and not m.state.cache


def test_off_goes_to_the_rule_and_counts_nothing():
    inner = _counting(_reducer())
    m = memoized(inner, 10, enabled=False)
    for _ in range(2):
        m(str_to_combo_tree("*(+($1 2) $3)"))
    assert m.r.calls == 2
    assert m.state.report() == memo_state(10).report()


def test_the_capacity_is_at_least_one():
    with pytest.raises(ValueError, match="at least 1"):
        memoized(_reducer(), 0)


def test_the_lru_keeps_the_recent_entries():
    m = memoized(_reducer(), 2)
    for text in ("+($1 1)", "+($1 2)", "+($1 1)", "+($1 3)", "+($1 1)", "+($1 2)"):
        m(str_to_combo_tree(text))
    # +($1 1) is used again before +($1 3) comes in, so +($1 2) is the oldest and goes; then
    # +($1 2) comes back and +($1 3) goes
    assert [m.state.hits, m.state.misses, m.state.evictions] == [2, 4, 2]
    assert list(m.state.cache) == [_key("+($1 1)"), _key("+($1 2)")]


def test_the_counters():
    m = memoized(_reducer(), 2)
    for text in ("+($1 1)", "+($1 1)", "+($1 rand)", "+($1 2)", "+($1 3)"):
        m(str_to_combo_tree(text))
    tr = str_to_combo_tree("+(*($1 2) $3)")
    m(tr, tr.begin().first_child)
    rep = m.state.report()
    assert set(rep) == REPORT_KEYS
    assert rep["key_s"] > 0.0
    assert {k: v for k, v in rep.items() if k != "key_s"} == {
        "capacity": 2, "entries": 2, "hits": 1, "misses": 3, "no_key": 1, "not_root": 1,
        "not_stored": 0, "evictions": 1}  # fmt: skip
    m.state.reset_counters()
    m.state.clear()
    assert m.state.report() == memo_state(2).report()


def test_a_clone_shares_the_store():
    m = memoized(_reducer(), 10)
    c = m.clone()
    m(str_to_combo_tree("+($1 1)"))
    c(str_to_combo_tree("+($1 1)"))
    assert c.state is m.state and m.state.hits == 1


# ------------------------------------------------------------ the memo of reduce_distribute


def _memo():
    return cr._distribute_memo


def test_the_memo_is_off_by_default_and_in_the_inner_call_of_reduce_distribute():
    assert cr.REDUCT_MEMO_CHOICES == ("off", "on") and cr.REDUCT_MEMO_CAPACITY == 2000
    assert not cr.reduct_memo_on()
    assert cr.reduct_memo_report() == memo_state(2000).report()
    _reducer()(str_to_combo_tree("*(+($1 $2) $3)"))
    memo = _memo()
    assert memo is not None and memo.state.enabled is False
    assert memo.state.capacity == 2000
    assert cr.reduct_memo_report() == memo_state(2000).report()  # off counts nothing


@pytest.mark.parametrize("order", ["set-then-build", "build-then-set"])
def test_the_switch_works_before_and_after_the_first_build(order):
    if order == "set-then-build":
        cr.set_reduct_memo(True)
        red = _reducer()
    else:
        red = _reducer()
        cr.set_reduct_memo(True)
    assert cr.reduct_memo_on() and _memo().state.enabled
    for _ in range(2):
        red(str_to_combo_tree("*(+($1 $2) $3)"))
    rep = cr.reduct_memo_report()
    assert rep["hits"] > 0 and rep["misses"] > 0 and rep["entries"] > 0
    cr.set_reduct_memo(False)
    assert not _memo().state.enabled
    assert cr.reduct_memo_report() == memo_state(2000).report()


def test_the_switch_empties_the_store_and_resets_the_counters():
    cr.set_reduct_memo(True)
    _reducer()(str_to_combo_tree("*(+($1 $2) $3)"))
    assert cr.reduct_memo_report()["entries"] > 0
    cr.set_reduct_memo(True)
    assert cr.reduct_memo_report() == memo_state(2000).report()


def test_a_new_rule_has_a_new_store_and_keeps_the_setting():
    cr.set_reduct_memo(True)
    _reducer()(str_to_combo_tree("*(+($1 $2) $3)"))
    old = _memo()
    cr._reset_cache_for_testing()
    assert cr.reduct_memo_report() == memo_state(2000).report()
    _reducer()
    assert _memo() is not old and _memo().state.enabled and not _memo().state.cache


def test_the_rules_of_the_logical_reduction_reach_the_memo():
    """`simplify_predicates` reduces the contin argument of a `0<` with the same reducer, at a
    node that is not the root; the inner call of `reduce_distribute` is still at the root of
    its copy."""
    from pymoses.comboreduct.reduct.logical_reduction import logical_reduction

    lr = logical_reduction(set())(2)
    text = "and(0<(*(+($1 $2) $3 log(+($1 $3)))) 0<(+(*(+($2 1) 2) $1)) $4)"
    want = str_to_combo_tree(text)
    lr(want)
    cr.set_reduct_memo(True)
    for _ in range(2):
        tr = str_to_combo_tree(text)
        lr(tr)
        assert combo_tree_to_str(tr) == combo_tree_to_str(want)
    rep = cr.reduct_memo_report()
    assert rep["hits"] > 0 and rep["misses"] > 0 and rep["not_root"] == 0


# ------------------------------------------------------------ the differential test


class _Timeout(Exception):
    pass


def _on_timeout(*_args):
    raise _Timeout


def _trees() -> list[combo_tree]:
    """The C++ golden corpus of contin_reduce, the inputs of the contin rule corpus, and random
    programs (`random_spec` of test_contin_columns.py: + * / log exp sin, numbers and $1 .. $3;
    with `odd` also rand, inf, NaN, childless + and *, and $4)."""
    trees = [str_to_combo_tree(c["input"]) for c in CONTIN_CORPUS]
    trees += [str_to_combo_tree(c["input"]) for c in RULE_CORPUS]
    for odd in (False, True):
        rng = random.Random(f"round26:{odd}")
        trees += [build(random_spec(rng, rng.randint(2, 4), hard=False, odd=odd))
                  for _ in range(300)]  # fmt: skip
    return trees


def _outcomes(trees) -> list[tuple]:
    """For each tree: its reduced text and exact key, the type of the error, or "timeout".

    The continuous reducer does not stop on some trees (a constant NaN, or `log` of a negative
    constant: the fixed-point loop never sees two equal trees; see `simplify_predicates`, UPSTREAM
    NON-TERMINATION). So each reduction gets 1 s of CPU time (SIGPROF)."""
    red = _reducer()
    out = []
    old = signal.signal(signal.SIGPROF, _on_timeout)
    try:
        for t in trees:
            tr = combo_tree(t.begin())
            signal.setitimer(signal.ITIMER_PROF, 1.0)
            try:
                red(tr)
                out.append((combo_tree_to_str(tr), exact_subtree_key(tr.begin())))
            except _Timeout:
                out.append(("timeout",))
            except Exception as exc:  # the same error with the memo off and on
                out.append(("error", type(exc).__name__))
            finally:
                signal.setitimer(signal.ITIMER_PROF, 0)
    finally:
        signal.signal(signal.SIGPROF, old)
    return out


def test_memo_off_and_on_give_the_same_reduced_trees_cold_and_warm(monkeypatch):
    every = _trees()
    first_off = _outcomes(every)
    # the golden corpus has its C++ results
    for case, got in zip(CONTIN_CORPUS, first_off, strict=False):
        assert got[0].strip() == case["reduced"]
    # leave out the few trees that do not stop
    trees = [t for t, o in zip(every, first_off, strict=True) if o != ("timeout",)]
    assert len(every) - len(trees) < 10
    off = _outcomes(trees)
    assert ("timeout",) not in off
    cr.set_reduct_memo(True)
    cold = _outcomes(trees)
    first = cr.reduct_memo_report()
    warm = _outcomes(trees)
    second = cr.reduct_memo_report()
    assert cold == off and warm == off
    # the memo was used: hits in the cold pass (the fixed-point loop repeats its tries)
    assert first["hits"] > 100 and first["misses"] > 100 and first["no_key"] > 0
    assert first["evictions"] == 0 and first["not_root"] == 0 and first["not_stored"] == 0
    # the warm pass makes the same calls, and each call with a key is a hit
    assert second["misses"] == first["misses"] and second["no_key"] == 2 * first["no_key"]
    assert second["hits"] - first["hits"] == first["hits"] + first["misses"]
    # a small store: many evictions, the same trees
    cr._reset_cache_for_testing()
    monkeypatch.setattr(cr, "REDUCT_MEMO_CAPACITY", 16)
    assert _outcomes(trees) == off
    rep = cr.reduct_memo_report()
    assert rep["capacity"] == 16 and rep["entries"] == 16 and rep["evictions"] > 0
