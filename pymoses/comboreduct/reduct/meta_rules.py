"""C++: moses/comboreduct/reduct/meta_rules.{h,cc}

`downwards`, `upwards`, `sequential`, `iterative`, `assum_iterative` -- the
traversal and fixpoint combinators every rule set (Tasks 3-5) is built
from. THIS ORDERING IS DELIBERATE: these decide traversal direction, where
a wrapped rule is applied, and when a fixpoint terminates, so they are
ported -- and their VISIT ORDER tested -- before any actual rule exists to
wrap. Getting this file wrong would let a fully-correct rule set still
converge to a different normal form than C++, silently, with no
rule-level test able to catch it (see the task brief and
docs/superpowers/plans/2026-09-04-pymoses-s7-reduct.md's Task 2 section).

S14 Task 4 UPDATE: `when` (meta_rules.h:44-56) and `ignore_size_increase`
(meta_rules.h:60-71) are now ported below -- they were DELIBERATELY NOT
PORTED through S7-S13 (zero call sites anywhere in those slices' scope:
`grep -rln "when(\\|ignore_size_increase(" logical_reduction.cc
general_rules.cc logical_rules.cc clean_reduction.cc` under $CLASSIC's
moses/comboreduct/reduct/ returns nothing), because both are used only by
`contin_reduction.cc` (S14 Task 4's own `contin_reduction.py`, which wires
`ignore_size_increase` around `complete_factorize`/`complete_distribute`,
and `contin_rules.cc`'s `#ifndef`-guarded call sites gate `when` on
`ignore_ops` membership). `ignore_size_increase` is also the real call
site of reduct.h's `replace_without_changing_it`, now ported in
`reduct.py` for this same reason.

VISIT ORDER, verified against the real compiled library, not inferred
from the C++ comments alone (`tools/cpp_probe/meta_rules_probe.cc`,
built against $CLASSIC's actual `libcomboreduct.so` and run bounded --
`( ulimit -v 1048576; timeout 20 tools/cpp_probe/build/meta_rules_probe
)`). Every literal expected sequence in this task's test files is a
value from that probe's real stdout, not a hand-derived guess:

    downwards:              [and(...), $1, or($2 $3), $2, $3, not($4), $4]
    upwards:                [$1, $2, $3, or($2 $3), $4, not($4), and(...)]
    sequential(A,B,C):      [A:..., B:..., C:...]           (same node)
    downwards(sequential(A,B)):
                            [A:root, B:root, A:$1, B:$1, A:$2, B:$2]
    iterative(step $1->$2->$3, cap 3):     calls=3, final=$3
    assum_iterative(grow assumptions to 3):
                            initial=1, calls=3, final=3
    assum_iterative(no-op rule):           calls=1, final=1 (control)
    downwards + insert-sibling-after mid-walk:
                            [and($1 $2 $3), $1, $2, $99, $3]  (the new
                            sibling IS visited by the SAME pass -- live
                            re-derivation, not a snapshot)

`downwards`'s typed constructors (meta_rules.h:83,87 -- `downwards(r,
combo::type_node t)` / `downwards(r, input_, output_)`) are ported for
SHAPE (the constructors accept and store the type arguments, and
`apply`'s branch structure matches C++'s `if (input == unknown_type_tree)
... else ...` exactly). The TYPED branch's actual comparison --
`opencog::combo::get_output_type_tree(*it) == type_tree(output)`
(meta_rules.cc:101) -- was a disclosed `NotImplementedError` stub through
Task 2 (`type_checker/type_tree.{h,cc}` was PLANNED: S8); Task 5 (S7)
scoped a narrow slice of it in early, since 10 of 12 `downwards()` calls
in `logical_reduction.cc` pass `id::boolean_type` and effort 2/3 cannot be
assembled without a real typed `downwards`. See `pymoses.comboreduct.
type_checker.type_tree`'s own module docstring for exactly what that
slice does and does not cover (a per-vertex OUTPUT-type lookup, not the
general type-inference engine S8 still owns).

MEASURED CONSEQUENCE (Task 4/5 finding, not a Task 2-era guess): typed
`downwards` does not just complete an API -- it CHANGES which nodes a
wrapped rule fires on, because `get_output_type_tree(argument) ==
type_tree(unknown_type)` ALWAYS (an argument's output type is only
pinned down by its enclosing expression, never in isolation -- see that
function's own docstring). So `downwards(rule, id::boolean_type)` skips
every bare argument leaf a corresponding UNTYPED `downwards(rule)` would
have visited. `logical_reduction.py`'s own effort-2 composition measurably
diverges from an all-untyped approximation on exactly this mechanism (see
that module's docstring and task-5-report.md).
"""

import struct
import threading
import time
from collections import OrderedDict

from pymoses.comboreduct.combo.argument import argument
from pymoses.comboreduct.combo.assumption import copy_all_assumptions, equal_assumptions
from pymoses.comboreduct.combo.vertex import builtin, combo_tree, equal_subtree_vertex_safe
from pymoses.comboreduct.reduct.reduct import replace_without_changing_it, rule
from pymoses.comboreduct.table.table import type_node
from pymoses.comboreduct.type_checker.type_tree import get_output_type_node
from pymoses.util.tree import tree_node


class downwards(rule):
    """C++: moses/comboreduct/reduct/meta_rules.h:77 downwards

    Apply the wrapped rule in PRE-ORDER (left-to-right, parents before
    children) over `it`'s own subtree -- `it` itself is visited FIRST.
    """

    def __init__(
        self,
        r: rule,
        input_type: type_node = type_node.unknown_type,
        output_type: type_node | None = None,
        name: str = "downwards",
    ) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.h:79 downwards

        Three constructor overloads (79, 83, 87), collapsed into one
        Python signature via defaults (the convention this port uses
        throughout for overloaded C++ constructors -- see e.g. tree.py's
        own combined `tree(iterator)` constructor):

            downwards(r)                 -> input=output=unknown_type
                                             (meta_rules.h:79)
            downwards(r, t)               -> input=output=t
                                             (meta_rules.h:83; `output_type`
                                             left `None` resolves to
                                             `input_type` below)
            downwards(r, input_, output_) -> both given explicitly
                                             (meta_rules.h:87)
        """
        super().__init__(name)
        self.r = r.clone()
        self.input = input_type
        self.output = input_type if output_type is None else output_type

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.cc:79 downwards::operator()

        `tr.iter_pre_at(it)` (pymoses/util/tree.py, added this task as
        the pre-order counterpart of Task 0's `iter_post_at`) is exactly
        `combo_tree::iterator end = it; end.skip_children(); ++end;` plus
        the `for (; it != end; ++it)` loop it bounds. It is a LIVE walk,
        not a snapshot -- `list(tr.iter_pre_at(it))` up front would be a
        real behavioural DIVERGENCE here, silently changing what a
        mutating wrapped rule can and cannot affect mid-walk (see
        `iter_pre_at`'s own docstring, and the module docstring's
        "insert-sibling-after mid-walk" probe result, for the measured
        real behaviour this reproduces).

        Only `self.input` is compared against `unknown_type` here --
        `self.output` is IGNORED whenever `self.input` is `unknown_type`,
        even if `self.output` was set to something else via the 3-arg
        constructor. This exactly mirrors C++'s own asymmetric check
        (`if (input == unknown_type_tree)`, meta_rules.cc:89 -- `output`
        never even appears in that branch), not something this port
        smooths over.
        """
        if self.input == type_node.unknown_type:
            for node in tr.iter_pre_at(it):
                self.r(tr, node)
        else:
            # `get_output_type_tree(*it) == type_tree(output)`, compared
            # node to node: both sides are always one-node trees (see
            # `get_output_type_node`).
            from pymoses.comboreduct.combo.descriptions import builtins_properties

            output = self.output
            output_type_of_builtin = builtins_properties.instance().output_type_of_builtin
            for node in tr.iter_pre_at(it):
                v = node.data
                if type(v) is builtin:  # get_output_type_node's first arm
                    matches = output_type_of_builtin(v) == output
                else:
                    matches = get_output_type_node(v) == output
                if matches:
                    self.r(tr, node)


class upwards(rule):
    """C++: moses/comboreduct/reduct/meta_rules.h:107 upwards

    Apply the wrapped rule in POST-ORDER (left-to-right, children before
    parent, deepest first) over `it`'s own subtree -- `it` itself is
    visited LAST.
    """

    def __init__(self, r: rule, name: str = "upwards") -> None:
        """C++: moses/comboreduct/reduct/meta_rules.h:108 upwards::upwards"""
        super().__init__(name)
        self.r = r.clone()

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.cc:108 upwards::operator()

        `tr.iter_post_at(it)` (Task 0) IS `combo_tree::post_order_iterator
        at=it, end=it; ++end; at.descend_all();` plus the loop it bounds
        -- see that method's own docstring.
        """
        for node in tr.iter_post_at(it):
            self.r(tr, node)


class sequential(rule):
    """C++: moses/comboreduct/reduct/meta_rules.h:149 sequential

    Apply every wrapped rule, IN ORDER, at the SAME point of application.
    """

    def __init__(self, *rules: rule, name: str = "sequential") -> None:
        """C++: moses/comboreduct/reduct/meta_rules.h:151 sequential

        The copy constructor (151) plus the 50 boost-preprocessor-generated
        variadic constructors (157-165: `sequential(r, r1)`, `sequential(r,
        r1, r2)`, ... up to 50 rules) collapse to Python's native `*args`;
        `boost::ptr_vector<rule> rules` (meta_rules.h:171) is a plain
        Python `list`.
        """
        super().__init__(name)
        self.rules = [r.clone() for r in rules]

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.cc:122 sequential::operator()

        `r(tr, it)` for each wrapped rule `r`, in declaration order --
        this is the 2-arg call (`__call__` with `it` already given),
        dispatching straight to that rule's own `apply`, never the 1-arg
        empty-tree-guarded wrapper.
        """
        for r in self.rules:
            r(tr, it)


class iterative(rule):
    """C++: moses/comboreduct/reduct/meta_rules.h:121 iterative

    Apply the wrapped rule repeatedly AT the point of application `it`
    until `it`'s own subtree stops changing (a fixpoint).
    """

    def __init__(self, r: rule | None = None, name: str = "iterative") -> None:
        """C++: moses/comboreduct/reduct/meta_rules.h:122 iterative

        Lines 122-125, including the C++ default constructor
        (`iterative()`, no wrapped rule at all). Verified by
        grep across every `*.cc` under $CLASSIC's moses/comboreduct/
        reduct/ that this default constructor is never actually invoked
        anywhere real (every real use passes a rule: `iterative(sequential
        (...))` etc.) -- kept here purely for interface fidelity, not
        because it is reachable. Calling `apply` on an `iterative()` built
        this way fails (there is no wrapped rule to call), matching what a
        null-`shared_ptr` dereference in C++ would do if this path were
        ever actually exercised, which real $CLASSIC never does.
        """
        super().__init__(name)
        self.r = None if r is None else r.clone()

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.cc:131 iterative::operator()

        `combo_tree(it)` (tree.py's iterator-copy constructor, added
        Task 1) is C++'s `combo_tree tmp = combo_tree(it)` -- a
        STANDALONE deep copy of `it`'s CURRENT subtree, snapshotted BEFORE
        the wrapped rule runs. `equal_subtree_vertex_safe` (vertex.py),
        NOT `tree.equal_subtree`, compares the post-apply subtree at `it`
        against that snapshot -- the same type-before-value reason
        `assumption.equal_assumptions` uses it, and load-bearing here for
        the identical reason: `tree.equal_subtree`'s bare `a.data !=
        b.data` was flagged by Task 1's review as reachable from exactly
        this fixpoint check, and a false "already equal" from a
        `contin_t`/`builtin` collision would terminate the loop one
        iteration too early.
        """
        while True:
            tmp = combo_tree(it)
            self.r(tr, it)
            if equal_subtree_vertex_safe(it, tmp.begin()):
                break


class assum_iterative(rule):
    """C++: moses/comboreduct/reduct/meta_rules.h:135 assum_iterative

    Like `iterative`, but the fixpoint check ALSO covers the assumption
    set -- keeps iterating if either the main tree OR the assumptions
    changed.
    """

    def __init__(self, r: rule | None = None, name: str = "assum_iterative") -> None:
        """C++: moses/comboreduct/reduct/meta_rules.h:136 assum_iterative

        Lines 136-141 -- see `iterative.__init__`'s docstring; the same
        never-actually-invoked default constructor exists here too, for
        the same reason.
        """
        super().__init__(name)
        self.r = None if r is None else r.clone()

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.cc:143 assum_iterative::operator()

        ASSUM_ITERATIVE DECISION (deferred by Task 1's review, settled
        here): C++'s `tmp = tr;` (meta_rules.cc:147) is a WHOLE-TREE value
        copy. For a real C++ `combo_tree` that copies BOTH the main
        "conclusion" tree AND every assumption sibling held under the
        shared head/feet sentinels (assumption.py's own module
        docstring) -- there is only ONE tree object in C++, and
        assignment copies all of it. This port's `combo_tree` carries
        assumptions as a SIDE LIST, `tr.assumptions` (assumption.py), not
        real tree-node siblings, and a bare `combo_tree(some_node)` copy
        (the constructor `iterative.apply` uses above) never carries that
        list forward -- a bare `tree_node` has no back-reference to
        whatever tree it came from (assumption.py's own "UNSETTLED" note,
        now settled). Reproducing `tmp = tr` therefore needs TWO Python
        steps in place of C++'s one assignment: `combo_tree(tr.begin())`
        (copies the main tree) PLUS `copy_all_assumptions(tmp, tr)`
        (assumption.py, added by Task 1 for exactly this dest-always-empty
        call pattern) to carry `.assumptions` across too.

        DECISION: carry them. Not a `# DIVERGENCE` -- this reproduces
        C++'s real `tmp = tr` semantics exactly, via the two primitives
        this port has in place of one C++ copy-assignment operator.
        Skipping the second step would make `tmp` report zero assumptions
        on every iteration, and `equal_assumptions`'s own documented
        behaviour ("true whenever EITHER side has zero assumptions") would
        then make the assumption half of the fixpoint check
        UNCONDITIONALLY pass every time -- silently degrading
        `assum_iterative` to plain `iterative`'s main-tree-only fixpoint.
        That is exactly the "converges to a different normal form"
        failure this whole cycle exists to prevent, and it is MEASURED,
        not hypothetical: `tools/cpp_probe/meta_rules_probe.cc`'s
        "assum_iterative" case (pre-seed 1 assumption, a rule that grows
        the set to 3 before going quiet) gets calls=3/final=3 against the
        real library; a `tmp` that never carries assumptions forward would
        make an EQUIVALENT Python rule stop after just 1 call, matching
        this module's own "no-op rule" control case (calls=1/final=1)
        instead -- observably wrong, not just theoretically so.

        `tr != tmp` (meta_rules.cc:150, `tree<T>::operator!=`) is, per
        opencog/util/tree.h:3011-3018, `!t1.equal_subtree(t1.begin(),
        t2.begin())` -- comparing ONLY `t1.begin()`'s subtree, NEVER the
        assumption siblings (confirmed by reading that operator directly).
        That is exactly why `assum_iterative` needs the SEPARATE
        `equal_assumptions` check at all: plain tree comparison is blind
        to the assumption region. It is also why this comparison is
        against the WHOLE tree's OWN root (`tr.begin()`), regardless of
        what `it` is -- unlike `iterative.apply`, which compares AT the
        point of application `it` (meta_rules.cc:139). A real, narrower-
        vs-wider distinction between the two combinators, preserved here
        deliberately rather than unified with `iterative`'s own check.
        `equal_subtree_vertex_safe`, not `tree.equal_subtree`, is used for
        the main-tree half too, for the same type-before-value reason as
        `iterative.apply`.
        """
        while True:
            tmp = combo_tree(tr.begin())
            copy_all_assumptions(tmp, tr)
            self.r(tr, it)
            tr_root, tmp_root = tr.begin(), tmp.begin()
            same_tree = (tr_root is None and tmp_root is None) or (
                tr_root is not None
                and tmp_root is not None
                and equal_subtree_vertex_safe(tr_root, tmp_root)
            )
            if same_tree and equal_assumptions(tmp, tr):
                break


class when(rule):
    """C++: moses/comboreduct/reduct/meta_rules.h:46 when

    Apply the wrapped rule only when `cond` is true. `cond` is a plain
    Python `bool` computed ONCE, by the caller, at construction time --
    matching every real C++ call site (`contin_reduction.cc`'s
    `when(downwards(reduce_sin()), ignore_ops.find(id::sin) ==
    ignore_ops.end())`): the `ignore_ops.find(...)` membership test runs
    exactly once, while the static rule tree is being assembled, not once
    per `apply()` call.
    """

    def __init__(self, r: rule, cond: bool, name: str = "when") -> None:
        """C++: moses/comboreduct/reduct/meta_rules.h:47 when::when"""
        super().__init__(name)
        self.r = r.clone()
        self.cond = cond

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.cc:60 when::operator()"""
        if self.cond:
            self.r(tr, it)


class ignore_size_increase(rule):
    """C++: moses/comboreduct/reduct/meta_rules.h:61 ignore_size_increase

    Apply the wrapped rule; if doing so did not DECREASE the size of the
    combo_tree (stayed the same or grew), revert `it`'s subtree back to
    what it was before the wrapped rule ran.
    """

    def __init__(self, r: rule, name: str = "ignore_size_increase") -> None:
        """C++: moses/comboreduct/reduct/meta_rules.h:62 ignore_size_increase"""
        super().__init__(name)
        self.r = r.clone()

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        """C++: moses/comboreduct/reduct/meta_rules.cc:68 ignore_size_increase::operator()

        `combo_tree tmp(it)` (C++) snapshots `it`'s subtree BEFORE the
        wrapped rule runs -- ported as `combo_tree(it)`, this port's same
        iterator-copy constructor `iterative.apply` already uses above.
        C++ then compares that pre-mutation size against a SECOND,
        POST-mutation snapshot's size (`combo_tree(it).size()`, a fresh
        deep copy taken only to read `.size()` off it and immediately
        discarded). `tr.count(it)` (subtree_size) reads the identical
        number directly off the now-mutated live tree without the
        redundant deep copy -- both count exactly the nodes in `it`'s
        current subtree, so this is not a behavioural difference, only an
        implementation one.
        """
        tmp = combo_tree(it)
        self.r(tr, it)
        if tmp.size() <= tr.count(it):
            replace_without_changing_it(tr, it, tmp.begin())


# ---------------------------------------------------------------------------
# NOT A PORT (pyMoses extension, `--reduct-memo`, server round 26; no C++
# counterpart): a memo of the rules that apply at the root of a standalone
# tree. See SERVER-ROUND26-PREREGISTRATION.md, section 3.
# ---------------------------------------------------------------------------

_DOUBLE = struct.Struct("<d")


def exact_subtree_key(node: tree_node) -> tuple | None:
    """No C++ counterpart: an exact, collision-free key of the subtree at
    `node`, or None ("do not memoize").

    The key is a flat pre-order sequence of (vertex class, exact value,
    child count), one triple for each node. The triples have a fixed length,
    so the sequence gives the tree and nothing else. The values:

    * a contin (`float`): its 8 raw bytes, so `0.0` and `-0.0` are
      different, and so are NaNs with different signs or payloads;
    * an argument: its signed index (`idx`);
    * a builtin: its int; the class stays in the key, so `1.0` and a
      builtin with the int 1 never give the same key;
    * a string or an `enum_t`: its text.

    The key holds no vertex object: an `argument` is mutable (`negate()`).
    A tree with `rand` gives None, because its value is random. Any other
    payload type gives None too, so a vertex kind that this function does
    not know never gets a wrong hit.
    """
    key: list = []
    append = key.append
    stack = [node]
    pop = stack.pop
    while stack:
        n = pop()
        data = n.data
        cls = type(data)
        if cls is float:
            value: object = _DOUBLE.pack(data)
        elif cls is argument:
            value = data.idx
        elif cls is builtin:
            if data is builtin.rand:
                return None
            value = int(data)
        elif isinstance(data, str):
            value = str(data)
        else:
            return None
        children = []
        child = n.first_child
        while child is not None:
            children.append(child)
            child = child.next_sibling
        append(cls)
        append(value)
        append(len(children))
        if children:
            children.reverse()
            stack.extend(children)
    return tuple(key)


class memo_state:
    """No C++ counterpart: the store and the counters of one `memoized`.

    A separate object, so that the shallow `rule.clone()` copies of a
    `memoized` share one store and one set of counters. `enabled` False
    makes the `memoized` a plain call of its rule.
    """

    def __init__(self, capacity: int, enabled: bool = True) -> None:
        if capacity < 1:
            raise ValueError(f"memo capacity must be at least 1, got {capacity}")
        self.capacity = capacity
        self.enabled = enabled
        self.cache: OrderedDict[tuple, combo_tree] = OrderedDict()
        self.lock = threading.Lock()
        self.reset_counters()

    def reset_counters(self) -> None:
        self.hits = 0  # the stored result replaced the call of the rule
        self.misses = 0  # a key, but no stored result: the rule ran
        self.no_key = 0  # no key (`rand` or an unknown payload): the rule ran
        self.not_root = 0  # not at the root, or the tree has assumptions: the rule ran
        self.not_stored = 0  # a miss whose result is not stored (see `memoized.apply`)
        self.evictions = 0  # entries that the LRU removed
        self.key_s = 0.0  # seconds in `exact_subtree_key`

    def clear(self) -> None:
        with self.lock:
            self.cache.clear()

    def report(self) -> dict:
        """The counters, the capacity and the number of stored entries."""
        return {
            "capacity": self.capacity,
            "entries": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "no_key": self.no_key,
            "not_root": self.not_root,
            "not_stored": self.not_stored,
            "evictions": self.evictions,
            "key_s": self.key_s,
        }


class memoized(rule):
    """No C++ counterpart: apply the wrapped rule through a bounded LRU memo
    of its results on standalone trees.

    The memo applies only when the rule is called at the ROOT of a tree
    that has no assumptions. There the result depends only on the content
    of the tree, because each comboreduct rule is a deterministic tree
    rewriter (no random draw, no log, no counter). The key is
    `exact_subtree_key` of the tree. A hit replaces the content of the tree
    with a copy of the stored result and keeps the root node
    (`replace_without_changing_it`). The stored value is a copy of the
    reduced tree. A rule that adds assumptions, or that replaces the root
    node, gives no stored entry. Each other call goes to the wrapped rule
    unchanged. The memo knows nothing about the domain of the tree.
    """

    def __init__(
        self, r: rule, capacity: int, enabled: bool = True, name: str = "memoized"
    ) -> None:
        super().__init__(name)
        self.r = r.clone()
        self.state = memo_state(capacity, enabled)

    def apply(self, tr: combo_tree, it: tree_node) -> None:
        st = self.state
        if not st.enabled:
            self.r(tr, it)
            return
        if it is not tr.begin() or getattr(tr, "assumptions", None):
            st.not_root += 1
            self.r(tr, it)
            return
        t0 = time.perf_counter()
        key = exact_subtree_key(it)
        st.key_s += time.perf_counter() - t0
        if key is None:
            st.no_key += 1
            self.r(tr, it)
            return
        cache = st.cache
        with st.lock:
            stored = cache.get(key)
            if stored is not None:
                cache.move_to_end(key)
                st.hits += 1
            else:
                st.misses += 1
        if stored is not None:
            replace_without_changing_it(tr, it, stored.begin())
            return
        self.r(tr, it)
        if getattr(tr, "assumptions", None) or it is not tr.begin():
            # The rule added assumptions or replaced the root node: the
            # content of the tree alone does not give the result.
            st.not_stored += 1
            return
        result = combo_tree(it)
        with st.lock:
            cache[key] = result
            cache.move_to_end(key)
            while len(cache) > st.capacity:
                cache.popitem(last=False)
                st.evictions += 1
