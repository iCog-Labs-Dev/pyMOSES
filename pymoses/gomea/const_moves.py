"""NOT A PORT, server round 19 (``docs/gomea/SERVER-ROUND19-PREREGISTRATION.md``): new contin
values during a GOMEA deme. Two moves on each new deme best, selected by
``--const-opt-during step`` (TLS-STEP) and ``--const-opt-during mutate`` (TLS-MUT).

* **The trigger** is the trigger of ``--const-opt-during elite`` (server round 12): the hook
  gets each GOM offspring and acts only when the offspring is a new deme best (the deme's best
  under the MOSES score strictly improved since the previous call, and the offspring is that
  best program). Else it returns the offspring unchanged.
* **STEP** (``_step_walk``): a first-improvement walk. The moves of a genotype are the contin
  neighbours at distance 1 of the classic neighbourhood (``contin_neighbours``: all the codes
  that ``neighborhood_sampling.generate_contin_neighbor`` can make with ``dist`` 1) of each active
  contin gene whose decoded value is not 0 and whose code is a legal path code (a free code,
  ``>= 4**depth``, has no path). A gene with the value 0 (an absent term, or a zero
  coefficient that knob building inserted) is not moved, and a neighbour whose decoded value is
  0 is not tried: a move changes constants, not structure. Code 0 is the exemplar's value, a
  real constant when it is not 0, so it is moved. The genes come in a random order, and the
  neighbours of each gene come in a random order. A move is kept by the keep rule
  (below); after a kept move the walk starts again from the new genotype. The walk ends when a
  full pass keeps no move, or at the cap. It visits no genotype twice.
* **MUT** (``_mutate_pass``): the pass of ``--const-opt mutate`` (one Gaussian change
  ``c + N(0, sigma)``, sigma = ``mutation_sigma(c)``, to each active contin gene in gene
  order, a free contin value through ``FrozenSchema.register_contin_value``), with the keep
  rule below. As in STEP (and as LM with ``elite``), a gene whose value is 0 is not changed,
  and a new value of exactly 0 is not tried.
* **The keep rule.** With tolerance 0 (the default): STEP keeps a move only if it is strictly
  better under the deme's comparator; MUT keeps it if it is not worse (the rule of
  ``--const-opt mutate``). With tolerance ``tol`` > 0 (both moves): a move is kept if
  ``f(new) >= f(cur) - tol * |f(cur)|``, with ``f`` the deme's scalar fitness (``raw -
  complexity / R`` with ``--gomea-accept-complexity-ratio`` R > 0, else the penalized score).
  A NaN is never kept.
* **Best so far.** Each call keeps the best genotype it saw (a genotype replaces it when it is
  not worse under the deme's comparator) and returns it. So the returned genotype is never
  worse than the start.
* **The cap.** A move evaluation runs only if, after it, the move evaluations of the deme are
  at most ``share`` (default 0.10) of all the evaluations of the deme:
  ``(m + 1) <= share * (n + 1)``, with ``m`` the charged move evaluations of the deme so far
  and ``n`` the charged evaluations of the deme so far. So the share is never above ``share``
  in any deme at any time. Every move evaluation goes through the oracle: it counts against the
  run budget, the deme cap, the time limit and the stall rule.
* **The random stream.** Each deme gets its own stream (``MoveStreams``), from a master
  generator seeded by the run seed (``-r``). It never draws from the global ``randGen()`` or
  from the GOM streams.
* **Write-back.** The returned genotype replaces the offspring in the population. With
  ``--gomea-deme-store accepted`` it is marked with ``keep`` when it differs from the start
  (as the LM write-back of ``elite`` does).
"""

from __future__ import annotations

import math
from fractions import Fraction

from pymoses.gomea.const_opt import gaussian, mutation_sigma
from pymoses.gomea.gom import GomInterrupted, Individual
from pymoses.gomea.oracle import BudgetExhausted
from pymoses.moses.representation.field_set import contin_spec
from pymoses.util.rng import MT19937RandGen

__all__ = [
    "MOVE_MODES",
    "MOVE_SEED_SALT",
    "MOVE_SHARE_DEFAULT",
    "MoveStreams",
    "ContinMover",
    "contin_neighbours",
    "path_length",
]

# The two moves (values of ``--const-opt-during``).
MOVE_MODES = ("step", "mutate")
# The cap: the largest share of a deme's evaluations that the moves may use (pre-registration).
MOVE_SHARE_DEFAULT = 0.1
# The salt of the master generator of the move streams ("MOV1" in ASCII).
MOVE_SEED_SALT = 0x4D4F5631

_STEPS = (contin_spec.Left, contin_spec.Right)


def path_length(code: int, depth: int) -> int:
    """The number of Left/Right steps of a legal path code (the steps before the first Stop),
    as ``field_set.contin_length`` counts them."""
    for k in range(depth):
        if (code >> (2 * k)) & 3 == contin_spec.Stop:
            return k
    return depth


def contin_neighbours(code: int, depth: int) -> list[int]:
    """The codes at distance 1 from the legal path ``code`` of a contin gene of depth
    ``depth``, in a fixed order: the codes that ``generate_contin_neighbor(fs, inst, idx, 1)``
    can make (each one for some draws of its generator).

    With L = ``path_length(code)``, the classic code draws the changed step k uniformly in
    ``[0, min(L + 1, depth))`` (``lazy_random_selector`` draws from 0, not from ``L - 1``, in
    C++ and in this port). Then: for k < L - 1, step k becomes the other direction (the path
    keeps its length); for k = L - 1, step k becomes Stop (one step shorter) or the other
    direction; for k = L < depth, step k becomes Left or Right (one step longer). So a path of
    length L has L + 3 neighbours (2 for L = 0, ``depth`` + 1 for L = ``depth``), and each one
    is a legal path."""
    if code < 0 or code >= 4**depth:
        raise ValueError(f"code {code} is not a legal path code of depth {depth}")
    length = path_length(code, depth)
    out = []
    for k in range(min(length + 1, depth)):
        shift = 2 * k
        rest = code & ~(3 << shift)
        if k == length:
            out.extend(rest | (step << shift) for step in _STEPS)
            continue
        if k == length - 1:
            out.append(rest)  # Stop
        step = (code >> shift) & 3
        other = contin_spec.Right if step == contin_spec.Left else contin_spec.Left
        out.append(rest | (other << shift))
    return out


def _shuffle(items: list, rng: MT19937RandGen) -> None:
    """Fisher-Yates in place, one ``randint_n`` draw for each position from the end."""
    for i in range(len(items) - 1, 0, -1):
        j = rng.randint_n(i + 1)
        items[i], items[j] = items[j], items[i]


class MoveStreams:
    """The random streams of the moves of one run: the k-th deme (call) of the optimizer gets
    ``MT19937RandGen(s_k)``, with ``s_k`` the k-th ``randint()`` draw of the master generator
    ``MT19937RandGen((run_seed XOR MOVE_SEED_SALT) mod 2**32)``. No draw from ``randGen()``."""

    def __init__(self, run_seed: int) -> None:
        self._master = MT19937RandGen((run_seed ^ MOVE_SEED_SALT) & 0xFFFFFFFF)
        self.demes = 0

    def next(self) -> MT19937RandGen:
        self.demes += 1
        return MT19937RandGen(self._master.randint())


def new_move_record(mode: str, tolerance: float, share: float) -> dict:
    """The move record of one deme (``last_result["const_opt_moves"]``)."""
    rec = {
        "mode": mode,
        "tolerance": tolerance,
        "share": share,
        "calls": 0,  # new deme bests that started a move
        "attempts": 0,  # trial genotypes scored by the moves (memo hits included)
        "kept": 0,  # moves kept by the keep rule
        "evals": 0,  # charged evaluations of the moves
        "improved": 0,  # calls that returned a genotype strictly better than the start
        "capped": 0,  # calls that the cap stopped
        "budget": 0,  # calls that a budget rule stopped (GomInterrupted)
    }
    if mode == "step":
        rec["path_lengths"] = {}  # the path length of the new code of each kept move
    return rec


class _Capped(Exception):
    pass


class ContinMover:
    """The engine's ``tune_elite`` hook for ``--const-opt-during step`` or ``mutate`` (one
    deme). See the module docstring."""

    def __init__(
        self,
        mode: str,
        schema,
        oracle,
        ev,
        rng: MT19937RandGen,
        keep,
        tolerance: float,
        share: float,
        ratio: float,
    ) -> None:
        if mode not in MOVE_MODES:
            raise ValueError(f"mode must be one of {MOVE_MODES}, got {mode!r}")
        self.mode = mode
        self.schema = schema
        self.oracle = oracle
        self.ev = ev
        self.rng = rng
        self.keep = keep
        self.tolerance = tolerance
        self.share = Fraction(repr(float(share)))
        self.ratio = ratio
        self.record = new_move_record(mode, tolerance, share)
        self._at = oracle.evals_at_best()

    # ---- the rules

    def fitness(self, s) -> float:
        """The deme's scalar fitness of a score (the value the tolerance rule compares)."""
        if self.ratio > 0:
            return s.get_score() - s.get_complexity() / self.ratio
        return s.get_penalized_score()

    def accepts(self, new, cur) -> bool:
        """The keep rule (module docstring)."""
        if self.tolerance > 0:
            fn, fc = self.fitness(new), self.fitness(cur)
            if math.isnan(fn) or math.isnan(fc):
                return False
            return fn >= fc - self.tolerance * abs(fc)
        if self.mode == "step":
            return self.ev.worse(cur, new)
        return not self.ev.worse(new, cur)

    def cap_allows(self) -> bool:
        """The 10 % cap (module docstring)."""
        m = self.record["evals"] + (self.oracle.ledger.requests - self._before)
        n = self.oracle.ledger.requests
        return m + 1 <= self.share * (n + 1)

    # ---- the hook

    def __call__(self, ind: Individual) -> Individual:
        at = self.oracle.evals_at_best()
        new_best = at != self._at and self.oracle.best_genotype() == ind.genotype
        self._at = at
        if not new_best:
            return ind
        try:
            return self._move(ind)
        finally:
            self._at = self.oracle.evals_at_best()

    def _move(self, ind: Individual) -> Individual:
        rec = self.record
        rec["calls"] += 1
        self._before = self.oracle.ledger.requests
        self._best = ind
        try:
            if self.mode == "step":
                self._step_walk(ind)
            else:
                self._mutate_pass(ind)
        except _Capped:
            rec["capped"] += 1
        except BudgetExhausted as exc:
            rec["budget"] += 1
            raise GomInterrupted(self._finish(ind), exc.reason) from exc
        finally:
            rec["evals"] += self.oracle.ledger.requests - self._before
        return self._finish(ind)

    def _finish(self, start: Individual) -> Individual:
        """The best genotype of the call, marked with ``keep`` when it is new."""
        best = self._best
        if best.genotype != start.genotype:
            if self.ev.worse(start.score, best.score):
                self.record["improved"] += 1
            if self.keep is not None:
                self.keep(best.genotype)
        self._best = start  # a second call of _finish (the budget path) changes nothing
        return best

    def _trial(self, g: tuple[int, ...]):
        """Score one trial genotype (after the cap check). ``BudgetExhausted`` goes up."""
        if not self.cap_allows():
            raise _Capped
        score = self.ev.evaluate(g)
        self.record["attempts"] += 1
        return score

    def _offer_best(self, g: tuple[int, ...], score) -> None:
        if not self.ev.worse(score, self._best.score):
            self._best = Individual(g, score, self.ev.phenotype_key(g))

    def _step_walk(self, ind: Individual) -> None:
        schema, rng, rec = self.schema, self.rng, self.record
        depths = schema.contin_depths
        cur_g, cur_s = ind.genotype, ind.score
        visited = {cur_g}
        while True:
            # constants only: a legal path code whose value is not 0 (value 0 = no term)
            genes = [
                p
                for p in schema.active_contin(cur_g)
                if cur_g[p] < 4 ** depths[p] and schema.contin_value(p, cur_g[p]) != 0
            ]
            _shuffle(genes, rng)
            moved = False
            for p in genes:
                codes = contin_neighbours(cur_g[p], depths[p])
                _shuffle(codes, rng)
                for c in codes:
                    trial = cur_g[:p] + (c,) + cur_g[p + 1 :]
                    if trial in visited or schema.contin_value(p, c) == 0:
                        continue  # visited, or a move that removes the term
                    visited.add(trial)
                    score = self._trial(trial)
                    if not self.accepts(score, cur_s):
                        continue
                    rec["kept"] += 1
                    n = path_length(c, depths[p])
                    rec["path_lengths"][str(n)] = rec["path_lengths"].get(str(n), 0) + 1
                    cur_g, cur_s = trial, score
                    self._offer_best(trial, score)
                    moved = True
                    break
                if moved:
                    break
            if not moved:
                return

    def _mutate_pass(self, ind: Individual) -> None:
        schema, rng, rec = self.schema, self.rng, self.record
        cur_g, cur_s = ind.genotype, ind.score
        for p in schema.active_contin(cur_g):
            c = schema.contin_value(p, cur_g[p])
            if c == 0:
                continue  # value 0 = no term: a move changes constants, not structure
            new = c + mutation_sigma(c) * gaussian(rng)
            if new == 0:
                continue
            code = schema.register_contin_value(p, new)
            if code == cur_g[p]:
                continue
            trial = cur_g[:p] + (code,) + cur_g[p + 1 :]
            score = self._trial(trial)
            if not self.accepts(score, cur_s):
                continue
            rec["kept"] += 1
            cur_g, cur_s = trial, score
            self._offer_best(trial, score)
