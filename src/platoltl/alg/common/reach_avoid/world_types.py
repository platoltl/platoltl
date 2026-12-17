"""World-type feasibility of reach-avoid sequences.

A *world type* is the bit vector of facts a sampled world fixes that the semantic universe
leaves open (see :attr:`Alphabet.world_bits`). Two questions are answerable here:

* Is a sequence realisable in world ``t``? -- :func:`admits`, exact, no witness.
* Is it realisable in any world, and which? -- :func:`solve`, returning a subcube of the type
  space to draw from, or ``None``.

The two are not interchangeable: :func:`solve` commits to one witness assignment per step, so it
is a proposal distribution for drawing. Every filter goes through :func:`admits`.

Callers must order the pipeline formula -> constraint -> type, not type-first.

With no dependencies declared every subcube is ``(A, 0)``, so :func:`admits` is vacuously true
and :func:`solve` returns the empty cube. There is no ``if num_world_bits`` in this module or
its callers.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from platoltl.alg.common.reach_avoid.reach_avoid_sequence import (
    AssignmentSet,
    EpsilonType,
    ReachAvoidSequence,
)
from platoltl.environments.predicates import Alphabet
from platoltl.ltl.logic.boolean_parser import BooleanNode

# An axis-aligned region of the world-type space: ``care[b]`` -- is bit ``b`` constrained,
# ``val[b]`` -- to what. Both of shape ``(num_world_bits,)``, and ``val & ~care == 0``.
Subcube = tuple[np.ndarray, np.ndarray]


@functools.lru_cache(maxsize=2**16)
def step_subcubes(
    alphabet: Alphabet,
    reach: AssignmentSet | EpsilonType,
    avoid: AssignmentSet,
) -> Subcube:
    """The distinct world-type subcubes of the assignments satisfying one reach-avoid step.

    Returns ``(care, val)`` of shape ``(S, num_world_bits)`` -- ``S`` alternatives, any one of
    which realises the step. ``S == 0`` means no assignment satisfies the step at all (the
    reach set is contained in the avoid set), which no world can repair.

    An epsilon step is a jump inside the automaton rather than a demand on the world, so it
    contributes the single unconstrained subcube.

    Keyed on the satisfying sets rather than the formulas that produced them, so two formulas
    with the same models share an entry. The LRU is sized for key diversity, not hit rate.
    """
    if isinstance(reach, EpsilonType):
        return _unconstrained(alphabet)
    return _rows_to_cubes(alphabet, alphabet.sat_rows(reach) - alphabet.sat_rows(avoid))


@functools.lru_cache(maxsize=16)
def _subcube_table(
    alphabet: Alphabet,
) -> tuple[tuple[frozenset[int], ...], np.ndarray, np.ndarray]:
    """The alphabet's *distinct* assignment constraints, and which assignments have each.

    Returns ``(members, care, val)``: ``members[k]`` is the set of assignment rows whose
    constraint is row ``k`` of the ``(K, B)`` tables ``care``/``val``. ``K`` is at most
    ``2 ** num_world_bits`` however many assignments there are, and is ``1`` for an environment
    that pins nothing, which is what bounds the caches around this one.

    Grouping rather than tabulating a subcube per assignment keeps the per-step work ``O(K)``
    C-level intersections instead of ``O(A)`` Python lookups, and ``K <= A`` always.
    """
    care, val = alphabet.assignment_constraints
    _, index, inverse = np.unique(
        np.concatenate([care, val], axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    cube_of = inverse.reshape(-1).tolist()
    members: list[set[int]] = [set() for _ in range(len(index))]
    for row, k in enumerate(cube_of):
        members[k].add(row)
    return tuple(frozenset(m) for m in members), care[index], val[index]


@functools.lru_cache(maxsize=16)
def _unconstrained(alphabet: Alphabet) -> Subcube:
    """The one subcube that is the whole type space -- what a step demanding nothing contributes."""
    empty = np.zeros((1, alphabet.num_world_bits), dtype=bool)
    return empty, empty.copy()


def _rows_to_cubes(alphabet: Alphabet, rows: frozenset[int]) -> Subcube:
    """The distinct constraint subcubes of a set of assignment rows.

    Shared by the two ways a step arrives: as satisfying sets (:func:`step_subcubes`) and as
    encoded index arrays (:func:`encoded_sequence_subcubes`).
    """
    members, _, _ = _subcube_table(alphabet)
    return _cubes(
        alphabet, frozenset(k for k, m in enumerate(members) if not m.isdisjoint(rows))
    )


@functools.lru_cache(maxsize=4096)
def _cubes(alphabet: Alphabet, ids: frozenset[int]) -> Subcube:
    """Gather distinct subcubes ``ids`` into the ``(S, B)`` pair callers consume, widened.

    Keyed on the set of subcubes, which is the small space: a step is one of hundreds of
    thousands of distinct assignment sets but only ever a handful of distinct subcube sets.

    Cubes are widened before return, so :func:`solve` -- which commits to one of them -- does not
    pin bits the formula never spoke about. Adjacent cubes (agreeing except on a single bit) are
    merged, and a cube containing another drops the contained one. Both preserve the union of
    admitted types, so :func:`solve` stays exact.
    """
    _, care, val = _subcube_table(alphabet)
    keep = sorted(ids)
    return _widen(care[keep], val[keep])


def _widen(care: np.ndarray, val: np.ndarray) -> Subcube:
    """Merge adjacent cubes to a fixpoint, then drop the ones another already contains."""
    while True:
        differs = val[:, None, :] ^ val[None, :, :]
        adjacent = (care[:, None, :] == care[None, :, :]).all(axis=2) & (
            differs.sum(axis=2) == 1
        )
        pairs = np.argwhere(np.triu(adjacent, k=1))
        if len(pairs) == 0:
            break
        i, j = pairs[0]
        free = ~differs[i, j]
        survives = np.ones(len(care), dtype=bool)
        survives[[i, j]] = False
        care = np.concatenate([care[survives], (care[i] & free)[None]])
        val = np.concatenate([val[survives], (val[i] & free)[None]])

    # `np.unique` first: a merge can land on a cube already present, and two identical cubes each
    # contain the other, so the containment prune would drop both.
    if len(care):
        rows = np.unique(np.concatenate([care, val], axis=1), axis=0)
        care, val = rows[:, : care.shape[1]], rows[:, care.shape[1] :]
    # `i` is contained in `j` when `j` cares about less and they agree wherever `j` does.
    coarser = ~(care[None, :, :] & ~care[:, None, :]).any(axis=2)
    agrees = ~(care[None, :, :] & (val[:, None, :] ^ val[None, :, :])).any(axis=2)
    contained = coarser & agrees
    np.fill_diagonal(contained, False)
    maximal = ~contained.any(axis=1)
    return care[maximal], val[maximal]


def formula_subcubes(
    alphabet: Alphabet,
    reach: BooleanNode | EpsilonType,
    avoid: BooleanNode,
) -> Subcube:
    """:func:`step_subcubes` for a step still in *formula* form.

    Not cached on the formula pair: :class:`BooleanNode` hashes by identity, and one side of the
    pair is a freshly built coupled reach, so such a cache grows without bound. The caches this
    needs live one level down, on the satisfying sets -- :meth:`Alphabet.sat` and
    :func:`step_subcubes` -- where the key is a value.
    """
    reach_sat = reach if isinstance(reach, EpsilonType) else alphabet.sat(reach)
    return step_subcubes(alphabet, reach_sat, alphabet.sat(avoid))


def sequence_subcubes(alphabet: Alphabet, seq: ReachAvoidSequence) -> list[Subcube]:
    """:func:`step_subcubes` for every step of ``seq``, in order.

    ``repeat_last`` is not expanded: repeating a step imposes the same constraint again, and
    conjoining a subcube with itself is a no-op.
    """
    return [step_subcubes(alphabet, reach, avoid) for reach, avoid in seq.reach_avoid]


def encoded_sequence_subcubes(
    alphabet: Alphabet, reach: jax.Array, avoid: jax.Array
) -> list[Subcube]:
    """:func:`sequence_subcubes` for a sequence already encoded for the device.

    ``reach`` / ``avoid`` are the ``(max_length, num_assignments)`` index arrays a
    :class:`~platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence.JaxReachAvoidSequence` carries
    -- ``-1`` padding, ``num_assignments`` marking epsilon. That is the only form a
    :class:`~platoltl.alg.common.samplers.goal.Goal` keeps.

    Fully padded steps are dropped: they demand nothing, as ``step_padded`` treats them in
    :func:`admits_mask`.

    This and :func:`admits_mask` are two readings of one encoding;
    ``test_world_types.py::test_encoded_subcubes_agree_with_the_python_form`` pins them to one
    meaning and must stay green.
    """
    epsilon = len(alphabet.assignments)
    steps = []
    for reach_row, avoid_row in zip(np.asarray(reach), np.asarray(avoid), strict=True):
        if reach_row[0] < 0:
            continue
        rows = {int(r) for r in reach_row if r >= 0} - {
            int(a) for a in avoid_row if a >= 0
        }
        # A step offering an epsilon jump is satisfiable whatever the type, and the unconstrained
        # cube absorbs whatever else the step offers.
        steps.append(
            _unconstrained(alphabet)
            if epsilon in rows
            else _rows_to_cubes(alphabet, frozenset(rows))
        )
    return steps


def admits(alphabet: Alphabet, seq: ReachAvoidSequence, world_type: np.ndarray) -> bool:
    """Is every step of ``seq`` satisfiable by some assignment realisable in ``world_type``?

    Exact: the per-step test is a disjunction over the step's satisfying assignments, which a
    witness-based summary cannot express.
    """
    for care, val in sequence_subcubes(alphabet, seq):
        fits = ~(care & (world_type[None, :] ^ val)).any(axis=1)
        if not fits.any():
            return False
    return True


def solve(
    alphabet: Alphabet,
    seq: ReachAvoidSequence,
    rng: np.random.Generator | None = None,
) -> Subcube | None:
    """A subcube of world types that all realise ``seq``, or ``None`` if none do."""
    return solve_steps(sequence_subcubes(alphabet, seq), alphabet.num_world_bits, rng)


def solve_steps(
    steps: list[Subcube],
    num_world_bits: int,
    rng: np.random.Generator | None = None,
) -> Subcube | None:
    """A subcube of world types realising every step, or ``None`` if none does.

    Takes steps rather than a sequence because the sampler asks about partial chains it has not
    built a sequence for yet.

    Exact despite committing to one witness per step::

        exists t. admits(seq, t)  <=>  exists one witness assignment per step
                                       whose subcubes do not conflict

    ``rng`` randomises the witness order, spreading repeated calls across branches instead of
    always proposing the same corner of the type space. Without it the search is deterministic.
    """
    if any(care.shape[0] == 0 for care, _ in steps):
        return None

    def search(i: int, acc_care: np.ndarray, acc_val: np.ndarray) -> Subcube | None:
        if i == len(steps):
            return acc_care, acc_val
        care, val = steps[i]
        order = range(care.shape[0]) if rng is None else rng.permutation(care.shape[0])
        for s in order:
            # Two subcubes conflict where both care and disagree; otherwise the join is
            # ``care |``, ``val |``, which preserves ``val & ~care == 0``.
            if (acc_care & care[s] & (acc_val ^ val[s])).any():
                continue
            found = search(i + 1, acc_care | care[s], acc_val | val[s])
            if found is not None:
                return found
        return None

    zero = np.zeros(num_world_bits, dtype=bool)
    return search(0, zero, zero.copy())


class InfeasibleFormulaError(ValueError):
    """A formula whose LDBA is non-empty, but which no world of this environment realises.

    Satisfiability is decided over the free product of propositions; feasibility over the world
    types the environment can build.
    """


def drop_infeasible(
    alphabet: Alphabet,
    state_to_seqs: dict[int, list[ReachAvoidSequence]],
    initial_state: int,
    formula: str,
) -> dict[int, list[ReachAvoidSequence]]:
    """Drop the sequences that no world type realises, and reject a formula with none left.

    The static half of the filtering; :func:`admits_mask` is the dynamic half. Neither subsumes
    the other: this quantifies over all types, the mask over the type drawn at each reset.

    Raises:
        InfeasibleFormulaError: if the initial state had sequences and all of them died. A
            state that was already empty stays empty -- an unsatisfiable formula is a different
            failure, decided upstream.
    """
    kept = {
        state: [seq for seq in seqs if solve(alphabet, seq) is not None]
        for state, seqs in state_to_seqs.items()
    }
    if state_to_seqs.get(initial_state) and not kept[initial_state]:
        raise InfeasibleFormulaError(
            f"formula {formula!r} is physically infeasible in this environment: it is "
            "logically satisfiable, but every accepting sequence demands a combination of "
            "predicate values no world this environment can build supplies"
        )
    return kept


def admits_mask(
    care: jax.Array,
    val: jax.Array,
    reach: jax.Array,
    avoid: jax.Array,
    world_type: jax.Array,
) -> jax.Array:
    """:func:`admits`, on device, for a batch of already-encoded sequences.

    The reset-time half: the drawn world type is only known inside the traced reset, where
    sequences are padded index arrays rather than Python sets. It computes the same predicate as
    :func:`admits`, and ``test_world_types.py::test_admits_mask_agrees_with_admits`` checks that
    exhaustively. That test must stay green -- it is what keeps the two forms one fact.

    ``reach \\ avoid`` is recovered from the two index rows, so no ``sat`` array is stored.

    Args:
        care, val: ``jnp.asarray`` of :attr:`Alphabet.assignment_constraints`, ``(A, B)``.
        reach, avoid: assignment indices with ``-1`` padding and ``A`` marking epsilon, shape
            ``(..., max_length, A)``.
        world_type: ``(B,)`` bool.

    Returns:
        ``(...)`` bool -- per sequence, whether every step is realisable in ``world_type``.
        A fully padded sequence is vacuously admitted; the caller masks those separately.
    """
    num_assignments = care.shape[0]
    fits = ~(care & (world_type[None, :] ^ val)).any(axis=-1)  # (A,)
    # Two trailing slots: the epsilon marker (a jump, never a demand on the world) and a sink
    # for padding, which never fits.
    fits_ext = jnp.concatenate([fits, jnp.array([True, False])])
    reach_idx = jnp.where(reach < 0, num_assignments + 1, reach)
    avoid_idx = jnp.where(avoid < 0, num_assignments + 1, avoid)
    # Each step's avoid set as a mask over the extended index range, read at the reach indices:
    # linear in A, where comparing the two index rows pairwise is quadratic.
    in_avoid = jnp.put_along_axis(
        jnp.zeros(avoid.shape[:-1] + (num_assignments + 2,), dtype=bool),
        avoid_idx,
        True,
        axis=-1,
        inplace=False,
    )
    excluded = jnp.take_along_axis(in_avoid, reach_idx, axis=-1)
    step_ok = (fits_ext[reach_idx] & ~excluded).any(axis=-1)
    step_padded = reach[..., 0] == -1
    return (step_ok | step_padded).all(axis=-1)
