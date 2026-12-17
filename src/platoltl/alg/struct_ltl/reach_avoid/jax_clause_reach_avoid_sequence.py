from collections.abc import Sequence
from dataclasses import replace
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from platoltl.alg.common.reach_avoid import clause_robustness as clause_robustness_ops
from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EpsilonType
from platoltl.alg.struct_ltl.reach_avoid.boolean_reach_avoid_sequence import (
    BooleanReachAvoidSequence,
)
from platoltl.environments.environment import Environment
from platoltl.environments.wrappers.wrapper import EnvWrapper
from platoltl.ltl.logic.assignment import Assignment


def _max_clause_literals(seqs: Sequence[BooleanReachAvoidSequence]) -> int:
    """Max literal count over every reach/avoid clause in ``seqs``.

    This is the tight size for the literal-slot (last) axis of the clause arrays.
    Floored at 1 so an epsilon reach clause (which occupies slot 0) always fits.
    ``reach``/``avoid`` may be ``None`` (absent) in path-search-derived sequences.
    """
    width = 1
    for seq in seqs:
        for reach, avoid in seq.clauses:
            if reach is not None and not isinstance(reach, EpsilonType):
                clause = reach[0]
                width = max(width, len(clause.neg) + len(clause.pos))
            if avoid is not None:
                for clause in avoid:
                    width = max(width, len(clause.neg) + len(clause.pos))
    return width


def _epsilon_markers(
    propositions: Sequence[str], assignments: Sequence[Assignment]
) -> tuple[int, int]:
    """The epsilon marker for each of the two index spaces this class stores.

    An epsilon step is a jump inside the automaton, so it has no atom to point at and is
    instead marked by the one-past-the-end index of whichever vocabulary the array indexes.
    There are TWO such vocabularies here -- ``reach``/``avoid`` hold assignment indices,
    ``reach_clauses``/``avoid_clauses`` hold proposition indices -- so there are two markers,
    and they differ (``len(assignments) >= len(propositions) + 1`` always, since the
    assignments include the empty one plus every singleton).

    Returns ``(assignment-space marker, proposition-space marker)``. Both are returned
    together, and named, because a single ``epsilon_idx`` local used to serve both arrays:
    the clause arrays were written with the ASSIGNMENT marker, which the model reads as
    "the last proposition, positively" -- silently aliasing every epsilon step onto a real
    literal. Ask for the pair and the wrong one cannot be picked up by accident.
    """
    return len(assignments), len(propositions)


def _resolve_max_literals(
    max_literals: int | None, seqs: Sequence[BooleanReachAvoidSequence]
) -> int:
    """Resolve the literal-slot width: derive the tight value when unset, else
    validate the caller-pinned value covers every clause (fail loudly, never
    silently truncate a real clause)."""
    derived = _max_clause_literals(seqs)
    if max_literals is None:
        return derived
    if max_literals < derived:
        raise ValueError(
            f"max_literals={max_literals} is too small: a clause has {derived} literals."
        )
    return max_literals


class JaxClauseReachAvoidSequence(JaxReachAvoidSequence):
    """Jax representation of a reach-avoid sequence with assignments and clauses."""

    # reach: only single clause, whereas avoid can be multiple clauses.
    # Last axis is the literal-slot width (max literals in any clause), NOT the
    # proposition vocabulary — slots store proposition indices in [0, num_propositions),
    # `num_propositions` for an epsilon jump (reach only, slot 0), or -1 for padding.
    # `reach`/`avoid` index the ASSIGNMENTS instead and mark epsilon at `len(assignments)`:
    # two index spaces, two markers, both from `_epsilon_markers`.
    reach_clauses: jax.Array  # shape: (max_length, max_literals)
    reach_negatives: jax.Array  # shape: (max_length, max_literals), bool
    avoid_clauses: jax.Array  # shape: (max_length, max_clauses, max_literals)
    avoid_negatives: jax.Array  # shape: (max_length, max_clauses, max_literals)
    num_avoid_clauses: jax.Array  # shape: (max_length,)
    # number of avoid clauses at each step, needed for proper padding

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    @override
    def advance(self) -> "JaxClauseReachAvoidSequence":
        """Advance the reach-avoid sequence by one step. Returns a new sequence."""

        is_last_step = self.depth == 1
        should_repeat = jnp.logical_and(
            is_last_step, self.last_index + 1 < self.repeat_last
        )

        def _repeat_step():
            return replace(self, last_index=self.last_index + 1)

        def _advance_step():
            # Advance assignment arrays one step
            new_reach = jnp.roll(self.reach, -1, axis=0)
            new_avoid = jnp.roll(self.avoid, -1, axis=0)

            # Pad the last row with -1s
            new_reach = new_reach.at[-1, :].set(-1)
            new_avoid = new_avoid.at[-1, :].set(-1)

            # Advance clause arrays one step
            new_reach_clauses = jnp.roll(self.reach_clauses, -1, axis=0)
            new_reach_negatives = jnp.roll(self.reach_negatives, -1, axis=0)
            new_avoid_clauses = jnp.roll(self.avoid_clauses, -1, axis=0)
            new_avoid_negatives = jnp.roll(self.avoid_negatives, -1, axis=0)

            # Pad the last row with -1s and Falses
            new_reach_clauses = new_reach_clauses.at[-1, :].set(-1)
            new_reach_negatives = new_reach_negatives.at[-1, :].set(False)
            new_avoid_clauses = new_avoid_clauses.at[-1, :, :].set(-1)
            new_avoid_negatives = new_avoid_negatives.at[-1, :, :].set(False)

            # Advance num_avoid_clauses
            new_num_avoid_clauses = jnp.roll(self.num_avoid_clauses, -1, axis=0)
            new_num_avoid_clauses = new_num_avoid_clauses.at[-1].set(0)

            return JaxClauseReachAvoidSequence(
                reach=new_reach,
                avoid=new_avoid,
                reach_clauses=new_reach_clauses,
                reach_negatives=new_reach_negatives,
                avoid_clauses=new_avoid_clauses,
                avoid_negatives=new_avoid_negatives,
                num_avoid_clauses=new_num_avoid_clauses,
                repeat_last=self.repeat_last,
                last_index=jnp.zeros_like(self.last_index),
            )

        return jax.lax.cond(
            jnp.all(should_repeat),
            _repeat_step,
            _advance_step,
        )

    # Delegates to the shared operators so every backbone shapes with the same semantics; the
    # contract docstrings live in `clause_robustness`.
    @staticmethod
    def _smooth_and(signed: jax.Array, smoothing: float) -> jax.Array:
        return clause_robustness_ops.smooth_and(signed, smoothing)

    @staticmethod
    def _smooth_or(clause_vals: jax.Array, smoothing: float) -> jax.Array:
        return clause_robustness_ops.smooth_or(clause_vals, smoothing)

    def _clause_robustness(
        self,
        idx_row: jax.Array,
        neg_row: jax.Array,
        rho: jax.Array,
        smoothing: float,
        persistent: jax.Array | None = None,
        split: float = 0.5,
    ) -> jax.Array:
        """Robustness of one clause; see `clause_robustness.clause_robustness`."""
        return clause_robustness_ops.clause_robustness(
            idx_row, neg_row, rho, smoothing, persistent, split
        )

    @override
    def reach_robustness(
        self,
        rho: jax.Array,
        conj_smoothing: float = 0.0,
        disj_smoothing: float = 0.0,
        persistent: jax.Array | None = None,
        persistence_split: float = 0.5,
    ) -> jax.Array:
        """Robustness of the current step's single reach clause.

        An epsilon step demands nothing of the environment -- it is a jump inside the automaton --
        so it reads the step after it. Shaping through an epsilon toward its own marker would point
        the agent at no atom at all.
        """
        current = self._clause_robustness(
            self.reach_clauses[0],
            self.reach_negatives[0],
            rho,
            conj_smoothing,
            persistent,
            persistence_split,
        )
        after_epsilon = self._clause_robustness(
            self.reach_clauses[1],
            self.reach_negatives[1],
            rho,
            conj_smoothing,
            persistent,
            persistence_split,
        )
        is_epsilon = self.reach_clauses[0, 0] >= rho.shape[0]
        return jnp.where(is_epsilon, after_epsilon, current)

    @override
    def avoid_robustness(
        self,
        rho: jax.Array,
        conj_smoothing: float = 0.0,
        disj_smoothing: float = 0.0,
        persistent: jax.Array | None = None,
        persistence_split: float = 0.5,
    ) -> jax.Array:
        """Robustness of the current step's avoid DNF: a disjunction over hazard clauses.

        Padding clauses take ``-1``, the identity of a bounded disjunction, so a step with fewer
        hazards than the array is wide -- or none at all -- reads as maximally safe.

        Gating is a property of the conjunction, so it applies to a hazard clause exactly as to a
        reach clause and the disjunction simply aggregates whatever the clauses report. Anything
        else would leave the two potentials built from different operators.
        """
        clause_vals = jax.vmap(
            lambda idx, neg: self._clause_robustness(
                idx, neg, rho, conj_smoothing, persistent, persistence_split
            )
        )(self.avoid_clauses[0], self.avoid_negatives[0])
        active = jnp.arange(clause_vals.shape[0]) < self.num_avoid_clauses[0]
        return self._smooth_or(jnp.where(active, clause_vals, -1.0), disj_smoothing)

    @classmethod
    def from_reach_avoid_seqs(
        cls,
        seqs: list[BooleanReachAvoidSequence],
        env: Environment | EnvWrapper,
        max_clauses: int | None = None,
        max_length: int | None = None,
        max_literals: int | None = None,
    ) -> "JaxClauseReachAvoidSequence":
        """Converts a list of BooleanReachAvoidSequences into a batched Jax representation."""
        max_length = max_length or max(len(seq.reach_avoid) for seq in seqs)
        max_clauses = max_clauses or max(
            len(avoid) for seq in seqs for _, avoid in seq.clauses
        )
        max_literals = _resolve_max_literals(max_literals, seqs)

        # --- Assignments ---
        assignments = env.assignments
        propositions = env.propositions
        assignment_map = {name: i for i, name in enumerate(assignments)}
        epsilon_assign_idx, epsilon_prop_idx = _epsilon_markers(
            propositions, assignments
        )
        reach_assign = -np.ones(
            (len(seqs), max_length, len(assignments)), dtype=np.int32
        )
        avoid_assign = -np.ones_like(reach_assign)

        # --- Clauses ---
        prop_map = {name: i for i, name in enumerate(propositions)}
        reach_clauses = -np.ones((len(seqs), max_length, max_literals), dtype=np.int32)
        reach_negatives = np.zeros_like(reach_clauses, dtype=bool)
        avoid_clauses = -np.ones(
            (len(seqs), max_length, max_clauses, max_literals),
            dtype=np.int32,
        )
        avoid_negatives = np.zeros_like(avoid_clauses, dtype=bool)
        num_avoid_clauses = np.zeros((len(seqs), max_length), dtype=np.int32)

        # --- Other ---
        repeat_last = np.ones((len(seqs),), dtype=np.int32)

        # --- Fill arrays ---
        for seq_idx, seq in enumerate(seqs):
            repeat_last[seq_idx] = seq.repeat_last
            for ra_idx, (r, a) in enumerate(seq.reach_avoid):
                if isinstance(r, EpsilonType):
                    reach_assign[seq_idx, ra_idx, 0] = epsilon_assign_idx
                else:
                    for j, assign in enumerate(r):
                        reach_assign[seq_idx, ra_idx, j] = assignment_map[assign]
                for j, assign in enumerate(a):
                    avoid_assign[seq_idx, ra_idx, j] = assignment_map[assign]

            for i, (reach, avoid) in enumerate(seq.clauses):
                # Reach clauses
                if isinstance(reach, EpsilonType):
                    reach_clauses[seq_idx, i, 0] = epsilon_prop_idx
                else:
                    if len(reach) != 1:
                        raise ValueError(
                            "Reach clauses must contain exactly one clause. "
                            f"Got {len(reach)} clauses."
                        )
                    clause = reach[0]
                    for j, atom in enumerate(list(clause.neg) + list(clause.pos)):
                        reach_clauses[seq_idx, i, j] = prop_map[atom]
                    reach_negatives[seq_idx, i, : len(clause.neg)] = True

                # Avoid clauses
                for c_idx, clause in enumerate(avoid):
                    for j, atom in enumerate(list(clause.neg) + list(clause.pos)):
                        avoid_clauses[seq_idx, i, c_idx, j] = prop_map[atom]
                    avoid_negatives[seq_idx, i, c_idx, : len(clause.neg)] = True
                num_avoid_clauses[seq_idx, i] = len(avoid)

        return cls(
            reach=jnp.array(reach_assign),
            avoid=jnp.array(avoid_assign),
            reach_clauses=jnp.array(reach_clauses),
            reach_negatives=jnp.array(reach_negatives),
            avoid_clauses=jnp.array(avoid_clauses),
            avoid_negatives=jnp.array(avoid_negatives),
            num_avoid_clauses=jnp.array(num_avoid_clauses),
            repeat_last=jnp.array(repeat_last),
            last_index=jnp.zeros_like(repeat_last),
        )

    @classmethod
    def from_seq(
        cls,
        seq: BooleanReachAvoidSequence,
        propositions: Sequence[str],
        assignments: Sequence[Assignment],
        max_clauses: int | None = None,
        max_length: int | None = None,
        max_literals: int | None = None,
    ) -> "JaxClauseReachAvoidSequence":
        """Converts a single BooleanReachAvoidSequence into an unbatched Jax representation."""
        seq_len = len(seq.reach_avoid)
        arr_len = max_length if max_length is not None else seq_len
        max_clauses = max_clauses or max(
            (len(avoid) for _, avoid in seq.clauses), default=1
        )
        max_literals = _resolve_max_literals(max_literals, [seq])

        assignment_map = {name: i for i, name in enumerate(assignments)}
        prop_map = {name: i for i, name in enumerate(propositions)}
        epsilon_assign_idx, epsilon_prop_idx = _epsilon_markers(
            propositions, assignments
        )

        reach_assign = -np.ones((arr_len, len(assignments)), dtype=np.int32)
        avoid_assign = -np.ones_like(reach_assign)
        reach_cls = -np.ones((arr_len, max_literals), dtype=np.int32)
        reach_neg = np.zeros_like(reach_cls, dtype=bool)
        avoid_cls = -np.ones((arr_len, max_clauses, max_literals), dtype=np.int32)
        avoid_neg = np.zeros_like(avoid_cls, dtype=bool)
        num_avoid = np.zeros((arr_len,), dtype=np.int32)

        for ra_idx, (r, a) in enumerate(seq.reach_avoid):
            if isinstance(r, EpsilonType):
                reach_assign[ra_idx, 0] = epsilon_assign_idx
            else:
                for j, assign in enumerate(r):
                    reach_assign[ra_idx, j] = assignment_map[assign]
            for j, assign in enumerate(a):
                avoid_assign[ra_idx, j] = assignment_map[assign]

        for i, (reach, avoid) in enumerate(seq.clauses):
            if isinstance(reach, EpsilonType):
                reach_cls[i, 0] = epsilon_prop_idx
            else:
                if len(reach) != 1:
                    raise ValueError(
                        "Reach clauses must contain exactly one clause. "
                        f"Got {len(reach)} clauses."
                    )
                clause = reach[0]
                for j, atom in enumerate(list(clause.neg) + list(clause.pos)):
                    reach_cls[i, j] = prop_map[atom]
                reach_neg[i, : len(clause.neg)] = True

            for c_idx, clause in enumerate(avoid):
                for j, atom in enumerate(list(clause.neg) + list(clause.pos)):
                    avoid_cls[i, c_idx, j] = prop_map[atom]
                avoid_neg[i, c_idx, : len(clause.neg)] = True
            num_avoid[i] = len(avoid)

        return cls(
            reach=jnp.array(reach_assign),
            avoid=jnp.array(avoid_assign),
            reach_clauses=jnp.array(reach_cls),
            reach_negatives=jnp.array(reach_neg),
            avoid_clauses=jnp.array(avoid_cls),
            avoid_negatives=jnp.array(avoid_neg),
            num_avoid_clauses=jnp.array(num_avoid),
            repeat_last=jnp.array(seq.repeat_last, dtype=jnp.int32),
            last_index=jnp.array(0, dtype=jnp.int32),
        )

    @classmethod
    def from_state_to_seqs(
        cls,
        state_to_seqs: dict[int, list[BooleanReachAvoidSequence]],
        env: Environment | EnvWrapper,
    ) -> "JaxClauseReachAvoidSequence":
        """Converts a mapping from LDBA states to lists of ReachAvoidSequences into a
        batched Jax reach-avoid sequence."""

        assignments = env.assignments
        n_assign = len(assignments)
        assignment_index = {a: i for i, a in enumerate(assignments)}
        epsilon_assign_idx, epsilon_prop_idx = _epsilon_markers(
            env.propositions, assignments
        )

        max_seqs = max(len(seqs) for seqs in state_to_seqs.values())
        max_length = max(
            len(seq.reach_avoid) for seqs in state_to_seqs.values() for seq in seqs
        )
        num_states = len(state_to_seqs)
        repeat_last = np.ones((num_states, max_seqs), dtype=np.int32)
        reach_np = -np.ones(
            (num_states, max_seqs, max_length, n_assign),
            dtype=np.int32,
        )
        avoid_np = -np.ones_like(reach_np)
        for state, seqs in state_to_seqs.items():
            for seq_idx, seq in enumerate(seqs):
                repeat_last[state, seq_idx] = seq.repeat_last
                for i, (r, a) in enumerate(seq.reach_avoid):
                    if isinstance(r, EpsilonType):
                        reach_np[state, seq_idx, i, 0] = epsilon_assign_idx
                    else:
                        for j, assignment in enumerate(r):
                            reach_np[state, seq_idx, i, j] = assignment_index[
                                assignment
                            ]
                    for j, assignment in enumerate(a):
                        avoid_np[state, seq_idx, i, j] = assignment_index[assignment]

        prop_map = {name: i for i, name in enumerate(env.propositions)}
        max_literals = _max_clause_literals(
            [seq for seqs in state_to_seqs.values() for seq in seqs]
        )
        reach_clauses = -np.ones(
            (num_states, max_seqs, max_length, max_literals), dtype=np.int32
        )
        reach_negatives = np.zeros_like(reach_clauses, dtype=bool)
        max_clauses = max(
            len(avoid)
            for seqs in state_to_seqs.values()
            for seq in seqs
            for _, avoid in seq.clauses
            if avoid is not None
        )
        max_clauses = max(1, max_clauses)
        avoid_clauses = -np.ones(
            (num_states, max_seqs, max_length, max_clauses, max_literals),
            dtype=np.int32,
        )
        avoid_negatives = np.zeros_like(avoid_clauses, dtype=bool)
        num_avoid_clauses = np.zeros(
            (num_states, max_seqs, max_length),
            dtype=np.int32,
        )
        for state, seqs in state_to_seqs.items():
            for seq_idx, seq in enumerate(seqs):
                for i, (reach, avoid) in enumerate(seq.clauses):
                    if reach is not None:
                        if isinstance(reach, EpsilonType):
                            reach_clauses[state, seq_idx, i, 0] = epsilon_prop_idx
                            continue
                        if len(reach) != 1:
                            raise ValueError(
                                "Reach clauses must contain exactly one clause. "
                                f"Got {len(reach)} clauses."
                            )
                        clause = reach[0]
                        for j, atom in enumerate(list(clause.neg) + list(clause.pos)):
                            reach_clauses[state, seq_idx, i, j] = prop_map[atom]
                        reach_negatives[state, seq_idx, i, : len(clause.neg)] = True

                    if avoid is not None:
                        for c_idx, clause in enumerate(avoid):
                            for j, atom in enumerate(
                                list(clause.neg) + list(clause.pos)
                            ):
                                avoid_clauses[state, seq_idx, i, c_idx, j] = prop_map[
                                    atom
                                ]
                            avoid_negatives[
                                state, seq_idx, i, c_idx, : len(clause.neg)
                            ] = True
                        num_avoid_clauses[state, seq_idx, i] = len(avoid)

        return cls(
            reach=jnp.array(reach_np),
            avoid=jnp.array(avoid_np),
            reach_clauses=jnp.array(reach_clauses),
            reach_negatives=jnp.array(reach_negatives),
            avoid_clauses=jnp.array(avoid_clauses),
            avoid_negatives=jnp.array(avoid_negatives),
            num_avoid_clauses=jnp.array(num_avoid_clauses),
            repeat_last=jnp.array(repeat_last),
            last_index=jnp.zeros_like(repeat_last),
        )
