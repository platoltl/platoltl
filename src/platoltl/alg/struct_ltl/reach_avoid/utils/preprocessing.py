"""Utilities for preprocessing LTL formulas into JaxLDBAs and JaxClauseReachAvoidSequences."""

import jax
import jax.numpy as jnp
import numpy as np

from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.reach_avoid.utils import path_search
from platoltl.alg.common.reach_avoid.utils.preprocessing import (
    _batch_ldbas,
    _ldba_and_sequences,
)
from platoltl.alg.struct_ltl.reach_avoid.boolean_reach_avoid_sequence import (
    BooleanReachAvoidSequence,
)
from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)
from platoltl.environments.environment import Environment
from platoltl.environments.wrappers.wrapper import EnvWrapper
from platoltl.ltl.automata.jax_ldba import JaxLDBA


def preprocess_formulas(
    formulas: list[str],
    env: Environment | EnvWrapper,
    avoid_sets: path_search.AvoidSets = "regressions",
) -> tuple[JaxLDBA, JaxReachAvoidSequence]:
    """Converts a list of formulas into a batched JaxLDBA and batched JaxClauseReachAvoidSequence,
    with a set of sequences for every LDBA state."""

    ldbas, seqs = [], []
    for formula in formulas:
        ldba, batched_seqs = _preprocess_formula(formula, env, avoid_sets)
        ldbas.append(ldba)
        seqs.append(batched_seqs)
    ldba = _batch_ldbas(ldbas)
    batched_seqs = _batch_sequences(seqs)
    return ldba, batched_seqs


def _preprocess_formula(
    formula: str,
    env: Environment | EnvWrapper,
    avoid_sets: path_search.AvoidSets = "regressions",
) -> tuple[JaxLDBA, JaxReachAvoidSequence]:
    """Preprocesses the formula into a JaxLDBA and batched JaxReachAvoidSequence."""

    jldba, state_to_seqs = _ldba_and_sequences(formula, env, avoid_sets)
    state_to_seqs = {
        state: [
            expanded_seq
            for seq in seq_list
            for expanded_seq in BooleanReachAvoidSequence.from_reach_avoid_sequence(
                seq, env
            ).expand_clauses()
        ]
        for state, seq_list in state_to_seqs.items()
    }
    batched_seqs = JaxClauseReachAvoidSequence.from_state_to_seqs(state_to_seqs, env)
    return jldba, batched_seqs


def _batch_sequences(
    seqs: list[JaxClauseReachAvoidSequence],
) -> JaxClauseReachAvoidSequence:
    """Batch multiple JaxClauseReachAvoidSequence into a single one with an added batch
    dimension.

    Pads every leaf up to the elementwise-max shape across ``seqs`` before stacking, so
    formulas that differ on ANY axis batch cleanly. This includes the literal-slot (last)
    axis of the clause arrays, which is now derived per-formula (max literals in any
    clause) rather than fixed at ``num_propositions``; the assignment arrays' last axis is
    constant across formulas, so padding it is a no-op.
    """

    def pad_and_stack(*leaves: jax.Array) -> jax.Array:
        # Assemble on host with numpy; pad/stack of device arrays would trigger a
        # fresh XLA compilation per leaf (hundreds per corpus). Convert once at the end.
        arrays = [np.asarray(x) for x in leaves]
        ndim = arrays[0].ndim
        target = tuple(max(a.shape[d] for a in arrays) for d in range(ndim))
        padded = [
            np.pad(
                a,
                pad_width=[(0, target[d] - a.shape[d]) for d in range(ndim)],
                mode="constant",
                constant_values=-1 if a.dtype == np.int32 else 0,
            )
            for a in arrays
        ]
        return jnp.asarray(np.stack(padded, axis=0))

    return jax.tree.map(pad_and_stack, *seqs)
