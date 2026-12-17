"""Utilities for preprocessing LTL formulas into JaxLDBAs and JaxReachAvoidSequences."""

import jax
import jax.numpy as jnp
import numpy as np

from platoltl.alg.common.reach_avoid.graph_reach_avoid_sequence import (
    GraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    JaxGraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import ReachAvoidSequence
from platoltl.alg.common.reach_avoid.utils import path_search
from platoltl.alg.common.reach_avoid.utils.graph_size import compute_graph_size
from platoltl.alg.common.reach_avoid.world_types import (
    InfeasibleFormulaError,
    drop_infeasible,
    solve,
)
from platoltl.environments.environment import Environment
from platoltl.environments.wrappers.wrapper import EnvWrapper
from platoltl.ltl.automata import ltl2ldba
from platoltl.ltl.automata.jax_ldba import JaxLDBA


def preprocess_formulas(
    formulas: list[str],
    env: Environment | EnvWrapper,
    avoid_sets: path_search.AvoidSets = "regressions",
) -> tuple[JaxLDBA, JaxReachAvoidSequence]:
    """Converts a list of formulas into a batched JaxLDBA and batched JaxReachAvoidSequence,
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
    batched_seqs = JaxReachAvoidSequence.from_state_to_seqs(state_to_seqs, env)
    return jldba, batched_seqs


def preprocess_graph_formulas(
    formulas: list[str],
    env: Environment | EnvWrapper,
    avoid_sets: path_search.AvoidSets = "regressions",
) -> tuple[JaxLDBA, JaxGraphReachAvoidSequence]:
    """Converts a list of formulas into a batched JaxLDBA and batched JaxGraphReachAvoidSequence."""

    ldbas, seqs = [], []
    for formula in formulas:
        ldba, batched_seqs = _preprocess_graph_formula(formula, env, avoid_sets)
        ldbas.append(ldba)
        seqs.append(batched_seqs)
    ldba = _batch_ldbas(ldbas)
    batched_seqs = _batch_graph_sequences(seqs)
    return ldba, batched_seqs


def _preprocess_graph_formula(
    formula: str,
    env: Environment | EnvWrapper,
    avoid_sets: path_search.AvoidSets = "regressions",
) -> tuple[JaxLDBA, JaxGraphReachAvoidSequence]:
    """Preprocesses the formula into a JaxLDBA and batched JaxGraphReachAvoidSequence."""

    jldba, state_to_seqs = _ldba_and_sequences(formula, env, avoid_sets)

    # Convert assignment-based sequences to graph-based sequences
    state_to_graph_seqs = {}
    max_len = 0
    seq_sizes = []  # (reach_nodes, avoid_nodes, reach_edges, avoid_edges, seq_len)
    for state, seq_list in state_to_seqs.items():
        state_to_graph_seqs[state] = []
        for seq in seq_list:
            graph_seq = GraphReachAvoidSequence.from_reach_avoid_sequence(seq, env)
            state_to_graph_seqs[state].append(graph_seq)
            reach_nodes, reach_edges = 0, 0
            avoid_nodes, avoid_edges = 0, 0
            for reach_graph, avoid_graph in graph_seq.reach_avoid_graphs:
                rn, re = compute_graph_size(reach_graph)
                an, ae = compute_graph_size(avoid_graph)
                reach_nodes += rn
                reach_edges += re
                avoid_nodes += an
                avoid_edges += ae
            seq_len = len(graph_seq.reach_avoid_graphs)
            max_len = max(max_len, seq_len)
            seq_sizes.append(
                (reach_nodes, avoid_nodes, reach_edges, avoid_edges, seq_len)
            )

    # Sequences shorter than max_len are padded with 1-node graphs per missing step,
    # so the actual flat buffer size is actual_nodes + (max_len - seq_len).
    max_nodes = 0
    max_edges = 0
    for reach_nodes, avoid_nodes, reach_edges, avoid_edges, seq_len in seq_sizes:
        padding = max_len - seq_len
        max_nodes = max(max_nodes, reach_nodes + padding, avoid_nodes + padding)
        max_edges = max(max_edges, reach_edges, avoid_edges)

    batched_seqs = JaxGraphReachAvoidSequence.from_state_to_seqs(
        state_to_graph_seqs,
        env.propositions,
        env.assignments,
        max(max_nodes, 1),
        max(max_edges, 1),
    )
    return jldba, batched_seqs


def _build_ldba(formula: str, env: Environment | EnvWrapper):
    ldba = ltl2ldba(formula, env.propositions)
    ldba.prune(env.assignments)
    ldba.eliminate_forced_epsilons()
    ldba.complete_sink_state()
    ldba.compute_sccs()
    return ldba


def _ldba_and_sequences(
    formula: str,
    env: Environment | EnvWrapper,
    avoid_sets: path_search.AvoidSets = "regressions",
) -> tuple[JaxLDBA, dict[int, list[ReachAvoidSequence]]]:
    """The LDBA and its reach-avoid sequences, minus the ones no world can realise.

    Every encoding (assignment, graph, clause) starts here, so the world-type drop happens
    once rather than once per backbone. Raises
    :class:`~platoltl.alg.common.reach_avoid.world_types.InfeasibleFormulaError` if nothing
    survives from the initial state.
    """
    ldba = _build_ldba(formula, env)
    state_to_seqs = path_search.compute_sequences(
        ldba, num_loops=2, avoid_sets=avoid_sets
    )
    state_to_seqs = drop_infeasible(
        env.alphabet, state_to_seqs, ldba.initial_state, formula
    )
    return JaxLDBA.from_ldba(ldba, env), state_to_seqs


def formula_world_subcubes(
    formulas: list[str],
    env: Environment | EnvWrapper,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """`(F, S, num_world_bits)` care/val -- the world regions each formula may be evaluated in.

    An evaluation bank drawn free of its formula is unwinnable in most of the worlds it contains
    (`2 ** -k` of them for a k-location fallout chain), so the bank is drawn inside a region the
    formula admits, exactly as a curriculum entry is (`Goal.world_subcube`). What is different
    here is that a formula is *fixed* and re-run for hundreds of episodes: one region for the
    whole bank would evaluate one branch of the formula and call it the formula. So this returns
    one region per sequence the initial state offers -- which for a formula whose branches need
    mutually exclusive types (`test_one_formula_can_need_mutually_exclusive_types`) is the
    difference between measuring the formula and measuring half of it.

    Regions repeat where formulas differ in branch count, since the array is rectangular. That
    changes how often a region is drawn, never which regions exist.

    Rebuilding the LDBA here rather than threading the regions out of `preprocess_formulas` is
    deliberate: it would otherwise have to come back through all four backbone-specific
    preprocessors and every caller of `cfg.alg.preprocess_formulas`, to reach one script. The
    rebuild is cheap -- `ltl2ldba` is disk-cached, so only the path search re-runs.
    """
    per_formula = []
    for formula in formulas:
        jldba, state_to_seqs = _ldba_and_sequences(formula, env)
        cubes = {}
        for seq in state_to_seqs[int(jldba.initial_state)]:
            cube = solve(env.alphabet, seq, rng)
            if cube is None:
                # `drop_infeasible` has already removed these, so this is a broken invariant
                # rather than a formula the user got wrong.
                raise InfeasibleFormulaError(
                    f"`{formula}` kept a sequence no world realises past `drop_infeasible`"
                )
            cubes[tuple(np.concatenate(cube).tolist())] = cube
        per_formula.append(list(cubes.values()))

    width = max(len(cubes) for cubes in per_formula)
    care = np.stack(
        [
            np.stack([c for c, _ in cubes] + [cubes[0][0]] * (width - len(cubes)))
            for cubes in per_formula
        ]
    )
    val = np.stack(
        [
            np.stack([v for _, v in cubes] + [cubes[0][1]] * (width - len(cubes)))
            for cubes in per_formula
        ]
    )
    return care, val


def _batch_graph_sequences(
    seqs: list[JaxGraphReachAvoidSequence],
) -> JaxGraphReachAvoidSequence:
    """Batch multiple JaxGraphReachAvoidSequences into a single JaxGraphReachAvoidSequence."""

    def pad_and_stack_pytree(pytrees: list):
        max_shapes = jax.tree.map(
            lambda *xs: jnp.max(jnp.array([x.shape for x in xs]), axis=0), *pytrees
        )

        def pad_leaf(leaf, max_shape):
            pad_config = tuple(
                (0, max_d - d) for d, max_d in zip(leaf.shape, max_shape, strict=True)
            )
            return jnp.pad(
                leaf, pad_width=pad_config, mode="constant", constant_values=-1
            )

        padded_pytrees = [
            jax.tree.map(pad_leaf, pytree, max_shapes) for pytree in pytrees
        ]
        return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *padded_pytrees)

    batched_reach_graphs = pad_and_stack_pytree([s.reach_graphs for s in seqs])
    batched_avoid_graphs = pad_and_stack_pytree([s.avoid_graphs for s in seqs])

    def pad_and_stack(get_field_fn):
        fields = [get_field_fn(s) for s in seqs]
        max_shape = list(fields[0].shape)
        for field in fields[1:]:
            for i, dim in enumerate(field.shape):
                max_shape[i] = max(max_shape[i], dim)
        padded_fields = []
        for field in fields:
            pad_config = tuple(
                (0, max_d - d) for d, max_d in zip(field.shape, max_shape, strict=True)
            )
            padded_fields.append(
                jnp.pad(
                    field, pad_width=pad_config, mode="constant", constant_values=-1
                )
            )
        return jnp.stack(padded_fields, axis=0)

    return JaxGraphReachAvoidSequence(
        reach=pad_and_stack(lambda s: s.reach),
        avoid=pad_and_stack(lambda s: s.avoid),
        reach_graphs=batched_reach_graphs,
        avoid_graphs=batched_avoid_graphs,
        repeat_last=pad_and_stack(lambda s: s.repeat_last),
        last_index=pad_and_stack(lambda s: s.last_index),
    )


def _batch_ldbas(ldbas: list[JaxLDBA]) -> JaxLDBA:
    """Batch multiple JaxLDBAs into a single JaxLDBA with an added batch dimension."""

    num_states = jnp.array([ldba.num_states for ldba in ldbas], dtype=jnp.int32)
    max_num_states = jnp.max(num_states)
    batch_size = len(ldbas)
    num_assignments = ldbas[0].transitions.shape[1] - 1

    transitions = -jnp.ones(
        (batch_size, max_num_states, num_assignments + 1), dtype=jnp.int32
    )
    accepting = jnp.zeros((batch_size, max_num_states, num_assignments), dtype=bool)
    sink_states = jnp.zeros((batch_size, max_num_states), dtype=bool)
    initial_states = jnp.zeros((batch_size,), dtype=jnp.int32)

    for i, ldba in enumerate(ldbas):
        transitions = transitions.at[i, : ldba.num_states, :].set(ldba.transitions)
        accepting = accepting.at[i, : ldba.num_states, :].set(ldba.accepting)
        sink_states = sink_states.at[i, : ldba.num_states].set(ldba.sink_states)
        initial_states = initial_states.at[i].set(ldba.initial_state)

    return JaxLDBA(
        num_states=num_states,
        initial_state=initial_states,
        transitions=transitions,
        accepting=accepting,
        sink_states=sink_states,
        finite=jnp.array([ldba.finite for ldba in ldbas]),
    )


def _batch_sequences(
    seqs: list[JaxReachAvoidSequence],
) -> JaxReachAvoidSequence:
    """Batch multiple JaxReachAvoidSequences into a single JaxReachAvoidSequence with an added batch dimension.

    Args:
        seqs: List of JaxReachAvoidSequence to batch. Shape: (num_states, num_seqs, max_length, num_assignments)

    Returns:
        JaxReachAvoidSequence: Batched sequence. Shape: (batch_size, max_num_states, max_num_seqs, max_length, num_assignments)
    """
    max_num_states = max(seq.reach.shape[0] for seq in seqs)
    max_num_seqs = max(seq.reach.shape[1] for seq in seqs)
    max_length = max(seq.reach.shape[2] for seq in seqs)

    def pad_leaf(x):
        # Calculate padding
        pad_axis0 = max(0, max_num_states - x.shape[0])
        pad_axis1 = max(0, max_num_seqs - x.shape[1])

        pad_config = (
            (0, pad_axis0),  # Axis 0 (states)
            (0, pad_axis1),  # Axis 1 (seqs)
        )

        if x.ndim > 2:  # noqa: PLR2004
            pad_axis2 = max(0, max_length - x.shape[2])
            pad_config += ((0, pad_axis2),)  # Axis 2 (length)

        pad_config += ((0, 0),) * (x.ndim - len(pad_config))

        return jnp.pad(x, pad_width=pad_config, mode="constant", constant_values=-1)

    seqs = jax.tree.map(pad_leaf, seqs)
    return jax.tree.map(
        lambda *xs: jnp.stack(xs, axis=0),
        *seqs,
    )
