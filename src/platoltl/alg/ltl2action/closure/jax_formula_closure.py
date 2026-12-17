from collections.abc import Iterable
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from platoltl.alg.ltl2action.closure.formula_closure import FormulaClosureGraph
from platoltl.alg.ltl2action.closure.utils.formula_processing import replace_implication
from platoltl.environments.environment import Environment
from platoltl.environments.wrappers.wrapper import EnvWrapper
from platoltl.ltl.logic.assignment import Assignment
from platoltl.ltl.progression.ltl_parser import (
    AlwaysNode,
    AndNode,
    EventuallyNode,
    FalseNode,
    LTLNode,
    NotNode,
    OrNode,
    TrueNode,
    UntilNode,
    VarNode,
)


class JaxFormulaGraph(NamedTuple):
    """Jax representation of a formula graph."""

    nodes: jax.Array  # shape: (num_nodes,) int32
    prop_idx: jax.Array  # shape: (num_nodes,) int32, -1 for non-proposition nodes
    op_idx: jax.Array  # shape: (num_nodes,) int32, -1 for proposition nodes
    edges: jax.Array  # shape: (num_edges, 2) int32
    edge_types: jax.Array  # shape: (num_edges,) int32
    node_mask: jax.Array  # shape: (num_nodes,) bool
    edge_mask: jax.Array  # shape: (num_edges,) bool


class JaxFormulaClosureGraph(eqx.Module):
    """Jax representation of a formula closure graph. If batched, uses -1 for padding."""

    num_states: jax.Array  # int32
    initial_state: jax.Array  # int32
    true_state: jax.Array  # int32
    false_state: jax.Array  # int32, -1 if not present
    transitions: jax.Array  # shape: (num_states, num_assignments) -> int32
    graphs: JaxFormulaGraph  # batched formula graphs (num_states, ...)

    def get_next_state(
        self, state: jax.Array, assignment_index: jax.Array
    ) -> jax.Array:
        """Get the next state given the current state and assignment."""
        return self.transitions[state, assignment_index]

    def get_graph(self, state: jax.Array) -> JaxFormulaGraph:
        """Get the formula graph corresponding to a given state."""
        return jax.tree.map(lambda x: x[state], self.graphs)

    @classmethod
    def from_closure_graphs(
        cls,
        closures: list[FormulaClosureGraph],
        env: Environment | EnvWrapper,
    ) -> "JaxFormulaClosureGraph":
        """Convert a list of FormulaClosureGraphs to a batched Jax representation."""

        initial_states = np.zeros(len(closures), dtype=np.int32)
        num_assignments = len(env.assignments)
        assignment_to_index = {
            assignment: idx for idx, assignment in enumerate(env.assignments)
        }
        max_closure_nodes = max(closure.num_nodes for closure in closures)
        transitions = -np.ones(
            (len(closures), max_closure_nodes, num_assignments), dtype=np.int32
        )
        true_states = -np.ones(len(closures), dtype=np.int32)
        false_states = -np.ones(len(closures), dtype=np.int32)
        max_graph_nodes = 0
        max_graph_edges = 0
        for closure in closures:
            for node in closure.nodes.values():
                max_graph_nodes = max(max_graph_nodes, node.formula.num_nodes)
                max_graph_edges = max(max_graph_edges, node.formula.num_edges)
        graphs: list[JaxFormulaGraph] = []

        for i, closure in tqdm(
            enumerate(closures), desc="Converting closures", total=len(closures)
        ):
            if closure.initial_node is None:
                raise ValueError("FormulaClosureGraph not initialized.")

            assert len(set(closure.formula_graphs)) == closure.num_nodes

            formula_to_index = {
                formula: idx for idx, formula in enumerate(closure.formula_graphs)
            }
            initial_states[i] = formula_to_index[closure.initial_node.formula]

            true_state = -1
            false_state = -1
            for node in closure.nodes.values():
                node_idx = formula_to_index[node.formula]
                for assignment, target_node in node.edges.items():
                    assignment_idx = assignment_to_index[assignment]
                    transitions[i, node_idx, assignment_idx] = formula_to_index[
                        target_node.formula
                    ]
                    if isinstance(node.formula, TrueNode):
                        true_state = node_idx
                    elif isinstance(node.formula, FalseNode):
                        false_state = node_idx

            assert true_state >= 0, "True state not found."
            true_states[i] = true_state
            false_states[i] = false_state

            # Graphs
            current_closure_graphs = [None] * len(formula_to_index)
            for node in closure.nodes.values():
                node_idx = formula_to_index[node.formula]
                jax_graph = cls._graph_to_jax(
                    node.formula,
                    env.propositions,
                    max_graph_nodes,
                    max_graph_edges,
                )
                current_closure_graphs[node_idx] = jax_graph  # type: ignore
            assert all(g is not None for g in current_closure_graphs)

            current_jax_graphs = jax.tree.map(
                lambda *xs: jnp.stack(xs), *current_closure_graphs
            )

            # add padding graphs
            pad_size = max_closure_nodes - len(current_closure_graphs)
            current_jax_graphs = jax.tree.map(
                lambda x, pad_size=pad_size: jnp.pad(
                    x,
                    ((0, pad_size),) + ((0, 0),) * (x.ndim - 1),
                    constant_values=0,
                ),
                current_jax_graphs,
            )
            graphs.append(current_jax_graphs)

        batched_graphs = jax.tree.map(lambda *xs: jnp.stack(xs), *graphs)

        return cls(
            num_states=jnp.array(
                [closure.num_nodes for closure in closures], dtype=jnp.int32
            ),
            initial_state=jnp.array(initial_states, dtype=jnp.int32),
            true_state=jnp.array(true_states, dtype=jnp.int32),
            false_state=jnp.array(false_states, dtype=jnp.int32),
            transitions=jnp.array(transitions),
            graphs=batched_graphs,
        )

    @classmethod
    def from_single_closure(
        cls,
        closure: FormulaClosureGraph,
        propositions: Iterable[str],
        assignments: Iterable[Assignment],
        max_closure_states: int,
        max_graph_nodes: int,
        max_graph_edges: int,
    ) -> "JaxFormulaClosureGraph":
        """Convert a single FormulaClosureGraph to a JaxFormulaClosureGraph with
        fixed padding sizes, suitable for stacking across samples."""
        if closure.initial_node is None:
            raise ValueError("FormulaClosureGraph not initialized (call build first).")
        if closure.num_nodes > max_closure_states:
            raise ValueError(
                f"Closure has {closure.num_nodes} states, exceeds "
                f"max_closure_states {max_closure_states}."
            )

        assignment_list = list(assignments)
        num_assignments = len(assignment_list)
        assignment_to_index = {a: idx for idx, a in enumerate(assignment_list)}

        formula_to_index = {
            formula: idx for idx, formula in enumerate(closure.formula_graphs)
        }
        initial_state = formula_to_index[closure.initial_node.formula]

        # Build transition table
        transitions = -np.ones((max_closure_states, num_assignments), dtype=np.int32)
        true_state = -1
        false_state = -1
        for node in closure.nodes.values():
            node_idx = formula_to_index[node.formula]
            for assignment, target_node in node.edges.items():
                a_idx = assignment_to_index[assignment]
                transitions[node_idx, a_idx] = formula_to_index[target_node.formula]
            if isinstance(node.formula, TrueNode):
                true_state = node_idx
            elif isinstance(node.formula, FalseNode):
                false_state = node_idx

        assert true_state >= 0, "True state not found."

        # Build formula graphs for each closure state
        graphs_list: list[JaxFormulaGraph | None] = [None] * len(formula_to_index)
        for node in closure.nodes.values():
            node_idx = formula_to_index[node.formula]
            jax_graph = cls._graph_to_jax(
                node.formula,
                propositions,
                max_graph_nodes,
                max_graph_edges,
            )
            graphs_list[node_idx] = jax_graph
        assert all(g is not None for g in graphs_list)

        stacked_graphs = jax.tree.map(lambda *xs: jnp.stack(xs), *graphs_list)

        # Pad to max_closure_states
        pad_size = max_closure_states - len(graphs_list)
        if pad_size > 0:
            stacked_graphs = jax.tree.map(
                lambda x: jnp.pad(
                    x,
                    ((0, pad_size),) + ((0, 0),) * (x.ndim - 1),
                    constant_values=0,
                ),
                stacked_graphs,
            )

        return cls(
            num_states=jnp.array(closure.num_nodes, dtype=jnp.int32),
            initial_state=jnp.array(initial_state, dtype=jnp.int32),
            true_state=jnp.array(true_state, dtype=jnp.int32),
            false_state=jnp.array(false_state, dtype=jnp.int32),
            transitions=jnp.array(transitions),
            graphs=stacked_graphs,
        )

    @classmethod
    def _graph_to_jax(  # noqa: PLR0915
        cls,
        graph: LTLNode,
        propositions: Iterable[str],
        max_nodes: int,
        max_edges: int,
    ) -> JaxFormulaGraph:
        """Convert a single formula graph to its Jax representation."""
        graph = replace_implication(graph)  # ensure no implications

        nodes = []
        prop_indices = []
        op_indices = []
        edges = []
        edge_types = []

        node_to_type = {
            t: idx
            for idx, t in enumerate(
                [
                    AndNode,
                    OrNode,
                    NotNode,
                    EventuallyNode,
                    AlwaysNode,
                    UntilNode,
                    TrueNode,
                    FalseNode,
                ]
            )
        }
        proposition_order = tuple(propositions)
        prop_to_idx = {p: idx for idx, p in enumerate(proposition_order)}
        prop_to_type = {
            p: idx + len(node_to_type) for idx, p in enumerate(proposition_order)
        }
        edge_to_type = {
            "unary": 0,
            "binary_left": 1,
            "binary_right": 2,
        }
        unary_arity = 1
        binary_arity = 2

        def traverse(node: LTLNode) -> int:
            node_idx = len(nodes)
            if isinstance(node, VarNode):
                assert node.name in prop_to_type, f"Unknown proposition: {node.name}"
                nodes.append(prop_to_type[node.name])
                prop_indices.append(prop_to_idx[node.name])
                op_indices.append(-1)
            else:
                nodes.append(node_to_type[type(node)])  # type: ignore
                prop_indices.append(-1)
                op_indices.append(node_to_type[type(node)])  # type: ignore
            child_indices = []
            for c in node.children:
                child_idx = traverse(c)
                child_indices.append(child_idx)
            for idx in child_indices:
                edges.append((idx, node_idx))  # reverse edge
            if len(child_indices) == binary_arity:
                edge_types.append(edge_to_type["binary_left"])
                edge_types.append(edge_to_type["binary_right"])
            elif len(child_indices) == unary_arity:
                edge_types.append(edge_to_type["unary"])
            return node_idx

        root_idx = traverse(graph)
        assert root_idx == 0
        assert len(edge_types) == len(edges)

        num_nodes = len(nodes)
        num_edges = len(edges)
        if num_nodes > max_nodes:
            raise ValueError(
                f"Graph has {num_nodes} nodes, exceeds max_nodes {max_nodes}."
            )
        if num_edges > max_edges:
            raise ValueError(
                f"Graph has {num_edges} edges, exceeds max_edges {max_edges}."
            )

        # padding
        pad_nodes = max_nodes - num_nodes
        nodes += [-1] * pad_nodes
        prop_indices += [-1] * pad_nodes
        op_indices += [-1] * pad_nodes
        pad_edges = max_edges - num_edges
        edges += [(0, 0)] * pad_edges
        edge_types += [-1] * pad_edges

        node_mask = jnp.array(
            [1] * num_nodes + [0] * (max_nodes - num_nodes),
            dtype=bool,
        )
        edge_mask = jnp.array(
            [1] * num_edges + [0] * (max_edges - num_edges),
            dtype=bool,
        )
        return JaxFormulaGraph(
            nodes=jnp.array(nodes, dtype=jnp.int32),
            prop_idx=jnp.array(prop_indices, dtype=jnp.int32),
            op_idx=jnp.array(op_indices, dtype=jnp.int32),
            edges=jnp.array(edges, dtype=jnp.int32),
            edge_types=jnp.array(edge_types, dtype=jnp.int32),
            node_mask=node_mask,
            edge_mask=edge_mask,
        )
