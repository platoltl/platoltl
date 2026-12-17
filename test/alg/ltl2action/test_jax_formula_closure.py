from platoltl.alg.ltl2action.closure.jax_formula_closure import JaxFormulaClosureGraph
from platoltl.ltl.progression.ltl_parser import parse


def test_graph_to_jax_exposes_prop_and_op_indices() -> None:
    formula = parse("(a & b)")

    graph = JaxFormulaClosureGraph._graph_to_jax(
        formula,
        propositions=("b", "a"),
        max_nodes=6,
        max_edges=6,
    )

    assert int(graph.op_idx[0]) >= 0
    assert int(graph.prop_idx[0]) == -1

    # Traversal order for (a & b): root, then left var a, then right var b.
    assert int(graph.op_idx[1]) == -1
    assert int(graph.op_idx[2]) == -1
    assert int(graph.prop_idx[1]) == 1
    assert int(graph.prop_idx[2]) == 0

    assert int(graph.prop_idx[3]) == -1
    assert int(graph.op_idx[3]) == -1


def test_graph_to_jax_env_order_proposition_mapping() -> None:
    formula = parse("(a & b)")

    graph = JaxFormulaClosureGraph._graph_to_jax(
        formula,
        propositions=("b", "a"),
        max_nodes=6,
        max_edges=6,
    )

    # Propositions are ordered by env order: b=0, a=1
    assert int(graph.prop_idx[1]) == 1
    assert int(graph.prop_idx[2]) == 0
