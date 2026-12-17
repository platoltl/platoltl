"""The reach-stay stay-avoid a graph sampler trains on is the one eval reconstructs.

Training materialises formulas verbatim; eval rebuilds every formula from its
satisfying-assignment set with ``synthesize_formula`` (minimum-cardinality DNF). For the
vocabulary itself that is harmless, because ``FormulaCache`` already emits minimum-DNF.
The stay-avoid is the one shape built *outside* the vocabulary, and the naive
``NotNode(reach)`` is not DNF for any composite reach — LTL-GNN would then be trained on a
tree it never sees at eval (the worst warehouse case is 9 nodes vs 20, sharing almost no
structure). ``graph_stay_avoid`` synthesizes it instead, and these tests pin that.

Both directions are checked: the *unit* property (the stay-avoid is DNF and identical to
what eval would synthesize from the same assignment set), and the *end-to-end* property
(the graphs a sampled sequence carries at its stay steps survive a round-trip through
``GraphReachAvoidSequence.from_reach_avoid_sequence`` unchanged).
"""

import jax
import pytest

from platoltl.alg.common.reach_avoid.graph_reach_avoid_sequence import (
    GraphReachAvoidSequence,
)
from platoltl.alg.common.samplers.boolean_graph_samplers import (
    GraphBooleanReachStaySampler,
    graph_sequence,
    graph_stay_avoid,
    reach_stay_buffer_sizes,
)
from platoltl.alg.common.samplers.utils.formula_cache import FormulaCache
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import (
    RGBXYWarehouseEnv,
)
from platoltl.environments.rgb_zone_env.rgb_zone_env import RGBZoneEnv
from platoltl.ltl.logic.boolean_parser import (
    AndNode,
    BooleanNode,
    FalseNode,
    MultiAndNode,
    MultiOrNode,
    NotNode,
    OrNode,
    VarNode,
)
from platoltl.ltl.logic.utils import compute_sat, synthesize_formula
from test.conftest import make_shipped_env

_MAX_LENGTH = 3
_NUM_SAMPLES = 64


def _operands(node: BooleanNode) -> list[BooleanNode]:
    return list(node.operands) if hasattr(node, "operands") else [node.left, node.right]


def _is_literal(node: BooleanNode) -> bool:
    return isinstance(node, VarNode) or (
        isinstance(node, NotNode) and isinstance(node.operand, VarNode)
    )


def _is_dnf(node: BooleanNode) -> bool:
    """An OR of ANDs of literals (a bare literal or clause counts)."""
    if _is_literal(node):
        return True
    if isinstance(node, AndNode | MultiAndNode):
        return all(_is_literal(o) for o in _operands(node))
    if isinstance(node, OrNode | MultiOrNode):
        return all(
            _is_literal(o)
            or (
                isinstance(o, AndNode | MultiAndNode)
                and all(_is_literal(x) for x in _operands(o))
            )
            for o in _operands(node)
        )
    return False


def _vocabulary(env) -> list[BooleanNode]:
    """Every shape a graph reach-stay reach vocabulary can draw, widest env settings.

    Warehouse's curriculum is the one that reaches all of them: it feeds the full reach
    vocabulary (props, conjunctions, negated conjunctions *and* disjunctions) into
    ``reach_stay``, which is what made the naive negation a live defect rather than a
    hypothetical one.
    """
    cache = FormulaCache(
        env.propositions, env.assignments, conj_length=3, disj_pure_length=2
    )
    groups = [
        cache.props,
        *cache.ands,
        *cache.and_nots,
        cache.nots,
        cache.disj_pure,
        cache.disj_mixed,
    ]
    return [f for g in groups for f in g]


@pytest.fixture(
    scope="module",
    params=[RGBZoneEnv, RGBXYWarehouseEnv],
    ids=lambda env_cls: env_cls.__name__,
)
def env_and_vocabulary(request):
    env, _ = make_shipped_env(request.param.__name__)
    return env, _vocabulary(env)


def test_stay_avoid_is_dnf_and_matches_eval_synthesis(env_and_vocabulary):
    """The unit property, over the whole vocabulary rather than a sampled subset."""
    env, vocab = env_and_vocabulary
    assignments = env.alphabet.assignments
    possible = frozenset(assignments)

    checked = 0
    for reach in vocab:
        stay = graph_stay_avoid(reach, env.alphabet)
        stay_set = possible - compute_sat(reach, assignments)
        if isinstance(stay, FalseNode):
            # "No avoid", reserved for a reach true everywhere; must really be empty.
            assert not stay_set
            continue

        assert _is_dnf(stay), f"stay-avoid for {reach} is not DNF: {stay}"
        # Semantics: exactly the complement of the reach.
        assert compute_sat(stay, assignments) == stay_set
        # Representation: byte-identical to what eval rebuilds from that same set.
        assert str(stay) == str(
            synthesize_formula(stay_set, possible, env.alphabet.propositions)
        )
        checked += 1

    assert checked > 0


def test_sampled_reach_stay_graphs_survive_the_eval_round_trip(env_and_vocabulary):
    """The end-to-end property: sample real sequences, then rebuild them the way eval
    does and require the stay steps to come back unchanged.

    Only the stay steps are pinned. The reach side is materialised verbatim from the
    vocabulary, where the synthesizer is free to pick a different equal-cardinality
    representative (operand order), which the permutation-equivariant GCN does not see.
    """
    env, vocab = env_and_vocabulary
    max_nodes, max_edges = reach_stay_buffer_sizes(
        vocab,
        vocab,
        max_length=_MAX_LENGTH,
        alphabet=env.alphabet,
    )

    class _SeqSampler(GraphBooleanReachStaySampler):
        """Stops before the Jax form so the boolean graphs can be compared."""

        def _build_goal(self, reach_avoid):
            return graph_sequence(self, reach_avoid[: self.max_length], self.num_stay)

    sampler = _SeqSampler(
        num_stay=10,
        reach_formulas=vocab,
        avoid_formulas=vocab,
        avoid_prob=1.0,
        alphabet=env.alphabet,
        max_length=_MAX_LENGTH,
        max_nodes=max_nodes,
        max_edges=max_edges,
    )

    key = jax.random.key(0)
    for _ in range(_NUM_SAMPLES):
        key, subkey = jax.random.split(key)
        seq = sampler.sample(subkey)
        rebuilt = GraphReachAvoidSequence.from_reach_avoid_sequence(seq, env)

        # Steps 1.. are the stay steps; step 0 carries the drawn initial avoid.
        for i in range(1, _MAX_LENGTH):
            trained = seq.reach_avoid_graphs[i][1]
            from_eval = rebuilt.reach_avoid_graphs[i][1]
            assert str(trained) == str(from_eval), (
                f"stay-avoid at step {i} differs between training and eval: "
                f"{trained} vs {from_eval}"
            )
