"""End-to-end sequence invariants of the graph-emitting Boolean samplers.

``test_boolean_graph_sampler`` pins the ``_build_goal`` hooks and the min-DNF eval
converter in isolation. This is the other half: draw many real sequences from both
samplers on a real env and check the properties every sampled goal must have, which is
where a break in the *sampling* path (rather than the materialisation path) shows up.

The two that matter, and are checked in both directions:

  * graph ↔ assignment set agreement. Each step carries both a boolean graph and the
    set of assignments satisfying it; LTL-GNN reads the graph while the env's acceptance
    check reads the set, so a disagreement is a silent train/eval mismatch rather than a
    crash. Every assignment in the set must satisfy the graph *and* every assignment
    outside it must not.
  * the reach-stay shape. ``(EPSILON, avoid) → (reach, ¬reach) → (reach, ¬reach)``,
    with ``repeat_last`` carrying the stay duration. The stay-avoid is derived from the
    reach rather than drawn, so it is the one part of the sequence a vocabulary change
    cannot fix if it drifts.
"""

import jax

from platoltl.alg.common.reach_avoid.graph_reach_avoid_sequence import (
    GraphReachAvoidSequence,
)
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import EPSILON, EpsilonType
from platoltl.alg.common.samplers.boolean_graph_samplers import (
    GraphBooleanReachAvoidSampler,
    GraphBooleanReachStaySampler,
    graph_sequence,
    reach_avoid_buffer_sizes,
    reach_stay_buffer_sizes,
)
from platoltl.alg.common.samplers.utils.formula_cache import FormulaCache
from platoltl.alg.common.samplers.utils.graph_sizing import combine_side_sizes
from platoltl.ltl.logic.boolean_parser import MultiOrNode, NotNode, VarNode
from test.conftest import make_shipped_env

_env, _ = make_shipped_env("RGBZoneEnv")
_alphabet = _env.alphabet
propositions = _alphabet.propositions
assignments = _alphabet.assignments
_max_length = 3
_max_depth = 3

# RGBZoneEnv's own curriculum vocabulary: single zones and their 2-way disjuncts, on both
# sides (its assignment universe is the singletons plus the empty one, so conjunctions are
# unsatisfiable and negations dedup into bare propositions — props and ors[0] is all there
# is). Buffers are sized from it, the same way the curriculum does.
_cache = FormulaCache(propositions, assignments, disj_pure_length=2)
_vocab = [(_cache.props, 0.5), (_cache.disj_pure, 0.5)]
_max_nodes, _max_edges = combine_side_sizes(
    reach_avoid_buffer_sizes(
        _vocab, _vocab, max_length=_max_length, max_depth=_max_depth
    ),
    reach_stay_buffer_sizes(
        _cache.props,
        _vocab,
        max_length=_max_length,
        alphabet=_alphabet,
    ),
)


class _SeqReachAvoidSampler(GraphBooleanReachAvoidSampler):
    """Stops one step short of the Jax form, so the boolean sequence can be inspected."""

    def _build_goal(self, reach_avoid, repeat_last=0):
        return graph_sequence(self, reach_avoid, repeat_last)


class _SeqReachStaySampler(GraphBooleanReachStaySampler):
    """Reach-stay peer of :class:`_SeqReachAvoidSampler`.

    The reach-stay hook takes no ``repeat_last`` — it applies ``num_stay`` and the
    sequence-budget truncation itself, so the override mirrors both.
    """

    def _build_goal(self, reach_avoid):
        return graph_sequence(self, reach_avoid[: self.max_length], self.num_stay)


def _check_graph_matches_assignments(graph, assignment_set):
    """The graph and its assignment set must agree on *every* assignment, both ways."""
    if isinstance(assignment_set, EpsilonType):
        assert graph is EPSILON
        return
    for assignment in assignments:
        satisfied = graph is not None and graph.eval(assignment)
        assert satisfied == (assignment in assignment_set), (
            f"{graph} disagrees with its assignment set on {assignment}"
        )


def test_reach_avoid_sampler_sequences():
    env = _env  # for the min-DNF reconstruction
    sampler = _SeqReachAvoidSampler(
        depth=(1, _max_depth),
        reach_formulas=_vocab,
        avoid_formulas=_vocab,
        avoid_prob=0.5,
        alphabet=_alphabet,
        max_length=_max_length,
        max_nodes=_max_nodes,
        max_edges=_max_edges,
    )
    key = jax.random.key(0)

    seen_disjunctive_reach = False
    for _ in range(50):
        key, subkey = jax.random.split(key)
        seq = sampler.sample(subkey)

        assert len(seq.reach_avoid_graphs) == _max_length
        assert len(seq.reach_avoid) == _max_length

        for i in range(_max_length):
            reach_graph, avoid_graph = seq.reach_avoid_graphs[i]
            reach_assigns, avoid_assigns = seq.reach_avoid[i]

            # Only the vocabulary's shapes, never a FalseNode: "no avoid" is the None graph.
            assert reach_graph is None or isinstance(reach_graph, VarNode | MultiOrNode)
            assert avoid_graph is None or isinstance(avoid_graph, VarNode | MultiOrNode)
            seen_disjunctive_reach |= isinstance(reach_graph, MultiOrNode)

            _check_graph_matches_assignments(reach_graph, reach_assigns)
            _check_graph_matches_assignments(avoid_graph, avoid_assigns)

        # The eval-side converter round-trips the assignment sets back to graphs.
        GraphReachAvoidSequence.from_reach_avoid_sequence(seq, env)

    # The shape LTL-GNN sees at eval but StructLTL never does; a reach vocabulary that
    # silently lost its disjuncts would otherwise pass everything above.
    assert seen_disjunctive_reach


def test_reach_stay_sampler_sequences():
    env = _env
    sampler = _SeqReachStaySampler(
        num_stay=60,
        reach_formulas=_cache.props,
        avoid_formulas=_vocab,
        avoid_prob=0.5,
        alphabet=_alphabet,
        max_length=_max_length,
        max_nodes=_max_nodes,
        max_edges=_max_edges,
    )
    key = jax.random.key(42)

    for _ in range(50):
        key, subkey = jax.random.split(key)
        seq = sampler.sample(subkey)

        assert len(seq.reach_avoid_graphs) == _max_length
        assert len(seq.reach_avoid) == _max_length
        assert seq.repeat_last == sampler.num_stay

        # Step 0: no reach yet, just the initial avoid.
        reach_graph_0, avoid_graph_0 = seq.reach_avoid_graphs[0]
        reach_assigns_0, avoid_assigns_0 = seq.reach_avoid[0]
        assert reach_graph_0 is EPSILON
        assert reach_assigns_0 is EPSILON
        assert avoid_graph_0 is None or isinstance(avoid_graph_0, VarNode | MultiOrNode)
        _check_graph_matches_assignments(avoid_graph_0, avoid_assigns_0)

        # Steps 1+: reach it, then don't leave it. The stay-avoid is the reach's
        # complement, synthesized rather than wrapped, so it is compared by name — the
        # node is a fresh object, not the reach's own (Node has no structural equality).
        for i in range(1, _max_length):
            reach_graph, avoid_graph = seq.reach_avoid_graphs[i]
            reach_assigns, avoid_assigns = seq.reach_avoid[i]

            assert isinstance(reach_graph, VarNode)
            assert isinstance(avoid_graph, NotNode)
            assert str(avoid_graph.operand) == str(reach_graph)

            _check_graph_matches_assignments(reach_graph, reach_assigns)
            _check_graph_matches_assignments(avoid_graph, avoid_assigns)

        GraphReachAvoidSequence.from_reach_avoid_sequence(seq, env)
