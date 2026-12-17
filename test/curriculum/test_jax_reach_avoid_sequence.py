from typing import override

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt

from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.reach_avoid.reach_avoid_sequence import (
    EPSILON,
    ReachAvoidSequence,
)
from platoltl.environments.environment import Environment
from platoltl.environments.predicates import Alphabet, Domain, PredicateSpec
from platoltl.ltl.logic.assignment import Assignment


def make_set(*assignments: set[str]) -> frozenset[Assignment]:
    return frozenset(Assignment(frozenset(a)) for a in assignments)


# Sentinel for the epsilon marker, which the encoding writes as `len(assignments)`.
_EPSILON_ROW = "EPSILON"


def _row(*assignments):
    """One encoded row: the given assignment sets' indices, then `-1` padding."""
    out = [-1] * len(_MOCK_ALPHABET.assignments)
    for j, a in enumerate(assignments):
        out[j] = (
            len(_MOCK_ALPHABET.assignments)
            if a == _EPSILON_ROW
            else _MOCK_ALPHABET.assignment_index(Assignment(frozenset(a)))
        )
    return out


# Four propositions over one predicate. The names come from the alphabet, which is the only thing
# that names propositions -- a caller cannot hand its own set to an environment.
_MOCK_SPEC = PredicateSpec(
    "color",
    (Domain("rgb", dim=3, low=0.0, high=1.0, tol=0.25, margin=0.0, keepout=0.7),),
    cap=2,
)
_MOCK_ALPHABET = Alphabet([_MOCK_SPEC], {"color": 4})
RED, GREEN, PURPLE, YELLOW = _MOCK_ALPHABET.propositions


class MockEnv(Environment):
    def __init__(self):
        super().__init__(None, _MOCK_ALPHABET)

    @staticmethod
    @override
    def predicate_specs(params):
        return (_MOCK_SPEC,)

    # No `assignments` override: a hand-written list is the second-derivation hazard
    # `Environment.assignments` warns about, where an assignment the env can emit but the list
    # omits maps to index 0 silently. The expectations below name assignment *sets* and look their
    # positions up in the alphabet instead of restating the enumeration.

    def _sample_reset(self):
        pass

    def _cheap_reset(self):
        pass

    def _step(self):
        pass

    def _compute_obs(self):
        pass

    def compute_propositions(self):
        pass

    def compute_robustness(self):
        pass

    def _observation_space(self):
        pass

    def _action_space(self):
        pass

    def get_renderer(self):
        pass


def test_from_state_to_seq():
    mock_env = MockEnv()
    ras = ReachAvoidSequence(
        reach_avoid=[
            (make_set({GREEN}, {RED}), frozenset()),
            (make_set({PURPLE}), make_set({GREEN}, {YELLOW})),
            (make_set({YELLOW, RED}, {RED}), make_set({YELLOW})),
            (EPSILON, make_set({YELLOW})),
            (
                make_set({GREEN}),
                make_set({RED}, {PURPLE}, {YELLOW}, {RED, YELLOW}, set()),
            ),
        ]
    )
    state_to_seq = {0: [ras]}
    jax_ras = JaxReachAvoidSequence.from_state_to_seqs(state_to_seq, mock_env)
    # remove batch dimension
    jax_ras = jax.tree.map(lambda x: x[0, 0], jax_ras)

    expected_reach = jnp.array(
        [
            _row({GREEN}, {RED}),
            _row({PURPLE}),
            _row({YELLOW, RED}, {RED}),
            _row(_EPSILON_ROW),
            _row({GREEN}),
        ],
        dtype=jnp.int32,
    )

    expected_avoid = jnp.array(
        [
            _row(),
            _row({GREEN}, {YELLOW}),
            _row({YELLOW}),
            _row({YELLOW}),
            _row({RED}, {PURPLE}, {YELLOW}, {RED, YELLOW}, set()),
        ],
        dtype=jnp.int32,
    )

    expected_jax_ras = JaxReachAvoidSequence(expected_reach, expected_avoid)
    assert_ragged_set_equal(jax_ras.reach, expected_jax_ras.reach)
    assert_ragged_set_equal(jax_ras.avoid, expected_jax_ras.avoid)


def assert_ragged_set_equal(actual, expected, pad_val=-1):
    """
    Asserts that two dense arrays representing ragged sets are equal.

    This checks two things:
    1. The padding structure (locations of pad_val) is identical.
    2. The non-padded elements in each row are the same,
       ignoring their order.
    """
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)

    npt.assert_equal(
        actual_np.shape, expected_np.shape, "Arrays must have the same shape."
    )

    actual_mask = actual_np != pad_val
    expected_mask = expected_np != pad_val
    npt.assert_array_equal(
        actual_mask, expected_mask, "Padding structure (mask) must be identical."
    )

    # 3. Check that the non-padded elements in each row are a
    #    set-equivalent match (by sorting them)
    for i in range(actual_np.shape[0]):
        # Extract only the valid (non-padded) elements from this row
        actual_valid = actual_np[i][actual_mask[i]]
        expected_valid = expected_np[i][expected_mask[i]]

        # Sort the valid elements to make the comparison order-invariant
        npt.assert_array_equal(
            np.sort(actual_valid),
            np.sort(expected_valid),
            f"Row {i} non-padded elements do not match (order-invariant): {actual_np[i]} vs {expected_np[i]}",
        )
