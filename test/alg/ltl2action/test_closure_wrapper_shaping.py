"""Potential-based shaping in the formula-closure wrapper.

The soundness properties mirror `test/curriculum/test_wrapper_shaping.py` -- telescoping,
the avoid term's sign, terminal zeroing -- plus the two things specific to this wrapper:
the candidate potentials agree with the sequence wrappers' operators, and the committed
candidate is re-selected only on a closure-state change.
"""

import jax
import jax.numpy as jnp
import pytest

from platoltl.alg.ltl2action.closure.goal import FormulaClosureGoal
from platoltl.alg.ltl2action.wrappers.pred_inst_curriculum_wrapper import (
    FormulaClosureCurriculumState,
    PredInstFormulaClosureCurriculumWrapper,
)
from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)
from platoltl.environments.environment import Environment
from test.conftest import declare_new_env_class_traced, make_shipped_env

REACH_PROP = 0
AVOID_PROP = 1

import equinox as eqx


@pytest.fixture(scope="module")
def env_and_params():
    declare_new_env_class_traced(Environment.reset)
    declare_new_env_class_traced(Environment.sample_reset)
    return make_shipped_env("PosesEnv")


def _goal(env_state) -> FormulaClosureGoal:
    """Two closure states: state 0 with candidates (reach 0 avoid 1) and (reach 1, no avoid);
    state 1 terminal (no candidates). The closure itself is never read by `_shape`."""
    return FormulaClosureGoal(
        pred_inst_params=env_state.pred_inst_params,
        closure=None,
        closure_state=jnp.zeros((), dtype=jnp.int32),
        graph=None,
        cand_reach=jnp.array(
            [[[REACH_PROP], [AVOID_PROP]], [[-1], [-1]]], dtype=jnp.int32
        ),
        cand_avoid=jnp.array(
            [[[[AVOID_PROP]], [[-1]]], [[[-1]], [[-1]]]], dtype=jnp.int32
        ),
    )


def _wrapper(env, **shaping):
    # The curriculum is only read by `reset`, which these tests do not exercise: they drive the
    # shaping term directly, off states placed where the potentials are known.
    return PredInstFormulaClosureCurriculumWrapper(
        env, curriculum=None, pooled_window=1, shaping_enabled=True, **shaping
    )


def _state(env, env_state, selected=0) -> FormulaClosureCurriculumState:
    n = len(env.alphabet.predicates)
    return FormulaClosureCurriculumState(
        state=env_state,
        goal=_goal(env_state),
        curriculum_stage=jnp.zeros((), dtype=jnp.int32),
        adopted_stage=jnp.zeros((), dtype=jnp.int32),
        curriculum_frontier=jnp.zeros((), dtype=jnp.int32),
        final_stage_passes=jnp.zeros((), dtype=jnp.int32),
        last_returns=jnp.zeros((1,)),
        last_raw_returns=jnp.zeros((1,)),
        returns_index=jnp.zeros((), dtype=jnp.int32),
        current_stage_episodes=jnp.zeros((), dtype=jnp.int32),
        contributed_at_frontier=jnp.zeros((), dtype=jnp.bool),
        episode_reward_so_far=jnp.zeros(()),
        episode_sparse_reward_so_far=jnp.zeros(()),
        kappa=jnp.ones((n,)),
        g_tilde=jnp.ones((n,)),
        g_tilde_set=jnp.zeros((n,), dtype=jnp.bool),
        selected_candidate=jnp.asarray(selected, dtype=jnp.int32),
    )


def _at(env_state, position):
    """Body 0 at `position`; the shipped params have only the one body."""
    return eqx.tree_at(
        lambda s: s.positions,
        env_state,
        env_state.positions.at[0].set(jnp.asarray(position)),
    )


def _path(env, params, num_steps=8):
    """States walking from the avoid instance towards the reach instance."""
    env_state, _ = env.reset(jax.random.key(0), None, params)
    targets = env_state.pred_inst_params.pos.pos_0
    start, end = targets[AVOID_PROP], targets[REACH_PROP]
    return [
        _at(env_state, start + (end - start) * t)
        for t in jnp.linspace(0.0, 1.0, num_steps + 1)
    ]


def _shaping(
    wrapper,
    env,
    params,
    old,
    new,
    *,
    q_new=0,
    is_true=False,
    is_false=False,
    env_terminated=False,
    selected=0,
):
    """The shaping term alone: `_shape` applied to a zero sparse reward."""
    shaped, _, _, _ = wrapper._shape(
        jnp.zeros(()),
        _state(env, old, selected=selected),
        new,
        jnp.asarray(q_new, dtype=jnp.int32),
        params,
        jnp.asarray(is_true),
        jnp.asarray(is_false),
        jnp.asarray(env_terminated),
    )
    return shaped


def _potentials(wrapper, env, params, env_state, candidate=0):
    """The committed candidate's potentials as `wrapper` computes them for closure state 0."""
    state = _state(env, env_state)
    rho = wrapper._rho(env_state, params, state.kappa, state.g_tilde)
    phi_r, phi_v = wrapper._candidate_potentials(
        state.goal.cand_reach[0], state.goal.cand_avoid[0], rho
    )
    phi_r, phi_v = phi_r[candidate], phi_v[candidate]
    if wrapper.cap_potentials:
        phi_r = jnp.minimum(phi_r, 0.0)
        phi_v = jnp.minimum(phi_v, 0.0)
    return phi_r, phi_v


def test_shaping_telescopes_over_a_trajectory(env_and_params) -> None:
    """With gamma = 1 and an unchanged closure state, the sum over a path depends only on its
    endpoints' potentials on the committed candidate."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=0.3, scale_avoid=0.7)
    path = _path(env, params)

    total = sum(
        _shaping(wrapper, env, params, old, new)
        for old, new in zip(path, path[1:], strict=False)
    )

    phi_r_0, phi_v_0 = _potentials(wrapper, env, params, path[0])
    phi_r_n, phi_v_n = _potentials(wrapper, env, params, path[-1])
    expected = 0.3 * (phi_r_n - phi_r_0) - 0.7 * (phi_v_n - phi_v_0)
    assert total == pytest.approx(float(expected), abs=1e-5)


def test_approaching_the_target_pays_and_approaching_the_hazard_costs(
    env_and_params,
) -> None:
    """The avoid term's sign, which nothing downstream would catch."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0)
    path = _path(env, params)

    towards_reach = _shaping(wrapper, env, params, path[-2], path[-1])
    towards_hazard = _shaping(wrapper, env, params, path[1], path[0])
    assert towards_reach > 0.0
    assert towards_hazard < 0.0


def test_terminal_potentials_are_zeroed(env_and_params) -> None:
    """Every termination zeroes both new potentials; only the old ones reach the reward."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0)
    old, new = _path(env, params)[3:5]

    phi_r_old, phi_v_old = _potentials(wrapper, env, params, old)
    expected = float((0.0 - phi_r_old) - (0.0 - phi_v_old))

    for kwargs in (
        {"is_true": True, "q_new": 1},
        {"is_false": True, "q_new": 1},
        {"env_terminated": True},
    ):
        shaped = _shaping(wrapper, env, params, old, new, **kwargs)
        assert shaped == pytest.approx(expected, abs=1e-5)


def test_committed_candidate_survives_a_self_loop(env_and_params) -> None:
    """While the closure state does not change, the potential stays on the committed candidate
    even where the other candidate scores better."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0)
    path = _path(env, params)
    # Near the hazard, candidate 1 (reach = AVOID_PROP's instance, no avoid) scores best; a
    # state committed to candidate 0 must keep using it.
    old, new = path[1], path[2]

    _, _, _, c_new = wrapper._shape(
        jnp.zeros(()),
        _state(env, old, selected=0),
        new,
        jnp.zeros((), dtype=jnp.int32),
        params,
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(False),
    )
    assert int(c_new) == 0

    rho = wrapper._rho(new, params, jnp.ones((2,)), jnp.ones((2,)))
    goal = _goal(old)
    assert (
        int(wrapper._select_candidate(goal.cand_reach[0], goal.cand_avoid[0], rho)) == 1
    )


def test_transition_reselects_the_best_candidate(env_and_params) -> None:
    """A closure-state change re-selects by combined potential at the new state."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0)
    path = _path(env, params)

    for new, expected in ((path[1], 1), (path[-1], 0)):
        # Both closure states share the candidate table here; what matters is q_new != q_old
        # forcing a re-selection. State 1's rows are padding, so use q_old=1 -> q_new=0.
        state = _state(env, path[4], selected=0)
        state = eqx.tree_at(
            lambda s: s.goal.closure_state, state, jnp.ones((), dtype=jnp.int32)
        )
        _, _, _, c_new = wrapper._shape(
            jnp.zeros(()),
            state,
            new,
            jnp.zeros((), dtype=jnp.int32),
            params,
            jnp.asarray(False),
            jnp.asarray(False),
            jnp.asarray(False),
        )
        assert int(c_new) == expected


def test_candidate_potentials_match_the_sequence_operators(env_and_params) -> None:
    """A candidate evaluates to the same potentials as the equivalent clause sequence."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, conj_smoothing=0.3, disj_smoothing=0.2)
    seq = JaxClauseReachAvoidSequence(
        reach=jnp.array([[0], [-1]], dtype=jnp.int32),
        avoid=jnp.array([[-1], [-1]], dtype=jnp.int32),
        reach_clauses=jnp.array([[REACH_PROP, -1], [-1, -1]], dtype=jnp.int32),
        reach_negatives=jnp.zeros((2, 2), dtype=bool),
        avoid_clauses=jnp.array([[[AVOID_PROP, -1]], [[-1, -1]]], dtype=jnp.int32),
        avoid_negatives=jnp.zeros((2, 1, 2), dtype=bool),
        num_avoid_clauses=jnp.array([1, 0], dtype=jnp.int32),
    )
    for env_state in _path(env, params)[::3]:
        rho = wrapper._rho(env_state, params, jnp.ones((2,)), jnp.ones((2,)))
        goal = _goal(env_state)
        phi_r, phi_v = wrapper._candidate_potentials(
            goal.cand_reach[0], goal.cand_avoid[0], rho
        )
        assert float(phi_r[0]) == pytest.approx(
            float(seq.reach_robustness(rho, 0.3, 0.2)), abs=1e-6
        )
        assert float(phi_v[0]) == pytest.approx(
            float(seq.avoid_robustness(rho, 0.3, 0.2)), abs=1e-6
        )


def test_conjunctive_candidate_matches_the_sequence_operators(env_and_params) -> None:
    """A conjunctive reach clause and a conjunctive hazard clause evaluate as the equivalent
    clause sequence, and an all-padding avoid clause stays out of the disjunction."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, conj_smoothing=0.3, disj_smoothing=0.2)
    cand_reach = jnp.array([[[REACH_PROP, AVOID_PROP]]], dtype=jnp.int32)
    cand_avoid = jnp.array([[[[REACH_PROP, AVOID_PROP], [-1, -1]]]], dtype=jnp.int32)
    seq = JaxClauseReachAvoidSequence(
        reach=jnp.array([[0], [-1]], dtype=jnp.int32),
        avoid=jnp.array([[-1], [-1]], dtype=jnp.int32),
        reach_clauses=jnp.array([[REACH_PROP, AVOID_PROP], [-1, -1]], dtype=jnp.int32),
        reach_negatives=jnp.zeros((2, 2), dtype=bool),
        avoid_clauses=jnp.array(
            [[[REACH_PROP, AVOID_PROP]], [[-1, -1]]], dtype=jnp.int32
        ),
        avoid_negatives=jnp.zeros((2, 1, 2), dtype=bool),
        num_avoid_clauses=jnp.array([1, 0], dtype=jnp.int32),
    )
    for env_state in _path(env, params)[::3]:
        rho = wrapper._rho(env_state, params, jnp.ones((2,)), jnp.ones((2,)))
        phi_r, phi_v = wrapper._candidate_potentials(cand_reach[0], cand_avoid[0], rho)
        assert float(phi_r[0]) == pytest.approx(
            float(seq.reach_robustness(rho, 0.3, 0.2)), abs=1e-6
        )
        assert float(phi_v[0]) == pytest.approx(
            float(seq.avoid_robustness(rho, 0.3, 0.2)), abs=1e-6
        )


def test_padded_candidate_is_never_selected(env_and_params) -> None:
    """Selection validity reads the whole reach row: a padded candidate loses even where its
    +1 reach reading would score best."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0)
    reach_rows = jnp.array([[REACH_PROP, -1], [-1, -1]], dtype=jnp.int32)
    avoid_mats = jnp.full((2, 1, 2), -1, dtype=jnp.int32)
    for env_state in _path(env, params)[::4]:
        rho = wrapper._rho(env_state, params, jnp.ones((2,)), jnp.ones((2,)))
        assert int(wrapper._select_candidate(reach_rows, avoid_mats, rho)) == 0


def test_rejected_modes(env_and_params) -> None:
    env, _ = env_and_params
    with pytest.raises(NotImplementedError, match="automaton"):
        _wrapper(env, shaping_mode="automaton")
    with pytest.raises(ValueError, match="shaping_mode"):
        _wrapper(env, shaping_mode="distance")
    with pytest.raises(NotImplementedError, match="reach_same_seq"):
        _wrapper(env, reach_same_seq=True)


def test_epsilon_tuple_actions_are_rejected() -> None:
    from platoltl.alg.ltl2action.wrappers.pred_inst_curriculum_wrapper import (
        check_bare_action,
    )
    from platoltl.environments.spaces import Box, Composite, Discrete

    box = Box(low=-1.0, high=1.0, shape=(2,))
    composite = Composite(continuous=box, discrete=Discrete(n=3))
    cont, disc, eps = jnp.zeros((2,)), jnp.zeros((), jnp.int32), jnp.zeros((), bool)

    check_bare_action(cont, box)
    # A Composite space's action is legitimately an (continuous, discrete) tuple.
    check_bare_action((cont, disc), composite)
    with pytest.raises(TypeError, match="use_epsilon"):
        check_bare_action((cont, eps), box)
    with pytest.raises(TypeError, match="use_epsilon"):
        check_bare_action(((cont, disc), eps), composite)
