"""Potential-based shaping in the curriculum wrapper: the three properties that make it sound.

- It telescopes. Summed over a trajectory the shaping collapses to the endpoints' potentials, so
  it adds no return to any policy and cannot change which policy is optimal.
- The avoid term is subtracted. `avoid_robustness` is the robustness of the HAZARD, so approaching
  one must lower the reward; a sign slip here rewards driving into the thing being avoided and
  nothing else in the stack would notice.
- A terminal transition is not bootstrapped, so its new potential reads zero, or the telescoping
  leaves a residual at exactly the states the sparse reward is decided on.

Automaton mode (`shaping_mode="automaton"`) is checked against Icarte et al. (2022) §4.4 at
their γ = 0.9: Φ = -γ^(d-1), a zero pulse on subgoal completion, self-loop annuities of 0.09
and 0.10, and positive terminal releases. Its tests drive plain `JaxReachAvoidSequence`s, whose
robustness methods raise, so they also prove the mode never reads a margin.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from omegaconf import OmegaConf

from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.samplers.goal import ReachAvoidGoal
from platoltl.alg.common.wrappers.pred_inst_curriculum_wrapper import (
    PredInstCurriculumState,
    PredInstCurriculumWrapper,
)
from platoltl.alg.common.wrappers.utils import _shaping_kwargs
from platoltl.alg.struct_ltl.reach_avoid.jax_clause_reach_avoid_sequence import (
    JaxClauseReachAvoidSequence,
)
from platoltl.environments.environment import Environment
from test.conftest import declare_new_env_class_traced, make_shipped_env

REACH_PROP = 0
AVOID_PROP = 1


@pytest.fixture(scope="module")
def env_and_params():
    declare_new_env_class_traced(Environment.reset)
    declare_new_env_class_traced(Environment.sample_reset)
    return make_shipped_env("PosesEnv")


def _seq() -> JaxClauseReachAvoidSequence:
    """Reach `REACH_PROP`, avoid `AVOID_PROP`, for one step then padding."""

    def clause(prop):
        return [prop, -1], [False, False]

    reach_idx, reach_neg = clause(REACH_PROP)
    avoid_idx, avoid_neg = clause(AVOID_PROP)
    pad_idx, pad_neg = clause(-1)
    return JaxClauseReachAvoidSequence(
        reach=jnp.array([[0], [-1]], dtype=jnp.int32),
        avoid=jnp.array([[-1], [-1]], dtype=jnp.int32),
        reach_clauses=jnp.array([reach_idx, pad_idx], dtype=jnp.int32),
        reach_negatives=jnp.array([reach_neg, pad_neg]),
        avoid_clauses=jnp.array([[avoid_idx], [pad_idx]], dtype=jnp.int32),
        avoid_negatives=jnp.array([[avoid_neg], [pad_neg]]),
        num_avoid_clauses=jnp.array([1, 0], dtype=jnp.int32),
    )


def _wrapper(env, **shaping):
    # The curriculum is only read by `reset`, which these tests do not exercise: they drive the
    # shaping term directly, off states placed where the potentials are known.
    return PredInstCurriculumWrapper(
        env, curriculum=None, pooled_window=1, shaping_enabled=True, **shaping
    )


def _state(env, env_state, seq) -> PredInstCurriculumState:
    n = len(env.alphabet.predicates)
    return PredInstCurriculumState(
        state=env_state,
        goal=ReachAvoidGoal(pred_inst_params=env_state.pred_inst_params, seq=seq),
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
        steps_since_progress=jnp.zeros((), dtype=jnp.int32),
        kappa=jnp.ones((n,)),
        g_tilde=jnp.ones((n,)),
        g_tilde_set=jnp.zeros((n,), dtype=jnp.bool),
        obs=None,
        propositions=jnp.zeros((0,), dtype=jnp.int32),
        info={},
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
    seq,
    *,
    avoided=True,
    reached_end=False,
    env_terminated=False,
):
    """The shaping term alone: `_shape` applied to a zero sparse reward."""
    shaped, _, _ = wrapper._shape(
        jnp.zeros(()),
        _state(env, old, seq),
        new,
        seq,
        params,
        jnp.asarray(avoided),
        jnp.asarray(reached_end),
        jnp.asarray(env_terminated),
    )
    return shaped


def _potentials(wrapper, env, params, env_state, seq):
    """The potentials as `wrapper` computes them: capped only if it caps."""
    state = _state(env, env_state, seq)
    rho = wrapper._bounded_robustness(
        env.compute_robustness(env_state, params), state.kappa[0], state.g_tilde[0]
    )
    phi_r = seq.reach_robustness(rho)
    phi_v = seq.avoid_robustness(rho)
    if wrapper.cap_potentials:
        phi_r = jnp.minimum(phi_r, 0.0)
        phi_v = jnp.minimum(phi_v, 0.0)
    return phi_r, phi_v


def test_shaping_telescopes_over_a_trajectory(env_and_params) -> None:
    """With gamma = 1 the sum over a path depends only on its endpoints."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=0.3, scale_avoid=0.7)
    seq = _seq()
    path = _path(env, params)

    total = sum(
        _shaping(wrapper, env, params, old, new, seq)
        for old, new in zip(path, path[1:], strict=False)
    )

    phi_r_0, phi_v_0 = _potentials(wrapper, env, params, path[0], seq)
    phi_r_n, phi_v_n = _potentials(wrapper, env, params, path[-1], seq)
    expected = 0.3 * (phi_r_n - phi_r_0) - 0.7 * (phi_v_n - phi_v_0)
    assert total == pytest.approx(float(expected), abs=1e-5)


def test_approaching_the_target_pays_and_approaching_the_hazard_costs(
    env_and_params,
) -> None:
    """The avoid term's sign, which nothing downstream would catch."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0)
    seq = _seq()
    path = _path(env, params)

    towards_reach = _shaping(wrapper, env, params, path[-2], path[-1], seq)
    towards_hazard = _shaping(wrapper, env, params, path[1], path[0], seq)
    assert towards_reach > 0.0
    assert towards_hazard < 0.0


def test_terminal_potentials_are_zeroed(env_and_params) -> None:
    """Every termination zeroes both new potentials; only the old ones reach the reward."""
    env, params = env_and_params
    wrapper = _wrapper(env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0)
    seq = _seq()
    old, new = _path(env, params)[3:5]

    phi_r_old, phi_v_old = _potentials(wrapper, env, params, old, seq)
    expected = float((0.0 - phi_r_old) - (0.0 - phi_v_old))

    for kwargs in (
        {"avoided": False},
        {"reached_end": True},
        {"env_terminated": True},
    ):
        shaped = _shaping(wrapper, env, params, old, new, seq, **kwargs)
        assert shaped == pytest.approx(expected, abs=1e-5)


def test_cap_is_inert_while_no_condition_is_satisfied(env_and_params) -> None:
    """Between the instances both robustnesses are negative, so the cap changes nothing."""
    env, params = env_and_params
    capped = _wrapper(
        env, gamma=1.0, scale_reach=0.3, scale_avoid=0.7, cap_potentials=True
    )
    uncapped = _wrapper(
        env, gamma=1.0, scale_reach=0.3, scale_avoid=0.7, cap_potentials=False
    )
    seq = _seq()
    path = _path(env, params)[3:6]

    for old, new in zip(path, path[1:], strict=False):
        a = _shaping(capped, env, params, old, new, seq)
        b = _shaping(uncapped, env, params, old, new, seq)
        assert a == pytest.approx(float(b), abs=1e-6)


def test_uncapped_potentials_keep_satisfied_values_at_live_steps(
    env_and_params,
) -> None:
    """With the cap off, a satisfied condition's positive robustness reaches the reward.

    The reach side is the reach-stay hold; the avoid side is the handoff step where the
    advanced sequence's avoid set contains the state the previous stage's check passed.
    """
    env, params = env_and_params
    capped = _wrapper(
        env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0, cap_potentials=True
    )
    uncapped = _wrapper(
        env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0, cap_potentials=False
    )
    seq = _seq()
    path = _path(env, params)

    # New state on the reach instance: uncapped pays the satisfied margin, capped reads 0.
    at_reach = (path[-2], path[-1])
    assert _shaping(uncapped, env, params, *at_reach, seq) > _shaping(
        capped, env, params, *at_reach, seq
    )

    # New state on the hazard at a live step: uncapped charges the positive hazard robustness.
    at_hazard = (path[1], path[0])
    assert _shaping(uncapped, env, params, *at_hazard, seq) < _shaping(
        capped, env, params, *at_hazard, seq
    )


def test_uncapped_terminal_potentials_still_zero(env_and_params) -> None:
    """Terminal transitions read zero new potentials with the cap off too.

    With the cap the min supplies the zero at success (padded reach clause) and violation
    (satisfied hazard clause); without it only the terminal mask does, so a satisfied state
    at a terminal is what catches a mask that covers less than every termination.
    """
    env, params = env_and_params
    uncapped = _wrapper(
        env, gamma=1.0, scale_reach=1.0, scale_avoid=1.0, cap_potentials=False
    )
    seq = _seq()
    path = _path(env, params)

    # Success and crash, with the new state satisfying the reach clause.
    phi_r_old, phi_v_old = _potentials(uncapped, env, params, path[-2], seq)
    expected = float((0.0 - phi_r_old) - (0.0 - phi_v_old))
    for kwargs in ({"reached_end": True}, {"env_terminated": True}):
        shaped = _shaping(uncapped, env, params, path[-2], path[-1], seq, **kwargs)
        assert shaped == pytest.approx(expected, abs=1e-5)

    # Violation with the new state inside the hazard.
    phi_r_old, phi_v_old = _potentials(uncapped, env, params, path[1], seq)
    shaped = _shaping(uncapped, env, params, path[1], path[0], seq, avoided=False)
    assert shaped == pytest.approx(
        float((0.0 - phi_r_old) - (0.0 - phi_v_old)), abs=1e-5
    )


GAMMA_RM = 0.9  # the paper's example discount, so expected values match their Figure 3


def _plain_seq(depth, *, max_length=3, repeat_last=1, last_index=0):
    """A structureless sequence of `depth` live steps; assignment content is irrelevant here."""
    reach = -jnp.ones((max_length, 1), dtype=jnp.int32)
    reach = reach.at[:depth, 0].set(0)
    return JaxReachAvoidSequence(
        reach=reach,
        avoid=-jnp.ones((max_length, 1), dtype=jnp.int32),
        repeat_last=jnp.array(repeat_last, dtype=jnp.int32),
        last_index=jnp.array(last_index, dtype=jnp.int32),
    )


def _auto_shaping(
    wrapper,
    env,
    params,
    seq_old,
    seq_new,
    *,
    avoided=True,
    reached_end=False,
    env_terminated=False,
):
    """The automaton shaping term alone: `_shape_automaton` applied to a zero sparse reward."""
    env_state, _ = env.reset(jax.random.key(0), None, params)
    return wrapper._shape_automaton(
        jnp.zeros(()),
        _state(env, env_state, seq_old),
        seq_new,
        jnp.asarray(avoided),
        jnp.asarray(reached_end),
        jnp.asarray(env_terminated),
    )


def test_automaton_completion_pulse_is_zero(env_and_params) -> None:
    """Advancing the chain pays nothing at the transition: γΦ(d-1) - Φ(d) = 0 by construction.

    This is the canonical method's signature (their Figure 3 labels the get-coffee transition
    0+0), and what separates it from a hand-rolled progress bonus.
    """
    env, params = env_and_params
    wrapper = _wrapper(env, shaping_mode="automaton", gamma=GAMMA_RM)
    for d in (2, 3):
        shaped = _auto_shaping(wrapper, env, params, _plain_seq(d), _plain_seq(d - 1))
        assert shaped == pytest.approx(0.0, abs=1e-6)


def test_automaton_self_loop_annuity_grows_with_progress(env_and_params) -> None:
    """A non-advancing step pays (1-γ)γ^(d-1): 0.09 two steps out, 0.10 one step out."""
    env, params = env_and_params
    wrapper = _wrapper(env, shaping_mode="automaton", gamma=GAMMA_RM)

    far = _auto_shaping(wrapper, env, params, _plain_seq(2), _plain_seq(2))
    near = _auto_shaping(wrapper, env, params, _plain_seq(1), _plain_seq(1))
    assert far == pytest.approx(0.09, abs=1e-6)
    assert near == pytest.approx(0.10, abs=1e-6)


def test_automaton_terminal_releases(env_and_params) -> None:
    """Every termination releases the old potential: +1 at success, +γ^(d-1) at a violation or
    crash -- the equal-terminal-potentials behaviour the method documents."""
    env, params = env_and_params
    wrapper = _wrapper(env, shaping_mode="automaton", gamma=GAMMA_RM)

    success = _auto_shaping(
        wrapper, env, params, _plain_seq(1), _plain_seq(0), reached_end=True
    )
    assert success == pytest.approx(1.0, abs=1e-6)

    for kwargs in ({"avoided": False}, {"env_terminated": True}):
        released = _auto_shaping(
            wrapper, env, params, _plain_seq(2), _plain_seq(2), **kwargs
        )
        assert released == pytest.approx(GAMMA_RM, abs=1e-6)


def test_automaton_distance_counts_repeats(env_and_params) -> None:
    """The RM distance is pending steps plus the last step's remaining repeats, and a hold
    step (last_index +1) is a zero-pulse chain transition like any other."""
    remaining = PredInstCurriculumWrapper._remaining_transitions
    assert int(remaining(_plain_seq(3))) == 3
    assert int(remaining(_plain_seq(1, repeat_last=30, last_index=4))) == 26
    assert int(remaining(_plain_seq(2, repeat_last=30))) == 31
    assert int(remaining(_plain_seq(0))) == 0

    env, params = env_and_params
    wrapper = _wrapper(env, shaping_mode="automaton", gamma=GAMMA_RM)
    hold = _auto_shaping(
        wrapper,
        env,
        params,
        _plain_seq(1, repeat_last=30, last_index=4),
        _plain_seq(1, repeat_last=30, last_index=5),
    )
    assert hold == pytest.approx(0.0, abs=1e-6)


def test_automaton_distance_treats_sampler_repeat_zero_as_one(env_and_params) -> None:
    """The samplers encode a non-repeating last step as repeat_last=0, which `advance()` treats
    like 1. The RM distance must agree, or a live depth-1 step reads d=0 and the mismatched
    exponents turn the annuity into a per-step leak."""
    remaining = PredInstCurriculumWrapper._remaining_transitions
    assert int(remaining(_plain_seq(1, repeat_last=0))) == 1
    assert int(remaining(_plain_seq(3, repeat_last=0))) == 3

    env, params = env_and_params
    wrapper = _wrapper(env, shaping_mode="automaton", gamma=GAMMA_RM)
    annuity = _auto_shaping(
        wrapper, env, params, _plain_seq(1, repeat_last=0), _plain_seq(1, repeat_last=0)
    )
    assert annuity == pytest.approx(0.10, abs=1e-6)


def test_automaton_rejects_unknown_mode(env_and_params) -> None:
    env, _ = env_and_params
    with pytest.raises(ValueError, match="shaping_mode"):
        _wrapper(env, shaping_mode="distance", gamma=GAMMA_RM)


def test_shaping_kwargs_mode_plumbing() -> None:
    """`mode: automaton` reaches the wrapper without the margin keys; the default is the
    dense mode with every key, so pre-mode configs are unchanged."""
    auto = OmegaConf.create(
        {
            "reward_shaping": {"enabled": True, "mode": "automaton"},
            "rl_alg": {"gamma": 0.995},
        }
    )
    assert _shaping_kwargs(auto) == {
        "shaping_enabled": True,
        "shaping_mode": "automaton",
        "gamma": 0.995,
    }

    dense = OmegaConf.create(
        {
            "reward_shaping": {
                "enabled": True,
                "scale_reach": 0.4,
                "scale_avoid": 0.1,
            },
            "rl_alg": {"gamma": 0.995},
        }
    )
    kwargs = _shaping_kwargs(dense)
    assert kwargs["shaping_mode"] == "robustness"
    assert kwargs["scale_reach"] == 0.4
    assert "persistence_gating" in kwargs
