"""How PPO's GAE values the two kinds of episode ending.

A termination is worth zero beyond itself; a timeout is worth its bootstrap. Either way the
reverse scan must stop there, or the accumulator carries the next episode back over the boundary.
"""

import jax.numpy as jnp

from platoltl.rl.ppo import PPO, PPOTransition

GAMMA = 0.9
LAM = 0.5
BIG = 1000.0  # a reward the boundary must hide from earlier steps


class _ValueIsObs:
    """Stub critic: an observation is its own value, so tests name the bootstrap directly."""

    def get_value(self, obs):
        return obs

    def get_sparse_value(self, obs):
        return obs


def _ppo() -> PPO:
    return PPO(
        name="ppo",
        total_timesteps=16,
        num_envs=1,
        num_steps=3,
        num_minibatches=1,
        update_epochs=1,
        gamma=GAMMA,
        gae_lambda=LAM,
        clip_eps=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        lr=1e-3,
        max_grad_norm=0.5,
        adam_eps=1e-5,
    )


def _trajs(
    rewards: list[float],
    terminated: list[bool],
    truncated: list[bool],
    terminal_values: list[float],
) -> PPOTransition:
    """A single-env trajectory whose values are all zero, so an advantage is its own delta sum."""
    n = len(rewards)
    col = lambda xs, dtype: jnp.array(xs, dtype=dtype).reshape(n, 1)
    zeros = jnp.zeros((n, 1))
    return PPOTransition(
        terminated=col(terminated, bool),
        truncated=col(truncated, bool),
        action=zeros,
        value=zeros,
        sparse_value=zeros,
        reward=col(rewards, jnp.float32),
        log_prob=zeros,
        obs=zeros,
        terminal_obs=col(terminal_values, jnp.float32),
        info={"sparse_reward": col(rewards, jnp.float32)},
        is_draw_step=None,
    )


class TestGAEBoundaries:
    def test_termination_hides_later_rewards(self):
        # Terminated at step 1, with a large reward at step 2. Nothing from step 2 may reach
        # step 1 or step 0.
        trajs = _trajs(
            rewards=[1.0, 2.0, BIG],
            terminated=[False, True, False],
            truncated=[False, False, False],
            terminal_values=[0.0, 0.0, 0.0],
        )
        adv, _ = _ppo()._calculate_gae(trajs, jnp.zeros((1,)), _ValueIsObs())
        assert jnp.allclose(adv[1], 2.0, atol=1e-5)  # no bootstrap, no carry
        assert jnp.allclose(adv[0], 1.0 + GAMMA * LAM * 2.0, atol=1e-5)

    def test_truncation_bootstraps_but_still_cuts_the_scan(self):
        # The distinction the fix exists for. At step 1 the advantage must hold the bootstrap off
        # the terminal observation and nothing at all from step 2.
        v_terminal = 7.0
        trajs = _trajs(
            rewards=[1.0, 2.0, BIG],
            terminated=[False, False, False],
            truncated=[False, True, False],
            terminal_values=[0.0, v_terminal, 0.0],
        )
        adv, _ = _ppo()._calculate_gae(trajs, jnp.zeros((1,)), _ValueIsObs())
        assert jnp.allclose(adv[1], 2.0 + GAMMA * v_terminal, atol=1e-5)
        assert jnp.allclose(
            adv[0], 1.0 + GAMMA * LAM * (2.0 + GAMMA * v_terminal), atol=1e-5
        )

    def test_truncation_and_termination_differ_only_by_the_bootstrap(self):
        v_terminal = 7.0
        rewards = [1.0, 2.0, BIG]
        term = _trajs(rewards, [False, True, False], [False, False, False], [0.0] * 3)
        trunc = _trajs(
            rewards, [False] * 3, [False, True, False], [0.0, v_terminal, 0.0]
        )
        alg, model = _ppo(), _ValueIsObs()
        adv_term, _ = alg._calculate_gae(term, jnp.zeros((1,)), model)
        adv_trunc, _ = alg._calculate_gae(trunc, jnp.zeros((1,)), model)
        assert jnp.allclose(adv_trunc[1] - adv_term[1], GAMMA * v_terminal, atol=1e-5)

    def test_a_step_that_both_terminates_and_times_out_gets_no_bootstrap(self):
        # Reaching the goal on the last permitted step raises both flags; termination wins.
        trajs = _trajs(
            rewards=[1.0, 2.0, BIG],
            terminated=[False, True, False],
            truncated=[False, True, False],
            terminal_values=[0.0, 7.0, 0.0],
        )
        adv, _ = _ppo()._calculate_gae(trajs, jnp.zeros((1,)), _ValueIsObs())
        assert jnp.allclose(adv[1], 2.0, atol=1e-5)

    def test_sparse_head_values_the_boundaries_the_same_way(self):
        v_terminal = 7.0
        trajs = _trajs(
            rewards=[1.0, 2.0, BIG],
            terminated=[False, False, False],
            truncated=[False, True, False],
            terminal_values=[0.0, v_terminal, 0.0],
        )
        targets = _ppo()._calculate_sparse_gae(trajs, jnp.zeros((1,)), _ValueIsObs())
        # sparse_value is zero throughout, so the target is the advantage itself.
        assert jnp.allclose(targets[1], 2.0 + GAMMA * v_terminal, atol=1e-5)

    def test_an_uninterrupted_window_bootstraps_off_the_final_observation(self):
        trajs = _trajs(
            rewards=[1.0, 1.0, 1.0],
            terminated=[False] * 3,
            truncated=[False] * 3,
            terminal_values=[0.0] * 3,
        )
        last_val = jnp.array([5.0])
        adv, _ = _ppo()._calculate_gae(trajs, last_val, _ValueIsObs())
        assert jnp.allclose(adv[2], 1.0 + GAMMA * 5.0, atol=1e-5)
