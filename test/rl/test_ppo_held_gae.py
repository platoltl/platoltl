"""The chunk-aligned advantage stream PPO scores the held factor with under `held_gae_lambda`.

λ is 1 inside a hold window and `held_gae_lambda` across window boundaries, so at λ_c = 0 a draw
step's advantage is its window's discounted return bootstrapped at the next draw.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.rl.actor.continuous_actor import ContinuousActor
from platoltl.rl.actor.utils.factor_split import split_log_prob
from platoltl.rl.ppo import PPO, PPOTransition

GAMMA = 0.9
LAM = 0.5
K = 4
N = 3 * K


class _ValueIsObs:
    """Stub critic: an observation is its own value."""

    def get_value(self, obs):
        return obs


def _ppo(held_gae_lambda: float | None, noise_repeat_steps: int = K) -> PPO:
    return PPO(
        name="ppo",
        total_timesteps=N,
        num_envs=1,
        num_steps=N,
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
        noise_repeat_steps=noise_repeat_steps,
        held_gae_lambda=held_gae_lambda,
    )


def _trajs(is_draw: jax.Array, terminated: jax.Array | None = None) -> PPOTransition:
    """A single-env trajectory with random rewards and values; obs carries the value."""
    reward = jax.random.normal(jax.random.PRNGKey(0), (N, 1))
    value = jax.random.normal(jax.random.PRNGKey(1), (N, 1))
    term = jnp.zeros((N, 1), bool) if terminated is None else terminated.reshape(N, 1)
    return PPOTransition(
        terminated=term,
        truncated=jnp.zeros((N, 1), bool),
        action=jnp.zeros((N, 1)),
        value=value,
        sparse_value=value,
        reward=reward,
        log_prob=jnp.zeros((N, 1)),
        obs=value,
        terminal_obs=value,
        info={},
        is_draw_step=is_draw.reshape(N, 1),
    )


def _streams(alg: PPO, trajs: PPOTransition, last_val: jax.Array):
    std, held = alg._gae_streams(
        trajs,
        last_val,
        _ValueIsObs(),
        (alg.config.gae_lambda, alg._held_lambdas(trajs.is_draw_step)),
    )
    return std[:, 0], held[:, 0]


WINDOW_DRAWS = jnp.arange(N) % K == 0


def test_at_zero_a_draw_step_scores_its_window_return():
    alg, trajs = _ppo(0.0), _trajs(WINDOW_DRAWS)
    last_val = jnp.array([2.0])
    _, held = _streams(alg, trajs, last_val)
    r, v = trajs.reward[:, 0], trajs.value[:, 0]
    next_v = jnp.concatenate([v[1:], last_val])
    discounts = GAMMA ** jnp.arange(K)
    for t in range(0, N, K):
        expected = (
            jnp.sum(discounts * r[t : t + K]) + GAMMA**K * next_v[t + K - 1] - v[t]
        )
        assert jnp.allclose(held[t], expected, atol=1e-5)


def test_one_step_windows_reduce_to_standard_gae():
    trajs = _trajs(jnp.ones(N, bool))
    std_at_lam, held = _streams(_ppo(LAM), trajs, jnp.array([2.0]))
    assert jnp.allclose(held, std_at_lam, atol=1e-5)


def test_the_standard_stream_is_unchanged():
    trajs = _trajs(WINDOW_DRAWS)
    std, _ = _streams(_ppo(0.3), trajs, jnp.array([2.0]))
    adv, _ = _ppo(None)._calculate_gae(trajs, jnp.array([2.0]), _ValueIsObs())
    assert jnp.allclose(std, adv[:, 0], atol=1e-6)


def test_an_episode_end_inside_a_window_cuts_it():
    # Terminated at step 5, inside the second window: that window's draw step sees steps 4 and 5
    # and no bootstrap.
    terminated = jnp.zeros(N, bool).at[5].set(True)
    trajs = _trajs(WINDOW_DRAWS, terminated)
    _, held = _streams(_ppo(0.7), trajs, jnp.array([2.0]))
    r, v = trajs.reward[:, 0], trajs.value[:, 0]
    assert jnp.allclose(held[4], r[4] + GAMMA * r[5] - v[4], atol=1e-5)


@pytest.mark.parametrize(("lam", "repeat"), [(0.5, 1), (-0.1, K), (1.5, K)])
def test_invalid_configurations_are_refused(lam, repeat):
    with pytest.raises(ValueError, match="held_gae_lambda"):
        _ppo(lam, noise_repeat_steps=repeat)


class _Model(eqx.Module):
    actor: eqx.Module

    def __call__(self, obs):
        no_eps = jnp.zeros(obs.shape[0], bool)
        return self.actor(obs, no_eps, None), jnp.zeros(obs.shape[0])


def test_the_held_stream_trains_the_held_factor():
    actor = ContinuousActor(
        in_size=5, action_dim=2, hidden_sizes=[8], key=jax.random.PRNGKey(0)
    )
    model = _Model(actor)
    obs = jax.random.normal(jax.random.PRNGKey(1), (N, 5))
    pi, value = model(obs)
    action = pi.sample(seed=jax.random.PRNGKey(2))
    zeros = jnp.zeros(N)
    trajs = PPOTransition(
        terminated=zeros.astype(bool),
        truncated=zeros.astype(bool),
        action=action,
        value=value,
        sparse_value=value,
        reward=zeros,
        log_prob=split_log_prob(pi, action),
        obs=obs,
        terminal_obs=obs,
        info={},
        is_draw_step=WINDOW_DRAWS,
    )
    gae = jax.random.normal(jax.random.PRNGKey(3), (N,))
    held_gae = jax.random.normal(jax.random.PRNGKey(4), (N,))
    alg = _ppo(0.0)
    diff, static = eqx.partition(model, eqx.is_inexact_array)

    def grads(g, hg):
        out, _ = eqx.filter_grad(alg._loss_fn, has_aux=True)(
            diff, static, trajs, g, zeros, zeros, None, hg
        )
        return jax.tree.leaves(out.actor)

    via_held = grads(gae, held_gae)
    via_gae = grads(held_gae, None)
    for a, b in zip(via_held, via_gae, strict=True):
        assert jnp.allclose(a, b, atol=1e-6)
