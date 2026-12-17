"""The Evaluator's continuity costs over the executed and the modal action."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments.environment import EnvTransition
from platoltl.environments.spaces import Box
from platoltl.environments.wrappers.wrapper import WrapperState
from platoltl.eval.eval import Evaluator

EPISODE_LENGTH = 5
LOW, HIGH = -1.0, 1.0


class _Params(NamedTuple):
    max_steps_in_episode: int = EPISODE_LENGTH
    mjx_impl: str = "jax"


def _mode(t: jax.Array) -> jax.Array:
    return 0.1 * t


def _sample(t: jax.Array) -> jax.Array:
    return _mode(t) + jnp.where(t % 2 == 0, 0.2, -0.2)


class _Dist(eqx.Module):
    t: jax.Array  # (num_episodes, 1) step counter

    def mode(self) -> jax.Array:
        return _mode(self.t)

    def entropy(self) -> jax.Array:
        return jnp.zeros(self.t.shape[0])


class _Agent(eqx.Module):
    """Modal action `0.1 t`; the sampled one adds a deterministic `+-0.2` alternation."""

    noise_dim: int = eqx.field(static=True, default=0)

    def get_action(self, obsv) -> _Dist:
        return _Dist(obsv)

    def sample_action(self, obsv, key, noise, noise_countdown):
        return _sample(obsv), key, noise, noise_countdown

    def update(self, obsv, state, propositions, env) -> "_Agent":
        return self


class _Env(eqx.Module):
    """Observation is the step counter; every episode terminates after `EPISODE_LENGTH` steps."""

    num_episodes: int = eqx.field(static=True)

    def action_space(self, params) -> Box:
        return Box(low=LOW, high=HIGH, shape=(1,))

    def reset(self, keys, state, params, options):
        t = jnp.zeros((self.num_episodes, 1))
        return WrapperState(state=t), t

    def step(self, keys, state, action, params) -> EnvTransition:
        t = state.state + 1.0
        done = t[:, 0] >= EPISODE_LENGTH
        return EnvTransition(
            state=WrapperState(state=t),
            observation=t,
            reward=jnp.zeros((self.num_episodes,)),
            terminated=done,
            truncated=jnp.zeros((self.num_episodes,), dtype=bool),
            terminal_observation=t,
            propositions=jnp.zeros((self.num_episodes, 1), dtype=jnp.int32),
            info={"env_terminated": jnp.zeros((self.num_episodes,), dtype=bool)},
        )

    def compute_propositions(self, state, params) -> jax.Array:
        return jnp.zeros((1,), dtype=jnp.int32)


def _expected(actions: jax.Array) -> float:
    delta = np.diff(np.asarray(actions)) / (HIGH - LOW)
    return float(100.0 * np.mean(np.square(delta)))


def _continuity_costs(greedy: bool) -> tuple[jax.Array, jax.Array]:
    num_episodes = 3
    _, _, lengths, _, cost, cost_mean_action, *_ = Evaluator(
        num_episodes=num_episodes
    ).eval(
        _Agent(),
        greedy,
        _Env(num_episodes),  # type: ignore[arg-type]
        _Params(),
        task=jnp.zeros(()),
        key=jax.random.PRNGKey(0),
    )
    assert jnp.all(lengths == EPISODE_LENGTH)
    return cost, cost_mean_action


def test_stochastic_rollout_separates_sampled_and_modal_continuity():
    cost, cost_mean_action = _continuity_costs(greedy=False)
    t = jnp.arange(EPISODE_LENGTH, dtype=jnp.float32)
    np.testing.assert_allclose(cost, _expected(_sample(t)), rtol=1e-5)
    np.testing.assert_allclose(cost_mean_action, _expected(_mode(t)), rtol=1e-5)


def test_greedy_rollout_reports_equal_costs():
    cost, cost_mean_action = _continuity_costs(greedy=True)
    np.testing.assert_allclose(cost, cost_mean_action, rtol=1e-6)
