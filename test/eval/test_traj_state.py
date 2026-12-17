"""The `traj_state` hook: what a recorded trajectory carries, and that the Evaluator uses it."""

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco

from platoltl.environments.environment import EnvTransition
from platoltl.environments.mjx_utils import TrajData, mjx_traj_state
from platoltl.environments.wrappers.wrapper import WrapperState
from platoltl.eval.eval import Evaluator
from platoltl.utils.mjx_quiet import mjx

_TINY_MODEL_XML = """
<mujoco>
  <worldbody>
    <body>
      <joint type="slide" axis="1 0 0"/>
      <geom size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


class _MjxState(eqx.Module):
    data: mjx.Data
    flag: jax.Array


def test_mjx_traj_state_reduces_each_data_to_its_coordinates():
    model = mjx.put_model(mujoco.MjModel.from_xml_string(_TINY_MODEL_XML))
    data = mjx.make_data(model)
    data = data.replace(qpos=jnp.ones_like(data.qpos))
    state = WrapperState(state=_MjxState(data=data, flag=jnp.array(True)))

    reduced = mjx_traj_state(state)

    assert not any(
        isinstance(leaf, mjx.Data)
        for leaf in jax.tree.leaves(reduced, is_leaf=lambda x: isinstance(x, mjx.Data))
    )
    assert isinstance(reduced.state.data, TrajData)
    assert jnp.array_equal(reduced.state.data.qpos, data.qpos)
    assert jnp.array_equal(reduced.state.data.qvel, data.qvel)
    assert jnp.array_equal(reduced.state.data.qfrc_constraint, data.qfrc_constraint)
    # Everything outside the `Data`, and the wrapper nesting, survive untouched.
    assert isinstance(reduced, WrapperState)
    assert reduced.state.flag == state.state.flag


class _Inner(eqx.Module):
    x: jax.Array  # (num_episodes, 2): the payload trajectories keep
    bulky: jax.Array  # (num_episodes, 3): what `traj_state` drops


class _TrajPayload(eqx.Module):
    x: jax.Array


class _Params(NamedTuple):
    max_steps_in_episode: int = 3
    mjx_impl: str = "warp"


class _Dist(eqx.Module):
    n: int = eqx.field(static=True)

    def mode(self) -> jax.Array:
        return jnp.zeros((self.n,))

    def entropy(self) -> jax.Array:
        return jnp.zeros((self.n,))


class _Agent(eqx.Module):
    n: int = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True, default=0)

    def get_action(self, obsv) -> _Dist:
        return _Dist(self.n)

    def update(self, obsv, state, propositions, env) -> "_Agent":
        return self


class _Env(eqx.Module):
    """Vectorized-env stand-in whose `traj_state` keeps `x` and drops `bulky`.

    `x` counts the steps taken, so the recorded values pin down which state each
    trajectory slot was written from.
    """

    num_episodes: int = eqx.field(static=True)

    def action_space(self, params) -> None:
        return None

    def reset(self, keys, state, params, options) -> tuple[WrapperState, jax.Array]:
        inner = _Inner(
            x=jnp.zeros((self.num_episodes, 2)),
            bulky=jnp.ones((self.num_episodes, 3)),
        )
        return WrapperState(state=inner), jnp.zeros((self.num_episodes, 1))

    def step(self, keys, state, action, params) -> EnvTransition:
        inner = state.state
        new_state = WrapperState(state=_Inner(x=inner.x + 1.0, bulky=inner.bulky))
        obs = jnp.zeros((self.num_episodes, 1))
        return EnvTransition(
            state=new_state,
            observation=obs,
            reward=jnp.ones((self.num_episodes,)),
            terminated=jnp.ones((self.num_episodes,), dtype=bool),
            truncated=jnp.zeros((self.num_episodes,), dtype=bool),
            terminal_observation=obs,
            propositions=jnp.zeros((self.num_episodes, 1), dtype=jnp.int32),
            info={"env_terminated": jnp.zeros((self.num_episodes,), dtype=bool)},
        )

    def compute_propositions(self, state, params) -> jax.Array:
        return jnp.zeros((1,), dtype=jnp.int32)

    def traj_state(self, state: Any) -> Any:
        return jax.tree.map(
            lambda inner: _TrajPayload(x=inner.x),
            state,
            is_leaf=lambda node: isinstance(node, _Inner),
        )


def test_evaluator_records_the_traj_state_reduction():
    num_episodes = 4
    params = _Params()
    evaluator = Evaluator(num_episodes=num_episodes, return_trajs=True)

    *_, trajs, _, _, _, _, _ = evaluator.eval(
        _Agent(num_episodes),
        True,
        _Env(num_episodes),  # type: ignore[arg-type]
        params,
        task=jnp.zeros(()),
        key=jax.random.PRNGKey(0),
    )

    assert isinstance(trajs, _TrajPayload), (
        f"trajectories recorded {type(trajs).__name__}, not the env's traj_state reduction"
    )
    assert trajs.x.shape == (num_episodes, params.max_steps_in_episode + 1, 2)
    # Slot t holds the state after t steps: the reduction is applied per step, not just at init.
    assert jnp.all(trajs.x[:, 0] == 0.0)
    assert jnp.all(trajs.x[:, 1] == 1.0)
