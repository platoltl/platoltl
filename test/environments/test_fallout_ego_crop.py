"""FalloutWorld's `topdown_ego` exteroception: the agent-centred crop and the space that declares it."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest

from platoltl.environments.environment import Environment
from platoltl.environments.fallout_world.fallout_world import FalloutWorld
from test.conftest import declare_new_env_class_traced, make_shipped_env


@pytest.fixture(scope="module")
def env_and_params():
    return make_shipped_env("FalloutWorld", exteroception="topdown_ego")


def test_obs_matches_declared_space(env_and_params):
    env, params = env_and_params
    _, obs = env.reset(jax.random.PRNGKey(0), None, params)
    space = env.observation_space(params)

    assert obs.features.features.shape == space.shape.features
    assert obs.features.ego.shape == space.shape.ego


def test_crop_is_centred_on_the_agent(env_and_params):
    _, params = env_and_params
    r = params.ego_radius
    field = jax.random.uniform(
        jax.random.PRNGKey(1), (params.grid_size, params.grid_size, 1)
    )

    # A position far enough from every edge that the whole crop is in bounds.
    pos = jnp.array([r + 2, r + 3])
    crop = FalloutWorld._ego_crop(pos, field, params)

    expected = jax.lax.dynamic_slice(
        field, (pos[0] - r, pos[1] - r, 0), (2 * r + 1, 2 * r + 1, 1)
    )
    assert jnp.array_equal(crop[..., :1], expected)
    assert crop[r, r, 0] == field[pos[0], pos[1], 0]
    assert jnp.all(crop[..., 1] == 1.0)


def test_off_grid_cells_read_clean_and_out_of_bounds(env_and_params):
    _, params = env_and_params
    r = params.ego_radius
    field = jnp.ones((params.grid_size, params.grid_size, 1))

    crop = FalloutWorld._ego_crop(jnp.array([0, 0]), field, params)

    # The agent sits at the corner, so everything left of or above the centre is off-grid.
    assert jnp.all(crop[:r, :, 1] == 0.0)
    assert jnp.all(crop[:, :r, 1] == 0.0)
    assert jnp.all(crop[:r, :, 0] == 0.0)
    assert jnp.all(crop[r:, r:, 1] == 1.0)


def test_topdown_carries_no_crop():
    declare_new_env_class_traced(Environment.reset)
    env, params = make_shipped_env("FalloutWorld", exteroception="topdown")
    _, obs = env.reset(jax.random.PRNGKey(0), None, params)
    assert not hasattr(obs.features, "ego")


def test_crop_follows_the_agent_through_a_step(env_and_params):
    env, params = env_and_params
    state, _ = env.reset(jax.random.PRNGKey(2), None, params)
    r = params.ego_radius

    # Any action moves or stays; either way the crop must recentre on the resulting position.
    for action in range(5):
        transition = env.step(jax.random.PRNGKey(3), state, jnp.int32(action), params)
        pos = transition.state.position
        assert (
            transition.observation.features.ego[r, r, 0]
            == transition.state.radiation[pos[0], pos[1], 0]
        )


def test_unknown_exteroception_is_rejected(env_and_params):
    env, params = env_and_params
    bad = dataclasses.replace(params, exteroception="sideways")
    with pytest.raises(ValueError, match="Unknown exteroception"):
        env.observation_space(bad)
