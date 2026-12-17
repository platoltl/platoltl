"""The X2's proximity sensors, and that they read the terminations they warn about."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from platoltl.environments.environment import Environment
from platoltl.environments.predicates import Alphabet
from platoltl.environments.x2_drones_env.x2_drones_env import X2DronesEnv
from test.conftest import declare_new_env_class_traced


def _make(**overrides):
    """An X2 over two position instances. Each `num_bodies` is a legitimately new env class."""
    for method in (Environment.reset, Environment.sample_reset, Environment.step):
        declare_new_env_class_traced(method)
    params = dataclasses.replace(
        X2DronesEnv.default_params,
        **{"num_bodies": 3, "observe_proximity": True, **overrides},
    )
    alphabet = Alphabet(X2DronesEnv.predicate_specs(params), {"pos": 2, "rot": 0})
    return X2DronesEnv(params, alphabet), params


@pytest.fixture(scope="module")
def env_and_params():
    return _make()


def _bound(env) -> float:
    return float(env.alphabet.spec("pos").args[0].high[0])


def test_a_breaching_clearance_reads_one(env_and_params):
    """Both sensors read 1 exactly where their own termination fires, and below it inside."""
    env, params = env_and_params
    bound, hull = _bound(env), 2.0 * params.separation_radius

    at_wall = jnp.array([[bound, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, -5.0, 0.0]])
    assert env._proximity(at_wall, params)[0, 0] == pytest.approx(1.0)
    assert not bool(env._separation_breached(at_wall, params))

    touching = jnp.array([[0.0, 0.0, 0.0], [hull, 0.0, 0.0], [0.0, 8.0, 0.0]])
    assert env._proximity(touching, params)[0, 1] == pytest.approx(1.0)

    # A clearance either side of each surface brackets it: the sensor saturates at 1 and the
    # termination flips there, so the two agree about where the surface is.
    inside = jnp.array([[bound - 0.5, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, -5.0, 0.0]])
    outside = inside.at[0, 0].add(1.0)
    assert env._proximity(inside, params)[0, 0] < 1.0
    assert env._proximity(outside, params)[0, 0] == pytest.approx(1.0)
    assert not bool(jnp.any(env._wall_clearances(inside) < 0.0))
    assert bool(jnp.any(env._wall_clearances(outside) < 0.0))


def test_wall_clearance_agrees_with_the_termination_it_replaced(env_and_params):
    """The wall termination is the sign of `_wall_clearances`, on every axis and both faces."""
    env, params = env_and_params
    bound = _bound(env)
    key = jax.random.key(0)
    positions = jax.random.uniform(
        key, (64, params.num_bodies, 3), minval=-1.2 * bound, maxval=1.2 * bound
    )
    left = jax.vmap(lambda p: jnp.any(env._wall_clearances(p) < 0.0))(positions)
    expected = jax.vmap(lambda p: jnp.any(jnp.abs(p) > bound))(positions)
    assert bool(jnp.all(left == expected))


def test_the_sibling_sensor_takes_the_nearest_drone_only(env_and_params):
    """Max over siblings, not a sum: a second neighbour never adds to the reading."""
    env, params = env_and_params
    k, hull = params.separation_proximity_sharpness, 2.0 * params.separation_radius

    near, far = 1.0, 3.0
    positions = jnp.array(
        [[0.0, 0.0, 0.0], [near + hull, 0.0, 0.0], [0.0, far + hull, 0.0]]
    )
    reading = env._proximity(positions, params)[0, 1]
    assert reading == pytest.approx(math.exp(-k * near), rel=1e-5)
    # Distinguishable from a sum over the same two siblings, which is what the max rules out.
    assert reading < math.exp(-k * near) + math.exp(-k * far) - 1e-3

    # The reading is the pair's, so it is symmetric, and the far drone reports the same pair only
    # if that pair is its own nearest.
    assert env._proximity(positions, params)[1, 1] == pytest.approx(
        math.exp(-k * near), rel=1e-5
    )


def test_the_sensors_follow_the_parameters_they_read(env_and_params):
    """Retuning a plant lever moves the sensor with it -- neither surface is a literal."""
    env, params = env_and_params
    positions = jnp.array([[6.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, -8.0, 0.0]])

    wider_hull = dataclasses.replace(
        params, separation_radius=2.0 * params.separation_radius
    )
    assert (
        env._proximity(positions, wider_hull)[0, 1]
        > env._proximity(positions, params)[0, 1]
    )

    blunter = dataclasses.replace(
        params, wall_proximity_sharpness=0.5 * params.wall_proximity_sharpness
    )
    assert (
        env._proximity(positions, blunter)[0, 0]
        > env._proximity(positions, params)[0, 0]
    )

    # A smaller world puts the same drone nearer the wall. The domain is derived from the
    # parameters, so this needs a new env rather than a replaced `EnvParams`.
    small, small_params = _make(num_bodies=3, world_size=0.5 * params.world_size)
    assert (
        small._proximity(positions, small_params)[0, 0]
        > env._proximity(positions, params)[0, 0]
    )


def test_a_lone_drone_reports_no_neighbour():
    """One drone has no sibling to be near, and the empty max must not become an infinity."""
    env, params = _make(num_bodies=1)
    reading = env._proximity(jnp.zeros((1, 3)), params)
    assert reading[0, 1] == 0.0
    assert bool(jnp.all(jnp.isfinite(reading)))


@pytest.mark.parametrize("exteroception", ["partial", "privileged"])
def test_the_observation_carries_the_sensors_only_when_asked(exteroception):
    """Off is the observation the drones alone determine, so a model predating the sensors loads."""
    widths = {}
    for observe_proximity in (False, True):
        env, params = _make(
            observe_proximity=observe_proximity, exteroception=exteroception
        )
        _, obs = env.reset(jax.random.key(0), None, params)
        features = obs.features
        space = env.observation_space(params)
        assert features.proximity.shape == space.proximity.shape
        assert features.proximity.shape[-1] == 2 * observe_proximity
        assert bool(space.proximity.contains(features.proximity))
        widths[observe_proximity] = sum(
            int(np.prod(leaf.shape)) for leaf in jax.tree.leaves(features)
        )
    assert widths[True] - widths[False] == 2 * 3
