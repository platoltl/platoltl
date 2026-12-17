"""State-dependent std head under `std_range` (sigmoid-bounded) and its default (softplus of tanh)."""

import jax
import jax.numpy as jnp
import pytest

from platoltl.rl.actor.actor import sigmoid_std
from platoltl.rl.actor.composite_actor import CompositeActor
from platoltl.rl.actor.continuous_actor import ContinuousActor

IN_SIZE = 6
ACTION_DIM = 3
BATCH = 64
STD_RANGE = (0.01, 1.314)


def _make(kind: str, std_range):
    common = {
        "in_size": IN_SIZE,
        "hidden_sizes": [16, 16],
        "use_epsilon": False,
        "std_range": std_range,
        "key": jax.random.PRNGKey(0),
    }
    if kind == "composite":
        return CompositeActor(
            continuous_action_dim=ACTION_DIM, num_discrete_actions=3, **common
        )
    return ContinuousActor(action_dim=ACTION_DIM, **common)


def _std(actor, features):
    return actor._encoded_mean_std(features)[2]


def _features(scale: float) -> jax.Array:
    return scale * jax.random.normal(jax.random.PRNGKey(1), (BATCH, IN_SIZE))


KINDS = ["composite", "continuous"]


def test_sigmoid_std_midpoint_and_limits():
    low, high = STD_RANGE
    out = sigmoid_std(jnp.array([-50.0, 0.0, 50.0]), STD_RANGE)
    assert jnp.allclose(out, jnp.array([low, (low + high) / 2, high]), atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_bounded_std_spans_the_full_range(kind):
    actor = _make(kind, STD_RANGE)
    std = _std(actor, _features(1e4))
    low, high = STD_RANGE
    assert jnp.all((std >= low) & (std <= high))
    # Reaching both ends requires the head to be linear before the sigmoid.
    assert std.min() < low + 1e-3
    assert std.max() > high - 1e-3


@pytest.mark.parametrize("kind", KINDS)
def test_bounded_std_log_gradient_survives_near_the_floor(kind):
    actor = _make(kind, STD_RANGE)
    raw = jnp.float32(-4.0)
    dlog = jax.grad(lambda x: jnp.log(sigmoid_std(x, actor.std_range)))(raw)
    assert dlog > 0.5


@pytest.mark.parametrize("kind", KINDS)
def test_default_std_head_is_softplus_of_tanh(kind):
    actor = _make(kind, None)
    std = _std(actor, _features(1e4))
    floor = jax.nn.softplus(-1.0) + 1e-3
    ceiling = jax.nn.softplus(1.0) + 1e-3
    assert jnp.all((std >= floor - 1e-5) & (std <= ceiling + 1e-5))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bad", [(0.0, 1.0), (0.5, 0.5), (1.0, 0.1)])
def test_invalid_std_range_raises(kind, bad):
    with pytest.raises(ValueError, match="std_range"):
        _make(kind, bad)


@pytest.mark.parametrize("kind", KINDS)
def test_bounded_std_log_prob_matches_reparametrised_sample(kind):
    actor = _make(kind, STD_RANGE)
    features = _features(1.0)
    noise = jax.random.normal(jax.random.PRNGKey(2), (BATCH, ACTION_DIM))
    _, mean, std = actor._encoded_mean_std(features)
    if kind == "composite":
        (continuous, discrete), log_prob = actor.sample_actions_with_noise(
            features, noise, jax.random.PRNGKey(3)
        )
        ref = actor(features, jnp.zeros(BATCH, dtype=bool)).log_prob(
            (continuous, discrete)
        )
    else:
        continuous, log_prob = actor.sample_actions_with_noise(features, noise)
        ref = actor(features, jnp.zeros(BATCH, dtype=bool)).log_prob(continuous)
    assert jnp.allclose(continuous, mean + std * noise, atol=1e-5)
    assert jnp.allclose(log_prob, ref, atol=1e-4)
