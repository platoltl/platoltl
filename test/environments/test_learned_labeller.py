"""Synthetic labeller data, the cap-1 decision, and `LearnedLabellerWrapper`'s label path."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from omegaconf import OmegaConf

import platoltl
from platoltl.alg.common.wrappers import utils as wrap_utils
from platoltl.environments.environment import Environment
from platoltl.environments.rgb_zone_env.learned_labeller import (
    LearnedLabellerWrapper,
    LidarLabeller,
    decide,
    draw_world,
    load_labeller,
    save_labeller,
    synthetic_sample,
)
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from test.conftest import declare_new_env_class_traced

NUM_POSES = 4096


@pytest.fixture(scope="module")
def env_and_params():
    for method in (Environment.reset, Environment.sample_reset, Environment.step):
        declare_new_env_class_traced(method)
    return platoltl.make("RGBZoneEnv", {"at": 4})


class RuleLabeller(eqx.Module):
    """The env's labelling rule read off the lidar: an intense-enough bin of a matching colour."""

    min_intensity: float
    tol: float

    def __call__(self, rgb_lidar, anchors):
        rgb = (rgb_lidar[:, :3] + 1.0) / 2.0
        intensity = (rgb_lidar[:, 3] + 1.0) / 2.0
        hit = (rgb_lidar[:, 4] > 0.5) & (intensity >= self.min_intensity)
        close = jnp.linalg.norm(rgb[None] - anchors[:, None], axis=-1) <= self.tol
        return jnp.where(jnp.any(close & hit[None], axis=1), 10.0, -10.0)


def _rule(params) -> RuleLabeller:
    # A hair inside the edge, so float rounding at d == radius cannot split the two rules.
    return RuleLabeller(
        float(jnp.exp(-params.exp_gain * (params.zone_radius - 1e-4))), params.rgb_tol
    )


def _samples(env, params, sigma, delta, seed=0):
    keys = jax.random.split(jax.random.key(seed), NUM_POSES)

    def one(key):
        k_world, k_pose = jax.random.split(key)
        world = draw_world(env, params, k_world)
        return synthetic_sample(env, params, k_pose, world, sigma, delta)

    return jax.jit(jax.vmap(one))(keys)


def test_label_is_the_spatial_rule_under_bounded_offset(env_and_params):
    env, params = env_and_params
    s = _samples(env, params, sigma=0.35, delta=params.rgb_tol)
    assert bool(jnp.all(s.label == (s.signed_edge <= 0.0)))
    # Every anchor is admitted for its own zones, so each query has a finite edge distance.
    assert bool(jnp.all(jnp.isfinite(s.signed_edge)))
    assert 0.03 < float(jnp.mean(s.label)) < 0.2


def test_oracle_equals_label_without_noise(env_and_params):
    env, params = env_and_params
    s = _samples(env, params, sigma=0.0, delta=0.0)
    assert bool(jnp.all(s.oracle == s.label))
    assert not bool(jnp.any(s.inside_other & s.label))


def test_rule_on_synthetic_lidar_reproduces_label(env_and_params):
    env, params = env_and_params
    s = _samples(env, params, sigma=0.0, delta=0.0, seed=1)
    logits = jax.vmap(_rule(params))(s.rgb_lidar, s.anchors)
    # Poses within 0.1 mm of an edge sit on the rule's float margin; exclude them.
    clear = jnp.abs(s.signed_edge) > 1e-4
    assert bool(jnp.all(((logits > 0) == s.label) | ~clear))


def test_decide_keeps_at_most_one_and_the_most_probable():
    probs = jnp.array(
        [[0.6, 0.9, 0.2, 0.7], [0.4, 0.1, 0.3, 0.2], [0.5, 0.5, 0.0, 0.0]]
    )
    out = jax.vmap(decide, in_axes=(0, None))(probs, 0.5)
    assert out.tolist() == [
        [False, True, False, False],
        [False, False, False, False],
        [True, False, False, False],
    ]


def test_wrapper_labels_match_env_inside_and_outside_zones(env_and_params):
    env, params = env_and_params
    wrapper = LearnedLabellerWrapper(env, _rule(params), cutoff=0.5)
    state, _ = env.reset(jax.random.key(3), None, params)
    for zone in range(state.zone_centers.shape[0]):
        for offset in (0.0, 0.3, 0.5):
            placed = eqx.tree_at(
                lambda s: s.position,
                state,
                state.zone_centers[zone] + jnp.array([offset, 0.0]),
            )
            assert bool(
                jnp.all(
                    wrapper.compute_propositions(placed, params)
                    == env.compute_propositions(placed, params)
                )
            )
            transition = wrapper.step(
                jax.random.key(zone), placed, jnp.zeros(2), params
            )
            expected = env.step(jax.random.key(zone), placed, jnp.zeros(2), params)
            assert bool(jnp.all(transition.propositions == expected.propositions))


def test_save_load_and_config_hook(env_and_params, tmp_path, monkeypatch):
    env, params = env_and_params
    model = LidarLabeller(jax.random.key(0), width=8, depth=1)
    save_labeller(
        tmp_path / "RGBZoneEnv" / "labellers" / "toy", model, 0.7, {"note": 1}
    )
    loaded, cutoff, header = load_labeller(
        tmp_path / "RGBZoneEnv" / "labellers" / "toy"
    )
    assert cutoff == 0.7 and header["note"] == 1
    lidar = (
        jnp.zeros((params.num_lidar_bins, 5))
        .at[0]
        .set(jnp.array([0.2, 0.1, -0.3, 0.6, 1.0]))
    )
    anchors = jnp.full((4, 3), 0.5)
    assert bool(jnp.all(loaded(lidar, anchors) == model(lidar, anchors)))

    monkeypatch.setattr(wrap_utils, "DATA_DIR", tmp_path)
    cfg = OmegaConf.create({"env": {"name": "RGBZoneEnv"}})
    assert wrap_utils._with_learned_labeller(env, cfg) is env
    cfg.learned_labeller = {"name": "toy"}
    assert wrap_utils._with_learned_labeller(env, cfg).cutoff == 0.7
    cfg.learned_labeller.cutoff = 0.9
    assert wrap_utils._with_learned_labeller(env, cfg).cutoff == 0.9
    cfg.learned_labeller.cutoff = 0.0
    assert wrap_utils._with_learned_labeller(env, cfg).cutoff == 0.0


def test_wrapper_labels_match_env_under_a_time_limit(env_and_params):
    # The training stack applies the labeller over a `TimeLimitWrapper`.
    env, params = env_and_params
    limited = TimeLimitWrapper(env)
    wrapper = LearnedLabellerWrapper(limited, _rule(params), cutoff=0.5)
    state, _ = limited.reset(jax.random.key(4), None, params)
    inner = state.state
    for zone in range(inner.zone_centers.shape[0]):
        for offset in (0.0, 0.3, 0.5):
            placed = eqx.tree_at(
                lambda s: s.state.position,
                state,
                inner.zone_centers[zone] + jnp.array([offset, 0.0]),
            )
            assert bool(
                jnp.all(
                    wrapper.compute_propositions(placed, params)
                    == env.compute_propositions(placed.state, params)
                )
            )
            transition = wrapper.step(
                jax.random.key(zone), placed, jnp.zeros(2), params
            )
            expected = env.step(
                jax.random.key(zone), placed.state, jnp.zeros(2), params
            )
            assert bool(jnp.all(transition.propositions == expected.propositions))
