"""Unit coverage for the noisy / imperfect predicate-label ablation (NeurIPS rebuttal).

Covers the three novel mechanisms wired for the RGBZone noise/offset ablation:

* Fig-1 runtime perceived-colour noise: ``RGBZoneEnv._perceive_rgbs`` (per-channel std
  = sigma/sqrt(3) so RMS-Euclidean displacement = sigma), routed to obs + noisy labels
  while ``state.zone_rgbs`` stays clean for the shadow.
* L2-ball labeling (``rgb_tol = 0.25`` Euclidean) with a genuine dead zone.
* Fig-2 precompute offset: ``param_sampling.apply_domain_offset`` (per-object isotropic ball
  offset, magnitude <= delta) and the zero-flip property for delta <= the domain's tolerance.

The sampler draws the palette under the ``rgb`` domain's own ``keepout`` (0.7), so these tests
assert against that declaration rather than a hand-built palette -- a hand-built one would state
the same separation a second time, free to drift from what the environment labels against.
"""

import dataclasses

import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.rgb_zone_env.pred_inst_sampler import RGBZoneEnvSampler
from platoltl.environments.param_sampling import apply_domain_offset
from test.conftest import make_shipped_env


# --------------------------------------------------------------------------- helpers
def _make_sampler(env, env_params, rgb_offset=0.0):
    # `env.alphabet` verbatim: no dataset attached, so the draw is over the whole `rgb` domain.
    return RGBZoneEnvSampler(
        alphabet=env.alphabet,
        num_idxs=env_params.num_idxs,
        zones_per_idx=env_params.zones_per_idx,
        rgb_offset=rgb_offset,
    )


def _rgb_domain(env):
    return env.alphabet.spec("at").args[0]


def _reset_state(key, sigma=0.0, rgb_offset=0.0):
    env, env_params = make_shipped_env("RGBZoneEnv", rgb_noise_sigma=sigma)
    sampler = _make_sampler(env, env_params, rgb_offset=rgb_offset)
    partial, _ = sampler.sample(key)
    return env, env._sample_reset(key, partial, env_params, None), env_params


# --------------------------------------------------------------------- Fig-1 perceive
def test_perceive_rgbs_identity_at_zero_sigma():
    env, params = make_shipped_env("RGBZoneEnv")  # rgb_noise_sigma == 0.0
    rgbs = jnp.array([[0.2, 0.4, 0.6], [0.5, 0.5, 0.5]], dtype=jnp.float32)
    perceived = env._perceive_rgbs(rgbs, jax.random.key(0), params)
    assert jnp.array_equal(perceived, rgbs)


def test_perceive_rgbs_clipped_to_unit_cube():
    env, params = make_shipped_env("RGBZoneEnv", rgb_noise_sigma=1.0)
    rgbs = jnp.array([[0.0, 1.0, 0.5]] * 64, dtype=jnp.float32)
    perceived = env._perceive_rgbs(rgbs, jax.random.key(1), params)
    assert float(perceived.min()) >= 0.0
    assert float(perceived.max()) <= 1.0


def test_perceive_rgbs_std_scaling_rms_equals_sigma():
    # per-channel std = sigma/sqrt(3) => RMS Euclidean displacement = sigma.
    sigma = 0.1
    env, params = make_shipped_env("RGBZoneEnv", rgb_noise_sigma=sigma)
    rgbs = jnp.full(
        (20000, 3), 0.5, dtype=jnp.float32
    )  # centred => negligible clipping
    perceived = env._perceive_rgbs(rgbs, jax.random.key(2), params)
    diff = perceived - rgbs
    per_channel_std = float(diff.std())
    rms_euclidean = float(jnp.sqrt((diff**2).sum(axis=1).mean()))
    assert abs(per_channel_std - sigma / jnp.sqrt(3.0)) < 0.005
    assert abs(rms_euclidean - sigma) < 0.01


# ------------------------------------------------------------------- L2-ball labeling
def test_l2_ball_dead_zone_matches_nothing():
    # A perceived colour 0.30 from every anchor (< half-sep 0.35, > tol 0.25) must match
    # NO predicate: the label demands "genuinely red", not "reddest of the options".
    env, state, params = _reset_state(jax.random.key(0))
    assert float(params.rgb_tol) == 0.25

    # Place the agent at some zone's centre, then perturb that zone's perceived colour
    # to sit 0.30 away from its own anchor along a fixed axis.
    param_rgb = state.pred_inst_params.at.rgb_0[0]
    zdist = jnp.linalg.norm(state.zone_rgbs - param_rgb[None, :], axis=1)
    zj = int(jnp.argmin(zdist))
    anchor = state.zone_rgbs[zj]
    # push 0.30 toward the cube interior (0.5) so it stays in [0,1]
    direction = jnp.sign(0.5 - anchor)
    direction = jnp.where(direction == 0, 1.0, direction)
    unit = direction / jnp.linalg.norm(direction)
    perturbed_rgbs = state.zone_rgbs.at[zj].set(anchor + 0.30 * unit)
    perturbed = dataclasses.replace(
        state, position=state.zone_centers[zj], perceived_zone_rgbs=perturbed_rgbs
    )
    props = env.compute_propositions(perturbed, params)
    # proposition 0's zone now perceived 0.30 from its anchor => outside its 0.25 shell.
    assert not bool(jnp.any(props == 0)), "0.30-from-anchor colour should match nothing"


def test_clean_and_noisy_props_identical_at_zero_sigma():
    env, state, params = _reset_state(jax.random.key(3), sigma=0.0)
    assert jnp.array_equal(state.perceived_zone_rgbs, state.zone_rgbs)
    noisy = env.compute_propositions(state, params)
    clean = env.compute_propositions_clean(state, params)
    assert jnp.array_equal(noisy, clean)


def test_noisy_labels_can_flip_vs_clean_at_high_sigma():
    # sigma pushed past the tolerance boundary should induce at least one false-negative
    # flip at a target zone (perceived colour crosses out of its 0.25 shell).
    key = jax.random.key(4)
    env, state, params = _reset_state(key, sigma=0.3)
    param_rgb = state.pred_inst_params.at.rgb_0[0]
    zdist = jnp.linalg.norm(state.zone_rgbs - param_rgb[None, :], axis=1)
    zj = int(jnp.argmin(zdist))
    base = dataclasses.replace(state, position=state.zone_centers[zj])
    clean_true = bool(jnp.any(env.compute_propositions_clean(base, params) == 0))
    flips = 0
    for i in range(200):
        k = jax.random.fold_in(key, i + 1)
        perturbed = dataclasses.replace(
            base, perceived_zone_rgbs=env._perceive_rgbs(base.zone_rgbs, k, params)
        )
        noisy_true = bool(jnp.any(env.compute_propositions(perturbed, params) == 0))
        if clean_true and not noisy_true:
            flips += 1
    assert clean_true, "agent placed at its target zone should be clean-true"
    assert flips > 0, "sigma=0.3 should induce false-negative label flips"


# --------------------------------------------------------------- Fig-2 offset sampler
def test_apply_domain_offset_identity_at_zero_delta():
    env, _ = make_shipped_env("RGBZoneEnv")
    rgbs = jnp.array([[0.2, 0.4, 0.6], [0.5, 0.5, 0.5]], dtype=jnp.float32)
    out = apply_domain_offset(jax.random.key(0), rgbs, _rgb_domain(env), 0.0)
    assert jnp.array_equal(out, rgbs)


def test_apply_domain_offset_bounded_by_delta():
    env, _ = make_shipped_env("RGBZoneEnv")
    delta = 0.2
    # interior colours => clipping never activates => realised offset == drawn magnitude.
    rgbs = jnp.full((256, 3), 0.5, dtype=jnp.float32)
    out = apply_domain_offset(jax.random.key(1), rgbs, _rgb_domain(env), delta)
    disp = jnp.linalg.norm(out - rgbs, axis=1)
    assert float(disp.max()) <= delta + 1e-5
    assert float(disp.min()) >= 0.0
    # non-degenerate: some zones actually move.
    assert float(disp.max()) > 0.0


def test_apply_domain_offset_clipped_to_the_domain():
    env, _ = make_shipped_env("RGBZoneEnv")
    rgbs = jnp.array([[0.0, 1.0, 0.0]] * 128, dtype=jnp.float32)  # cube corner
    out = apply_domain_offset(jax.random.key(2), rgbs, _rgb_domain(env), 0.25)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_offset_produces_zero_flips_for_delta_leq_tol():
    # delta <= rgb_tol: perturbed target stays inside its 0.25 shell and every distractor
    # is >= 0.45 (keepout 0.7 minus delta) from the pinned param => zero label flips. This is
    # the Fig-2 premise.
    delta = 0.25
    env, env_params = make_shipped_env("RGBZoneEnv")
    sampler = _make_sampler(env, env_params, rgb_offset=delta)
    key = jax.random.key(0)
    total_flips = 0
    total_checks = 0
    for i in range(40):
        k = jax.random.fold_in(key, 1000 + i)
        partial, _ = sampler.sample(k)
        st = env._sample_reset(k, partial, env_params, None)  # sigma == 0
        rgbs = st.pred_inst_params.at.rgb_0
        for p in range(len(env.propositions)):
            zdist = jnp.linalg.norm(st.zone_rgbs - rgbs[p][None, :], axis=1)
            zj = int(jnp.argmin(zdist))
            assert float(zdist[zj]) <= delta + 1e-5  # offset magnitude bound
            st2 = dataclasses.replace(st, position=st.zone_centers[zj])
            props = env.compute_propositions(st2, env_params)
            total_checks += 1
            if not bool(jnp.any(props == p)):
                total_flips += 1
    assert total_checks > 0
    assert total_flips == 0, "delta <= rgb_tol must produce zero label flips"
