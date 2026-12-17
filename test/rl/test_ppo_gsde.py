"""gSDE: the marginal a held noise matrix has to keep producing.

Under `use_sde` the action is a reparametrization through a held noise matrix, but the loss
scores it under the analytic marginal. These tests pin the two together, pin the guards that
keep the exploration std tied to the noise matrix rather than the latent magnitude, and pin
the draw-step gating that keeps the held steps out of the surrogate.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.rl.actor.continuous_actor import ContinuousActor

IN_SIZE = 6
ACTION_DIM = 3
LATENT_DIM = 16
BATCH = 4


def _make_actor(use_epsilon: bool, **kwargs) -> ContinuousActor:
    return ContinuousActor(
        in_size=IN_SIZE,
        action_dim=ACTION_DIM,
        hidden_sizes=[16, LATENT_DIM],
        use_epsilon=use_epsilon,
        use_sde=True,
        key=jax.random.PRNGKey(0),
        **kwargs,
    )


def _set_log_std(actor: ContinuousActor, value: float) -> ContinuousActor:
    return eqx.tree_at(
        lambda a: a.sde_log_std, actor, jnp.full_like(actor.sde_log_std, value)
    )


def _theta_schedule(num_steps: int, k: int, num_envs: int, actor, key):
    """The held-theta carry update from `PPO._gsde_rollout_action`."""
    theta = jnp.zeros((num_envs, LATENT_DIM, ACTION_DIM))
    countdown = jnp.zeros(num_envs, dtype=jnp.int32)
    out = []
    for _ in range(num_steps):
        key, theta_key = jax.random.split(key)
        should_resample = countdown <= 0
        new_theta = actor.sample_sde_theta(theta_key, num_envs)
        theta = jnp.where(should_resample[:, None, None], new_theta, theta)
        countdown = jnp.where(should_resample, k - 1, countdown - 1)
        out.append(theta)
    return jnp.stack(out, axis=0)


class TestSdeThetaSchedule:
    def test_held_for_exactly_k_steps(self):
        actor = _make_actor(use_epsilon=False)
        k = 3
        seq = _theta_schedule(
            9, k=k, num_envs=2, actor=actor, key=jax.random.PRNGKey(2)
        )
        for block_start in range(0, 9, k):
            block = seq[block_start : block_start + k]
            for t in range(1, block.shape[0]):
                assert jnp.allclose(block[t], block[0])
            if block_start + k < seq.shape[0]:
                assert not jnp.allclose(seq[block_start + k], seq[block_start])

    def test_theta_shape(self):
        actor = _make_actor(use_epsilon=False)
        theta = actor.sample_sde_theta(jax.random.PRNGKey(1), BATCH)
        assert theta.shape == (BATCH, LATENT_DIM, ACTION_DIM)


class TestSigmaHat:
    def test_sigma_hat_matches_analytic_formula(self):
        actor = _make_actor(use_epsilon=False)
        features = jax.random.normal(jax.random.PRNGKey(3), (BATCH, IN_SIZE))
        encoded = jax.vmap(actor.encoder)(features)
        sigma = jnp.exp(actor.sde_log_std)
        expected = jnp.sqrt((encoded**2) @ (sigma**2) + 1e-8)
        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        assert jnp.allclose(dist.stddev(), expected + 1e-3, atol=1e-5)

    def test_feature_norm_decouples_std_from_latent_magnitude(self):
        """Without this the exploration std rides |z| upward instead of tracking sigma_eps."""
        features = jax.random.normal(jax.random.PRNGKey(12), (BATCH, IN_SIZE))
        normed = _make_actor(use_epsilon=False, sde_feature_norm=True)
        plain = _make_actor(use_epsilon=False, sde_feature_norm=False)
        z = jax.vmap(normed.encoder)(features)
        assert jnp.allclose(
            normed._sigma_hat(z), normed._sigma_hat(z * 100.0), atol=1e-4
        )
        assert not jnp.allclose(
            plain._sigma_hat(z), plain._sigma_hat(z * 100.0), atol=1e-4
        )

    def test_expln_curbs_growth_above_zero(self):
        """expln makes sigma_eps grow logarithmically, not exponentially, above log_std 0."""
        actor = _make_actor(use_epsilon=False, sde_use_expln=True)
        actor = _set_log_std(actor, 3.0)
        assert jnp.allclose(actor._sde_sigma(), jnp.log1p(3.0) + 1.0)
        plain = _set_log_std(_make_actor(use_epsilon=False), 3.0)
        assert jnp.all(plain._sde_sigma() > actor._sde_sigma())

    def test_log_std_max_clamps(self):
        actor = _make_actor(use_epsilon=False, sde_log_std_max=0.5)
        actor = _set_log_std(actor, 3.0)
        assert jnp.allclose(actor._sde_sigma(), jnp.exp(0.5))


class TestSampleActionsWithSde:
    def test_reparam_matches_distribution(self):
        actor = _make_actor(use_epsilon=False)
        features = jax.random.normal(jax.random.PRNGKey(4), (BATCH, IN_SIZE))
        theta = actor.sample_sde_theta(jax.random.PRNGKey(5), BATCH)

        continuous, log_prob = actor.sample_actions_with_sde(features, theta)

        encoded = jax.vmap(actor.encoder)(features)
        mean = jax.vmap(actor.action_mean)(encoded)
        expected = mean + jnp.einsum("bl,bla->ba", encoded, theta)
        assert jnp.allclose(continuous, expected, atol=1e-5)

        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        assert jnp.allclose(log_prob, dist.log_prob(continuous), atol=1e-5)

    def test_zero_theta_gives_mean(self):
        actor = _make_actor(use_epsilon=False)
        features = jax.random.normal(jax.random.PRNGKey(6), (BATCH, IN_SIZE))
        theta = jnp.zeros((BATCH, LATENT_DIM, ACTION_DIM))
        continuous, _ = actor.sample_actions_with_sde(features, theta)
        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        assert jnp.allclose(continuous, dist.mean(), atol=1e-5)

    def test_epsilon_path_log_prob_consistency(self):
        actor = _make_actor(use_epsilon=True)
        features = jax.random.normal(jax.random.PRNGKey(7), (BATCH, IN_SIZE))
        theta = actor.sample_sde_theta(jax.random.PRNGKey(8), BATCH)
        eps_mask = jnp.array([True, False, True, True])

        continuous, took_eps, log_prob = actor.sample_actions_with_sde(
            features, theta, jax.random.PRNGKey(9), eps_mask
        )
        assert continuous.shape == (BATCH, ACTION_DIM)
        assert took_eps.shape == (BATCH,)

        dist = actor(features, eps_mask)
        assert jnp.allclose(log_prob, dist.log_prob((continuous, took_eps)), atol=1e-5)

    def test_mode_is_mean(self):
        actor = _make_actor(use_epsilon=False)
        features = jax.random.normal(jax.random.PRNGKey(10), (BATCH, IN_SIZE))
        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        assert jnp.allclose(dist.mode(), dist.mean(), atol=1e-6)


class TestDrawStepGating:
    """The masked reductions in `PPO._loss_fn` must see only the draw steps."""

    def test_masked_reduction_ignores_held_steps(self):
        gae = jnp.array([1.0, 99.0, 99.0, 5.0, 99.0, 99.0])
        mask = jnp.array([True, False, False, True, False, False], dtype=gae.dtype)
        denom = jnp.maximum(jnp.sum(mask), 1.0)
        mean_m = jnp.sum(gae * mask) / denom
        var_m = jnp.sum(jnp.square(gae - mean_m) * mask) / denom

        draws = jnp.array([1.0, 5.0])
        assert jnp.allclose(mean_m, draws.mean())
        assert jnp.allclose(jnp.sqrt(var_m), draws.std())

    def test_all_true_mask_recovers_unmasked_mean(self):
        gae = jnp.array([1.0, 2.0, 3.0, 4.0])
        mask = jnp.ones_like(gae)
        denom = jnp.sum(mask)
        assert jnp.allclose(jnp.sum(gae * mask) / denom, gae.mean())
