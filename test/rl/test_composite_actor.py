"""CompositeActor exploration parity with ContinuousActor.

Held exploration noise (plain or gSDE) drives only the continuous sub-action; the discrete
one is re-drawn each step. The action and log_prob the sampling methods return must match
the joint distribution `__call__` builds, since that is what the PPO loss recomputes.
"""

import jax
import jax.numpy as jnp
import pytest

from platoltl.rl.actor.composite_actor import CompositeActor

IN_SIZE = 6
CONT_DIM = 3
NUM_DISC = 3
LATENT_DIM = 16
BATCH = 4
EPS_MASK = jnp.array([True, False, True, True])


def _make_actor(use_epsilon: bool, use_sde: bool) -> CompositeActor:
    return CompositeActor(
        in_size=IN_SIZE,
        continuous_action_dim=CONT_DIM,
        num_discrete_actions=NUM_DISC,
        hidden_sizes=[16, LATENT_DIM],
        use_epsilon=use_epsilon,
        use_sde=use_sde,
        key=jax.random.PRNGKey(0),
    )


def _features(seed: int) -> jax.Array:
    return jax.random.normal(jax.random.PRNGKey(seed), (BATCH, IN_SIZE))


class TestCall:
    def test_epsilon_off_yields_joint(self):
        actor = _make_actor(use_epsilon=False, use_sde=False)
        dist = actor(_features(1), jnp.zeros(BATCH, dtype=bool))
        continuous, discrete = dist.sample(seed=jax.random.PRNGKey(2))
        assert continuous.shape == (BATCH, CONT_DIM)
        assert discrete.shape == (BATCH,)
        assert jnp.all((discrete >= 0) & (discrete < NUM_DISC))
        assert dist.log_prob((continuous, discrete)).shape == (BATCH,)

    def test_epsilon_on_wraps_joint_and_honours_mask(self):
        actor = _make_actor(use_epsilon=True, use_sde=False)
        dist = actor(_features(3), EPS_MASK)
        (continuous, discrete), took_eps = dist.sample(seed=jax.random.PRNGKey(4))
        assert continuous.shape == (BATCH, CONT_DIM)
        assert discrete.shape == (BATCH,)
        assert took_eps[1] == 0  # masked-off env can never take epsilon


class TestSampleActionsWithNoise:
    def test_reparam_and_log_prob_consistency(self):
        actor = _make_actor(use_epsilon=False, use_sde=False)
        features = _features(5)
        noise = jax.random.normal(jax.random.PRNGKey(6), (BATCH, CONT_DIM))

        (continuous, discrete), log_prob = actor.sample_actions_with_noise(
            features, noise, jax.random.PRNGKey(7)
        )

        _, mean, std = actor._encoded_mean_std(features)
        assert jnp.allclose(continuous, mean + std * noise, atol=1e-5)
        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        assert jnp.allclose(log_prob, dist.log_prob((continuous, discrete)), atol=1e-5)

    def test_key_moves_only_the_discrete_sub_action(self):
        actor = _make_actor(use_epsilon=False, use_sde=False)
        features = _features(8)
        noise = jax.random.normal(jax.random.PRNGKey(9), (BATCH, CONT_DIM))

        (cont_a, _), _ = actor.sample_actions_with_noise(
            features, noise, jax.random.PRNGKey(10)
        )
        (cont_b, _), _ = actor.sample_actions_with_noise(
            features, noise, jax.random.PRNGKey(11)
        )
        assert jnp.allclose(cont_a, cont_b, atol=1e-6)

        discs = jnp.stack(
            [
                actor.sample_actions_with_noise(features, noise, jax.random.PRNGKey(s))[
                    0
                ][1]
                for s in range(40)
            ]
        )
        assert jnp.unique(discs).shape[0] > 1

    def test_epsilon_path_log_prob_consistency(self):
        actor = _make_actor(use_epsilon=True, use_sde=False)
        features = _features(13)
        noise = jax.random.normal(jax.random.PRNGKey(14), (BATCH, CONT_DIM))

        (continuous, discrete), took_eps, log_prob = actor.sample_actions_with_noise(
            features, noise, jax.random.PRNGKey(15), EPS_MASK
        )
        dist = actor(features, EPS_MASK)
        expected = dist.log_prob(((continuous, discrete), took_eps))
        assert jnp.allclose(log_prob, expected, atol=1e-5)

    def test_requires_key(self):
        actor = _make_actor(use_epsilon=False, use_sde=False)
        noise = jax.random.normal(jax.random.PRNGKey(17), (BATCH, CONT_DIM))
        with pytest.raises(ValueError, match="needs a key"):
            actor.sample_actions_with_noise(_features(16), noise)


class TestSde:
    def test_theta_held_for_exactly_k_steps(self):
        actor = _make_actor(use_epsilon=False, use_sde=True)
        k, num_envs, num_steps = 3, 2, 9
        theta = jnp.zeros((num_envs, LATENT_DIM, CONT_DIM))
        countdown = jnp.zeros(num_envs, dtype=jnp.int32)
        key = jax.random.PRNGKey(18)
        seq = []
        for _ in range(num_steps):
            key, theta_key = jax.random.split(key)
            should_resample = countdown <= 0
            new_theta = actor.sample_sde_theta(theta_key, num_envs)
            theta = jnp.where(should_resample[:, None, None], new_theta, theta)
            countdown = jnp.where(should_resample, k - 1, countdown - 1)
            seq.append(theta)
        seq = jnp.stack(seq)
        assert seq.shape == (num_steps, num_envs, LATENT_DIM, CONT_DIM)
        for start in range(0, num_steps, k):
            block = seq[start : start + k]
            assert jnp.allclose(block, block[0])
            if start + k < num_steps:
                assert not jnp.allclose(seq[start + k], seq[start])

    def test_sigma_hat_matches_analytic_marginal(self):
        actor = _make_actor(use_epsilon=False, use_sde=True)
        features = _features(20)
        encoded = jax.vmap(actor.encoder)(features)
        sigma = jnp.exp(actor.sde_log_std)
        expected = jnp.sqrt((encoded**2) @ (sigma**2) + 1e-8)
        cont_dist = actor(features, jnp.zeros(BATCH, dtype=bool)).distributions[0]
        assert jnp.allclose(cont_dist.stddev(), expected + 1e-3, atol=1e-5)

    def test_reparam_and_log_prob_consistency(self):
        actor = _make_actor(use_epsilon=False, use_sde=True)
        features = _features(21)
        theta = actor.sample_sde_theta(jax.random.PRNGKey(22), BATCH)

        (continuous, discrete), log_prob = actor.sample_actions_with_sde(
            features, theta, jax.random.PRNGKey(23)
        )

        encoded = jax.vmap(actor.encoder)(features)
        mean = jax.vmap(actor.cont_action_mean)(encoded)
        assert jnp.allclose(
            continuous, mean + jnp.einsum("bl,bla->ba", encoded, theta), atol=1e-5
        )
        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        assert jnp.allclose(log_prob, dist.log_prob((continuous, discrete)), atol=1e-5)

    def test_epsilon_path_log_prob_consistency(self):
        actor = _make_actor(use_epsilon=True, use_sde=True)
        features = _features(30)
        theta = actor.sample_sde_theta(jax.random.PRNGKey(31), BATCH)

        (continuous, discrete), took_eps, log_prob = actor.sample_actions_with_sde(
            features, theta, jax.random.PRNGKey(32), EPS_MASK
        )
        dist = actor(features, EPS_MASK)
        expected = dist.log_prob(((continuous, discrete), took_eps))
        assert jnp.allclose(log_prob, expected, atol=1e-5)

    def test_requires_key(self):
        actor = _make_actor(use_epsilon=False, use_sde=True)
        theta = actor.sample_sde_theta(jax.random.PRNGKey(34), BATCH)
        with pytest.raises(ValueError, match="needs a key"):
            actor.sample_actions_with_sde(_features(33), theta)


DISC_MASK = jnp.array([True, False, True, False])
NO_EPS = jnp.zeros(BATCH, dtype=bool)


class TestDiscreteMask:
    """A masked step drops the discrete term from log_prob and entropy, and nothing else."""

    def test_log_prob_loses_exactly_the_discrete_term(self):
        actor = _make_actor(use_epsilon=False, use_sde=False)
        features = _features(40)
        masked = actor(features, NO_EPS, DISC_MASK)
        action = masked.sample(seed=jax.random.PRNGKey(41))
        _, disc_dist = masked.distributions

        dropped = actor(features, NO_EPS).log_prob(action) - masked.log_prob(action)
        assert jnp.allclose(
            dropped, jnp.where(DISC_MASK, 0.0, disc_dist.log_prob(action[1])), atol=1e-6
        )

    def test_entropy_loses_exactly_the_discrete_term(self):
        actor = _make_actor(use_epsilon=False, use_sde=False)
        features = _features(42)
        masked = actor(features, NO_EPS, DISC_MASK)
        _, disc_dist = masked.distributions

        dropped = actor(features, NO_EPS).entropy() - masked.entropy()
        assert jnp.allclose(
            dropped, jnp.where(DISC_MASK, 0.0, disc_dist.entropy()), atol=1e-6
        )

    def test_sampling_is_unaffected(self):
        actor = _make_actor(use_epsilon=False, use_sde=False)
        features = _features(43)
        key = jax.random.PRNGKey(44)
        cont_m, disc_m = actor(features, NO_EPS, DISC_MASK).sample(seed=key)
        cont_u, disc_u = actor(features, NO_EPS).sample(seed=key)
        assert jnp.allclose(cont_m, cont_u)
        assert jnp.array_equal(disc_m, disc_u)

    @pytest.mark.parametrize("use_sde", [False, True])
    def test_sampling_paths_score_under_the_masked_joint(self, use_sde):
        """The rollout score and the one the loss recomputes must be masked identically."""
        actor = _make_actor(use_epsilon=True, use_sde=use_sde)
        features = _features(45)
        if use_sde:
            held = actor.sample_sde_theta(jax.random.PRNGKey(46), BATCH)
            sample = actor.sample_actions_with_sde
        else:
            held = jax.random.normal(jax.random.PRNGKey(46), (BATCH, CONT_DIM))
            sample = actor.sample_actions_with_noise

        (continuous, discrete), took_eps, log_prob = sample(
            features, held, jax.random.PRNGKey(47), EPS_MASK, DISC_MASK
        )
        expected = actor(features, EPS_MASK, DISC_MASK).log_prob(
            ((continuous, discrete), took_eps)
        )
        assert jnp.allclose(log_prob, expected, atol=1e-5)
