"""Noise Repetition: what a held-noise action must still be.

Holding exploration noise across steps only stays sound because the stored log_prob is the
policy's own score of the action, so the clipped ratio has the same meaning it does on the
i.i.d. path. These tests pin that consistency and the hold schedule itself.
"""

import jax
import jax.numpy as jnp

from platoltl.rl.actor.continuous_actor import ContinuousActor

IN_SIZE = 6
ACTION_DIM = 3
BATCH = 4


def _make_actor(use_epsilon: bool) -> ContinuousActor:
    return ContinuousActor(
        in_size=IN_SIZE,
        action_dim=ACTION_DIM,
        hidden_sizes=[16, 16],
        state_dependent_std=True,
        use_epsilon=use_epsilon,
        key=jax.random.PRNGKey(0),
    )


def _noise_repeat_schedule(num_steps: int, k: int, num_envs: int, key: jax.Array):
    """The held-noise carry update from `PPO._held_noise_rollout_action`.

    Returns the (num_steps, num_envs, ACTION_DIM) sequence of per-step noise vectors.
    """
    noise = jnp.zeros((num_envs, ACTION_DIM))
    countdown = jnp.zeros(num_envs, dtype=jnp.int32)
    out = []
    for _ in range(num_steps):
        key, noise_key = jax.random.split(key)
        should_resample = countdown <= 0
        new_noise = jax.random.normal(noise_key, shape=noise.shape)
        noise = jnp.where(should_resample[:, None], new_noise, noise)
        countdown = jnp.where(should_resample, k - 1, countdown - 1)
        out.append(noise)
    return jnp.stack(out, axis=0)


class TestNoiseRepeatSchedule:
    def test_k1_resamples_every_step(self):
        seq = _noise_repeat_schedule(6, k=1, num_envs=2, key=jax.random.PRNGKey(1))
        for t in range(1, seq.shape[0]):
            assert not jnp.allclose(seq[t], seq[t - 1])

    def test_held_for_exactly_k_steps(self):
        k = 3
        seq = _noise_repeat_schedule(9, k=k, num_envs=2, key=jax.random.PRNGKey(2))
        for block_start in range(0, 9, k):
            block = seq[block_start : block_start + k]
            for t in range(1, block.shape[0]):
                assert jnp.allclose(block[t], block[0])
            if block_start + k < seq.shape[0]:
                assert not jnp.allclose(seq[block_start + k], seq[block_start])


class TestSampleActionsWithNoise:
    def test_action_dim_field(self):
        assert _make_actor(use_epsilon=False).action_dim == ACTION_DIM

    def test_reparam_matches_distribution_mean_std(self):
        actor = _make_actor(use_epsilon=False)
        features = jax.random.normal(jax.random.PRNGKey(3), (BATCH, IN_SIZE))
        noise = jax.random.normal(jax.random.PRNGKey(4), (BATCH, ACTION_DIM))

        continuous, log_prob = actor.sample_actions_with_noise(features, noise)

        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        expected = dist.mean() + dist.stddev() * noise
        assert jnp.allclose(continuous, expected, atol=1e-5)
        assert jnp.allclose(log_prob, dist.log_prob(continuous), atol=1e-5)

    def test_zero_noise_gives_mean(self):
        actor = _make_actor(use_epsilon=False)
        features = jax.random.normal(jax.random.PRNGKey(5), (BATCH, IN_SIZE))
        continuous, _ = actor.sample_actions_with_noise(
            features, jnp.zeros((BATCH, ACTION_DIM))
        )
        dist = actor(features, jnp.zeros(BATCH, dtype=bool))
        assert jnp.allclose(continuous, dist.mean(), atol=1e-5)

    def test_epsilon_path_log_prob_consistency(self):
        actor = _make_actor(use_epsilon=True)
        features = jax.random.normal(jax.random.PRNGKey(6), (BATCH, IN_SIZE))
        noise = jax.random.normal(jax.random.PRNGKey(7), (BATCH, ACTION_DIM))
        eps_mask = jnp.array([True, False, True, True])

        continuous, took_eps, log_prob = actor.sample_actions_with_noise(
            features, noise, jax.random.PRNGKey(8), eps_mask
        )
        assert continuous.shape == (BATCH, ACTION_DIM)
        assert took_eps.shape == (BATCH,)

        dist = actor(features, eps_mask)
        assert jnp.allclose(log_prob, dist.log_prob((continuous, took_eps)), atol=1e-5)

    def test_epsilon_masked_off_never_takes_epsilon(self):
        actor = _make_actor(use_epsilon=True)
        features = jax.random.normal(jax.random.PRNGKey(9), (BATCH, IN_SIZE))
        noise = jax.random.normal(jax.random.PRNGKey(10), (BATCH, ACTION_DIM))
        _, took_eps, _ = actor.sample_actions_with_noise(
            features, noise, jax.random.PRNGKey(11), jnp.zeros(BATCH, dtype=bool)
        )
        assert jnp.all(took_eps == 0)
