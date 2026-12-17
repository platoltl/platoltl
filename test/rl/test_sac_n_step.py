"""Unit tests for the n-step return computation used in SAC._collect_steps."""

import jax.numpy as jnp

from platoltl.rl.sac import _window_bootstrap


def _compute_n_step_return(
    rew_seq: jnp.ndarray, done_seq: jnp.ndarray, gamma: float
) -> jnp.ndarray:
    """Replicates the n-step return logic from sac.py _collect_steps (lines 411–418)."""
    n_steps, num_envs = rew_seq.shape
    not_done_seq = 1.0 - done_seq.astype(jnp.float32)
    mask = jnp.concatenate(
        [jnp.ones((1, num_envs)), jnp.cumprod(not_done_seq[:-1], axis=0)], axis=0
    )  # mask[k] = prod_{j<k}(1 - done[j])
    discounts = jnp.array([gamma**k for k in range(n_steps)], dtype=jnp.float32)[
        :, None
    ]
    return jnp.sum(discounts * mask * rew_seq, axis=0)


class TestNStepReturn:
    def test_no_termination(self):
        gamma = 0.9
        rew_seq = jnp.array([[1.0], [2.0], [3.0]])
        done_seq = jnp.zeros((3, 1), dtype=bool)
        result = _compute_n_step_return(rew_seq, done_seq, gamma)
        expected = 1.0 + 0.9 * 2.0 + 0.81 * 3.0
        assert jnp.allclose(result, jnp.array([expected]), atol=1e-5)

    def test_n_steps_1_identity(self):
        gamma = 0.99
        rew_seq = jnp.array([[7.5]])
        done_seq = jnp.zeros((1, 1), dtype=bool)
        result = _compute_n_step_return(rew_seq, done_seq, gamma)
        assert jnp.allclose(result, jnp.array([7.5]), atol=1e-5)

    def test_early_termination_masks_subsequent_rewards(self):
        gamma = 0.9
        # Episode terminates at step index 2; rewards at steps 3 and 4 must be masked.
        rew_seq = jnp.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        done_seq = jnp.array([[False], [False], [True], [False], [False]])
        result = _compute_n_step_return(rew_seq, done_seq, gamma)
        expected = 1.0 + 0.9 * 2.0 + 0.9**2 * 3.0
        assert jnp.allclose(result, jnp.array([expected]), atol=1e-5)

    def test_termination_at_first_step(self):
        gamma = 0.9
        rew_seq = jnp.array([[1.0], [2.0], [3.0]])
        done_seq = jnp.array([[True], [False], [False]])
        result = _compute_n_step_return(rew_seq, done_seq, gamma)
        assert jnp.allclose(result, jnp.array([1.0]), atol=1e-5)

    def test_reward_strictly_after_termination_is_zero(self):
        # Canary: a large reward placed one step after termination must contribute nothing.
        gamma = 1.0
        rew_seq = jnp.array([[0.0], [0.0], [1.0], [999.0]])
        done_seq = jnp.array([[False], [False], [True], [False]])
        result = _compute_n_step_return(rew_seq, done_seq, gamma)
        assert jnp.allclose(result, jnp.array([1.0]), atol=1e-5)

    def test_multi_env_independent_masking(self):
        gamma = 0.9
        # env 0 terminates at step 1; env 1 never terminates.
        rew_seq = jnp.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        done_seq = jnp.array([[False, False], [True, False], [False, False]])
        result = _compute_n_step_return(rew_seq, done_seq, gamma)
        expected_0 = 1.0 + 0.9 * 2.0  # step 2 masked for env 0
        expected_1 = 1.0 + 0.9 * 2.0 + 0.81 * 3.0
        assert jnp.allclose(result[0], expected_0, atol=1e-5)
        assert jnp.allclose(result[1], expected_1, atol=1e-5)

    def test_window_bootstrap_no_boundary_runs_full_length(self):
        gamma = 0.9
        succ = jnp.array([[10.0], [11.0], [12.0]])
        done = jnp.zeros((3, 1), dtype=bool)
        obs, is_term, boot_gamma = _window_bootstrap(done, done, succ, gamma)
        assert jnp.allclose(obs, jnp.array([12.0]))  # the state 3 steps on
        assert not bool(is_term[0])
        assert jnp.allclose(boot_gamma, jnp.array([gamma**3]))

    def test_window_bootstrap_termination_zeroes_the_value(self):
        gamma = 0.9
        succ = jnp.array([[10.0], [11.0], [12.0]])
        done = jnp.array([[False], [True], [False]])
        obs, is_term, boot_gamma = _window_bootstrap(done, done, succ, gamma)
        assert jnp.allclose(obs, jnp.array([11.0]))
        assert bool(is_term[0])
        assert jnp.allclose(boot_gamma, jnp.array([gamma**2]))

    def test_window_bootstrap_truncation_still_bootstraps(self):
        # The distinction the flag exists for: same boundary, no termination, so the successor
        # keeps its value and only the discount to it is shortened.
        gamma = 0.9
        succ = jnp.array([[10.0], [11.0], [12.0]])
        done = jnp.array([[False], [True], [False]])
        term = jnp.zeros((3, 1), dtype=bool)
        obs, is_term, boot_gamma = _window_bootstrap(done, term, succ, gamma)
        assert jnp.allclose(obs, jnp.array([11.0]))
        assert not bool(is_term[0])
        assert jnp.allclose(boot_gamma, jnp.array([gamma**2]))

    def test_window_bootstrap_takes_the_first_boundary(self):
        gamma = 0.9
        succ = jnp.array([[10.0], [11.0], [12.0], [13.0]])
        done = jnp.array([[False], [True], [False], [True]])
        term = jnp.array([[False], [False], [False], [True]])
        obs, is_term, boot_gamma = _window_bootstrap(done, term, succ, gamma)
        assert jnp.allclose(obs, jnp.array([11.0]))
        assert not bool(
            is_term[0]
        )  # the later termination is outside the window's reach
        assert jnp.allclose(boot_gamma, jnp.array([gamma**2]))

    def test_window_bootstrap_termination_wins_a_shared_step(self):
        # Reaching the goal on the last permitted step raises both flags; V must be zero.
        gamma = 0.9
        succ = jnp.array([[10.0], [11.0]])
        done = jnp.array([[False], [True]])
        term = jnp.array([[False], [True]])
        _, is_term, _ = _window_bootstrap(done, term, succ, gamma)
        assert bool(is_term[0])

    def test_window_bootstrap_boundary_at_first_step(self):
        gamma = 0.9
        succ = jnp.array([[10.0], [11.0], [12.0]])
        done = jnp.array([[True], [False], [False]])
        term = jnp.zeros((3, 1), dtype=bool)
        obs, _, boot_gamma = _window_bootstrap(done, term, succ, gamma)
        assert jnp.allclose(obs, jnp.array([10.0]))
        assert jnp.allclose(boot_gamma, jnp.array([gamma]))

    def test_window_bootstrap_multi_env_independent(self):
        gamma = 0.9
        succ = jnp.array([[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]])
        done = jnp.array([[False, False], [True, False], [False, False]])
        term = jnp.array([[False, False], [True, False], [False, False]])
        obs, is_term, boot_gamma = _window_bootstrap(done, term, succ, gamma)
        assert jnp.allclose(obs, jnp.array([11.0, 22.0]))
        assert [bool(x) for x in is_term] == [True, False]
        assert jnp.allclose(boot_gamma, jnp.array([gamma**2, gamma**3]))

    def test_sparse_reward_reaches_buffer_correctly(self):
        # Simulates a 25-step window (n_steps=25) where a
        # sparse terminal reward arrives at the last step.
        n = 25
        gamma = 0.998
        rew_seq = jnp.zeros((n, 1)).at[-1, 0].set(1.0)
        done_seq = jnp.zeros((n, 1), dtype=bool).at[-1, 0].set(True)
        result = _compute_n_step_return(rew_seq, done_seq, gamma)
        expected = gamma ** (n - 1) * 1.0
        assert jnp.allclose(result, jnp.array([expected]), atol=1e-6)
