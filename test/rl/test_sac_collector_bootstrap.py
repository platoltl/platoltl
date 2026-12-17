"""What SAC's collectors store for an n-step window that hits an episode boundary.

Drives `_collect_steps` and `_collect_steps_sliding` over a scripted environment, so the checks
cover the wiring - which successor reaches `next_states`, which flag reaches `terminated`, which
exponent reaches `bootstrap_gamma` - and not only the arithmetic behind them.
"""

import jax
import jax.numpy as jnp
import pytest

from platoltl.environments.environment import EnvTransition
from platoltl.rl.sac import SAC, RewardScaleStats

GAMMA = 0.9
# What an auto-reset puts in `observation`; never a legitimate bootstrap.
RESET_OBS = -1.0


class _ScriptedEnv:
    """Replays per-step flags and successor observations, indexed by a step counter as the state.

    `terminal_observation` is each step's true successor; `observation` becomes RESET_OBS once
    the episode ends, matching how AutoResetWrapper diverges the two.
    """

    def __init__(
        self,
        terminated: list[bool],
        truncated: list[bool],
        succ_obs: list[float],
    ):
        self.terminated = jnp.asarray(terminated)
        self.truncated = jnp.asarray(truncated)
        self.succ_obs = jnp.asarray(succ_obs, dtype=jnp.float32)

    def step(self, key, state, action, params):
        terminated = self.terminated[state]
        truncated = self.truncated[state]
        succ = self.succ_obs[state][None]
        done = jnp.logical_or(terminated, truncated)
        return EnvTransition(
            state=state + 1,
            observation=jnp.where(done, RESET_OBS, succ),
            reward=jnp.ones((1,)),
            terminated=terminated[None],
            truncated=truncated[None],
            terminal_observation=succ,
            propositions=None,
            info={},
        )

    def action_space(self, params):
        return None  # neither Box nor Composite, so the continuity metric is skipped


class _Actor:
    action_dim = 1
    use_epsilon = False

    def sample_actions_with_noise(self, features, noise, key, eps_mask):
        return jnp.zeros((1, 1)), jnp.zeros((1,))

    def mean_action(self, features):
        return jnp.zeros((1, 1))


class _Backbone:
    def compute_features(self, obsv):
        return obsv


class _Model:
    actor = _Actor()
    backbone = _Backbone()


SUCC = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
NO_BOUNDARY = [False] * 6


def _sac(n_steps: int, n_steps_stride: int | None = None) -> SAC:
    return SAC(
        name="sac",
        total_timesteps=64,
        num_envs=1,
        buffer_size_per_env=8,
        batch_size=2,
        learning_starts=0,
        gamma=GAMMA,
        tau=0.005,
        lr_actor=1e-3,
        lr_critic=1e-3,
        lr_alpha=1e-3,
        nr_critic_updates_per_policy_update=1,
        nr_policy_updates_per_step=1,
        max_grad_norm=0.5,
        adam_eps=1e-8,
        adam_b2=0.999,
        n_steps=n_steps,
        n_steps_stride=n_steps_stride,
        noise_repeat_steps=1,
        use_reward_scaling=False,
    )


def _zero_stats() -> RewardScaleStats:
    return RewardScaleStats(jnp.zeros(()), jnp.zeros(()), jnp.zeros(()))


def _collect_fixed(terminated: list[bool], truncated: list[bool]):
    """One fixed-window collection over the script, returning the buffer entry it wrote."""
    alg = _sac(n_steps=4)
    env = _ScriptedEnv(terminated, truncated, SUCC)
    obsv = jnp.array([0.0])
    buffer, *_ = alg._collect_steps(
        _Model(),
        env,
        None,
        jnp.array(0),
        obsv,
        alg._init_buffer(obsv, action_dim=1),
        jax.random.key(0),
        _zero_stats(),
    )
    return buffer


def _collect_sliding(terminated: list[bool], truncated: list[bool]):
    """Sliding collection run until the aged window is the script's first four steps."""
    n_steps, n_stride = 4, 2
    alg = _sac(n_steps=n_steps, n_steps_stride=n_stride)
    env = _ScriptedEnv(terminated, truncated, SUCC)
    obsv = jnp.array([0.0])
    buffer = alg._init_buffer(obsv, action_dim=1)
    history = alg._init_history_buffer(obsv, action_dim=1)
    env_state = jnp.array(0)
    # The first two calls only warm the history; the third ages steps 0..3 into the window.
    for _ in range(3):
        buffer, history, env_state, obsv, _, _, _ = alg._collect_steps_sliding(
            _Model(),
            env,
            None,
            env_state,
            obsv,
            buffer,
            history,
            jax.random.key(0),
            _zero_stats(),
        )
    assert int(buffer.pos) == 1, "expected exactly one aged write"
    return buffer


COLLECTORS = pytest.mark.parametrize(
    "collect", [_collect_fixed, _collect_sliding], ids=["fixed", "sliding"]
)


@COLLECTORS
def test_truncation_stores_the_true_successor_and_bootstraps(collect):
    # Timeout at step 1: the entry keeps a bootstrap, off the successor the episode actually
    # had rather than the observation the reset installed.
    buf = collect(NO_BOUNDARY, [False, True, False, False, False, False])
    assert jnp.allclose(buf.next_states[0], SUCC[1])
    assert not bool(buf.terminated[0, 0])
    assert jnp.allclose(buf.bootstrap_gamma[0], GAMMA**2)


@COLLECTORS
def test_termination_marks_the_entry_terminal(collect):
    buf = collect([False, True, False, False, False, False], NO_BOUNDARY)
    assert bool(buf.terminated[0, 0])
    assert jnp.allclose(buf.bootstrap_gamma[0], GAMMA**2)


@COLLECTORS
def test_uninterrupted_window_runs_its_full_length(collect):
    buf = collect(NO_BOUNDARY, NO_BOUNDARY)
    assert jnp.allclose(buf.next_states[0], SUCC[3])
    assert not bool(buf.terminated[0, 0])
    assert jnp.allclose(buf.bootstrap_gamma[0], GAMMA**4)


@COLLECTORS
def test_the_first_boundary_wins(collect):
    # A truncation at step 1 and a termination at step 2: only the earlier one is in reach.
    buf = collect(
        [False, False, True, False, False, False],
        [False, True, False, False, False, False],
    )
    assert jnp.allclose(buf.next_states[0], SUCC[1])
    assert not bool(buf.terminated[0, 0])


@COLLECTORS
def test_no_entry_bootstraps_from_a_reset_observation(collect):
    # Timeout on the window's last step, where the reset observation is what a naive
    # "state n steps on" would pick up.
    buf = collect(NO_BOUNDARY, [False, False, False, True, False, False])
    assert not jnp.allclose(buf.next_states[0], RESET_OBS)
    assert jnp.allclose(buf.next_states[0], SUCC[3])
