"""FastSAC: off-policy SAC with replay buffer and optional distributional critic."""

import math
from collections.abc import Callable
from typing import NamedTuple, override

import equinox as eqx
import jax
import jax.experimental
import jax.numpy as jnp
import optax
from jax.experimental import io_callback
from jaxtyping import PyTree

from platoltl.environments.environment import Environment, EnvParams
from platoltl.environments.spaces import Box, Composite
from platoltl.environments.wrappers.wrapper import EnvWrapper
from platoltl.rl import curriculum_progress, episode_stagger, shaping_scales
from platoltl.rl.actor.utils.epsilon_distribution import EPS_LOGIT_CLIP, MASK_FALSE_LOGIT
from platoltl.rl.algorithm import RLAlgorithm
from platoltl.rl.sac_model import SACModel
from platoltl.utils import eqx_utils
from platoltl.utils.eqx_utils import create_filter_spec


class SACConfig(NamedTuple):
    name: str
    total_timesteps: int
    num_envs: int
    buffer_size_per_env: int
    batch_size: int
    learning_starts: int
    gamma: float
    tau: float
    lr_actor: float
    lr_critic: float
    lr_alpha: float
    target_entropy: float
    nr_critic_updates_per_policy_update: int
    nr_policy_updates_per_step: int
    max_grad_norm: float
    adam_eps: float
    adam_b2: float
    n_steps: int
    noise_repeat_steps: int
    use_reward_scaling: bool
    backbone_gradient: tuple[str, ...] = ("actor", "critic")
    use_per: bool = False
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    per_beta_end_timesteps: int | None = None  # if None, defaults to total_timesteps
    per_eps: float = 1e-6
    n_steps_stride: int | None = (
        None  # if None, falls back to n_steps (original behaviour)
    )
    deterministic: bool = True
    auto_tune_alpha: bool = True  # if False, alpha is fixed at exp(log_alpha_init)
    # ε-greedy rollout floor for the epsilon (discrete commit) action.
    # When > 0, the Bernoulli sample during data collection uses
    # max(epsilon_explore_floor, p_natural) on mask=True states *that are still
    # uncertain* (see `epsilon_explore_confidence_threshold` below). The actor
    # loss and stored log_probs are unaffected — gradients still flow against
    # the true p_natural.
    # Rationale: the ε action is a one-shot, non-MDP-affecting discrete decision.
    # For reach-stay-style LDBAs the optimal commit policy is deterministic
    # (commit ASAP). Standard SAC entropy regularization treats it as a
    # stochastic-optimum decision, which is the wrong abstraction and causes
    # pre-discovery α-collapse traps.
    epsilon_explore_floor: float = 0.5
    # Confidence threshold on |eps_logit| that gates the ε-greedy floor. The
    # floor only applies on mask=True states where |eps_logit| < threshold;
    # once the head commits in either direction (logit ≫ +τ → take ε, or
    # logit ≪ −τ → don't), the rollout respects the policy's natural sample.
    # Generalises the un-gated floor to state-dependent-optimum LDBAs like
    # `(¬a U b) | FG a` where the optimal commit policy varies by state.
    # MUST be paired with zero-init of the ε-head — see SACContinuousActor.
    # τ=2.0 ⇒ floor active for p ∈ (~0.12, ~0.88); set to 0.0 to disable the
    # gate and recover the un-gated floor behaviour.
    epsilon_explore_confidence_threshold: float = 2.0
    # Reward-shaping scale refresh (see `platoltl.rl.shaping_scales`). Only consulted when the
    # rollout carries shaping samples. `kappa_lambda = 0` pins κ at its initial 1.0, so a run
    # that does not set these is unaffected by them.
    kappa_q: float = 0.1
    kappa_lambda: float = 0.0
    kappa_min: float = 0.1
    kappa_max: float = 10.0
    kappa_n_min: int = 1
    # Ablations: false pins the factor at its initial 1 (g̃ = 1 / κ = 1 respectively).
    calibrate_g_tilde: bool = True
    calibrate_kappa: bool = True


def _has_sparse_critic(model: SACModel) -> bool:
    """Whether the model carries a dedicated sparse head, as a trace-time structural fact.

    Gating on this rather than on a config flag keeps a model built without the head free of
    every sparse term, so an unshaped run traces the same graph it did before shaping existed.
    """
    return getattr(model, "sparse_critic", None) is not None


class ReplayBuffer(NamedTuple):
    states: PyTree
    next_states: PyTree
    actions: jax.Array
    rewards: jax.Array
    sparse_returns: jax.Array  # (buf_size_per_env, num_envs); un-shaped n-step return
    # True only where the window's episode boundary was an environment-decided ending, past which
    # the value is zero. A window cut short by a timeout bootstraps from `next_states` like any
    # other, since `next_states` holds the boundary's true successor rather than a reset state.
    terminated: jax.Array
    # (buf_size_per_env, num_envs); the discount reaching `next_states`, which is short of
    # gamma**n_steps for a window that ended early.
    bootstrap_gamma: jax.Array
    pos: jax.Array
    size: jax.Array
    priorities: (
        jax.Array
    )  # (buf_size_per_env, num_envs); raw priorities before alpha exponent
    max_priority: jax.Array  # scalar; new entries are initialised to this value


class HistoryBuffer(NamedTuple):
    obs: PyTree  # (n_steps, num_envs, *obs_shape)
    # (n_steps, num_envs, *obs_shape); the true successor of each step, which differs from the
    # next entry of `obs` at an episode boundary, where `obs` has already been reset.
    succ_obs: PyTree
    actions: jax.Array  # (n_steps, num_envs, action_dim)
    rewards: jax.Array  # (n_steps, num_envs)
    sparse_rewards: jax.Array  # (n_steps, num_envs); un-shaped per-step reward
    dones: jax.Array  # (n_steps, num_envs) bool
    # (n_steps, num_envs) bool; of those endings, the ones that were not timeouts.
    terminated: jax.Array
    step_count: jax.Array  # scalar int32; gates buffer writes until history is warm


class RewardScaleStats(NamedTuple):
    return_mean: jax.Array
    return_sq_mean: jax.Array
    return_max: jax.Array


class SACTrainState(NamedTuple):
    model: SACModel
    actor_opt_state: optax.OptState
    critic_opt_state: optax.OptState
    backbone_opt_state: optax.OptState
    alpha_opt_state: optax.OptState
    reward_scale_stats: RewardScaleStats
    # None when the model carries no sparse head, which `_has_sparse_critic` decides at trace
    # time, so the train state's structure is fixed for a run.
    sparse_critic_opt_state: optax.OptState | None = None


def _update_reward_stats(
    stats: RewardScaleStats, returns: jax.Array, ema_alpha: float = 0.01
) -> RewardScaleStats:
    """Update exponential moving averages of return statistics from a batch of n-step returns."""
    batch_mean = jnp.mean(returns)
    batch_sq_mean = jnp.mean(jnp.square(returns))
    batch_max = jnp.max(jnp.abs(returns))
    return RewardScaleStats(
        return_mean=(1 - ema_alpha) * stats.return_mean + ema_alpha * batch_mean,
        return_sq_mean=(1 - ema_alpha) * stats.return_sq_mean
        + ema_alpha * batch_sq_mean,
        return_max=jnp.maximum(stats.return_max * (1 - 2 * ema_alpha), batch_max),
    )


def _reward_scale(stats: RewardScaleStats, v_min: float, v_max: float) -> jax.Array:
    """Compute the FlashSAC adaptive reward scale factor (σ_G)."""
    g_max = (v_max - v_min) / 2.0
    variance = jax.lax.stop_gradient(stats.return_sq_mean - stats.return_mean**2)
    std_g = jnp.sqrt(jnp.maximum(variance, 1e-6))
    abs_max_norm = jax.lax.stop_gradient(stats.return_max) / g_max
    return jnp.maximum(jnp.maximum(std_g, abs_max_norm), 1e-6)


def _normalise_reward(
    r: jax.Array, stats: RewardScaleStats, v_min: float, v_max: float
) -> jax.Array:
    """Scale rewards to fit within the C51 atom support (FlashSAC adaptive reward scaling)."""
    return r / _reward_scale(stats, v_min, v_max)


def _categorical_project(  # noqa: PLR0913
    rewards: jax.Array,
    not_dones: jax.Array,
    target_probs: jax.Array,
    support: jax.Array,
    v_min: float,
    v_max: float,
    gamma: jax.Array,
    nr_atoms: int,
    deterministic: bool = True,
) -> jax.Array:
    """C51 categorical projection of the Bellman target onto fixed atom support.

    `gamma` is per-entry, since an n-step window that ended early bootstraps from fewer steps on.
    """
    batch_size = rewards.shape[0]
    delta_z = (v_max - v_min) / (nr_atoms - 1)

    target_support = jnp.clip(
        rewards[:, None] + gamma[:, None] * not_dones[:, None] * support[None, :],
        v_min,
        v_max,
    )
    b = (target_support - v_min) / delta_z
    lo = jnp.clip(jnp.floor(b).astype(jnp.int32), 0, nr_atoms - 1)
    hi = jnp.clip(jnp.ceil(b).astype(jnp.int32), 0, nr_atoms - 1)

    lower_contrib = target_probs * (hi.astype(jnp.float32) - b)
    upper_contrib = target_probs * (b - lo.astype(jnp.float32))

    if deterministic:

        def scan_fn(_, k):
            lower = jnp.sum(lower_contrib * (lo == k), axis=-1)
            upper = jnp.sum(upper_contrib * (hi == k), axis=-1)
            return _, lower + upper

        _, proj_t = jax.lax.scan(scan_fn, None, jnp.arange(nr_atoms))
        return proj_t.T
    else:
        batch_idx = jnp.arange(batch_size)[:, None] * jnp.ones(
            (1, nr_atoms), dtype=jnp.int32
        )
        flat_batch = batch_idx.reshape(-1)
        flat_indices_l = flat_batch * nr_atoms + lo.reshape(-1)
        flat_indices_u = flat_batch * nr_atoms + hi.reshape(-1)

        proj = jnp.zeros((batch_size * nr_atoms,))
        proj = proj.at[flat_indices_l].add(lower_contrib.reshape(-1))
        proj = proj.at[flat_indices_u].add(upper_contrib.reshape(-1))
        return proj.reshape(batch_size, nr_atoms)


def _window_bootstrap(
    done_win: jax.Array,
    term_win: jax.Array,
    succ_win: PyTree,
    gamma: float,
) -> tuple[PyTree, jax.Array, jax.Array]:
    """Where an n-step window bootstraps from: the successor state, whether that state is
    terminal, and the discount reaching it.

    The window is cut at its first episode boundary, or runs its full length if it holds none.
    A boundary that was a timeout still bootstraps, so `succ_win` must hold each step's true
    successor and not the observation an auto-reset put in its place.
    """
    n_steps, num_envs = done_win.shape
    any_done = jnp.any(done_win, axis=0)  # (num_envs,)
    # Clamped rather than branched: with no boundary the window's last successor is the state
    # n_steps on, which is what a full-length window bootstraps from anyway.
    k = jnp.where(any_done, jnp.argmax(done_win, axis=0), n_steps - 1)  # (num_envs,)
    env_idx = jnp.arange(num_envs)
    boot_obs = jax.tree.map(lambda x: x[k, env_idx], succ_win)
    is_terminal = jnp.logical_and(any_done, term_win[k, env_idx])
    exponent = jnp.where(any_done, k + 1, n_steps)
    return boot_obs, is_terminal, gamma ** exponent.astype(jnp.float32)


def _add_to_buffer(  # noqa: PLR0913
    buffer: ReplayBuffer,
    obsv: PyTree,
    next_obsv: PyTree,
    actions: jax.Array,
    rewards: jax.Array,
    sparse_returns: jax.Array,
    terminated: jax.Array,
    bootstrap_gamma: jax.Array,
    buffer_size_per_env: int,
) -> ReplayBuffer:
    pos = buffer.pos % buffer_size_per_env
    new_states = jax.tree.map(lambda s, x: s.at[pos].set(x), buffer.states, obsv)
    new_next_states = jax.tree.map(
        lambda s, x: s.at[pos].set(x), buffer.next_states, next_obsv
    )
    new_priorities = buffer.priorities.at[pos].set(
        jnp.broadcast_to(buffer.max_priority, (buffer.priorities.shape[1],))
    )
    return buffer._replace(
        states=new_states,
        next_states=new_next_states,
        actions=buffer.actions.at[pos].set(actions),
        rewards=buffer.rewards.at[pos].set(rewards),
        sparse_returns=buffer.sparse_returns.at[pos].set(sparse_returns),
        terminated=buffer.terminated.at[pos].set(terminated),
        bootstrap_gamma=buffer.bootstrap_gamma.at[pos].set(bootstrap_gamma),
        pos=buffer.pos + 1,
        size=jnp.minimum(buffer.size + 1, buffer_size_per_env),
        priorities=new_priorities,
    )


def _sample_batch(
    buffer: ReplayBuffer,
    key: jax.Array,
    batch_size: int,
    num_envs: int,
) -> tuple[PyTree, PyTree, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    k1, k2 = jax.random.split(key)
    time_idx = jax.random.randint(k1, (batch_size,), 0, buffer.size)
    env_idx = jax.random.randint(k2, (batch_size,), 0, num_envs)
    obs = jax.tree.map(lambda s: s[time_idx, env_idx], buffer.states)
    next_obs = jax.tree.map(lambda s: s[time_idx, env_idx], buffer.next_states)
    actions = buffer.actions[time_idx, env_idx]
    rewards = buffer.rewards[time_idx, env_idx]
    sparse_returns = buffer.sparse_returns[time_idx, env_idx]
    terminated = buffer.terminated[time_idx, env_idx]
    bootstrap_gamma = buffer.bootstrap_gamma[time_idx, env_idx]
    return obs, next_obs, actions, rewards, sparse_returns, terminated, bootstrap_gamma


def _sample_batch_per(
    buffer: ReplayBuffer,
    key: jax.Array,
    batch_size: int,
    num_envs: int,
    alpha: float,
    beta: jax.Array,
    eps: float,
    replace: bool = True,
) -> tuple[
    PyTree,
    PyTree,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Priority-weighted batch sampling for PER.

    Returns obs, next_obs, actions, rewards, sparse_returns, terminated, bootstrap_gamma,
    flat_indices, is_weights.
    flat_indices index the flattened (buf_size * num_envs,) priority array (C-order).
    is_weights are normalised IS correction weights in [0, 1].
    """
    buf_size = buffer.priorities.shape[0]
    # Valid mask: time index < buffer.size (same for all envs at a given time)
    time_valid = jnp.arange(buf_size) < buffer.size  # (buf_size,)
    flat_valid = jnp.repeat(time_valid, num_envs)  # (buf_size * num_envs,)
    flat_priorities = buffer.priorities.reshape(-1)
    masked_p = jnp.where(flat_valid, jnp.maximum(flat_priorities, eps), 0.0)
    alpha_p = jnp.where(flat_valid, jnp.power(masked_p, alpha), 0.0)
    total = alpha_p.sum()
    probs = alpha_p / jnp.maximum(total, 1e-30)

    flat_indices = jax.random.choice(
        key, probs.shape[0], (batch_size,), replace=replace, p=probs
    )
    time_idx = flat_indices // num_envs
    env_idx = flat_indices % num_envs

    obs = jax.tree.map(lambda s: s[time_idx, env_idx], buffer.states)
    next_obs = jax.tree.map(lambda s: s[time_idx, env_idx], buffer.next_states)
    actions = buffer.actions[time_idx, env_idx]
    rewards = buffer.rewards[time_idx, env_idx]
    sparse_returns = buffer.sparse_returns[time_idx, env_idx]
    terminated = buffer.terminated[time_idx, env_idx]
    bootstrap_gamma = buffer.bootstrap_gamma[time_idx, env_idx]

    n_valid = jnp.maximum(buffer.size * num_envs, 1).astype(jnp.float32)
    sampled_probs = probs[flat_indices]
    # Guard against 0^{-beta}=inf (float32 edge case where cumsum doesn't reach 1.0
    # and the sampled index gets probs=0) and against inf/inf=NaN in normalisation.
    is_weights = jnp.power(jnp.maximum(sampled_probs * n_valid, 1e-10), -beta)
    is_weights = is_weights / jnp.maximum(is_weights.max(), 1e-10)
    return (
        obs,
        next_obs,
        actions,
        rewards,
        sparse_returns,
        terminated,
        bootstrap_gamma,
        flat_indices,
        is_weights,
    )


def _update_priorities(
    buffer: ReplayBuffer,
    flat_indices: jax.Array,
    td_errors: jax.Array,
    eps: float,
) -> ReplayBuffer:
    """Scatter new priorities to the sampled positions and update max_priority."""
    new_p = jnp.abs(td_errors) + eps
    flat_p = (
        buffer.priorities.reshape(-1).at[flat_indices].set(new_p, unique_indices=True)
    )
    return buffer._replace(
        priorities=flat_p.reshape(buffer.priorities.shape),
        max_priority=jnp.maximum(buffer.max_priority, jnp.max(new_p)),
    )


def _soft_update(online: PyTree, target: PyTree, tau: float) -> PyTree:
    return jax.tree.map(lambda c, t: tau * c + (1.0 - tau) * t, online, target)


class SAC(RLAlgorithm):
    """FastSAC: off-policy Soft Actor-Critic with replay buffer."""

    config: SACConfig
    _auto_target_entropy: bool = eqx.field(static=True)

    def __init__(self, target_entropy="auto", **kwargs):
        auto = isinstance(target_entropy, str) and target_entropy == "auto"
        te_val = -1.0 if auto else float(target_entropy)
        if "backbone_gradient" in kwargs:
            bg = tuple(kwargs["backbone_gradient"])
            invalid = set(bg) - {"actor", "critic"}
            if invalid:
                raise ValueError(
                    f"backbone_gradient contains unknown sources: {invalid}"
                )
            kwargs["backbone_gradient"] = bg
        self.config = SACConfig(target_entropy=te_val, **kwargs)
        self._auto_target_entropy = auto

    @override
    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def train(  # noqa: PLR0915
        self,
        model: SACModel,
        env: Environment | EnvWrapper,
        env_params: EnvParams,
        key: jax.Array,
        callback: Callable | None = None,
        callback_freq: int | None = None,
        seed: jax.Array | None = None,
    ) -> SACModel:
        # Resolve target entropy
        target_entropy = (
            -(
                float(model.actor.action_dim)
                + (math.log(2) if model.actor.use_epsilon else 0.0)
            )
            if self._auto_target_entropy
            else self.config.target_entropy
        )

        # Build optimizers
        def _make_optim(lr: float) -> optax.GradientTransformation:
            return optax.chain(
                optax.clip_by_global_norm(self.config.max_grad_norm),
                optax.adam(lr, b2=self.config.adam_b2, eps=self.config.adam_eps),
            )

        actor_optim = _make_optim(self.config.lr_actor)
        critic_optim = _make_optim(self.config.lr_critic)
        alpha_optim = optax.adam(
            self.config.lr_alpha, b2=self.config.adam_b2, eps=self.config.adam_eps
        )
        # Its own optimizer at the critic LR. Inert without a sparse head: the opt state stays
        # None and is never updated.
        sparse_critic_optim = _make_optim(self.config.lr_critic)

        diff_actor, _ = eqx.partition(model.actor, create_filter_spec(model.actor))
        diff_critic, _ = eqx.partition(model.critic, create_filter_spec(model.critic))
        diff_backbone, _ = eqx.partition(
            model.backbone, create_filter_spec(model.backbone)
        )
        init_reward_stats = RewardScaleStats(
            return_mean=jnp.zeros(()),
            return_sq_mean=jnp.ones(()),  # init to 1 avoids division by zero early on
            return_max=jnp.ones(()),
        )
        train_state = SACTrainState(
            model=model,
            actor_opt_state=actor_optim.init(diff_actor),
            critic_opt_state=critic_optim.init(diff_critic),
            backbone_opt_state=critic_optim.init(diff_backbone),
            alpha_opt_state=alpha_optim.init(model.log_alpha),
            reward_scale_stats=init_reward_stats,
            sparse_critic_opt_state=(
                sparse_critic_optim.init(
                    eqx.partition(
                        model.sparse_critic, create_filter_spec(model.sparse_critic)
                    )[0]
                )
                if _has_sparse_critic(model)
                else None
            ),
        )

        # Initialize environment
        key, reset_key, stagger_key = jax.random.split(key, 3)
        reset_keys = jax.random.split(reset_key, self.config.num_envs)
        env_state, obsv = env.reset(reset_keys, None, env_params, None)
        env_state = episode_stagger.stagger_initial_episodes(
            env_state,
            stagger_key,
            env_params.max_steps_in_episode,
            env_params.progress_timeout,
        )

        buffer = self._init_buffer(obsv, model.actor.total_action_dim)

        # Resolve collection stride (n_steps_stride < n_steps → sliding window mode)
        n_stride = self.config.n_steps_stride or self.config.n_steps
        _use_sliding = n_stride < self.config.n_steps

        if _use_sliding:
            history = self._init_history_buffer(obsv, model.actor.total_action_dim)
            # Warmup: history warm-up phase (no buffer writes) + buffer fill phase.
            n_warmup_for_history = self.config.n_steps // n_stride
            n_warmup_for_buffer = max(
                1,
                math.ceil(
                    self.config.learning_starts / (self.config.num_envs * n_stride)
                ),
            )
            warmup_iters = n_warmup_for_history + n_warmup_for_buffer

            def warmup_step(carry, _):
                env_state, obsv, buffer, history, key, reward_stats = carry
                key, step_key = jax.random.split(key)
                buffer, history, env_state, obsv, _, reward_stats, _ = (
                    self._collect_steps_sliding(
                        model,
                        env,
                        env_params,
                        env_state,
                        obsv,
                        buffer,
                        history,
                        step_key,
                        reward_stats,
                    )
                )
                return (env_state, obsv, buffer, history, key, reward_stats), None

            key, warmup_key = jax.random.split(key)
            (env_state, obsv, buffer, history, _, reward_stats_after_warmup), _ = (
                jax.lax.scan(
                    warmup_step,
                    (env_state, obsv, buffer, history, warmup_key, init_reward_stats),
                    None,
                    warmup_iters,
                )
            )
        else:
            history = None
            warmup_iters = max(
                1,
                math.ceil(
                    self.config.learning_starts / (self.config.num_envs * n_stride)
                ),
            )

            def warmup_step(carry, _):  # type: ignore[misc]
                env_state, obsv, buffer, key, reward_stats = carry
                key, step_key = jax.random.split(key)
                buffer, env_state, obsv, _, reward_stats, _ = self._collect_steps(
                    model,
                    env,
                    env_params,
                    env_state,
                    obsv,
                    buffer,
                    step_key,
                    reward_stats,
                )
                return (env_state, obsv, buffer, key, reward_stats), None

            key, warmup_key = jax.random.split(key)
            (env_state, obsv, buffer, _, reward_stats_after_warmup), _ = jax.lax.scan(
                warmup_step,
                (env_state, obsv, buffer, warmup_key, init_reward_stats),
                None,
                warmup_iters,
            )

        train_state = train_state._replace(reward_scale_stats=reward_stats_after_warmup)

        # Main training loop setup
        steps_per_env = self.config.total_timesteps // self.config.num_envs
        num_iters = max(1, steps_per_env // n_stride)
        per_beta_end_ts = (
            self.config.per_beta_end_timesteps or self.config.total_timesteps
        )

        if callback_freq is not None and callback is not None:
            iters_per_cb = max(1, callback_freq // (self.config.num_envs * n_stride))
            num_callbacks = math.ceil(num_iters / iters_per_cb)
        else:
            iters_per_cb = num_iters
            num_callbacks = 1

        target_entropy_jnp = jnp.asarray(target_entropy, dtype=jnp.float32)

        if _use_sliding:

            def callback_iter(carry, _):
                def sac_step(carry, _):
                    train_state, env_state, obsv, buffer, history, key, step_count = (
                        carry
                    )
                    key, collect_key, update_key = jax.random.split(key, 3)

                    (
                        buffer,
                        history,
                        env_state,
                        obsv,
                        info,
                        new_reward_stats,
                        (
                            ret_mean,
                            ret_max,
                            continuity_cost,
                            continuity_cost_mean_action,
                        ),
                    ) = self._collect_steps_sliding(
                        train_state.model,
                        env,
                        env_params,
                        env_state,
                        obsv,
                        buffer,
                        history,
                        collect_key,
                        train_state.reward_scale_stats,
                    )
                    train_state = train_state._replace(
                        reward_scale_stats=new_reward_stats
                    )
                    total_step = (
                        step_count.astype(jnp.float32) * self.config.num_envs * n_stride
                    )
                    beta = self.config.per_beta_start + jnp.clip(
                        total_step / per_beta_end_ts, 0.0, 1.0
                    ) * (self.config.per_beta_end - self.config.per_beta_start)
                    train_state, buffer, update_metrics = self._update(
                        train_state,
                        buffer,
                        target_entropy_jnp,
                        actor_optim,
                        critic_optim,
                        alpha_optim,
                        sparse_critic_optim,
                        update_key,
                        beta,
                    )

                    _alpha = jnp.exp(train_state.model.log_alpha)
                    train_metrics = {
                        "alpha": _alpha,
                        "target_entropy": target_entropy_jnp,
                        # Actual policy entropy E[-log π] derived from entropy_bonus = α·E[-log π].
                        # Floor α at a tiny value to avoid division explosions when α ≈ 0.
                        "entropy": update_metrics["entropy_bonus"]
                        / jnp.maximum(_alpha, 1e-8),
                        "buffer_fill": buffer.size.astype(jnp.float32)
                        / self.config.buffer_size_per_env,
                        "n_step_return_mean": ret_mean,
                        "n_step_return_max": ret_max,
                        "continuity_cost": continuity_cost,
                        "continuity_cost_mean_action": continuity_cost_mean_action,
                        "reward_scale": _reward_scale(
                            train_state.reward_scale_stats,
                            train_state.model.v_min,
                            train_state.model.v_max,
                        ),
                    } | update_metrics
                    info, train_metrics = shaping_scales.report_scales(
                        info, train_metrics, env_state
                    )
                    info, train_metrics = curriculum_progress.report_progress(
                        info, train_metrics, env_state
                    )

                    carry = (
                        train_state,
                        env_state,
                        obsv,
                        buffer,
                        history,
                        key,
                        step_count + 1,
                    )
                    return carry, info | {"train_metrics": train_metrics}

                carry, info = eqx_utils.filter_scan(sac_step, carry, None, iters_per_cb)

                if callback:
                    train_state, step_count = carry[0], carry[6]
                    total_step = step_count * self.config.num_envs * n_stride
                    params, _ = eqx.partition(train_state.model, eqx.is_array)
                    io_callback(callback, None, info, params, seed, total_step)

                return carry, None

            key, main_key = jax.random.split(key)
            carry = (
                train_state,
                env_state,
                obsv,
                buffer,
                history,
                main_key,
                jnp.zeros((), jnp.int32),
            )
        else:

            def callback_iter(carry, _):  # type: ignore[misc]
                def sac_step(carry, _):
                    train_state, env_state, obsv, buffer, key, step_count = carry
                    key, collect_key, update_key = jax.random.split(key, 3)

                    (
                        buffer,
                        env_state,
                        obsv,
                        info,
                        new_reward_stats,
                        (
                            ret_mean,
                            ret_max,
                            continuity_cost,
                            continuity_cost_mean_action,
                        ),
                    ) = self._collect_steps(
                        train_state.model,
                        env,
                        env_params,
                        env_state,
                        obsv,
                        buffer,
                        collect_key,
                        train_state.reward_scale_stats,
                    )
                    train_state = train_state._replace(
                        reward_scale_stats=new_reward_stats
                    )
                    total_step = (
                        step_count.astype(jnp.float32) * self.config.num_envs * n_stride
                    )
                    beta = self.config.per_beta_start + jnp.clip(
                        total_step / per_beta_end_ts, 0.0, 1.0
                    ) * (self.config.per_beta_end - self.config.per_beta_start)
                    train_state, buffer, update_metrics = self._update(
                        train_state,
                        buffer,
                        target_entropy_jnp,
                        actor_optim,
                        critic_optim,
                        alpha_optim,
                        sparse_critic_optim,
                        update_key,
                        beta,
                    )

                    _alpha = jnp.exp(train_state.model.log_alpha)
                    train_metrics = {
                        "alpha": _alpha,
                        "target_entropy": target_entropy_jnp,
                        # Actual policy entropy E[-log π] derived from entropy_bonus = α·E[-log π].
                        "entropy": update_metrics["entropy_bonus"]
                        / jnp.maximum(_alpha, 1e-8),
                        "buffer_fill": buffer.size.astype(jnp.float32)
                        / self.config.buffer_size_per_env,
                        "n_step_return_mean": ret_mean,
                        "n_step_return_max": ret_max,
                        "continuity_cost": continuity_cost,
                        "continuity_cost_mean_action": continuity_cost_mean_action,
                        "reward_scale": _reward_scale(
                            train_state.reward_scale_stats,
                            train_state.model.v_min,
                            train_state.model.v_max,
                        ),
                    } | update_metrics
                    info, train_metrics = shaping_scales.report_scales(
                        info, train_metrics, env_state
                    )
                    info, train_metrics = curriculum_progress.report_progress(
                        info, train_metrics, env_state
                    )

                    carry = (train_state, env_state, obsv, buffer, key, step_count + 1)
                    return carry, info | {"train_metrics": train_metrics}

                carry, info = eqx_utils.filter_scan(sac_step, carry, None, iters_per_cb)

                if callback:
                    train_state, step_count = carry[0], carry[5]
                    total_step = step_count * self.config.num_envs * n_stride
                    params, _ = eqx.partition(train_state.model, eqx.is_array)
                    io_callback(callback, None, info, params, seed, total_step)

                return carry, None

            key, main_key = jax.random.split(key)
            carry = (
                train_state,
                env_state,
                obsv,
                buffer,
                main_key,
                jnp.zeros((), jnp.int32),
            )

        carry, _ = eqx_utils.filter_scan(callback_iter, carry, None, num_callbacks)
        return carry[0].model

    def _init_buffer(self, obsv: PyTree, action_dim: int) -> ReplayBuffer:
        buf_size = self.config.buffer_size_per_env
        num_envs = self.config.num_envs
        zero_states = jax.tree.map(
            lambda x: jnp.zeros((buf_size, *x.shape), dtype=x.dtype), obsv
        )
        return ReplayBuffer(
            states=zero_states,
            next_states=zero_states,
            actions=jnp.zeros((buf_size, num_envs, action_dim)),
            rewards=jnp.zeros((buf_size, num_envs)),
            sparse_returns=jnp.zeros((buf_size, num_envs)),
            terminated=jnp.zeros((buf_size, num_envs), dtype=bool),
            bootstrap_gamma=jnp.zeros((buf_size, num_envs)),
            pos=jnp.zeros((), jnp.int32),
            size=jnp.zeros((), jnp.int32),
            priorities=jnp.ones((buf_size, num_envs)),
            max_priority=jnp.ones(()),
        )

    def _init_history_buffer(self, obsv: PyTree, action_dim: int) -> HistoryBuffer:
        n = self.config.n_steps
        num_envs = self.config.num_envs
        zero_obs = jax.tree.map(lambda x: jnp.zeros((n, *x.shape), dtype=x.dtype), obsv)
        return HistoryBuffer(
            obs=zero_obs,
            succ_obs=zero_obs,
            actions=jnp.zeros((n, num_envs, action_dim)),
            rewards=jnp.zeros((n, num_envs)),
            sparse_rewards=jnp.zeros((n, num_envs)),
            dones=jnp.zeros((n, num_envs), dtype=bool),
            terminated=jnp.zeros((n, num_envs), dtype=bool),
            step_count=jnp.zeros((), jnp.int32),
        )

    def _collect_steps(
        self,
        model: SACModel,
        env: Environment | EnvWrapper,
        env_params: PyTree,
        env_state: PyTree,
        obsv: PyTree,
        buffer: ReplayBuffer,
        key: jax.Array,
        reward_stats: RewardScaleStats,
    ) -> tuple[ReplayBuffer, PyTree, PyTree, PyTree, RewardScaleStats]:
        num_envs = self.config.num_envs
        noise_repeat_steps = self.config.noise_repeat_steps

        key, noise_key, curriculum_key = jax.random.split(key, 3)
        per_env_noise = jax.random.normal(
            noise_key, shape=(num_envs, model.actor.action_dim)
        )  # (num_envs, action_dim) — cached ε per env
        noise_countdown = jnp.zeros(
            num_envs, dtype=jnp.int32
        )  # 0 forces immediate resample

        def step_fn(carry, _):
            env_state, obsv, key, per_env_noise, noise_countdown = carry
            key, step_key, noise_key, eps_key = jax.random.split(key, 4)

            # Noise Repetition: resample ε where countdown <= 0. All envs share the
            # same countdown schedule (initialised to zeros, decremented uniformly).
            should_resample = noise_countdown <= 0  # (num_envs,) — all equal
            new_noise = jax.random.normal(
                noise_key, shape=(num_envs, model.actor.action_dim)
            )
            per_env_noise = jnp.where(
                should_resample[:, None], new_noise, per_env_noise
            )
            noise_countdown = jnp.where(
                should_resample, noise_repeat_steps - 1, noise_countdown - 1
            )

            features = model.backbone.compute_features(obsv)
            eps_mask = getattr(obsv, "epsilon_mask", jnp.zeros(num_envs, dtype=bool))

            step_keys = jax.random.split(step_key, num_envs)
            if model.actor.use_epsilon:
                continuous, eps_float, _ = model.actor.sample_actions_with_noise(
                    features,
                    per_env_noise,
                    eps_key,
                    eps_mask,
                    epsilon_explore_floor=self.config.epsilon_explore_floor,
                    epsilon_explore_confidence_threshold=self.config.epsilon_explore_confidence_threshold,
                )
                epsilon = eps_float.astype(jnp.int32)
                env_actions = (continuous, epsilon)
                stored_actions = jnp.concatenate(
                    [continuous, eps_float[:, None]], axis=-1
                )
            else:
                continuous, _ = model.actor.sample_actions_with_noise(
                    features,
                    per_env_noise,
                    eps_key,
                    eps_mask,
                )
                env_actions = (
                    (continuous, jnp.zeros(continuous.shape[0], dtype=jnp.int32))
                    if hasattr(obsv, "epsilon_mask")
                    else continuous
                )
                stored_actions = continuous
            mean_actions = model.actor.mean_action(features)[
                ..., : model.actor.action_dim
            ]
            transition = env.step(step_keys, env_state, env_actions, env_params)

            return (
                transition.state,
                transition.observation,
                key,
                per_env_noise,
                noise_countdown,
            ), (
                obsv,
                # The successor the episode actually had: `observation` is the reset state once
                # the episode ends, `terminal_observation` is not.
                transition.terminal_observation,
                stored_actions,
                mean_actions,
                transition.reward,
                transition.info,
                transition.done,
                transition.terminated,
            )

        (
            (env_state, final_obsv, _, _, _),
            (
                obs_seq,
                succ_seq,
                act_seq,
                mean_act_seq,
                rew_seq,
                info_seq,
                epi_done_seq,
                epi_term_seq,
            ),
        ) = jax.lax.scan(
            step_fn,
            (env_state, obsv, key, per_env_noise, noise_countdown),
            None,
            self.config.n_steps,
        )

        # Compute n-step discounted return with episode-boundary masking.
        # mask[k] = prod_{j<k}(1-done[j]): stops accumulation at the first episode end.
        # Intermediate entropy corrections (-α·logπ per step) are intentionally omitted.
        # Storing them in the buffer couples alpha into past data: as alpha adapts upward,
        # old entries get the wrong correction, and the total entropy contribution (~α·n·|logπ|)
        # can exceed the C51 support and trigger a feedback loop. Revisit if the Bellman bias
        # from missing intermediate terms becomes a bottleneck at large n_steps + large alpha.
        not_done_seq = 1.0 - epi_done_seq.astype(jnp.float32)  # (n, num_envs)
        mask = jnp.concatenate(
            [jnp.ones((1, num_envs)), jnp.cumprod(not_done_seq[:-1], axis=0)], axis=0
        )  # (n, num_envs); shape is (1, num_envs) when n_steps=1
        discounts = jnp.array(
            [self.config.gamma**k for k in range(self.config.n_steps)],
            dtype=jnp.float32,
        )[:, None]  # (n, 1)
        n_step_returns = jnp.sum(discounts * mask * rew_seq, axis=0)  # (num_envs,)
        boot_obs, is_terminal, bootstrap_gamma = _window_bootstrap(
            epi_done_seq, epi_term_seq, succ_seq, self.config.gamma
        )

        # The same return under the un-shaped reward, masked identically. Zero when the rollout
        # emits none, which leaves the sparse critic's targets zero rather than undefined.
        sparse_rew_seq = info_seq.get("sparse_reward", jnp.zeros_like(rew_seq))
        sparse_n_step_returns = jnp.sum(discounts * mask * sparse_rew_seq, axis=0)

        initial_obs = jax.tree.map(lambda x: x[0], obs_seq)  # (num_envs, *obs_shape)
        initial_act = act_seq[0]  # (num_envs, action_dim)

        buffer = _add_to_buffer(
            buffer,
            initial_obs,
            boot_obs,
            initial_act,
            n_step_returns,
            sparse_n_step_returns,
            is_terminal,
            bootstrap_gamma,
            self.config.buffer_size_per_env,
        )
        reward_stats = _update_reward_stats(reward_stats, n_step_returns)
        # Between collections, so κ and g̃ were frozen while these samples were collected and
        # every one of them was scaled the same way.
        if "shaping_g" in info_seq:
            env_state = self._update_shaping_scales(env_state, info_seq)
        if "curriculum_episode_stage" in info_seq:
            env_state = curriculum_progress.update_curriculum_progress(
                env_state,
                info_seq,
                curriculum_key,
                adopt=env.adopt,
                min_coverage=env.min_coverage,
            )
        continuity_cost = self._continuity_cost(
            act_seq, epi_done_seq, model, env, env_params
        )
        continuity_cost_mean_action = self._continuity_cost(
            mean_act_seq, epi_done_seq, model, env, env_params
        )
        return (
            buffer,
            env_state,
            final_obsv,
            info_seq,
            reward_stats,
            (
                jnp.mean(n_step_returns),
                jnp.max(n_step_returns),
                continuity_cost,
                continuity_cost_mean_action,
            ),
        )

    def _continuity_cost(
        self,
        act_seq: jax.Array,
        epi_done_seq: jax.Array,
        model: SACModel,
        env: Environment | EnvWrapper,
        env_params: PyTree,
    ) -> jax.Array:
        """Continuity cost `100 * E[((a_{t+1} - a_t) / delta_a_max)^2]` over a collection
        window, matching the eval-time smoothness metric. NaN for a discrete-only space.

        `act_seq` holds the sampled or the modal actions. SAC stores the continuous action in the leading `action_dim` components of `act_seq`,
        with epsilon concatenated after it. A delta from step t to t+1 counts only if the
        episode did not end at t, since step t+1 is then a fresh auto-reset.
        """
        action_space = env.action_space(env_params)
        if isinstance(action_space, Composite):
            cont_box = action_space.continuous
        elif isinstance(action_space, Box):
            cont_box = action_space
        else:
            return jnp.array(jnp.nan, dtype=jnp.float32)
        delta_a_max = jnp.asarray(cont_box.high) - jnp.asarray(cont_box.low)
        cont_act_seq = act_seq[..., : model.actor.action_dim]
        delta = (cont_act_seq[1:] - cont_act_seq[:-1]) / delta_a_max
        step_cost = jnp.mean(jnp.square(delta), axis=-1)  # (window-1, num_envs)
        valid = ~epi_done_seq[:-1]
        denom = jnp.maximum(jnp.sum(valid), 1.0)
        return 100.0 * jnp.sum(jnp.where(valid, step_cost, 0.0)) / denom

    def _update_shaping_scales(self, env_state: PyTree, info_seq: dict) -> PyTree:
        """`platoltl.rl.shaping_scales.update_shaping_scales` under this run's κ configuration."""
        return shaping_scales.update_shaping_scales(
            env_state,
            info_seq["shaping_g"].reshape(-1),
            info_seq["shaping_pred_idx"].reshape(-1),
            quantile=self.config.kappa_q,
            ema_lambda=self.config.kappa_lambda,
            kappa_min=self.config.kappa_min,
            kappa_max=self.config.kappa_max,
            min_samples=self.config.kappa_n_min,
            calibrate_g_tilde=self.config.calibrate_g_tilde,
            calibrate_kappa=self.config.calibrate_kappa,
        )

    def _collect_steps_sliding(  # noqa: PLR0913, PLR0915
        self,
        model: SACModel,
        env: Environment | EnvWrapper,
        env_params: PyTree,
        env_state: PyTree,
        obsv: PyTree,
        buffer: ReplayBuffer,
        history: HistoryBuffer,
        key: jax.Array,
        reward_stats: RewardScaleStats,
    ) -> tuple[
        ReplayBuffer, HistoryBuffer, PyTree, PyTree, PyTree, RewardScaleStats, tuple
    ]:
        """Sliding-window n-step collection.

        Collects n_steps_stride env-steps, then writes n_steps_stride buffer entries whose
        n-step returns span the full n_steps-length history window. Buffer writes are gated
        on the history being fully warm (history.step_count >= n_steps).
        """
        n_steps = self.config.n_steps
        n_stride = self.config.n_steps_stride  # caller guarantees this is not None
        num_envs = self.config.num_envs

        key, noise_key, curriculum_key = jax.random.split(key, 3)
        per_env_noise = jax.random.normal(
            noise_key, shape=(num_envs, model.actor.action_dim)
        )
        noise_countdown = jnp.zeros(num_envs, dtype=jnp.int32)

        def step_fn(carry, _):
            env_state, obsv, key, per_env_noise, noise_countdown = carry
            key, step_key, noise_key, eps_key = jax.random.split(key, 4)

            should_resample = noise_countdown <= 0
            new_noise = jax.random.normal(
                noise_key, shape=(num_envs, model.actor.action_dim)
            )
            per_env_noise = jnp.where(
                should_resample[:, None], new_noise, per_env_noise
            )
            noise_countdown = jnp.where(
                should_resample, self.config.noise_repeat_steps - 1, noise_countdown - 1
            )

            features = model.backbone.compute_features(obsv)
            eps_mask = getattr(obsv, "epsilon_mask", jnp.zeros(num_envs, dtype=bool))

            step_keys = jax.random.split(step_key, num_envs)  # noqa: F841
            if model.actor.use_epsilon:
                continuous, eps_float, _ = model.actor.sample_actions_with_noise(
                    features,
                    per_env_noise,
                    eps_key,
                    eps_mask,
                    epsilon_explore_floor=self.config.epsilon_explore_floor,
                    epsilon_explore_confidence_threshold=self.config.epsilon_explore_confidence_threshold,
                )
                epsilon = eps_float.astype(jnp.int32)
                env_actions = (continuous, epsilon)
                stored_actions = jnp.concatenate(
                    [continuous, eps_float[:, None]], axis=-1
                )
            else:
                continuous, _ = model.actor.sample_actions_with_noise(
                    features,
                    per_env_noise,
                    eps_key,
                    eps_mask,
                )
                env_actions = (
                    (continuous, jnp.zeros(continuous.shape[0], dtype=jnp.int32))
                    if hasattr(obsv, "epsilon_mask")
                    else continuous
                )
                stored_actions = continuous
            mean_actions = model.actor.mean_action(features)[
                ..., : model.actor.action_dim
            ]
            transition = env.step(step_keys, env_state, env_actions, env_params)

            return (
                transition.state,
                transition.observation,
                key,
                per_env_noise,
                noise_countdown,
            ), (
                obsv,
                # The successor the episode actually had: `observation` is the reset state once
                # the episode ends, `terminal_observation` is not.
                transition.terminal_observation,
                stored_actions,
                mean_actions,
                transition.reward,
                transition.info,
                transition.done,
                transition.terminated,
            )

        (
            (env_state, final_obsv, _, _, _),
            (
                obs_seq,
                succ_seq,
                act_seq,
                mean_act_seq,
                rew_seq,
                info_seq,
                epi_done_seq,
                epi_term_seq,
            ),
        ) = jax.lax.scan(
            step_fn,
            (env_state, obsv, key, per_env_noise, noise_countdown),
            None,
            n_stride,
        )

        # Build extended arrays spanning history (n_steps) + new collection (n_stride).
        # ext_obs[k] = obs at the START of step k throughout the extended timeline:
        #   ext_obs[0..n_steps-1]            = history.obs  (obs at start of each history step)
        #   ext_obs[n_steps..n_steps+n_stride-1] = obs_seq  (obs at start of each new step)
        # ext_act[k] = act_seq[k-n_steps] for the new portion — action taken AT ext_obs[k].
        # This keeps obs and actions aligned across the boundary (no off-by-one).
        ext_obs = jax.tree.map(
            lambda h, s: jnp.concatenate([h, s], axis=0),
            history.obs,
            obs_seq,
        )  # (n_steps + n_stride, num_envs, *obs_shape)
        ext_succ = jax.tree.map(
            lambda h, s: jnp.concatenate([h, s], axis=0),
            history.succ_obs,
            succ_seq,
        )  # (n_steps + n_stride, num_envs, *obs_shape)
        ext_rew = jnp.concatenate(
            [history.rewards, rew_seq], axis=0
        )  # (n_steps + n_stride, num_envs)
        # Zero when the rollout emits no un-shaped reward, which leaves the sparse critic's
        # targets zero rather than undefined.
        sparse_rew_seq = info_seq.get("sparse_reward", jnp.zeros_like(rew_seq))
        ext_sparse_rew = jnp.concatenate(
            [history.sparse_rewards, sparse_rew_seq], axis=0
        )
        ext_done = jnp.concatenate(
            [history.dones, epi_done_seq], axis=0
        )  # (n_steps + n_stride, num_envs)
        ext_term = jnp.concatenate(
            [history.terminated, epi_term_seq], axis=0
        )  # (n_steps + n_stride, num_envs)
        ext_act = jnp.concatenate(
            [history.actions, act_seq], axis=0
        )  # (n_steps + n_stride, num_envs, act_dim)

        # Write ONE buffer entry per call — the oldest aged entry (position 0 in ext arrays),
        # the only one whose full n_steps-length window lies inside the stored history.
        # buffer_size_per_env is sized against that rate; writing every window in the stride
        # instead fills the buffer n_stride× faster and cycles out earlier-stage data.
        #
        # Each terminal event still contributes to ~n_steps/n_stride buffer entries, because it
        # falls inside the oldest-entry window for that many consecutive calls.
        discounts = jnp.array(
            [self.config.gamma**k for k in range(n_steps)], dtype=jnp.float32
        )

        rew_win = ext_rew[:n_steps]  # (n_steps, num_envs) — entirely within history
        done_win = ext_done[:n_steps]  # (n_steps, num_envs)
        not_done = 1.0 - done_win.astype(jnp.float32)
        mask = jnp.concatenate(
            [jnp.ones((1, num_envs)), jnp.cumprod(not_done[:-1], axis=0)], axis=0
        )
        aged_return = jnp.sum(
            discounts[:, None] * mask * rew_win, axis=0
        )  # (num_envs,)
        aged_sparse_return = jnp.sum(
            discounts[:, None] * mask * ext_sparse_rew[:n_steps], axis=0
        )
        aged_boot_obs, aged_is_terminal, aged_bootstrap_gamma = _window_bootstrap(
            done_win,
            ext_term[:n_steps],
            jax.tree.map(lambda x: x[:n_steps], ext_succ),
            self.config.gamma,
        )

        buf_size = self.config.buffer_size_per_env
        is_warm = history.step_count >= n_steps
        buffer = jax.lax.cond(
            is_warm,
            lambda buf: _add_to_buffer(
                buf,
                jax.tree.map(lambda x: x[0], ext_obs),
                aged_boot_obs,
                ext_act[0],
                aged_return,
                aged_sparse_return,
                aged_is_terminal,
                aged_bootstrap_gamma,
                buf_size,
            ),
            lambda buf: buf,
            buffer,
        )

        new_history = HistoryBuffer(
            obs=jax.tree.map(lambda x: x[n_stride:], ext_obs),
            succ_obs=jax.tree.map(lambda x: x[n_stride:], ext_succ),
            actions=ext_act[n_stride:],
            rewards=ext_rew[n_stride:],
            sparse_rewards=ext_sparse_rew[n_stride:],
            dones=ext_done[n_stride:],
            terminated=ext_term[n_stride:],
            step_count=history.step_count + n_stride,
        )

        reward_stats = _update_reward_stats(reward_stats, aged_return)
        # Between collections, so κ and g̃ were frozen while these samples were collected and
        # every one of them was scaled the same way.
        if "shaping_g" in info_seq:
            env_state = self._update_shaping_scales(env_state, info_seq)
        if "curriculum_episode_stage" in info_seq:
            env_state = curriculum_progress.update_curriculum_progress(
                env_state,
                info_seq,
                curriculum_key,
                adopt=env.adopt,
                min_coverage=env.min_coverage,
            )
        ret_mean = jnp.mean(aged_return)
        ret_max = jnp.max(aged_return)
        continuity_cost = self._continuity_cost(
            act_seq, epi_done_seq, model, env, env_params
        )
        continuity_cost_mean_action = self._continuity_cost(
            mean_act_seq, epi_done_seq, model, env, env_params
        )
        return (
            buffer,
            new_history,
            env_state,
            final_obsv,
            info_seq,
            reward_stats,
            (ret_mean, ret_max, continuity_cost, continuity_cost_mean_action),
        )

    def _update(  # noqa: PLR0915
        self,
        train_state: SACTrainState,
        buffer: ReplayBuffer,
        target_entropy: jax.Array,
        actor_optim: optax.GradientTransformation,
        critic_optim: optax.GradientTransformation,
        alpha_optim: optax.GradientTransformation,
        sparse_critic_optim: optax.GradientTransformation,
        key: jax.Array,
        beta: jax.Array,
    ) -> tuple["SACTrainState", ReplayBuffer, dict]:
        model = train_state.model
        has_sparse = _has_sparse_critic(model)
        fs_actor = create_filter_spec(model.actor)
        fs_critic = create_filter_spec(model.critic)
        fs_backbone = create_filter_spec(model.backbone)

        def policy_update(carry, _):  # noqa: PLR0915
            (
                model,
                critic_opt_state,
                backbone_opt_state,
                alpha_opt_state,
                actor_opt_state,
                sparse_critic_opt_state,
                key,
                buffer,
            ) = carry

            def critic_step(carry, _):
                (
                    model,
                    critic_opt_state,
                    backbone_opt_state,
                    alpha_opt_state,
                    sparse_critic_opt_state,
                    key,
                    buffer,
                ) = carry
                key, sample_key, act_key = jax.random.split(key, 3)

                if self.config.use_per:
                    (
                        obs,
                        next_obs,
                        act_b,
                        rew_b,
                        sparse_b,
                        term_b,
                        boot_gamma_b,
                        flat_indices,
                        is_weights,
                    ) = _sample_batch_per(
                        buffer,
                        sample_key,
                        self.config.batch_size,
                        self.config.num_envs,
                        self.config.per_alpha,
                        beta,
                        self.config.per_eps,
                        replace=not self.config.deterministic,
                    )
                else:
                    (
                        obs,
                        next_obs,
                        act_b,
                        rew_b,
                        sparse_b,
                        term_b,
                        boot_gamma_b,
                    ) = _sample_batch(
                        buffer, sample_key, self.config.batch_size, self.config.num_envs
                    )

                # Critic gradient; backbone is updated iff "critic" in backbone_gradient
                diff_critic, static_critic = eqx.partition(model.critic, fs_critic)
                diff_backbone, static_backbone = eqx.partition(
                    model.backbone, fs_backbone
                )

                if "critic" in self.config.backbone_gradient:

                    def critic_loss_fn(diff_cb):
                        dc, db = diff_cb
                        critic = eqx.combine(dc, static_critic)
                        backbone = eqx.combine(db, static_backbone)
                        return self._critic_loss(
                            critic,
                            backbone,
                            model,
                            obs,
                            next_obs,
                            act_b,
                            rew_b,
                            term_b,
                            boot_gamma_b,
                            act_key,
                            train_state.reward_scale_stats,
                            is_weights if self.config.use_per else None,
                        )

                    (
                        (
                            c_loss,
                            (
                                next_log_probs,
                                mean_q,
                                q_std,
                                entropy_bonus,
                                td_errors,
                                entropy_stats,
                            ),
                        ),
                        (c_grads, b_grads),
                    ) = eqx.filter_value_and_grad(critic_loss_fn, has_aux=True)(
                        (diff_critic, diff_backbone)
                    )
                    c_updates, new_critic_opt = critic_optim.update(
                        c_grads, critic_opt_state, diff_critic
                    )
                    b_updates, new_backbone_opt = critic_optim.update(
                        b_grads, backbone_opt_state, diff_backbone
                    )
                    new_backbone = eqx.combine(
                        eqx.apply_updates(diff_backbone, b_updates), static_backbone
                    )
                else:

                    def critic_loss_fn(diff_critic):
                        critic = eqx.combine(diff_critic, static_critic)
                        return self._critic_loss(
                            critic,
                            model.backbone,
                            model,
                            obs,
                            next_obs,
                            act_b,
                            rew_b,
                            term_b,
                            boot_gamma_b,
                            act_key,
                            train_state.reward_scale_stats,
                            is_weights if self.config.use_per else None,
                        )

                    (
                        (
                            c_loss,
                            (
                                next_log_probs,
                                mean_q,
                                q_std,
                                entropy_bonus,
                                td_errors,
                                entropy_stats,
                            ),
                        ),
                        c_grads,
                    ) = eqx.filter_value_and_grad(critic_loss_fn, has_aux=True)(
                        diff_critic
                    )
                    c_updates, new_critic_opt = critic_optim.update(
                        c_grads, critic_opt_state, diff_critic
                    )
                    new_backbone_opt = backbone_opt_state
                    new_backbone = model.backbone

                new_critic = eqx.combine(
                    eqx.apply_updates(diff_critic, c_updates), static_critic
                )

                if self.config.use_per:
                    buffer = _update_priorities(
                        buffer, flat_indices, td_errors, self.config.per_eps
                    )

                if self.config.auto_tune_alpha:

                    def alpha_loss_fn(log_alpha):
                        alpha = jnp.exp(log_alpha)
                        per_sample = alpha * (
                            -jax.lax.stop_gradient(next_log_probs) - target_entropy
                        )
                        return jnp.mean(per_sample)

                    a_loss, a_grads = eqx.filter_value_and_grad(alpha_loss_fn)(
                        model.log_alpha
                    )
                    a_updates, new_alpha_opt = alpha_optim.update(
                        a_grads, alpha_opt_state, model.log_alpha
                    )
                    new_log_alpha = eqx.apply_updates(model.log_alpha, a_updates)
                else:
                    new_log_alpha = model.log_alpha
                    new_alpha_opt = alpha_opt_state

                # Soft-update target critic
                new_target = _soft_update(
                    new_critic, model.target_critic, self.config.tau
                )

                new_model = eqx.tree_at(
                    lambda m: (m.critic, m.target_critic, m.log_alpha, m.backbone),
                    model,
                    (new_critic, new_target, new_log_alpha, new_backbone),
                )

                # Reuses the sampled batch. No entropy term, no reward scaling and no PER
                # weighting: the head only ranks sequences at eval, so it neither improves the
                # policy nor sets priorities.
                if has_sparse:
                    fs_sparse = create_filter_spec(new_model.sparse_critic)
                    diff_sparse, static_sparse = eqx.partition(
                        new_model.sparse_critic, fs_sparse
                    )

                    def sparse_loss_fn(diff_s):
                        return self._sparse_critic_loss(
                            eqx.combine(diff_s, static_sparse),
                            new_model,
                            obs,
                            next_obs,
                            act_b,
                            sparse_b,
                            term_b,
                            boot_gamma_b,
                            act_key,
                        )

                    s_loss, s_grads = eqx.filter_value_and_grad(sparse_loss_fn)(
                        diff_sparse
                    )
                    s_updates, new_sparse_opt = sparse_critic_optim.update(
                        s_grads, sparse_critic_opt_state, diff_sparse
                    )
                    new_sparse_critic = eqx.combine(
                        eqx.apply_updates(diff_sparse, s_updates), static_sparse
                    )
                    new_model = eqx.tree_at(
                        lambda m: (m.sparse_critic, m.sparse_target_critic),
                        new_model,
                        (
                            new_sparse_critic,
                            _soft_update(
                                new_sparse_critic,
                                new_model.sparse_target_critic,
                                self.config.tau,
                            ),
                        ),
                    )
                else:
                    new_sparse_opt = sparse_critic_opt_state
                    s_loss = jnp.zeros(())

                return (
                    new_model,
                    new_critic_opt,
                    new_backbone_opt,
                    new_alpha_opt,
                    new_sparse_opt,
                    key,
                    buffer,
                ), (
                    c_loss,
                    mean_q,
                    q_std,
                    entropy_bonus,
                    jnp.mean(td_errors),
                    entropy_stats,
                    s_loss,
                )

            (
                (
                    model,
                    critic_opt_state,
                    backbone_opt_state,
                    alpha_opt_state,
                    sparse_critic_opt_state,
                    key,
                    buffer,
                ),
                (
                    c_losses,
                    mean_qs,
                    q_stds,
                    entropy_bonuses,
                    mean_td_errors,
                    entropy_stats_per_iter,
                    s_losses,
                ),
            ) = eqx_utils.filter_scan(
                critic_step,
                (
                    model,
                    critic_opt_state,
                    backbone_opt_state,
                    alpha_opt_state,
                    sparse_critic_opt_state,
                    key,
                    buffer,
                ),
                None,
                self.config.nr_critic_updates_per_policy_update,
            )

            # Actor update; backbone is updated iff "actor" in backbone_gradient.
            # Always sample uniformly for the actor: PER sampling is a critic-specific optimisation.
            key, sample_key, act_key = jax.random.split(key, 3)
            obs = _sample_batch(
                buffer, sample_key, self.config.batch_size, self.config.num_envs
            )[0]

            obs_eps_mask = getattr(
                obs, "epsilon_mask", jnp.zeros(self.config.batch_size, dtype=bool)
            )
            diff_actor, static_actor = eqx.partition(model.actor, fs_actor)
            diff_backbone, static_backbone = eqx.partition(model.backbone, fs_backbone)

            if "actor" in self.config.backbone_gradient:

                def actor_loss_fn(diff_ab):
                    da, db = diff_ab
                    actor = eqx.combine(da, static_actor)
                    backbone = eqx.combine(db, static_backbone)
                    features = backbone.compute_features(obs)
                    return self._actor_loss(
                        actor, model, features, act_key, obs_eps_mask
                    )

                (p_loss, _), (p_grads, b_actor_grads) = eqx.filter_value_and_grad(
                    actor_loss_fn, has_aux=True
                )((diff_actor, diff_backbone))
                b_updates, new_backbone_opt = critic_optim.update(
                    b_actor_grads, backbone_opt_state, diff_backbone
                )
                new_backbone = eqx.combine(
                    eqx.apply_updates(diff_backbone, b_updates), static_backbone
                )
            else:

                def actor_loss_fn(diff_actor):
                    actor = eqx.combine(diff_actor, static_actor)
                    features = model.backbone.compute_features(obs)
                    return self._actor_loss(
                        actor, model, features, act_key, obs_eps_mask
                    )

                (p_loss, _), p_grads = eqx.filter_value_and_grad(
                    actor_loss_fn, has_aux=True
                )(diff_actor)
                new_backbone_opt = backbone_opt_state
                new_backbone = model.backbone

            p_updates, new_actor_opt = actor_optim.update(
                p_grads, actor_opt_state, diff_actor
            )
            new_actor = eqx.combine(
                eqx.apply_updates(diff_actor, p_updates), static_actor
            )
            model = eqx.tree_at(
                lambda m: (m.actor, m.backbone), model, (new_actor, new_backbone)
            )

            # Epsilon-head commit-rate telemetry — populated only when use_epsilon=True.
            # p_eps_when_mask_on is conditional on epsilon_mask=True; most batch entries
            # have mask=False (non-reach-stay states or post-commit states), so an
            # unconditional mean would be dominated by masked-off zeros. use_epsilon is
            # static so this branches at trace time — pytree structure stays consistent
            # within the scan.
            eps_stats: dict[str, jax.Array] = {}
            if new_actor.use_epsilon:
                eps_features = new_backbone.compute_features(obs)
                eps_encoded = jax.vmap(new_actor._encode)(eps_features)
                eps_logit = jnp.clip(
                    jax.vmap(new_actor.epsilon_net)(eps_encoded).squeeze(-1),
                    -EPS_LOGIT_CLIP,
                    EPS_LOGIT_CLIP,
                )
                p_eps = jax.nn.sigmoid(eps_logit)
                mask_f = obs_eps_mask.astype(jnp.float32)
                mask_sum = jnp.sum(mask_f)
                safe_denom = jnp.maximum(mask_sum, 1.0)
                p_eps_when_on = jnp.where(
                    mask_sum > 0, jnp.sum(p_eps * mask_f) / safe_denom, 0.0
                )
                eps_stats = {"p_eps_when_mask_on": p_eps_when_on}

            update_metrics = (
                jnp.mean(c_losses),
                p_loss,
                jnp.mean(mean_qs),
                jnp.mean(q_stds),
                jnp.mean(entropy_bonuses),
                jnp.mean(mean_td_errors),
                jax.tree.map(
                    jnp.mean, entropy_stats_per_iter
                ),  # mean across critic_step iters
                eps_stats,
                jnp.mean(s_losses),
            )
            return (
                model,
                critic_opt_state,
                new_backbone_opt,
                alpha_opt_state,
                new_actor_opt,
                sparse_critic_opt_state,
                key,
                buffer,
            ), update_metrics

        (
            (
                model,
                critic_opt_state,
                backbone_opt_state,
                alpha_opt_state,
                actor_opt_state,
                sparse_critic_opt_state,
                _,
                buffer,
            ),
            (
                c_losses,
                p_losses,
                mean_qs,
                q_stds,
                entropy_bonuses,
                mean_td_errors,
                entropy_stats_stacked,
                eps_stats_stacked,
                s_losses,
            ),
        ) = eqx_utils.filter_scan(
            policy_update,
            (
                model,
                train_state.critic_opt_state,
                train_state.backbone_opt_state,
                train_state.alpha_opt_state,
                train_state.actor_opt_state,
                train_state.sparse_critic_opt_state,
                key,
                buffer,
            ),
            None,
            self.config.nr_policy_updates_per_step,
        )

        update_metrics = (
            {
                "critic_loss": jnp.mean(c_losses),
                "actor_loss": jnp.mean(p_losses),
                "mean_q": jnp.mean(mean_qs),
                "q_std": jnp.mean(q_stds),
                "entropy_bonus": jnp.mean(entropy_bonuses),
                "mean_td_error": jnp.mean(mean_td_errors),
            }
            | jax.tree.map(jnp.mean, entropy_stats_stacked)
            | jax.tree.map(jnp.mean, eps_stats_stacked)
        )
        if has_sparse:
            # The head is trained but never read during training, so this loss is the only
            # signal that it is learning the return sequence selection will rank by.
            update_metrics["sparse_critic_loss"] = jnp.mean(s_losses)
        new_train_state = SACTrainState(
            model=model,
            actor_opt_state=actor_opt_state,
            critic_opt_state=critic_opt_state,
            backbone_opt_state=backbone_opt_state,
            alpha_opt_state=alpha_opt_state,
            reward_scale_stats=train_state.reward_scale_stats,
            sparse_critic_opt_state=sparse_critic_opt_state,
        )
        return new_train_state, buffer, update_metrics

    def _sparse_critic_loss(  # noqa: PLR0913
        self,
        sparse_critic,
        model: SACModel,
        obs: PyTree,
        next_obs: PyTree,
        actions: jax.Array,
        sparse_returns: jax.Array,
        terminated: jax.Array,
        bootstrap_gamma: jax.Array,
        key: jax.Array,
    ) -> jax.Array:
        """Bellman loss for the sparse head, estimating the return under the un-shaped reward.

        `_critic_loss` with the sparse n-step return in place of the reward and the sparse target
        critic as the bootstrap. The entropy term, reward scaling and PER weighting are all
        dropped: this head ranks sequences at eval and does nothing else. Gradient-isolated from
        the backbone, so the features the actor and the shaped critic share are untouched by it.
        """
        features = jax.lax.stop_gradient(model.backbone.compute_features(obs))
        next_features = jax.lax.stop_gradient(model.backbone.compute_features(next_obs))

        next_eps_mask = getattr(
            next_obs, "epsilon_mask", jnp.zeros(next_features.shape[0], dtype=bool)
        )
        next_actions, _ = model.actor.sample_and_log_prob(
            next_features, key, next_eps_mask
        )
        next_actions = jax.lax.stop_gradient(next_actions)
        not_dones = 1.0 - terminated.astype(jnp.float32)

        tq1, tq2 = model.sparse_target_critic(next_features, next_actions)
        q1, q2 = sparse_critic(features, actions)

        if model.use_distributional_critic:
            target_probs = (
                jax.nn.softmax(tq1, axis=-1) + jax.nn.softmax(tq2, axis=-1)
            ) / 2
            proj = jax.lax.stop_gradient(
                _categorical_project(
                    sparse_returns,
                    not_dones,
                    target_probs,
                    jnp.linspace(model.v_min, model.v_max, model.nr_atoms),
                    model.v_min,
                    model.v_max,
                    bootstrap_gamma,
                    model.nr_atoms,
                    self.config.deterministic,
                )
            )
            # Mask log to 0 where proj=0, which is what keeps 0*(-inf) out of the sum.
            log_q1 = jnp.where(proj > 0, jax.nn.log_softmax(q1, axis=-1), 0.0)
            log_q2 = jnp.where(proj > 0, jax.nn.log_softmax(q2, axis=-1), 0.0)
            return jnp.mean(
                -jnp.sum(proj * log_q1, axis=-1) - jnp.sum(proj * log_q2, axis=-1)
            )

        min_tq = jnp.minimum(tq1.squeeze(-1), tq2.squeeze(-1))
        target_q = jax.lax.stop_gradient(
            sparse_returns + bootstrap_gamma * not_dones * min_tq
        )
        return jnp.mean(
            jnp.square(q1.squeeze(-1) - target_q)
            + jnp.square(q2.squeeze(-1) - target_q)
        )

    def _critic_loss(  # noqa: PLR0913, PLR0915
        self,
        critic,
        backbone,
        model: SACModel,
        obs: PyTree,
        next_obs: PyTree,
        actions: jax.Array,
        rewards: jax.Array,
        terminated: jax.Array,
        bootstrap_gamma: jax.Array,
        key: jax.Array,
        reward_stats: RewardScaleStats,
        is_weights: jax.Array | None = None,
    ) -> tuple[jax.Array, tuple]:
        features = backbone.compute_features(obs)
        next_features = backbone.compute_features(next_obs)

        next_eps_mask = getattr(
            next_obs, "epsilon_mask", jnp.zeros(next_features.shape[0], dtype=bool)
        )
        next_actions, next_log_probs = model.actor.sample_and_log_prob(
            next_features, key, next_eps_mask
        )
        alpha = jnp.exp(jax.lax.stop_gradient(model.log_alpha))
        not_dones = 1.0 - terminated.astype(jnp.float32)

        tq1, tq2 = model.target_critic(next_features, next_actions)
        q1, q2 = critic(features, actions)

        scaled_rewards = (
            _normalise_reward(rewards, reward_stats, model.v_min, model.v_max)
            if self.config.use_reward_scaling
            else rewards
        )
        w = jax.lax.stop_gradient(is_weights) if is_weights is not None else None

        if model.use_distributional_critic:
            target_probs = (
                jax.nn.softmax(tq1, axis=-1) + jax.nn.softmax(tq2, axis=-1)
            ) / 2
            support = jnp.linspace(model.v_min, model.v_max, model.nr_atoms)
            entropy_adj_rew = scaled_rewards - alpha * next_log_probs
            proj = _categorical_project(
                entropy_adj_rew,
                not_dones,
                target_probs,
                support,
                model.v_min,
                model.v_max,
                bootstrap_gamma,
                model.nr_atoms,
                self.config.deterministic,
            )
            proj = jax.lax.stop_gradient(proj)
            log_q1 = jax.nn.log_softmax(q1, axis=-1)
            log_q2 = jax.nn.log_softmax(q2, axis=-1)
            # Mask log to 0 where proj=0: prevents 0*(-inf)=NaN when an atom is never
            # targeted (extreme logit) but the projection happens to land on it.
            # Gradient is unaffected: ∂CE/∂q = softmax(q) - proj regardless of log value.
            safe_log_q1 = jnp.where(proj > 0, log_q1, 0.0)
            safe_log_q2 = jnp.where(proj > 0, log_q2, 0.0)
            per_sample_loss = -jnp.sum(proj * safe_log_q1, axis=-1)
            per_sample_loss += -jnp.sum(proj * safe_log_q2, axis=-1)
            loss = (
                jnp.mean(w * per_sample_loss)
                if w is not None
                else jnp.mean(per_sample_loss)
            )
            # TD error: |E[q1_online] - E[target]| used for priority updates
            online_ev = jnp.sum(jax.nn.softmax(q1, axis=-1) * support[None, :], axis=-1)
            target_ev = jax.lax.stop_gradient(jnp.sum(proj * support[None, :], axis=-1))
            td_errors = jnp.abs(online_ev - target_ev)
        else:
            min_tq = jnp.minimum(tq1.squeeze(-1), tq2.squeeze(-1))
            target_q = jax.lax.stop_gradient(
                scaled_rewards
                + bootstrap_gamma * not_dones * (min_tq - alpha * next_log_probs)
            )
            per_sample_loss = jnp.square(q1.squeeze(-1) - target_q) + jnp.square(
                q2.squeeze(-1) - target_q
            )
            loss = (
                jnp.mean(w * per_sample_loss)
                if w is not None
                else jnp.mean(per_sample_loss)
            )
            td_errors = jnp.abs(q1.squeeze(-1) - target_q)

        q_scalar = (model._q_to_scalar(q1) + model._q_to_scalar(q2)) / 2.0
        mean_q = jnp.mean(q_scalar)
        q_std = jnp.std(q_scalar)
        entropy_bonus = alpha * jnp.mean(-next_log_probs)

        # State-dependent entropy split for the bimodal-entropy hypothesis: a
        # successful reach-stay policy should be concentrated at stay states
        # (precise corrections) and exploratory elsewhere, averaging back to
        # target_entropy. is_stay_state detects "at the final reach-avoid pair
        # (depth==1) with a stay constraint (repeat_last>1)".
        next_seq = next_obs.goal.seq
        is_stay_state = (next_seq.depth == 1) & (next_seq.repeat_last > 1)
        h_per_sample = -next_log_probs
        n_stay = jnp.sum(is_stay_state.astype(jnp.float32))
        n_other = jnp.sum((~is_stay_state).astype(jnp.float32))
        h_in_stay = jnp.where(
            n_stay > 0,
            jnp.sum(jnp.where(is_stay_state, h_per_sample, 0.0))
            / jnp.maximum(n_stay, 1.0),
            0.0,
        )
        h_other = jnp.where(
            n_other > 0,
            jnp.sum(jnp.where(~is_stay_state, h_per_sample, 0.0))
            / jnp.maximum(n_other, 1.0),
            0.0,
        )
        frac_stay = jnp.mean(is_stay_state.astype(jnp.float32))
        entropy_stats = {
            "H_in_stay": h_in_stay,
            "H_other": h_other,
            "frac_stay": frac_stay,
        }
        return loss, (
            next_log_probs,
            mean_q,
            q_std,
            entropy_bonus,
            td_errors,
            entropy_stats,
        )

    def _actor_loss(
        self,
        actor,
        model: SACModel,
        features: jax.Array,
        key: jax.Array,
        epsilon_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        if model.actor.use_epsilon:
            return self._actor_loss_marginalised(
                actor, model, features, key, epsilon_mask
            )

        actions, log_probs = actor.sample_and_log_prob(features, key, epsilon_mask)
        q1, q2 = model.critic(jax.lax.stop_gradient(features), actions)
        alpha = jnp.exp(jax.lax.stop_gradient(model.log_alpha))
        loss = jnp.mean(
            alpha * log_probs - (model._q_to_scalar(q1) + model._q_to_scalar(q2)) / 2
        )
        return loss, log_probs

    def _actor_loss_marginalised(
        self,
        actor,
        model: SACModel,
        features: jax.Array,
        key: jax.Array,
        epsilon_mask: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Actor loss for epsilon-enabled SAC via marginalisation over {0,1}.

        Evaluates Q at both epsilon=0 and epsilon=1, weighted by the Bernoulli probability p.
        This makes ∂Q/∂epsilon_net non-zero — the reward signal reaches the epsilon head.
        """
        continuous, cont_log_probs, eps_logit = actor.sample_for_marginalised_loss(
            features, key
        )
        # eps_logit already clipped to ±EPS_LOGIT_CLIP inside sample_for_marginalised_loss.
        # MASK_FALSE_LOGIT is a large finite negative (sigmoid underflows to 0) — replaces
        # the prior -jnp.inf sentinel that could trigger 0·-inf=NaN under autodiff.
        gated_logit = jnp.where(epsilon_mask, eps_logit, MASK_FALSE_LOGIT)
        p = jax.nn.sigmoid(gated_logit)  # (batch,)

        batch = continuous.shape[0]
        a_no_eps = jnp.concatenate([continuous, jnp.zeros((batch, 1))], axis=-1)
        a_take_eps = jnp.concatenate([continuous, jnp.ones((batch, 1))], axis=-1)

        qa1, qa2 = model.critic(jax.lax.stop_gradient(features), a_no_eps)
        qb1, qb2 = model.critic(jax.lax.stop_gradient(features), a_take_eps)
        q_no_eps = model._q_to_scalar((qa1 + qa2) / 2)  # (batch,)
        q_take_eps = model._q_to_scalar((qb1 + qb2) / 2)  # (batch,)
        expected_q = (1 - p) * q_no_eps + p * q_take_eps

        # E[log π(a,ε|s)] = Bernoulli entropy + (1−p)·E_a[log π_a(a)]
        # stop_gradient on (1−p) weight: epsilon head trains via expected_q, not entropy coupling
        eps_log_prob = p * jnp.log(p + 1e-8) + (1 - p) * jnp.log(1 - p + 1e-8)
        joint_log_prob = eps_log_prob + jax.lax.stop_gradient(1 - p) * cont_log_probs

        alpha = jnp.exp(jax.lax.stop_gradient(model.log_alpha))
        loss = jnp.mean(alpha * joint_log_prob - expected_q)
        return loss, joint_log_prob
