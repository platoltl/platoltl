"""Proximal Policy Optimization (PPO) algorithm implementation.

Adapted from PureJaxRL's PPO implementation (https://github.com/luchris429/purejaxrl/blob/main/purejaxrl/ppo_continuous_action.py).
"""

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
from platoltl.rl.actor.utils.factor_split import split_entropy, split_log_prob
from platoltl.rl.actor_critic import ActorCritic
from platoltl.rl.algorithm import RLAlgorithm
from platoltl.utils import eqx_utils
from platoltl.utils.eqx_utils import TrainState

# Below this the value targets are constant to within float32 noise, so explained variance is
# undefined and reported as 0 rather than dividing by it.
_DEGENERATE_TARGET_VARIANCE = 1e-8


class PPOConfig(NamedTuple):
    name: str
    total_timesteps: int
    num_envs: int
    num_steps: int
    num_minibatches: int
    update_epochs: int
    gamma: float
    gae_lambda: float
    clip_eps: float
    ent_coef: float
    vf_coef: float
    lr: float
    max_grad_norm: float
    adam_eps: float
    anneal_lr: bool = False
    anneal_lr_end_timesteps: int | None = None
    anneal_lr_end: float = 0.0
    # Final-stage entropy anneal: each pass of the curriculum's success gate at its final stage,
    # judged at `ent_anneal_threshold`, lowers the entropy coefficient by `ent_coef /
    # ent_anneal_steps` until it reaches 0. 0 steps holds `ent_coef`. Needs the curriculum wrapper.
    ent_anneal_steps: int = 0
    ent_anneal_threshold: float | None = None
    # Noise Repetition: hold the exploration noise for this many env steps. 1 leaves the
    # per-step i.i.d. path, which skips the held-noise machinery entirely. Mirrors
    # SACConfig.noise_repeat_steps.
    noise_repeat_steps: int = 1
    # gSDE: the exploration std becomes the actor's learned noise matrix and the held noise
    # is the matrix itself rather than a per-action vector. gSDE is Noise Repetition with a
    # state-dependent noise matrix, so it reuses `noise_repeat_steps` as its hold count.
    use_sde: bool = False
    # Chunk-aligned advantage for the held factor: λ = 1 inside a hold window and this value
    # across window boundaries, so a draw step's advantage is its window's return bootstrapped at
    # the next draw (0 bootstraps at the window's end). The fresh factors and the critic target
    # keep `gae_lambda`. None scores the held factor with the standard GAE.
    held_gae_lambda: float | None = None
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


def _has_sparse_critic(model: ActorCritic) -> bool:
    """Whether the model carries a dedicated sparse head, as a trace-time structural fact.

    Gating on this rather than on a config flag keeps a model built without the head free of
    every sparse term, so an unshaped run traces the same graph it did before shaping existed.
    """
    return getattr(model, "sparse_critic", None) is not None


class PPOTransition(NamedTuple):
    """PPO-relevant transition information."""

    terminated: jax.Array
    truncated: jax.Array
    action: jax.Array
    value: jax.Array
    sparse_value: jax.Array
    reward: jax.Array
    # Under held noise, the `(held, fresh)` pair from `factor_split.split_log_prob`.
    log_prob: PyTree
    obs: PyTree
    terminal_obs: PyTree
    info: PyTree
    # True only on the step where held exploration noise is freshly drawn; None on the
    # i.i.d. path, where every step is its own draw. The noise is independent of the state
    # only at the draw step, so only there is the per-step marginal log_prob honest — see
    # the gating in `_loss_fn`.
    is_draw_step: PyTree = None
    # The policy's modal action at `obs`, read only by the mean-action continuity cost.
    mean_action: PyTree = None


class PPO(RLAlgorithm):
    """Proximal Policy Optimization (PPO) algorithm."""

    config: PPOConfig

    def __init__(self, **kwargs):
        self.config = PPOConfig(**kwargs)
        if (
            self.config.num_envs * self.config.num_steps
        ) % self.config.num_minibatches != 0:
            raise ValueError(
                "num_envs * num_steps (num_transitions) must be divisible by num_minibatches"
            )
        if self.config.held_gae_lambda is not None:
            if self.config.noise_repeat_steps <= 1:
                raise ValueError(
                    "held_gae_lambda needs held noise; set noise_repeat_steps > 1 or leave it null"
                )
            if not 0.0 <= self.config.held_gae_lambda <= 1.0:
                raise ValueError(
                    f"held_gae_lambda must lie in [0, 1], got {self.config.held_gae_lambda}"
                )
        if self.config.ent_anneal_steps < 0:
            raise ValueError(
                f"ent_anneal_steps must be >= 0, got {self.config.ent_anneal_steps}"
            )
        if (
            self.config.ent_anneal_steps > 0
            and self.config.ent_anneal_threshold is None
        ):
            raise ValueError(
                "ent_anneal_steps > 0 needs ent_anneal_threshold, the final-stage success rate "
                "that takes each step; set it or set ent_anneal_steps to 0"
            )

    @override
    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def train(
        self,
        model: ActorCritic,
        env: Environment | EnvWrapper,
        env_params: EnvParams,
        key: jax.Array,
        callback: Callable | None = None,
        callback_freq: int | None = None,
        seed: jax.Array | None = None,
    ) -> ActorCritic:
        """Train the model using PPO."""

        # Create filter spec
        filter_spec = eqx_utils.create_filter_spec(model)

        # Initialize optimizer and training state
        optim = optax.chain(
            optax.clip_by_global_norm(self.config.max_grad_norm),
            optax.adam(
                learning_rate=(
                    self.linear_schedule if self.config.anneal_lr else self.config.lr
                ),
                eps=self.config.adam_eps,
            ),
        )
        train_state = TrainState.create(model, optim, filter_spec)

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

        # Calculate number of updates and callback intervals
        num_steps_per_update = self.config.num_envs * self.config.num_steps
        num_updates = self.config.total_timesteps // num_steps_per_update
        if callback_freq is not None:
            if callback is None:
                raise ValueError("callback_freq is set but callback is None")
            updates_per_callback = math.ceil(callback_freq / num_steps_per_update)
            num_callbacks = math.ceil(num_updates / updates_per_callback)
        else:
            updates_per_callback = num_updates
            num_callbacks = 1

        # Training loop
        def callback_iter(
            carry: tuple[TrainState[ActorCritic], PyTree, PyTree, jax.Array, jax.Array],
            _,
        ):
            def step(
                carry: tuple[
                    TrainState[ActorCritic], PyTree, PyTree, jax.Array, jax.Array
                ],
                _,
            ):
                train_state, obsv, env_state, key, step_count = carry
                key, step_key = jax.random.split(key)
                train_state, obsv, env_state, metric = self._train_step(
                    train_state,
                    filter_spec,
                    optim,
                    obsv,
                    env,
                    env_state,
                    env_params,
                    key=step_key,
                )
                carry = (train_state, obsv, env_state, key, step_count + 1)
                return carry, metric

            carry, metric = eqx_utils.filter_scan(
                step, carry, None, updates_per_callback
            )
            if callback:
                train_state, step_count = carry[0], carry[4]
                total_step = step_count * self.config.num_envs * self.config.num_steps
                params, _ = eqx.partition(train_state.model, eqx.is_array)
                io_callback(callback, None, metric, params, seed, total_step)
            return carry, None

        key, update_key = jax.random.split(key)
        carry = (train_state, obsv, env_state, update_key, jnp.zeros((), jnp.int32))
        carry, _ = eqx_utils.filter_scan(callback_iter, carry, None, num_callbacks)
        train_state = carry[0]
        return train_state.model

    def ent_coef_schedule(self, env_state: PyTree) -> jax.Array:
        """Entropy coefficient for the update about to run on a rollout ending in `env_state`.

        `ent_coef` scaled by `1 - min(final_stage_passes, ent_anneal_steps) / ent_anneal_steps`;
        constant when `ent_anneal_steps` is 0.
        """
        if self.config.ent_anneal_steps == 0:
            return jnp.asarray(self.config.ent_coef, jnp.float32)
        fraction = curriculum_progress.final_stage_fraction(
            env_state, self.config.ent_anneal_steps
        )
        return self.config.ent_coef * (1.0 - fraction)

    def linear_schedule(self, count):
        lr_end_ts = self.config.anneal_lr_end_timesteps or self.config.total_timesteps
        num_steps_per_update = self.config.num_envs * self.config.num_steps
        update_count = count // (
            self.config.num_minibatches * self.config.update_epochs
        )
        elapsed_ts = update_count.astype(jnp.float32) * num_steps_per_update
        frac = 1.0 - jnp.clip(elapsed_ts / lr_end_ts, 0.0, 1.0)
        return (
            self.config.anneal_lr_end
            + (self.config.lr - self.config.anneal_lr_end) * frac
        )

    def _train_step(
        self,
        train_state: TrainState[ActorCritic],
        filter_spec: PyTree,
        optim: optax.GradientTransformation,
        obsv: PyTree,
        env: Environment | EnvWrapper,
        env_state: PyTree,
        env_params: PyTree,
        *,
        key: jax.Array,
    ) -> tuple[TrainState[ActorCritic], jax.Array, PyTree, PyTree]:
        """Perform a single PPO train step.

        Returns:
            train_state: The updated training state after the step.
            obsv: The last observation after the rollout.
            env_state: The updated environment state after the rollout.
            metric: Metrics collected during the rollout.
        """

        # Collect trajectories and compute advantages
        key, rollout_key = jax.random.split(key)
        trajs, last_obs, env_state = self._rollout(
            train_state.model,
            obsv,
            env,
            env_state,
            env_params,
            key=rollout_key,
        )

        # Between rollouts, so κ and g̃ were frozen while these samples were collected and every
        # one of them was scaled the same way, and so the task distribution moves between
        # successive batches rather than inside one.
        if "shaping_g" in trajs.info:
            env_state = self._update_shaping_scales(env_state, trajs.info)
        if "curriculum_episode_stage" in trajs.info:
            key, curriculum_key = jax.random.split(key)
            env_state = curriculum_progress.update_curriculum_progress(
                env_state,
                trajs.info,
                curriculum_key,
                adopt=env.adopt,
                min_coverage=env.min_coverage,
                final_threshold=(
                    self.config.ent_anneal_threshold
                    if self.config.ent_anneal_steps > 0
                    else None
                ),
            )
        elif self.config.ent_anneal_steps > 0:
            raise ValueError(
                "ent_anneal_steps > 0 needs the curriculum wrapper, whose final-stage gate drives "
                "the anneal; set ent_anneal_steps to 0 for a run without a curriculum"
            )

        if self.config.held_gae_lambda is None:
            advantages, targets = self._calculate_gae(
                trajs, last_obs, train_state.model
            )
            held_advantages = None
        else:
            advantages, held_advantages = self._gae_streams(
                trajs,
                last_obs,
                train_state.model,
                (self.config.gae_lambda, self._held_lambdas(trajs.is_draw_step)),
            )
            targets = advantages + trajs.value
        sparse_targets = (
            self._calculate_sparse_gae(trajs, last_obs, train_state.model)
            if _has_sparse_critic(train_state.model)
            else jnp.zeros_like(targets)
        )

        ent_coef = self.ent_coef_schedule(env_state)

        # Update update_epochs number of times over the collected data
        def update_epoch(carry: tuple[TrainState[ActorCritic], jax.Array], _):
            train_state, key = carry
            key, shuffle_key = jax.random.split(key)
            minibatches = self._get_minibatches(
                trajs,
                advantages,
                targets,
                sparse_targets,
                shuffle_key,
                held_advantages=held_advantages,
            )

            def update_minibatch(
                train_state: TrainState[ActorCritic], minibatch: PyTree
            ):
                trajs, advantages, targets, sparse_targets, held_advantages = minibatch
                grad_fn = eqx.filter_value_and_grad(self._loss_fn, has_aux=True)
                diff_model, static_model = eqx.partition(train_state.model, filter_spec)
                losses, grads = grad_fn(
                    diff_model,
                    static_model,
                    trajs,
                    advantages,
                    targets,
                    sparse_targets,
                    ent_coef,
                    held_advantages,
                )
                train_state = train_state.apply_gradients(optim, grads, filter_spec)
                return train_state, losses

            train_state, losses = eqx_utils.filter_scan(
                update_minibatch, train_state, minibatches
            )
            return (train_state, key), losses

        key, update_key = jax.random.split(key)
        (train_state, key), losses = eqx_utils.filter_scan(
            update_epoch, (train_state, update_key), None, self.config.update_epochs
        )
        (
            _,
            (
                value_loss,
                loss_actor,
                entropy,
                approx_kl,
                clip_fraction,
                explained_variance,
                mean_value,
                sparse_value_loss,
            ),
        ) = losses
        train_metrics = {
            "value_loss": jnp.mean(value_loss),
            "policy_loss": jnp.mean(loss_actor),
            "entropy": jnp.mean(entropy),
            "approx_kl": jnp.mean(approx_kl),
            "clip_fraction": jnp.mean(clip_fraction),
            "explained_variance": jnp.mean(explained_variance),
            "mean_value": jnp.mean(mean_value),
        }
        if self.config.ent_anneal_steps > 0:
            train_metrics["ent_coef"] = ent_coef
        cont_cost = self._action_continuity_cost(trajs.action, trajs, env, env_params)
        if cont_cost is not None:
            train_metrics["continuity_cost"] = cont_cost
            train_metrics["continuity_cost_mean_action"] = self._action_continuity_cost(
                trajs.mean_action, trajs, env, env_params
            )
        if _has_sparse_critic(train_state.model):
            # The head is trained but never read during training, so this loss is the only
            # signal that it is learning the return sequence selection will rank by.
            train_metrics["sparse_value_loss"] = jnp.mean(sparse_value_loss)
        info, train_metrics = shaping_scales.report_scales(
            trajs.info, train_metrics, env_state
        )
        info, train_metrics = curriculum_progress.report_progress(
            info, train_metrics, env_state, self.config.ent_anneal_steps
        )
        metric = info | {"train_metrics": train_metrics}
        return train_state, last_obs, env_state, metric

    def _action_continuity_cost(
        self,
        action: PyTree,
        trajs: PPOTransition,
        env: Environment | EnvWrapper,
        env_params: EnvParams,
    ) -> jax.Array | None:
        """Rollout smoothness `100 * E[((a_{t+1} - a_t) / delta_a_max)^2]` of `action`.

        `action` is a per-step action pytree over the rollout, sampled or modal. Matches the
        eval-time metric. Deltas spanning an episode boundary are dropped, as the next step is
        a fresh auto-reset rather than a continuation. Returns None for a discrete-only action
        space, which has no continuous component to measure.
        """
        action_space = env.action_space(env_params)
        if isinstance(action_space, Composite):
            cont_box = action_space.continuous
            # `(continuous, discrete)`, or `((continuous, discrete), took_epsilon)` under
            # epsilon: peel the epsilon wrapper, then the joint pair.
            act = (action[0] if isinstance(action[0], tuple) else action)[0]
        elif isinstance(action_space, Box):
            cont_box = action_space
            act = action[0] if isinstance(action, tuple) else action
        else:
            return None
        delta_a_max = jnp.asarray(cont_box.high) - jnp.asarray(cont_box.low)
        delta = (act[1:] - act[:-1]) / delta_a_max
        step_cost = jnp.mean(jnp.square(delta), axis=-1)
        valid = ~jnp.logical_or(trajs.terminated, trajs.truncated)[:-1]
        denom = jnp.maximum(jnp.sum(valid), 1.0)
        return 100.0 * jnp.sum(jnp.where(valid, step_cost, 0.0)) / denom

    def _init_rollout_exploration_state(
        self, model: ActorCritic
    ) -> tuple[jax.Array, jax.Array]:
        """Initial `(noise, noise_countdown)` carry for the rollout scan.

        The noise slot holds the gSDE noise matrix under `use_sde`, else the per-action
        reparametrization vector. A zero countdown makes the first step a draw step.
        """
        num_envs = self.config.num_envs
        action_dim = getattr(model.actor, "action_dim", 0)
        latent_dim = getattr(model.actor, "latent_dim", 0)
        shape = (
            (num_envs, latent_dim, action_dim)
            if self.config.use_sde
            else (num_envs, action_dim)
        )
        return jnp.zeros(shape, dtype=jnp.float32), jnp.zeros(num_envs, dtype=jnp.int32)

    def _held_noise_rollout_action(
        self,
        model: ActorCritic,
        pi,
        features: jax.Array,
        eps_mask: jax.Array,
        disc_mask: jax.Array,
        key: jax.Array,
        noise: jax.Array,
        noise_countdown: jax.Array,
    ) -> tuple:
        """One Noise-Repetition action, resampling the held noise where the countdown ran out.

        Returns `(key, action, log_prob, is_draw_step, noise, noise_countdown)`. The
        log_prob is the policy's own score of the action, so the clipped ratio stays
        unbiased; the held steps are excluded from the surrogate by `_loss_fn`'s gating.
        """
        key, noise_key, eps_key = jax.random.split(key, 3)
        should_resample = noise_countdown <= 0
        new_noise = jax.random.normal(noise_key, shape=noise.shape)
        noise = jnp.where(should_resample[:, None], new_noise, noise)
        noise_countdown = jnp.where(
            should_resample, self.config.noise_repeat_steps - 1, noise_countdown - 1
        )
        if model.actor.epsilon_prob is not None:
            continuous, took_epsilon, _ = model.actor.sample_actions_with_noise(
                features, noise, eps_key, eps_mask, disc_mask
            )
            action = (continuous, took_epsilon)
        else:
            # `eps_key` is inert for an epsilon-disabled ContinuousActor; CompositeActor
            # draws its discrete sub-action from it every step.
            continuous, _ = model.actor.sample_actions_with_noise(
                features, noise, eps_key, None, disc_mask
            )
            action = continuous
        return key, action, pi.log_prob(action), should_resample, noise, noise_countdown

    def _gsde_rollout_action(
        self,
        model: ActorCritic,
        features: jax.Array,
        eps_mask: jax.Array,
        disc_mask: jax.Array,
        key: jax.Array,
        noise: jax.Array,
        noise_countdown: jax.Array,
    ) -> tuple:
        """One gSDE action, resampling the held noise matrix where the countdown ran out.

        Returns `(key, action, log_prob, is_draw_step, noise, noise_countdown)`. The
        log_prob is the analytic marginal the loss recomputes, which is honest only at the
        draw step; `_loss_fn`'s gating is what keeps the held steps out of the surrogate.
        """
        key, theta_key, eps_key = jax.random.split(key, 3)
        should_resample = noise_countdown <= 0
        new_theta = model.actor.sample_sde_theta(theta_key, self.config.num_envs)
        noise = jnp.where(should_resample[:, None, None], new_theta, noise)
        noise_countdown = jnp.where(
            should_resample, self.config.noise_repeat_steps - 1, noise_countdown - 1
        )
        if model.actor.epsilon_prob is not None:
            continuous, took_epsilon, log_prob = model.actor.sample_actions_with_sde(
                features, noise, eps_key, eps_mask, disc_mask
            )
            action = (continuous, took_epsilon)
        else:
            continuous, log_prob = model.actor.sample_actions_with_sde(
                features, noise, eps_key, None, disc_mask
            )
            action = continuous
        return key, action, log_prob, should_resample, noise, noise_countdown

    def _rollout(
        self,
        model: ActorCritic,
        obsv: PyTree,
        env: Environment | EnvWrapper,
        env_state: PyTree,
        env_params: PyTree,
        *,
        key: jax.Array,
    ) -> tuple[PPOTransition, PyTree, PyTree]:
        """Collect a batch of trajectories using the current policy.

        Returns:
            trajs: A batch of collected transitions.
            last_obsv: The last observation after the rollout.
            env_state: The updated environment state after the rollout."""

        has_sparse = _has_sparse_critic(model)
        noise_repeat_steps = self.config.noise_repeat_steps
        use_sde = self.config.use_sde

        def env_step(carry, _):
            env_state, last_obs, key, noise, noise_countdown = carry
            is_draw_step = None

            # Single feature pass shared by the action distribution and the value head.
            features = model._compute_common_features(last_obs)
            eps_mask = model._resolve_epsilon_mask(last_obs, features)
            disc_mask = model._resolve_discrete_mask(last_obs, features)
            pi = model._get_action(features, eps_mask, disc_mask)
            value = model._get_value(features)
            # Without a sparse head the slot carries the dense value, so the transition's shape
            # does not depend on the run and the sparse terms below stay untraced.
            sparse_value = model.get_sparse_value(last_obs) if has_sparse else value

            # select action
            if use_sde:
                key, action, log_prob, is_draw_step, noise, noise_countdown = (
                    self._gsde_rollout_action(
                        model,
                        features,
                        eps_mask,
                        disc_mask,
                        key,
                        noise,
                        noise_countdown,
                    )
                )
            elif noise_repeat_steps == 1:
                key, sample_key = jax.random.split(key)
                action, log_prob = pi.sample_and_log_prob(seed=sample_key)
            else:
                key, action, log_prob, is_draw_step, noise, noise_countdown = (
                    self._held_noise_rollout_action(
                        model,
                        pi,
                        features,
                        eps_mask,
                        disc_mask,
                        key,
                        noise,
                        noise_countdown,
                    )
                )

            if noise_repeat_steps > 1:
                log_prob = split_log_prob(pi, action)

            # step env
            key, step_key = jax.random.split(key)
            step_key = jax.random.split(step_key, self.config.num_envs)
            transition = env.step(step_key, env_state, action, env_params)
            ppo_transition = PPOTransition(
                transition.terminated,
                transition.truncated,
                action,
                value,
                sparse_value,
                transition.reward,
                log_prob,  # type: ignore
                last_obs,
                transition.terminal_observation,
                transition.info,
                is_draw_step,
                pi.mode(),
            )
            carry = (
                transition.state,
                transition.observation,
                key,
                noise,
                noise_countdown,
            )
            return carry, ppo_transition

        noise, noise_countdown = self._init_rollout_exploration_state(model)
        carry = (env_state, obsv, key, noise, noise_countdown)
        carry, trajs = jax.lax.scan(env_step, carry, None, self.config.num_steps)
        return trajs, carry[1], carry[0]

    def _update_shaping_scales(self, env_state: PyTree, info: dict) -> PyTree:
        """`platoltl.rl.shaping_scales.update_shaping_scales` under this run's κ configuration."""
        return shaping_scales.update_shaping_scales(
            env_state,
            info["shaping_g"].reshape(-1),
            info["shaping_pred_idx"].reshape(-1),
            quantile=self.config.kappa_q,
            ema_lambda=self.config.kappa_lambda,
            kappa_min=self.config.kappa_min,
            kappa_max=self.config.kappa_max,
            min_samples=self.config.kappa_n_min,
            calibrate_g_tilde=self.config.calibrate_g_tilde,
            calibrate_kappa=self.config.calibrate_kappa,
        )

    def _calculate_gae(
        self, trajs: PPOTransition, last_obs: PyTree, model: ActorCritic
    ) -> tuple[jax.Array, jax.Array]:
        """Calculate Generalized Advantage Estimation (GAE) and target values.

        Returns:
            advantages: The calculated advantages.
            targets: The target values for the critic."""
        (advantages,) = self._gae_streams(
            trajs, last_obs, model, (self.config.gae_lambda,)
        )
        return advantages, advantages + trajs.value

    def _held_lambdas(self, is_draw_step: jax.Array) -> jax.Array:
        """Per-step λ of the chunk-aligned stream: `held_gae_lambda` where the next step draws, else 1.

        The last step's λ multiplies the zero initial accumulator, so its value is immaterial.
        """
        next_is_draw = jnp.concatenate(
            [is_draw_step[1:], jnp.ones_like(is_draw_step[:1])], axis=0
        )
        return jnp.where(next_is_draw, self.config.held_gae_lambda, 1.0)

    def _gae_streams(
        self,
        trajs: PPOTransition,
        last_obs: PyTree,
        model: ActorCritic,
        lambdas: tuple[float | jax.Array, ...],
    ) -> tuple[jax.Array, ...]:
        """One GAE advantage per entry of `lambdas`, from a single reverse scan.

        Each entry is a scalar or a `(num_steps, num_envs)` array of per-step λ, where step t's λ
        weights the advantage of step t+1. The streams share the TD errors and the boundary
        handling.
        """
        lambdas = tuple(
            jnp.broadcast_to(jnp.asarray(lam, jnp.float32), trajs.reward.shape)
            for lam in lambdas
        )

        def get_advantages(carry: tuple[tuple[jax.Array, ...], jax.Array], xs):
            gaes, next_value = carry
            transition, step_lambdas = xs
            next_value = jax.lax.select(
                transition.truncated,
                model.get_value(transition.terminal_obs),
                next_value,
            )
            term, value, reward = (
                transition.terminated,
                transition.value,
                transition.reward,
            )
            # The bootstrap is gated on termination, where V(s') = 0; the recursion is gated on
            # either ending, or the reverse scan folds the next episode's accumulator into a
            # truncated step.
            not_term = 1.0 - term.astype(jnp.float32)
            not_done = 1.0 - jnp.logical_or(term, transition.truncated).astype(
                jnp.float32
            )
            delta = reward + self.config.gamma * next_value * not_term - value
            gaes = tuple(
                delta + self.config.gamma * lam * not_done * gae
                for gae, lam in zip(gaes, step_lambdas, strict=True)
            )
            return (gaes, value), gaes

        last_val = jax.lax.select(
            trajs.truncated[-1],
            model.get_value(jax.tree.map(lambda x: x[-1], trajs.terminal_obs)),
            model.get_value(last_obs),
        )
        init = tuple(jnp.zeros_like(last_val) for _ in lambdas)
        _, advantages = jax.lax.scan(
            get_advantages,
            (init, last_val),
            (trajs, lambdas),
            reverse=True,
            unroll=16,
        )
        return advantages

    def _calculate_sparse_gae(
        self, trajs: PPOTransition, last_obs: PyTree, model: ActorCritic
    ) -> jax.Array:
        """Value targets for the sparse head: `_calculate_gae` off the un-shaped reward.

        Bootstraps off the sparse value and reads `info["sparse_reward"]`, so the head learns the
        return the task actually pays. Only the targets are returned; the head feeds sequence
        selection, and letting its advantages reach the policy would undo the shaping.
        """

        def get_advantages(
            gae_and_next_value: tuple[jax.Array, jax.Array], transition: PPOTransition
        ):
            gae, next_value = gae_and_next_value
            next_value = jax.lax.select(
                transition.truncated,
                model.get_sparse_value(transition.terminal_obs),
                next_value,
            )
            value = transition.sparse_value
            not_term = 1.0 - transition.terminated.astype(jnp.float32)
            not_done = 1.0 - jnp.logical_or(
                transition.terminated, transition.truncated
            ).astype(jnp.float32)
            delta = (
                transition.info["sparse_reward"]
                + self.config.gamma * next_value * not_term
                - value
            )
            gae = delta + self.config.gamma * self.config.gae_lambda * not_done * gae
            return (gae, value), gae

        last_val = jax.lax.select(
            trajs.truncated[-1],
            model.get_sparse_value(jax.tree.map(lambda x: x[-1], trajs.terminal_obs)),
            model.get_sparse_value(last_obs),
        )
        _, advantages = jax.lax.scan(
            get_advantages,
            (jnp.zeros_like(last_val), last_val),
            trajs,
            reverse=True,
            unroll=16,
        )
        return advantages + trajs.sparse_value

    def _get_minibatches(
        self,
        trajs: PPOTransition,
        advantages: jax.Array,
        targets: jax.Array,
        sparse_targets: jax.Array,
        key: jax.Array,
        held_advantages: jax.Array | None = None,
    ) -> PyTree:
        """Prepare shuffled minibatches from the collected trajectories.

        `held_advantages=None` stays None in every minibatch.

        Returns:
            minibatches: PyTree with shape (num_minibatches, batch_size_per_minibatch, ...).
        """

        num_transitions = self.config.num_steps * self.config.num_envs
        key, perm_key = jax.random.split(key)
        permutation = jax.random.permutation(perm_key, num_transitions)
        data = (trajs, advantages, targets, sparse_targets, held_advantages)
        # flatten from (steps, envs, ...) to (steps*envs, ...) = (num_transitions, ...)
        data = jax.tree.map(lambda x: x.reshape((num_transitions,) + x.shape[2:]), data)
        shuffled = jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), data)
        # Split the batch axis by its size rather than with `-1`: a leaf can be zero-sized in a
        # trailing axis -- a predicate counted 0 carries a `(0, dim)` parameter block -- and `-1`
        # has nothing to infer the split from there.
        minibatch_size = num_transitions // self.config.num_minibatches
        minibatches = jax.tree.map(
            lambda x: x.reshape(
                (self.config.num_minibatches, minibatch_size) + x.shape[1:]
            ),
            shuffled,
        )
        return minibatches

    def _actor_loss(
        self,
        log_prob: jax.Array,
        old_log_prob: jax.Array,
        entropy: jax.Array,
        gae: jax.Array,
        mask: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Clipped surrogate, entropy, approx_kl and clip fraction, as means over `mask`.

        Advantages are normalised over the same steps. `mask=None` takes every step.
        """
        if mask is None:
            masked_mean = jnp.mean
        else:
            m = mask.astype(gae.dtype)
            denom = jnp.maximum(jnp.sum(m), 1.0)
            masked_mean = lambda x: jnp.sum(x * m) / denom
        gae_mean = masked_mean(gae)
        gae = (gae - gae_mean) / (
            jnp.sqrt(masked_mean(jnp.square(gae - gae_mean))) + 1e-8
        )

        log_ratio = log_prob - old_log_prob
        ratio = jnp.exp(log_ratio)
        clipped = jnp.clip(
            ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps
        )
        surrogate = -jnp.minimum(ratio * gae, clipped * gae)
        per_step_kl = (ratio - 1.0) - log_ratio
        per_step_clip = (jnp.abs(ratio - 1.0) > self.config.clip_eps).astype(
            jnp.float32
        )
        return (
            masked_mean(surrogate),
            masked_mean(entropy),
            masked_mean(per_step_kl),
            masked_mean(per_step_clip),
        )

    def _held_noise_actor_loss(
        self,
        pi,
        trajs: PPOTransition,
        gae: jax.Array,
        held_gae: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """The held-noise surrogate, one clipped term per policy factor.

        The held factor is independent of the state only at the draw step, so only draw steps
        score it; the window's draw-step advantage carries the rest of the window. `held_gae`
        scores the held factor in place of `gae` when given. The fresh factors are drawn every
        step and every step scores them with `gae`. approx_kl and entropy sum over the factors;
        clip_fraction is the held factor's.
        """
        held, fresh = split_log_prob(pi, trajs.action)
        old_held, old_fresh = trajs.log_prob
        held_entropy, fresh_entropy = split_entropy(pi)
        held_terms = self._actor_loss(
            held,
            old_held,
            held_entropy,
            gae if held_gae is None else held_gae,
            trajs.is_draw_step,
        )
        fresh_terms = self._actor_loss(fresh, old_fresh, fresh_entropy, gae, None)
        return (
            held_terms[0] + fresh_terms[0],
            held_terms[1] + fresh_terms[1],
            held_terms[2] + fresh_terms[2],
            held_terms[3],
        )

    def _loss_fn(
        self,
        diff_model: ActorCritic,
        static_model: ActorCritic,
        trajs: PPOTransition,
        gae: jax.Array,
        targets: jax.Array,
        sparse_targets: jax.Array,
        ent_coef: jax.Array | None = None,
        held_gae: jax.Array | None = None,
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """Calculate the PPO loss.

        `ent_coef` overrides the configured entropy coefficient, which is how the schedule enters;
        None uses the configured value. `held_gae` scores the held factor under held noise; None
        scores it with `gae`.

        Returns:
            total_loss: The total loss combining actor and critic losses.
            (value_loss, actor_loss, entropy): A tuple of individual loss components."""
        if ent_coef is None:
            ent_coef = jnp.asarray(self.config.ent_coef, jnp.float32)
        model: ActorCritic = eqx.combine(diff_model, static_model)

        # re-run model
        pi, value = model(trajs.obs)

        # value loss
        value_pred_clipped = trajs.value + (value - trajs.value).clip(
            -self.config.clip_eps, self.config.clip_eps
        )
        value_losses = jnp.square(value - targets)
        value_losses_clipped = jnp.square(value_pred_clipped - targets)
        value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

        # actor loss
        if self.config.noise_repeat_steps > 1:
            loss_actor, entropy, approx_kl, clip_fraction = self._held_noise_actor_loss(
                pi, trajs, gae, held_gae
            )
        else:
            loss_actor, entropy, approx_kl, clip_fraction = self._actor_loss(
                pi.log_prob(trajs.action), trajs.log_prob, pi.entropy(), gae, None
            )

        # total loss
        total_loss = loss_actor + self.config.vf_coef * value_loss - ent_coef * entropy

        # The head's input is stop_gradient'd from the backbone, so this term trains the sparse
        # MLP alone and cannot move the policy or the shaped critic.
        if _has_sparse_critic(model):
            sparse_value_loss = (
                0.5
                * jnp.square(model.get_sparse_value(trajs.obs) - sparse_targets).mean()
            )
            total_loss = total_loss + self.config.vf_coef * sparse_value_loss
        else:
            sparse_value_loss = jnp.zeros(())

        var_y = jnp.var(targets)
        explained_variance = jnp.where(
            var_y < _DEGENERATE_TARGET_VARIANCE,
            0.0,
            1.0 - jnp.var(targets - value) / var_y,
        )
        mean_value = jnp.mean(value)

        return total_loss, (
            value_loss,
            loss_actor,
            entropy,
            approx_kl,
            clip_fraction,
            explained_variance,
            mean_value,
            sparse_value_loss,
        )
