from collections.abc import Callable

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.environment import EnvObservation
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState
from platoltl.rl.actor_critic import ActorCritic


class Agent[TEvalState: WrapperState](eqx.Module):
    """Agent interface for evaluation. Implements a default agent that does not keep
    track of any state.

    Exploration is owned here and parameterised by the actor, so it does not depend on
    whether the agent tracks automaton state. Stateful subclasses override `_policy_obs`
    and `_epsilon_mask`; the sampling itself is shared.
    """

    model: ActorCritic
    noise_repeat_steps: int = eqx.field(default=1, static=True, kw_only=True)
    noise_dim: int = eqx.field(default=0, static=True, kw_only=True)
    use_sde: bool = eqx.field(default=False, static=True, kw_only=True)
    sde_latent_dim: int = eqx.field(default=0, static=True, kw_only=True)
    sde_action_dim: int = eqx.field(default=0, static=True, kw_only=True)

    @staticmethod
    def _exploration_dims(
        model: ActorCritic, noise_repeat_steps: int, use_sde: bool
    ) -> tuple[int, int, int]:
        """Resolve `(noise_dim, sde_latent_dim, sde_action_dim)` from the actor.

        The eval noise carry is flat `(num_episodes, noise_dim)`: the flattened noise matrix
        under gSDE, the action-dim Gaussian under plain repetition, and empty when neither
        is active.
        """
        actor = getattr(model, "actor", None)
        action_dim = getattr(actor, "action_dim", 0)
        latent_dim = getattr(actor, "latent_dim", 0)
        if use_sde:
            noise_dim = latent_dim * action_dim
        elif noise_repeat_steps > 1:
            noise_dim = action_dim
        else:
            noise_dim = 0
        return noise_dim, latent_dim, action_dim

    @classmethod
    def instantiate(
        cls,
        model: ActorCritic,
        noise_repeat_steps: int = 1,
        use_sde: bool = False,
    ) -> "Agent":
        """Instantiates an agent. Can be overriden by subclasses to take additional arguments.

        Args:
            model: The model to be used by the agent.
            noise_repeat_steps: Hold count for the exploration noise (1 = i.i.d. per step).
            use_sde: Whether to hold a state-dependent noise matrix instead of plain noise.
        """
        noise_dim, sde_latent_dim, sde_action_dim = cls._exploration_dims(
            model, noise_repeat_steps, use_sde
        )
        return cls(
            model=model,
            noise_repeat_steps=noise_repeat_steps,
            noise_dim=noise_dim,
            use_sde=use_sde,
            sde_latent_dim=sde_latent_dim,
            sde_action_dim=sde_action_dim,
        )

    def _policy_obs(self, obsv: EnvObservation) -> EnvObservation:
        """The model's policy input. Identity here; stateful subclasses attach their goal."""
        return obsv

    def _epsilon_mask(self, obsv: EnvObservation, features: jax.Array) -> jax.Array:
        """Epsilon-availability mask. Subclasses tracking sequence state supply their own."""
        return self.model._resolve_epsilon_mask(obsv, features)

    def get_action(self, obsv: EnvObservation) -> distrax.Distribution:
        return self.model.get_action(self._policy_obs(obsv))

    def _sample_held(
        self,
        obsv: EnvObservation,
        eps_key: jax.Array,
        sample: "Callable",
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Drive one held-noise actor call, tupling in the epsilon action when the head is on."""
        features = self.model._compute_common_features(self._policy_obs(obsv))
        actor = self.model.actor  # type: ignore[attr-defined]
        if actor.use_epsilon:
            continuous, eps_float, _ = sample(
                actor, features, eps_key, self._epsilon_mask(obsv, features)
            )
            return continuous, eps_float
        # `eps_key` is inert for an epsilon-disabled ContinuousActor; CompositeActor draws
        # its discrete sub-action from it every step.
        continuous, _ = sample(actor, features, eps_key, None)
        return continuous

    def sample_action(
        self,
        obsv: EnvObservation,
        key: jax.Array,
        noise: jax.Array,
        noise_countdown: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Sample an action and return updated noise carry.

        Dispatches to gSDE, held-noise repetition, or i.i.d. sampling. The noise carry is
        passed through unchanged in the i.i.d. case.

        Returns:
            (action, key, noise, noise_countdown)
        """
        if self.use_sde:
            return self._sample_action_sde(obsv, key, noise, noise_countdown)

        if self.noise_repeat_steps == 1:
            key, sample_key = jax.random.split(key)
            action = self.get_action(obsv).sample(seed=sample_key)
            return action, key, noise, noise_countdown

        key, noise_key, eps_key = jax.random.split(key, 3)
        should_resample = noise_countdown <= 0
        new_noise = jax.random.normal(noise_key, shape=noise.shape)
        noise = jnp.where(should_resample[:, None], new_noise, noise)
        noise_countdown = jnp.where(
            should_resample, self.noise_repeat_steps - 1, noise_countdown - 1
        )
        action = self._sample_held(
            obsv,
            eps_key,
            lambda actor, feats, ek, em: actor.sample_actions_with_noise(
                feats, noise, ek, em
            ),
        )
        return action, key, noise, noise_countdown

    def _sample_action_sde(
        self,
        obsv: EnvObservation,
        key: jax.Array,
        noise: jax.Array,
        noise_countdown: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """gSDE eval sampling, holding the noise matrix so the stochastic policy stays smooth.

        The carry is flat `(num_episodes, latent * action)`; it is reshaped to the matrix
        here and re-flattened on the way out.
        """
        num_eps = noise.shape[0]
        theta = noise.reshape(num_eps, self.sde_latent_dim, self.sde_action_dim)

        key, theta_key, eps_key = jax.random.split(key, 3)
        should_resample = noise_countdown <= 0
        new_theta = self.model.actor.sample_sde_theta(theta_key, num_eps)  # type: ignore[attr-defined]
        theta = jnp.where(should_resample[:, None, None], new_theta, theta)
        noise_countdown = jnp.where(
            should_resample, self.noise_repeat_steps - 1, noise_countdown - 1
        )
        action = self._sample_held(
            obsv,
            eps_key,
            lambda actor, feats, ek, em: actor.sample_actions_with_sde(
                feats, theta, ek, em
            ),
        )
        return action, key, theta.reshape(num_eps, -1), noise_countdown

    def update(
        self, obsv: EnvObservation, state: TEvalState, props: jax.Array, env: EnvWrapper
    ) -> "Agent":
        """Update the agent's state based on the observation and environment properties."""
        return self  # No state to update
