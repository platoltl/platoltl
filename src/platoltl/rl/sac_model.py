from typing import override

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from omegaconf import DictConfig

from platoltl.environments.predicates import Alphabet
from platoltl.environments.spaces import Box
from platoltl.networks.sac_critic import VectorCritic
from platoltl.rl.actor.sac_continuous_actor import SACContinuousActor
from platoltl.rl.actor_critic import ActorCritic, Backbone


class SACModel(ActorCritic):
    """Generic SAC model: backbone + tanh-squashed actor + double Q-network."""

    backbone: Backbone
    actor: SACContinuousActor
    critic: VectorCritic
    target_critic: VectorCritic
    # Built only under `use_sparse_critic`; their presence is what switches sequence ranking off
    # the shaped value. None on every unshaped run, which keeps their pytree structure unchanged.
    sparse_critic: VectorCritic | None
    sparse_target_critic: VectorCritic | None
    log_alpha: jax.Array

    use_distributional_critic: bool = eqx.field(static=True)
    v_min: float = eqx.field(static=True)
    v_max: float = eqx.field(static=True)
    nr_atoms: int = eqx.field(static=True)

    def __init__(
        self,
        obs_shape,
        act_space: Box,
        alphabet: Alphabet,
        key: jax.Array,
        param_alphabet: Alphabet | None = None,
        **kwargs,
    ):
        config = DictConfig(kwargs)

        (
            backbone_key,
            actor_key,
            critic_key,
            target_key,
            sparse_key,
            sparse_target_key,
        ) = jax.random.split(key, 6)
        # env_net lives at model.* (via @package directive); forward to backbone
        extra_backbone = {}
        if "env_net" in config:
            extra_backbone["env_net"] = config.env_net
        # `alphabet` is passed on the partial's call, not through `hydra.utils.instantiate`:
        # OmegaConf rejects any dataclass handed to it as a keyword argument, and `Alphabet` is a
        # frozen dataclass.
        backbone_fn = hydra.utils.instantiate(
            config.backbone,
            obs_shape=obs_shape,
            key=backbone_key,
            _partial_=True,
            **extra_backbone,
        )
        self.backbone = backbone_fn(alphabet=alphabet, param_alphabet=param_alphabet)

        action_dim: int = act_space.shape[0]
        self.actor = hydra.utils.instantiate(
            config.actor,
            in_size=self.backbone.feature_dim,
            action_dim=action_dim,
            key=actor_key,
        )

        use_distributional_critic: bool = bool(
            config.get("use_distributional_critic", True)
        )
        v_min: float = float(config.get("v_min", -20.0))
        v_max: float = float(config.get("v_max", 20.0))
        nr_atoms_cfg: int = int(config.get("nr_atoms", 101))
        nr_atoms = nr_atoms_cfg if use_distributional_critic else 1

        # When epsilon actions are enabled the stored action includes an extra float column
        effective_action_dim = self.actor.total_action_dim
        self.critic = VectorCritic(
            feature_dim=self.backbone.feature_dim,
            action_dim=effective_action_dim,
            hidden_sizes=list(config.critic_hidden_sizes),
            nr_atoms=nr_atoms,
            key=critic_key,
        )
        self.target_critic = VectorCritic(
            feature_dim=self.backbone.feature_dim,
            action_dim=effective_action_dim,
            hidden_sizes=list(config.critic_hidden_sizes),
            nr_atoms=nr_atoms,
            key=target_key,
        )

        if config.get("use_sparse_critic", False):
            # Same shape as the shaped pair, trained on the un-shaped n-step return.
            self.sparse_critic = VectorCritic(
                feature_dim=self.backbone.feature_dim,
                action_dim=effective_action_dim,
                hidden_sizes=list(config.critic_hidden_sizes),
                nr_atoms=nr_atoms,
                key=sparse_key,
            )
            self.sparse_target_critic = VectorCritic(
                feature_dim=self.backbone.feature_dim,
                action_dim=effective_action_dim,
                hidden_sizes=list(config.critic_hidden_sizes),
                nr_atoms=nr_atoms,
                key=sparse_target_key,
            )
        else:
            self.sparse_critic = None
            self.sparse_target_critic = None

        alpha_init: float = float(config.get("alpha_init", 0.001))
        self.log_alpha = jnp.log(jnp.array(alpha_init, dtype=jnp.float32))
        self.use_distributional_critic = use_distributional_critic
        self.v_min = v_min
        self.v_max = v_max
        self.nr_atoms = nr_atoms

    @override
    def _compute_common_features(self, obs: PyTree) -> jax.Array:
        return self.backbone.compute_features(obs)

    @override
    def _get_action(
        self, features: jax.Array, epsilon_mask: jax.Array, discrete_mask: jax.Array
    ):
        return self.actor(features, epsilon_mask, discrete_mask)

    @override
    def _get_value(self, features: jax.Array) -> jax.Array:
        """V(s) proxy for AutomatonAgent: V ≈ mean_Q(s, tanh(mean_action))."""
        modal_actions = self.actor.mean_action(features)
        q1, q2 = self.critic(features, modal_actions)
        return self._q_to_scalar((q1 + q2) / 2)

    def _q_to_scalar(self, q: jax.Array) -> jax.Array:
        if self.use_distributional_critic:
            support = jnp.linspace(self.v_min, self.v_max, self.nr_atoms)
            return jnp.sum(jax.nn.softmax(q, axis=-1) * support[None, :], axis=-1)
        return q.squeeze(-1)

    def get_q_values(
        self, features: jax.Array, action: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return self.critic(features, action)

    def get_target_q_values(
        self, features: jax.Array, action: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return self.target_critic(features, action)

    @override
    def get_sparse_value(self, obs: PyTree) -> jax.Array:
        if self.sparse_critic is None:
            return self.get_value(obs)
        features = self._compute_common_features(obs)
        modal_actions = self.actor.mean_action(features)
        q1, q2 = self.sparse_critic(features, modal_actions)
        return self._q_to_scalar((q1 + q2) / 2)

    def get_sparse_q_values(
        self, features: jax.Array, action: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return self.sparse_critic(features, action)

    def get_sparse_target_q_values(
        self, features: jax.Array, action: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return self.sparse_target_critic(features, action)
