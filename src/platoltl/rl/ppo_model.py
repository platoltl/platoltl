from typing import override

import hydra
import jax
from jaxtyping import PyTree
from omegaconf import DictConfig

from platoltl.environments import spaces
from platoltl.environments.predicates import Alphabet
from platoltl.environments.spaces import Space
from platoltl.networks.mlp import MLP
from platoltl.rl.actor.actor import Actor
from platoltl.rl.actor_critic import ActorCritic, Backbone


def _get_actor_params_from_space(act_space: Space) -> dict:
    if isinstance(act_space, spaces.Discrete):
        return {"num_actions": act_space.n}
    elif isinstance(act_space, spaces.Box):
        return {"action_dim": act_space.shape[0]}
    elif isinstance(act_space, spaces.Composite):
        return {
            "continuous_action_dim": act_space.continuous.shape[0],
            "num_discrete_actions": act_space.discrete.n,
        }
    else:
        raise NotImplementedError(
            f"Actor parameters extraction not implemented for space type {type(act_space)}"
        )


class PPOModel(ActorCritic):
    """Generic PPO model: composes a Backbone with an actor head and a V(s) critic."""

    backbone: Backbone
    actor: Actor
    critic: MLP
    # Built only under `use_sparse_critic`; its presence is what switches sequence ranking off
    # the shaped value. None on every unshaped run, which keeps their pytree structure unchanged.
    sparse_critic: MLP | None

    def __init__(
        self,
        obs_shape,
        act_space: Space,
        alphabet: Alphabet,
        key: jax.Array,
        param_alphabet: Alphabet | None = None,
        **kwargs,
    ):
        config = DictConfig(kwargs)

        backbone_key, actor_key, critic_key, sparse_key = jax.random.split(key, 4)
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
        actor_params = _get_actor_params_from_space(act_space)
        self.actor = hydra.utils.instantiate(
            config.actor,
            in_size=self.backbone.feature_dim,
            **actor_params,
            key=actor_key,
        )
        self.critic = MLP(
            in_size=self.backbone.feature_dim,
            out_size=1,
            hidden_sizes=list(config.critic_hidden_sizes),
            final_layer_activation=False,
            key=critic_key,
        )
        self.sparse_critic = (
            MLP(
                in_size=self.backbone.feature_dim,
                out_size=1,
                hidden_sizes=list(config.critic_hidden_sizes),
                final_layer_activation=False,
                key=sparse_key,
            )
            if config.get("use_sparse_critic", False)
            else None
        )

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
        return jax.vmap(self.critic)(features).squeeze(-1)

    @override
    def get_sparse_value(self, obs: PyTree) -> jax.Array:
        if self.sparse_critic is None:
            return self.get_value(obs)
        # Gradient-isolated: the head learns the sparse return without its error reaching the
        # backbone, so the features the actor and the shaped critic share are untouched by it.
        features = jax.lax.stop_gradient(self._compute_common_features(obs))
        return jax.vmap(self.sparse_critic)(features).squeeze(-1)
