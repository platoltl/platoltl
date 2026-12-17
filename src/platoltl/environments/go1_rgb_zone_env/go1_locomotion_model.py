"""The actor-critic trained in `Go1JoystickEnv`.

Asymmetric: the critic reads `JoystickObs.privileged`, the actor only `JoystickObs.actor`. Both
blocks travel as one feature vector and each head slices its own, which is what lets an
asymmetric pair sit inside `ActorCritic`'s shared-feature contract without changing it.

The deployable half is a field: `model.controller` is the `PolicyController` that goes into
`Go1RGBZoneEnv`, so freezing is extraction rather than reconstruction.
"""

from pathlib import Path
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree

from platoltl.environments.go1_rgb_zone_env.go1_joystick import (
    PRIVILEGED_DIM,
)
from platoltl.environments.go1_rgb_zone_env.go1_joystick import (
    EnvParams as JoystickEnvParams,
)
from platoltl.environments.go1_rgb_zone_env.locomotion import (
    PROPRIOCEPTION_DIM,
    PolicyController,
    build_controller,
)
from platoltl.networks.mlp import MLP
from platoltl.rl.actor.actor import Actor
from platoltl.rl.actor_critic import ActorCritic
from platoltl.utils import eqx_utils

_NUM_JOINTS = 12
_DEFAULT_HIDDEN_SIZES = (512, 256, 128)


class Go1LocomotionModel(ActorCritic):
    """Velocity-tracking policy and its privileged critic."""

    controller: PolicyController
    critic: MLP
    _actor_dim: int = eqx.field(static=True)
    _actor_hidden_sizes: tuple[int, ...] = eqx.field(static=True)
    _action_dim: int = eqx.field(static=True)

    def __init__(
        self,
        key: jax.Array,
        actor_hidden_sizes: list[int] | None = None,
        critic_hidden_sizes: list[int] | None = None,
        action_dim: int = _NUM_JOINTS,
    ):
        actor_key, critic_key = jax.random.split(key)
        self._actor_dim = PROPRIOCEPTION_DIM
        self._actor_hidden_sizes = tuple(actor_hidden_sizes or _DEFAULT_HIDDEN_SIZES)
        self._action_dim = action_dim
        self.controller = build_controller(
            actor_key, self._actor_hidden_sizes, action_dim
        )
        self.critic = MLP(
            in_size=PRIVILEGED_DIM,
            out_size=1,
            hidden_sizes=list(critic_hidden_sizes or [512, 256, 128]),
            final_layer_activation=False,
            key=critic_key,
        )

    @property
    def actor(self) -> Actor:
        """The actor under the name PPO's exploration machinery reads it by."""
        return self.controller.actor

    @override
    def _compute_common_features(self, obs: PyTree) -> jax.Array:
        features = obs.features
        return jnp.concatenate([features.actor, features.privileged], axis=-1)

    @override
    def _get_action(
        self, features: jax.Array, epsilon_mask: jax.Array, discrete_mask: jax.Array
    ):
        return self.controller.actor(
            features[..., : self._actor_dim], epsilon_mask, discrete_mask
        )

    @override
    def _get_value(self, features: jax.Array) -> jax.Array:
        return jax.vmap(self.critic)(features[..., self._actor_dim :]).squeeze(-1)


def save_controller(
    path: Path | str, model: Go1LocomotionModel, task_params: JoystickEnvParams
) -> None:
    """Write the deployable half of a trained model: weights, the shapes to rebuild it, and the
    command envelope and control period it was trained under.

    `task_params` must be the parameters the weights were trained under, since its envelope and
    `dt` are what `load_controller` holds a deployment to.
    """
    params, _ = eqx.partition(model.controller, eqx.is_array)
    eqx_utils.save(
        path,
        params,
        metadata={
            "proprioception_dim": PROPRIOCEPTION_DIM,
            "action_dim": model._action_dim,
            "actor_hidden_sizes": list(model._actor_hidden_sizes),
            "max_speed": task_params.max_speed,
            "max_angular_velocity": task_params.max_angular_velocity,
            "control_dt": task_params.dt,
        },
    )
