"""Scripted goal-reaching experts for the X2, used to generate robustness-metric training data."""

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from platoltl.environments.x2_drones_env.control import rotate_yaw_inverse, yaw

if TYPE_CHECKING:
    from platoltl.environments.x2_drones_env.x2_drones_env import EnvParams, EnvState

_EPS = 1e-9


def pos_expert_action(
    state: "EnvState",
    target: jax.Array,
    body: jax.Array | int,
    params: "EnvParams",
    brake_accel: float,
    stop_gain: float,
) -> jax.Array:
    """Flat action driving drone `body` toward the point `target` and stopping on it.

    The commanded speed along the error is `min(max_lin_vel, sqrt(2 * brake_accel * d), stop_gain * d)`:
    the drone cruises at the speed limit, decelerates at `brake_accel`, and within
    `2 * brake_accel / stop_gain**2` of the centre settles proportionally, which removes the
    unbounded slope of the square root at the centre. Yaw rate is zero. Every other drone receives the zero command, which the controller holds as a hover.
    """
    error = target - state.positions[body]
    dist = jnp.linalg.norm(error)
    speed = jnp.minimum(
        jnp.minimum(params.max_lin_vel, jnp.sqrt(2.0 * brake_accel * dist)),
        stop_gain * dist,
    )
    vel_world = speed * error / jnp.maximum(dist, _EPS)
    vel_heading = rotate_yaw_inverse(yaw(state.quats[body]), vel_world)
    command = jnp.concatenate([vel_heading / params.max_lin_vel, jnp.zeros(1)])
    action = jnp.zeros((params.num_bodies, 4)).at[body].set(command)
    return action.reshape(-1)
