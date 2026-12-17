"""A scripted goal-reaching expert for the Ant maze, used to generate robustness-metric training data."""

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from platoltl.environments.xy_ant_maze_env import maze
from platoltl.environments.xy_ant_maze_env.locomotion import heading_rotation

if TYPE_CHECKING:
    from platoltl.environments.xy_ant_maze_env.xy_ant_maze_env import (
        EnvParams,
        EnvState,
    )

_EPS = 1e-6


def xy_expert_action(
    state: "EnvState",
    goal: jax.Array,
    params: "EnvParams",
    brake_accel: float,
    stop_gain: float,
) -> jax.Array:
    """Action following the shortest cell route to the point `goal` and stopping on it.

    The heading is toward `maze.next_waypoint`; the speed is
    `min(max_lin_vel, sqrt(2 * brake_accel * d), stop_gain * d)` with `d` the straight-line
    distance to `goal`. Returned in the env's `command_frame`: a world-frame `(v_x, v_y)`, or a
    heading-frame `(v_x, v_y, 0)`, each over `max_lin_vel`.
    """
    p = state.position
    to_waypoint = maze.next_waypoint(p, goal) - p
    direction = to_waypoint / jnp.maximum(jnp.linalg.norm(to_waypoint), _EPS)
    dist = jnp.linalg.norm(goal - p)
    speed = jnp.minimum(
        jnp.minimum(params.max_lin_vel, jnp.sqrt(2.0 * brake_accel * dist)),
        stop_gain * dist,
    )
    velocity = direction * speed / params.max_lin_vel
    if params.command_frame == "world":
        return velocity
    return jnp.concatenate([heading_rotation(state.angle) @ velocity, jnp.zeros(1)])
