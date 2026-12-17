"""The Ant's low-level layer: planar velocity command in, joint torques out.

Proprioception is derived from the free joint rather than read from `data.sensordata`, as for
the Go1 (`go1_rgb_zone_env.locomotion`), so `materialise` need not run `mjx.forward`.
"""

from abc import abstractmethod
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.go1_rgb_zone_env.locomotion import rotate, rotate_inverse
from platoltl.rl.actor.actor import Actor
from platoltl.rl.actor.continuous_actor import ContinuousActor
from platoltl.utils import eqx_utils
from platoltl.utils.mjx_quiet import mjx

NUM_ACTUATORS = 8

# Torso-height band outside which the Ant counts as fallen, in metres.
MIN_TORSO_HEIGHT = 0.2
MAX_TORSO_HEIGHT = 1.0


def fallen(qpos: jax.Array) -> jax.Array:
    """Whether the torso has left its height band or rolled past horizontal.

    The one fall test, shared by pretraining and the maze env so both agree on what a fall is.
    """
    height = qpos[2]
    upright = rotate(qpos[3:7], jnp.array([0.0, 0.0, 1.0]))[2]
    return (height < MIN_TORSO_HEIGHT) | (height > MAX_TORSO_HEIGHT) | (upright < 0.0)


def heading_rotation(angle: jax.Array) -> jax.Array:
    """World-to-heading-frame rotation of a planar vector, for a torso at yaw `angle`."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.array([[c, s], [-s, c]])


class Proprioception(NamedTuple):
    """What the low-level policy sees. Frames are the torso's, not the world's."""

    linvel: jax.Array  # (3,) linear velocity, torso frame
    gyro: jax.Array  # (3,) angular velocity, torso frame
    gravity: jax.Array  # (3,) unit gravity direction, torso frame
    joint_angles: jax.Array  # (8,) relative to the default pose
    joint_velocities: jax.Array  # (8,)
    last_action: jax.Array  # (8,)
    command: jax.Array  # (3,) commanded (v_x, v_y, omega), torso frame


# Fixed divisors rather than online statistics, so a controller ships as weights alone.
LINVEL_SCALE = 1.0
GYRO_SCALE = 0.25
GRAVITY_SCALE = 1.0
JOINT_POS_SCALE = 1.0
JOINT_VEL_SCALE = 0.05
LAST_ACTION_SCALE = 1.0

# Flattened width of `flatten`'s output: 3 + 3 + 3 + 8 + 8 + 8 + 3.
PROPRIOCEPTION_DIM = 36

_CONTROL_DT_TOL = 1e-9


def flatten(obs: Proprioception) -> jax.Array:
    """Scale and concatenate proprioception into the vector a controller consumes, shape (36,).

    The one place the low-level observation layout is defined; training and deployment both go
    through it.
    """
    return jnp.concatenate(
        [
            obs.linvel * LINVEL_SCALE,
            obs.gyro * GYRO_SCALE,
            obs.gravity * GRAVITY_SCALE,
            obs.joint_angles * JOINT_POS_SCALE,
            obs.joint_velocities * JOINT_VEL_SCALE,
            obs.last_action * LAST_ACTION_SCALE,
            jnp.array(
                [
                    obs.command[0] * LINVEL_SCALE,
                    obs.command[1] * LINVEL_SCALE,
                    obs.command[2] * GYRO_SCALE,
                ]
            ),
        ]
    )


def proprioception(
    data: mjx.Data,
    default_pose: jax.Array,
    last_action: jax.Array,
    command: jax.Array,
) -> Proprioception:
    """Read the low-level policy's view off the free joint and the eight hinge joints.

    A free joint stores angular velocity in the body frame and linear velocity in the world
    frame; only the latter is rotated.
    """
    quat = data.qpos[3:7]
    return Proprioception(
        linvel=rotate_inverse(quat, data.qvel[0:3]),
        gyro=data.qvel[3:6],
        gravity=rotate_inverse(quat, jnp.array([0.0, 0.0, -1.0])),
        joint_angles=data.qpos[7:] - default_pose,
        joint_velocities=data.qvel[6:],
        last_action=last_action,
        command=command,
    )


class LowLevelController(eqx.Module):
    """Tracks a body-frame `(v_x, v_y, omega)` command, returning actuator controls in [-1, 1]."""

    @abstractmethod
    def __call__(self, obs: Proprioception) -> jax.Array:
        """Actuator controls, shape (8,), in the MJCF's actuator order."""


class PolicyController(LowLevelController):
    """A trained policy driving the motors, run at its distribution's mode."""

    actor: Actor

    def __call__(self, obs: Proprioception) -> jax.Array:
        batched = flatten(obs)[None, :]
        dist = self.actor(batched, jnp.zeros((1,), dtype=bool))
        return jnp.clip(dist.mode()[0], -1.0, 1.0)


class ZeroTorqueController(LowLevelController):
    """Applies no torque and ignores the command, for exercising the env without an artifact."""

    def __call__(self, obs: Proprioception) -> jax.Array:  # noqa: ARG002
        return jnp.zeros(NUM_ACTUATORS, dtype=jnp.float32)


def build_controller(
    key: jax.Array, hidden_sizes: tuple[int, ...], action_dim: int = NUM_ACTUATORS
) -> PolicyController:
    """The one construction path for a controller, so training and loading cannot diverge."""
    return PolicyController(
        actor=ContinuousActor(
            in_size=PROPRIOCEPTION_DIM,
            action_dim=action_dim,
            hidden_sizes=list(hidden_sizes),
            use_epsilon=False,
            key=key,
        )
    )


def load_controller(
    path: Path | str,
    max_lin_vel: float,
    max_ang_vel: float,
    control_dt: float,
) -> PolicyController:
    """Rebuild a controller saved by `ant_locomotion_model.save_controller`.

    A relative path is taken against `DATA_DIR`. Raises unless the artifact fits the deployment:
    same proprioception width, a command envelope containing `(max_lin_vel, max_ang_vel)`, and the
    same control period.
    """
    from platoltl import DATA_DIR

    path = Path(path)
    if not path.is_absolute():
        path = DATA_DIR / path
    metadata = eqx_utils.load_metadata(path)
    if metadata["proprioception_dim"] != PROPRIOCEPTION_DIM:
        raise ValueError(
            f"{path} was trained on a {metadata['proprioception_dim']}-dim proprioception "
            f"vector but this build's `flatten` produces {PROPRIOCEPTION_DIM}. Retrain it."
        )
    if max_lin_vel > metadata["max_lin_vel"] or max_ang_vel > metadata["max_ang_vel"]:
        raise ValueError(
            f"{path} was trained over commands up to ({metadata['max_lin_vel']} m/s, "
            f"{metadata['max_ang_vel']} rad/s) but is deployed over ({max_lin_vel}, "
            f"{max_ang_vel}). Lower the env's max_lin_vel/max_ang_vel or retrain."
        )
    if abs(metadata["control_dt"] - control_dt) > _CONTROL_DT_TOL:
        raise ValueError(
            f"{path} was trained at a control period of {metadata['control_dt']}s but is "
            f"stepped every {control_dt}s. Set timestep * sim_substeps to match."
        )
    template = build_controller(
        jax.random.key(0),
        tuple(metadata["actor_hidden_sizes"]),
        metadata["action_dim"],
    )
    params, static = eqx.partition(template, eqx.is_array)
    return eqx.combine(eqx_utils.load(path, params), static)
