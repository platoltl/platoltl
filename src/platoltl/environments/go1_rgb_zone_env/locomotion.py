"""The low-level layer under the LTL policy: velocity command in, joint targets out.

Proprioception is derived from the free joint rather than read from `data.sensordata`.
A velocity sensor forces `mjx.forward` inside `materialise`, which runs on the per-step
path; the free-joint quaternion and velocity give the same quantities from `qpos`/`qvel`
alone.
"""

from abc import abstractmethod
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.rl.actor.actor import Actor
from platoltl.rl.actor.continuous_actor import ContinuousActor
from platoltl.utils import eqx_utils
from platoltl.utils.mjx_quiet import mjx


class Proprioception(NamedTuple):
    """What the low-level policy sees. Frames are the torso's, not the world's."""

    linvel: jax.Array  # (3,) linear velocity, torso frame
    gyro: jax.Array  # (3,) angular velocity, torso frame
    gravity: jax.Array  # (3,) unit gravity direction, torso frame
    joint_angles: jax.Array  # (12,) relative to the default pose
    joint_velocities: jax.Array  # (12,)
    last_action: jax.Array  # (12,)
    command: jax.Array  # (2,) commanded (v_x, omega)


# Divisors from the physical range of each block, following `legged_gym`'s defaults. Constants
# rather than online statistics, so a controller ships as weights alone.
LINVEL_SCALE = 2.0
GYRO_SCALE = 0.25
GRAVITY_SCALE = 1.0
JOINT_POS_SCALE = 1.0
JOINT_VEL_SCALE = 0.05
LAST_ACTION_SCALE = 1.0

# Flattened width of `flatten`'s output: 3 + 3 + 3 + 12 + 12 + 12 + 2.
PROPRIOCEPTION_DIM = 47

# Tolerance on the saved-versus-deployed control period, which compares two declared constants.
_CONTROL_DT_TOL = 1e-9


def flatten(obs: Proprioception) -> jax.Array:
    """Scale and concatenate proprioception into the vector a controller consumes, shape (47,).

    The one place the low-level observation layout is defined. Training and deployment both go
    through it, so a controller cannot be trained on one vector and run on another.
    """
    return jnp.concatenate(
        [
            obs.linvel * LINVEL_SCALE,
            obs.gyro * GYRO_SCALE,
            obs.gravity * GRAVITY_SCALE,
            obs.joint_angles * JOINT_POS_SCALE,
            obs.joint_velocities * JOINT_VEL_SCALE,
            obs.last_action * LAST_ACTION_SCALE,
            jnp.array([obs.command[0] * LINVEL_SCALE, obs.command[1] * GYRO_SCALE]),
        ]
    )


def rotate_inverse(quat: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate `vec` from the world frame into the frame `quat` (w, x, y, z) describes."""
    w, xyz = quat[0], quat[1:]
    t = 2.0 * jnp.cross(xyz, vec)
    return vec - w * t + jnp.cross(xyz, t)


def rotate(quat: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate `vec` from the frame `quat` (w, x, y, z) describes into the world frame."""
    w, xyz = quat[0], quat[1:]
    t = 2.0 * jnp.cross(xyz, vec)
    return vec + w * t + jnp.cross(xyz, t)


def yaw(quat: jax.Array) -> jax.Array:
    """Heading angle in (-pi, pi] about the world z-axis. Batches over leading axes."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def proprioception(
    data: mjx.Data,
    default_pose: jax.Array,
    last_action: jax.Array,
    command: jax.Array,
) -> Proprioception:
    """Read the low-level policy's view off the free joint and the actuated joints.

    A MuJoCo free joint stores angular velocity in the body frame already, so `gyro` needs no
    rotation; linear velocity is world-frame and is rotated into the torso frame here.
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
    """Tracks a `(v_x, omega)` command, returning an action in the policy's own units.

    The action is a joint-target offset in units of `action_scale`; the environment maps it
    to `ctrl` so that a controller need not know the actuator layout.
    """

    @abstractmethod
    def __call__(self, obs: Proprioception) -> jax.Array:
        """Joint-target offsets, shape (12,)."""


class PolicyController(LowLevelController):
    """A trained policy driving the joints, run at its distribution's mode.

    Holds the actor the locomotion model trained rather than a copy rebuilt from it, so a
    deployed controller cannot differ from the one whose return was measured. Deployment is
    deterministic: the exploration noise belongs to training.
    """

    actor: Actor

    def __call__(self, obs: Proprioception) -> jax.Array:
        # The actor is batched; a controller is called per environment, inside the step's vmap.
        batched = flatten(obs)[None, :]
        dist = self.actor(batched, jnp.zeros((1,), dtype=bool))
        return dist.mode()[0]


def build_controller(
    key: jax.Array, hidden_sizes: tuple[int, ...], action_dim: int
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
    max_speed: float,
    max_angular_velocity: float,
    control_dt: float,
) -> PolicyController:
    """Rebuild a controller saved by `scripts/train/pretrain_controller.py`, for a deployment whose
    command box is `(max_speed, max_angular_velocity)` and which steps it every `control_dt`.

    A relative path is taken against `DATA_DIR`, so a configured path resolves the same before
    and after Hydra chdir's into a run directory.

    Raises unless the artifact fits the deployment: the observation layout must be the one it was
    trained on, its command envelope must contain the box asked for, and its control period must
    match. All three mismatches fail as a bad gait rather than as an error if they are not caught
    here.
    """
    # Imported here, not at module scope: `platoltl/__init__` registers this env's module while
    # still defining itself, so a top-level import of it is circular.
    from platoltl import DATA_DIR

    path = Path(path)
    if not path.is_absolute():
        path = DATA_DIR / path
    metadata = eqx_utils.load_metadata(path)
    saved_dim = metadata["proprioception_dim"]
    if saved_dim != PROPRIOCEPTION_DIM:
        raise ValueError(
            f"{path} was trained on a {saved_dim}-dim proprioception vector but this build's "
            f"`flatten` produces {PROPRIOCEPTION_DIM}. Retrain the controller."
        )
    saved_speed = metadata["max_speed"]
    saved_angular_velocity = metadata["max_angular_velocity"]
    if max_speed > saved_speed or max_angular_velocity > saved_angular_velocity:
        raise ValueError(
            f"{path} was trained over commands up to "
            f"({saved_speed}, {saved_angular_velocity}) but is being deployed over "
            f"({max_speed}, {max_angular_velocity}), which commands it off-distribution. "
            "Lower the environment's max_speed/max_angular_velocity, or retrain the controller "
            "over an envelope containing them."
        )
    if "control_dt" not in metadata:
        raise ValueError(
            f"{path} records no control period, so the rate its weights assume cannot be "
            "checked against this deployment. Retrain the controller."
        )
    saved_dt = metadata["control_dt"]
    if abs(saved_dt - control_dt) > _CONTROL_DT_TOL:
        raise ValueError(
            f"{path} was trained at a control period of {saved_dt}s but is being stepped every "
            f"{control_dt}s. Set the environment's timestep * sim_substeps to {saved_dt}, or "
            "retrain the controller at the deployment's period."
        )
    template = build_controller(
        jax.random.key(0),
        tuple(metadata["actor_hidden_sizes"]),
        metadata["action_dim"],
    )
    params, static = eqx.partition(template, eqx.is_array)
    return eqx.combine(eqx_utils.load(path, params), static)


class StandStillController(LowLevelController):
    """Holds the default pose and ignores the command.

    Satisfies the `LowLevelController` interface without an artifact, for exercising the
    environment above it. Tracks no velocity, so a task is not learnable against it.
    """

    num_joints: int = eqx.field(static=True, default=12)

    def __call__(self, obs: Proprioception) -> jax.Array:  # noqa: ARG002
        return jnp.zeros(self.num_joints, dtype=jnp.float32)
