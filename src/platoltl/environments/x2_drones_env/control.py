"""The low-level layer under the LTL policy: velocity command in, rotor thrusts out.

A cascaded velocity loop feeds a geometric attitude controller (Lee et al.) and a mixer, all
arithmetic and no learned weights, so unlike the Go1's locomotion layer there is no artifact to
train, ship or envelope-check. It is a pure function of one drone's state, so N drones cost a
`vmap` over the body axis.

The mixer and the rigid-body constants are read off the compiled model rather than transcribed
from the MJCF's geometry, so an asset edit cannot leave them stale.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from platoltl.utils.rotation import quat_to_matrix

# Velocity-loop proportional gain, s^-1: commanded acceleration per unit of velocity error.
_KV = 3.0
# Attitude loop as a second-order system. `kR`/`kw` below are these scaled by the inertia, so the
# closed-loop bandwidth is what is tuned rather than a torque per radian. Bounded above by the
# rotors: a bandwidth that demands more torque than they can deliver buys no response, only a
# saturated allocation.
_ATTITUDE_BANDWIDTH = 6.0
_ATTITUDE_DAMPING = 0.8
# Cap on the tilt the velocity loop may ask for, which bounds horizontal acceleration to
# `tan(tilt)` of the vertical force being produced.
_MAX_TILT = math.radians(30.0)
# Floor on the collective, as a fraction of the drone's weight. Rotors only push, so a descent
# demanded faster than free fall would need a downward thrust and would put the attitude target
# upside down; any positive floor keeps the thrust vector in the upper hemisphere, because the tilt
# cap scales with the collective. Zero does not: there the cap collapses the force vector and the
# attitude target is undefined.
_MIN_COLLECTIVE_FRACTION = 0.05
# Ceiling on the collective as a fraction of what the rotors can deliver, leaving them differential
# range for torque. The mirror of the floor about hover binds first on this drone; see `__call__`.
_MAX_COLLECTIVE_FRACTION = 0.7
# The most the heading reference may lead the drone's own heading. Yaw is a quadrotor's weakest
# axis, carrying only the rotors' drag torque, so a tilted drone can be unable to follow a
# commanded rate; past a quarter turn of lead the attitude error changes sign and drives it the
# wrong way, which is a flip rather than a lag.
_MAX_YAW_LEAD = math.radians(30.0)
# Feedforward against aerodynamic drag, m^-1: `a_drag ~ _DRAG_FEEDFORWARD * |v| * v`. Without it
# the proportional velocity loop droops by `a_drag / _KV`, which grows quadratically with speed
# (1.2% at 2 m/s, 6.6% at 12). Tuned rather than derived: MuJoCo's ellipsoid fluid model would
# have to be reimplemented here to compute it, and it is a controller gain like the two above.
_DRAG_FEEDFORWARD = 0.019

_EPS = 1e-9


def yaw(quat: jax.Array) -> jax.Array:
    """Heading angle of a quaternion (w, x, y, z): its body x-axis projected onto the horizontal.

    Defines the command frame. Both the action and the observed velocity are expressed in the
    frame this angle rotates, so a commanded `vx` and an observed `vx` mean the same direction.
    """
    r = quat_to_matrix(quat)
    return jnp.arctan2(r[..., 1, 0], r[..., 0, 0])


def rotate_yaw(angle: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate `vec` about +z by `angle`, taking a heading-frame vector into the world frame."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack(
        [
            c * vec[..., 0] - s * vec[..., 1],
            s * vec[..., 0] + c * vec[..., 1],
            vec[..., 2],
        ],
        axis=-1,
    )


def rotate_yaw_inverse(angle: jax.Array, vec: jax.Array) -> jax.Array:
    """Rotate `vec` from the world frame into the heading frame `angle` describes."""
    return rotate_yaw(-angle, vec)


def advance_yaw_ref(
    yaw_ref: jax.Array, yaw_rate: jax.Array, quat: jax.Array, dt: float
) -> jax.Array:
    """Integrate a commanded yaw rate into the heading reference, held near the drone's heading.

    Bounding the lead is what makes a yaw rate the drone cannot achieve saturate rather than wind
    up. Elementwise, so it serves all N drones at once.
    """
    current = yaw(quat)
    lead = yaw_ref + yaw_rate * dt - current
    lead = jnp.arctan2(jnp.sin(lead), jnp.cos(lead))
    return current + jnp.clip(lead, -_MAX_YAW_LEAD, _MAX_YAW_LEAD)


def _vee(m: jax.Array) -> jax.Array:
    """The inverse hat map: the axis vector of a skew-symmetric matrix."""
    return jnp.stack([m[2, 1], m[0, 2], m[1, 0]])


def _build_mixer(model: mujoco.MjModel) -> np.ndarray:
    """The matrix `A` with `[collective_thrust; tau_x; tau_y; tau_z] = A @ ctrl`, shape (4, nu).

    Each actuator contributes its `gear`'s force and moment components directly, plus the moment
    its thrust exerts about the body's centre of mass through the site it acts at. Reading the
    site offsets off the model is what keeps this from being a second, drifting copy of the
    rotor layout in the MJCF.
    """
    a = np.zeros((4, model.nu))
    com = model.body_ipos[1]
    for i in range(model.nu):
        gear = model.actuator(i).gear[:6]
        a[0, i] += gear[2]
        a[1:, i] += gear[3:6]
        acts_at_site = model.actuator(i).trntype == mujoco.mjtTrn.mjTRN_SITE
        if acts_at_site and abs(gear[2]) > 0:
            offset = model.site_pos[model.actuator(i).trnid[0]] - com
            a[1:, i] += np.cross(offset, np.array([0.0, 0.0, gear[2]]))
    return a


class DroneController(eqx.Module):
    """Tracks one drone's commanded heading-frame velocity and yaw rate.

    Constructed from the single-drone model; the N-drone world repeats the same body, so one
    instance serves every drone. Call it per physics substep -- it is arithmetic, so a tighter
    attitude loop than the policy rate is free, and the attitude loop needs one.
    """

    mixer_inv: jax.Array  # (nu, 4) pseudo-inverse of the wrench-to-thrust map
    inertia: jax.Array  # (3,) principal moments about the centre of mass
    mass: jax.Array  # () total mass of one drone
    gravity: jax.Array  # () magnitude of the world's gravitational acceleration
    max_collective: jax.Array  # () thrust with every rotor at its ctrl limit
    ctrl_low: jax.Array  # (nu,)
    ctrl_high: jax.Array  # (nu,)

    def __init__(self, model: mujoco.MjModel):
        mixer = _build_mixer(model)
        self.mixer_inv = jnp.asarray(np.linalg.pinv(mixer), dtype=jnp.float32)
        self.max_collective = jnp.asarray(
            mixer[0] @ model.actuator_ctrlrange[:, 1], dtype=jnp.float32
        )
        self.inertia = jnp.asarray(model.body(1).inertia, dtype=jnp.float32)
        self.mass = jnp.asarray(model.body_subtreemass[1], dtype=jnp.float32)
        self.gravity = jnp.asarray(-model.opt.gravity[2], dtype=jnp.float32)
        self.ctrl_low = jnp.asarray(model.actuator_ctrlrange[:, 0], dtype=jnp.float32)
        self.ctrl_high = jnp.asarray(model.actuator_ctrlrange[:, 1], dtype=jnp.float32)

    def __call__(
        self,
        quat: jax.Array,
        linvel: jax.Array,
        angvel: jax.Array,
        command: jax.Array,
        yaw_ref: jax.Array,
    ) -> jax.Array:
        """Rotor thrusts for one drone, shape (nu,).

        `linvel` is world-frame and `angvel` body-frame, which is how a MuJoCo free joint reports
        them. `command` is `[vx, vy, vz, yaw_rate]` in the heading frame, already in physical
        units. `yaw_ref` is the attitude loop's integrated heading reference, which the caller
        advances and carries: without it yaw has no position feedback and drifts.
        """
        rot = quat_to_matrix(quat)
        vel_target = rotate_yaw(yaw(quat), command[:3])
        yaw_rate = command[3]

        # Proportional velocity loop, plus the drag the loop would otherwise have to droop against.
        accel = (
            _KV * (vel_target - linvel)
            + _DRAG_FEEDFORWARD * jnp.linalg.norm(linvel) * linvel
        )
        # The thrust vector the drone must produce. Its vertical component is bounded first, since
        # the tilt the horizontal component asks for is measured against it: at a low collective
        # the same horizontal force tilts the drone further.
        weight = self.mass * self.gravity
        # Mirror the floor about hover, so that climbing and descending have equal acceleration
        # authority. An asymmetric band rectifies: a zero-mean vertical command would sit closer to
        # one bound than the other and buy a net climb.
        force_z = jnp.clip(
            self.mass * accel[2] + weight,
            _MIN_COLLECTIVE_FRACTION * weight,
            jnp.minimum(
                (2.0 - _MIN_COLLECTIVE_FRACTION) * weight,
                _MAX_COLLECTIVE_FRACTION * self.max_collective,
            ),
        )
        horizontal = self.mass * accel[:2]
        cap = jnp.tan(_MAX_TILT) * force_z
        norm = jnp.linalg.norm(horizontal)
        force = jnp.concatenate(
            [
                horizontal * jnp.minimum(1.0, cap / jnp.maximum(norm, _EPS)),
                force_z[None],
            ]
        )
        # The collective that lands the *vertical* force on target while the attitude loop tilts to
        # align the two. Projecting the desired force onto the current body axis instead would make
        # the vertical force a quadratic function of the horizontal command whenever attitude lags,
        # so zero-mean horizontal thrash would rectify into a climb.
        thrust = force_z / jnp.maximum(rot[2, 2], math.cos(_MAX_TILT))

        # Desired attitude: body z along the required thrust, body x as near the reference heading
        # as that allows.
        z_body = force / jnp.maximum(jnp.linalg.norm(force), _EPS)
        heading = jnp.stack(
            [jnp.cos(yaw_ref), jnp.sin(yaw_ref), jnp.zeros_like(yaw_ref)]
        )
        y_body = jnp.cross(z_body, heading)
        y_body = y_body / jnp.maximum(jnp.linalg.norm(y_body), _EPS)
        rot_target = jnp.stack([jnp.cross(y_body, z_body), y_body, z_body], axis=1)

        gain_rot = self.inertia * _ATTITUDE_BANDWIDTH**2
        gain_rate = self.inertia * 2.0 * _ATTITUDE_DAMPING * _ATTITUDE_BANDWIDTH
        error_rot = 0.5 * _vee(rot_target.T @ rot - rot.T @ rot_target)
        error_rate = angvel - rot.T @ rot_target @ jnp.array([0.0, 0.0, yaw_rate])
        torque = (
            -gain_rot * error_rot
            - gain_rate * error_rate
            + jnp.cross(angvel, self.inertia * angvel)
        )

        return self._allocate(jnp.concatenate([thrust.reshape(1), torque]))

    def _allocate(self, wrench: jax.Array) -> jax.Array:
        """Rotor thrusts delivering `wrench`, giving collective priority over torque.

        Shifting every rotor by the same amount moves only the collective, because each torque row
        of the mixer sums to zero. So the collective is honoured up to the actuators' own range and
        the differential part is scaled to whatever headroom is left.

        Torque may not take priority: rotors only push, so a differential wide enough to want a
        negative rotor can only be flown by raising the collective. That floor tracks the torque's
        magnitude, not its sign, so under torque priority a command that merely thrashes the
        attitude target buys lift -- which a policy will find and fly on.
        """
        raw = self.mixer_inv @ wrench
        collective = jnp.mean(raw)
        differential = raw - collective
        collective = jnp.clip(
            collective, jnp.max(self.ctrl_low), jnp.min(self.ctrl_high)
        )
        head = jnp.min(self.ctrl_high - collective)
        foot = jnp.min(collective - self.ctrl_low)
        scale = jnp.minimum(
            head / jnp.maximum(jnp.max(differential), _EPS),
            foot / jnp.maximum(-jnp.min(differential), _EPS),
        )
        return collective + differential * jnp.minimum(1.0, scale)
