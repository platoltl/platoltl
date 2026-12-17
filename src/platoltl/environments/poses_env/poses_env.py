"""An implementation of the Poses environment.

``num_bodies`` rigid bodies share one SE(3) world box. Each carries a position ``(x, y, z)`` and an
orientation held as a unit quaternion, and each is commanded by its own body-frame twist -- the
action is ``num_bodies`` blocks of ``[vx, vy, vz, wx, wy, wz]`` -- with no inertia or drag. Per
body the pose integrates as

    position <- position + R(quat) . (v . dt)
    quat     <- normalize(quat (x) Exp(omega . dt))

so position is bounded by the world box while orientation wraps freely on SO(3); the episode
terminates when any body leaves the box.

The world holds two independent families of targets, and both *are* the predicate-instance
parameters: position spheres at fixed ``(x, y, z)`` and rotation targets at fixed world-frame
orientations. ``pos(x, y, z)`` holds when some body is within Euclidean distance ``pos_radius`` of
the sphere; ``rot(r, p, y)`` holds when some body's orientation is within geodesic angle
``rot_radius`` of the target.

The two representations differ, and must. A body carries a quaternion, the only representation in
which the dynamics are singularity-free. The targets are stored as RPY, because a target is a
predicate parameter and a ``Domain`` is an affine box -- a unit-norm 4-vector is not one, and
storing quaternions there would break ``normalize``/``denormalize``. The two meet through the
``rot`` domain's declared metric, the geodesic angle in both directions.

Bodies do not interact: they pass through one another and through the spheres, which are trigger
regions rather than obstacles.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax

from platoltl.environments import environment, spaces
from platoltl.environments.environment import ResetOptions
from platoltl.environments.param_sampling import sample_separated_uniform
from platoltl.environments.predicates import (
    Domain,
    Metric,
    PredicateSpec,
    inset_by_margin,
)
from platoltl.environments.robustness import tolerance_margin
from platoltl.utils.rotation import (
    geodesic_angle,
    quat_mul,
    quat_normalize,
    quat_to_matrix,
    quat_to_sixd,
    rpy_to_quat,
    so3_exp,
)

if TYPE_CHECKING:
    from platoltl.environments.renderer.renderer import BaseRenderer

_MAX_SAMPLING_ITERS = 1000

# Twist components per body: [vx, vy, vz, wx, wy, wz].
_TWIST_DIM = 6

# The 6D continuous rotation representation: the first two columns of the rotation matrix. Named
# because it is a *representation* choice, not a dimension anything else here derives.
_SIXD_DIM = 6


@dataclass(frozen=True)
class EnvParams(environment.EnvParams):
    # How many bodies share the world. Sets both predicates' `cap`, so it is the ceiling on how
    # many `pos` (or `rot`) instances a task can require to hold at one instant.
    num_bodies: int
    # World box. Position only -- orientation is unbounded on SO(3), which is why it is carried as
    # a quaternion. `world_size` must not bound the rotation subspace.
    world_size: float
    # Two independent fractional margins off the world's walls, each the fraction of the world's
    # extent kept clear (0.25 draws from the middle 75%). `pos_margin` moves onto the `pos` domain
    # and shapes where targets are drawn; `spawn_margin` is where the bodies start. They are
    # separate fields: one inset serving both makes the sampler-less reset and the curriculum draw
    # targets in different boxes.
    pos_margin: float
    spawn_margin: float
    # One pair per subspace, each owned by its own `Domain`; a single pair cannot serve both, since
    # metres and radians are not the same quantity. `*_keepout` are full separations, not
    # half-radii.
    pos_radius: float
    pos_keepout: float
    # Geodesic angle thresholds on SO(3), radians.
    rot_radius: float
    rot_keepout: float
    # Physics (direct body-twist control: the action sets velocity, no inertia or drag).
    dt: float
    max_lin_vel: float
    max_ang_vel: float


class EnvState(eqx.Module):
    positions: jax.Array  # shape: (num_bodies, 3)
    quats: jax.Array  # shape: (num_bodies, 4) -- unit quaternions [w, x, y, z]
    # Predicate instances, keyed by predicate: `.pos.pos_0` (count("pos"), 3) and `.rot.rot_0`
    # (count("rot"), 3, world-frame RPY). The targets ARE those blocks, so nothing can disagree.
    pred_inst_params: tuple


class PartialObsFeatures(NamedTuple):
    positions: jax.Array  # shape: (num_bodies, 3)
    orientations: jax.Array  # shape: (num_bodies, 6)


class PrivilegedObsFeatures(NamedTuple):
    positions: jax.Array  # shape: (num_bodies, 3)
    orientations: jax.Array  # shape: (num_bodies, 6)
    # Flat, in alphabet declaration order: `pos` then `rot`, each normalised by its own domain.
    flat_norm_params: jax.Array


ObsFeatures = PartialObsFeatures | PrivilegedObsFeatures


class PartialObsSpace(spaces.Struct):
    positions: spaces.Box
    orientations: spaces.Box
    shape: "PartialObsSpace.Shape"

    class Shape(eqx.Module):
        positions: tuple[int, ...]
        orientations: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PartialObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class PrivilegedObsSpace(spaces.Struct):
    positions: spaces.Box
    orientations: spaces.Box
    flat_norm_params: spaces.Box
    shape: "PrivilegedObsSpace.Shape"

    class Shape(eqx.Module):
        positions: tuple[int, ...]
        orientations: tuple[int, ...]
        flat_norm_params: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PrivilegedObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


ObsSpace = PartialObsSpace | PrivilegedObsSpace


class PosesEnv(
    environment.Environment[
        EnvState, EnvState, EnvParams, ObsFeatures, ResetOptions, ObsSpace
    ]
):
    default_params = EnvParams(
        max_steps_in_episode=1000,
        exteroception="partial",
        num_bodies=1,
        world_size=2.0,
        pos_margin=0.25,
        spawn_margin=0.25,
        pos_radius=0.2,
        pos_keepout=0.55,
        rot_radius=0.3,
        rot_keepout=0.8,
        dt=0.05,
        max_lin_vel=1.25,
        # 1.25*pi: a half-turn (pi rad) costs ~16 steps, the same step count position needs to
        # cross its half-width (1.0) at max_lin_vel=1.25 -- rotational and translational traversal
        # are symmetric, which is what makes a pos target and a rot target comparably hard.
        max_ang_vel=1.25 * math.pi,
    )

    @staticmethod
    @override
    def predicate_specs(params: EnvParams) -> tuple[PredicateSpec, ...]:
        """Two predicates: ``pos(x, y, z)`` and ``rot(r, p, y)``.

        Both artificial (``supply=None``): neither a target position nor a target orientation
        is an object in a goal-less world, so the predicate instance parameters *are* the
        definition and nothing bounds how many a task may name. The two counts are independent --
        they come from the task spec, and nothing here requires them to be equal. Counting one 0
        drops it from the alphabet while the bodies keep carrying that part of their pose.

        ``pos`` and ``rot`` are separate domains even though both are 3-vectors, and they differ in
        more than their bounds: ``rot`` declares the geodesic metric on SO(3), so its ``tol`` and
        ``keepout`` are angles between *orientations* rather than distances between Euler triples.
        Merging the two on equal width would silently measure rotation with a ruler.

        ``cap=num_bodies`` each: an instance is satisfied by *some* body, so ``num_bodies`` of them
        can hold at once. The two predicates are not co-indexed -- ``pos_i & rot_j`` asks for a body
        at position ``i`` and a body at orientation ``j``, which need not be the same body.
        """
        pos = Domain(
            "pos",
            dim=3,
            low=-params.world_size / 2,
            high=params.world_size / 2,
            tol=params.pos_radius,
            margin=params.pos_margin,
            keepout=params.pos_keepout,
        )
        rot = Domain(
            "rot",
            dim=3,
            low=-math.pi,
            high=math.pi,
            tol=params.rot_radius,
            # SO(3) is periodic: it has no faces to stand off from, and the seam at +/-pi is not a
            # wall but the same orientation reached the other way. A margin here would carve a
            # hole out of the middle of nothing.
            margin=0.0,
            keepout=params.rot_keepout,
            metric=Metric.SO3_GEODESIC,
        )
        return (
            PredicateSpec("pos", (pos,), cap=params.num_bodies),
            PredicateSpec("rot", (rot,), cap=params.num_bodies),
        )

    @override
    def _observation_space(self, params: EnvParams) -> ObsSpace:
        positions = spaces.Box(
            low=-1.0, high=1.0, shape=(params.num_bodies, 3), dtype=jnp.float32
        )
        orientations = spaces.Box(
            low=-1.0, high=1.0, shape=(params.num_bodies, _SIXD_DIM), dtype=jnp.float32
        )
        if params.exteroception == "partial":
            return PartialObsSpace(positions=positions, orientations=orientations)
        elif params.exteroception == "privileged":
            return PrivilegedObsSpace(
                positions=positions,
                orientations=orientations,
                flat_norm_params=spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(self.alphabet.flat_param_size,),
                    dtype=jnp.float32,
                ),
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    @override
    def _action_space(self, params: EnvParams) -> spaces.Space:
        # One body-frame twist per body, flat: body 0's [vx, vy, vz, wx, wy, wz], then body 1's.
        # Flat rather than `(num_bodies, 6)` because the actor's output width is read off
        # `action_space.shape[0]`, which a 2-D shape would silently make `num_bodies`.
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(params.num_bodies * _TWIST_DIM,),
            dtype=jnp.float32,
        )

    @eqx.filter_jit
    @override
    def _sample_reset(
        self,
        key: jax.Array,
        state: EnvState | None,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        key_pos_targets, key_rot_targets, key_pos, key_rot = jax.random.split(key, 4)

        # The predicate-instance parameters are authoritative and normally arrive already sampled
        # (the curriculum draws them *before* the world so the world can be built to honour them).
        # A bare `env.reset(key)` has no sampler, so fall back to drawing them here.
        if (
            state is not None
            and hasattr(state, "pred_inst_params")
            and state.pred_inst_params is not None
        ):
            pred_inst_params = state.pred_inst_params
        else:
            pred_inst_params = self._sample_pred_inst_params(
                key_pos_targets, key_rot_targets
            )

        # The targets ARE the instances -- one source, so nothing can disagree.
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]

        # The two spawns differ in more than which array they avoid. Position spawns inside the
        # environment's own inset spawn box (metres); orientation has no such box and spawns over
        # the whole of SO(3), because there is no wall to stand off from.
        _, spawn_half = inset_by_margin(
            pos_domain.low[0], pos_domain.high[0], params.spawn_margin
        )
        # Bodies are drawn independently and may coincide: they do not collide, so the only
        # clearance a spawn owes is to the targets.
        positions = jax.vmap(
            lambda k: self._sample_body_point(
                k, pos_domain, pred_inst_params.pos.pos_0, half=spawn_half
            )
        )(jax.random.split(key_pos, params.num_bodies))
        quats = jax.vmap(
            lambda k: self._sample_body_orientation(
                k, rot_domain, pred_inst_params.rot.rot_0
            )
        )(jax.random.split(key_rot, params.num_bodies))

        return EnvState(
            positions=positions,
            quats=quats,
            pred_inst_params=pred_inst_params,
        )

    @override
    def _cheap_reset(
        self,
        key: jax.Array,
        state: EnvState,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        raise NotImplementedError("Cheap reset is not implemented for PosesEnv.")

    @eqx.filter_jit
    def _sample_body_point(
        self,
        key: jax.Array,
        domain: Domain,
        targets: jax.Array,
        *,
        half: float,
    ) -> jax.Array:
        """Sample one body's position, clear of every position target.

        ``half`` is where a body may start (the caller's business); the clearance it must keep from
        a target is the domain's own ``keepout``, the same separation the targets keep from each
        other.
        """

        def body_cond(carry):
            key, pos, it = carry
            dists = domain.distance(targets, pos)
            return jnp.logical_and(
                jnp.any(dists < domain.keepout), it < _MAX_SAMPLING_ITERS
            )

        def body_fn(carry):
            key, _pos, it = carry
            key, sub = jax.random.split(key)
            pos = jax.random.uniform(sub, (3,), minval=-half, maxval=half)
            return key, pos, it + 1

        key_init, key = jax.random.split(key)
        init_pos = jax.random.uniform(key_init, (3,), minval=-half, maxval=half)
        key, pos, _ = lax.while_loop(body_cond, body_fn, (key, init_pos, jnp.int32(0)))
        return pos

    @eqx.filter_jit
    def _sample_body_orientation(
        self, key: jax.Array, domain: Domain, targets: jax.Array
    ) -> jax.Array:
        """Sample one body's orientation (unit quaternion), clear of every rotation target.

        Returns a quaternion while the targets are RPY: a body's orientation is state, and state is
        carried in the singularity-free representation. Proposals are uniform RPY mapped onto SO(3)
        and accepted on the geodesic angle.

        Uniform RPY is not uniform on SO(3) -- it concentrates near the poles of the chart. That is
        the target distribution the environment was tuned against; changing it changes what the task
        is, so do not correct it without re-tuning.
        """
        target_quats = rpy_to_quat(targets)

        def body_cond(carry):
            key, quat, it = carry
            angles = geodesic_angle(quat, target_quats)
            return jnp.logical_and(
                jnp.any(angles < domain.keepout), it < _MAX_SAMPLING_ITERS
            )

        def body_fn(carry):
            key, _quat, it = carry
            key, sub = jax.random.split(key)
            rpy = jax.random.uniform(
                sub, (3,), minval=domain.low[0], maxval=domain.high[0]
            )
            return key, rpy_to_quat(rpy), it + 1

        key_init, key = jax.random.split(key)
        init_rpy = jax.random.uniform(
            key_init, (3,), minval=domain.low[0], maxval=domain.high[0]
        )
        key, quat, _ = lax.while_loop(
            body_cond, body_fn, (key, rpy_to_quat(init_rpy), jnp.int32(0))
        )
        return quat

    def _sample_pred_inst_params(self, key_pos: jax.Array, key_rot: jax.Array) -> tuple:
        """Draw a default set of predicate-instance parameters.

        Only for a sampler-less ``env.reset(key)``. The curriculum normally draws these itself --
        it is the layer that knows which parameters a task has pinned, and separation has to be
        solved against those all at once.

        The two predicates are drawn independently: separation is about telling two instances of
        *the same* predicate apart, and metres and radians are not the same space. Each draws inside
        its own domain's margin, which is what keeps this path and the curriculum agreeing: both
        ask the domain, so there is no second box to disagree about.
        """
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        return self.alphabet.build_params(
            pos={
                "pos_0": sample_separated_uniform(
                    key_pos,
                    pos_domain,
                    self.alphabet.count("pos"),
                    what="position targets",
                )
            },
            rot={
                "rot_0": sample_separated_uniform(
                    key_rot,
                    rot_domain,
                    self.alphabet.count("rot"),
                    what="rotation targets",
                )
            },
        )

    @override
    def _step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        twist = jnp.reshape(action, (params.num_bodies, _TWIST_DIM))
        v = jnp.clip(
            twist[:, :3] * params.max_lin_vel, -params.max_lin_vel, params.max_lin_vel
        )
        omega = jnp.clip(
            twist[:, 3:] * params.max_ang_vel, -params.max_ang_vel, params.max_ang_vel
        )

        # Body-frame integration, per body: position advances along that body's own axes, and its
        # orientation composes an incremental body-frame rotation on the right.
        rotations = quat_to_matrix(state.quats)
        positions = state.positions + jnp.einsum("bij,bj->bi", rotations, v * params.dt)
        quats = quat_normalize(quat_mul(state.quats, so3_exp(omega * params.dt)))

        # Position only. Orientation cannot leave SO(3), so there is no rotation bound to
        # terminate on. Any body out of the box ends the episode.
        pos_domain = self.alphabet.spec("pos").args[0]
        terminated = jnp.any(jnp.abs(positions) > jnp.asarray(pos_domain.high))

        next_state = EnvState(
            positions=positions,
            quats=quats,
            pred_inst_params=state.pred_inst_params,
        )
        return next_state, jnp.zeros((), dtype=jnp.float32), terminated, {}

    @override
    def _compute_obs(self, state: EnvState, params: EnvParams) -> ObsFeatures:
        # Position is normalised by the `Domain` that declares its range. Orientation is not
        # normalised at all: the 6D representation is two columns of a rotation matrix, so it is
        # already in [-1, 1] by construction.
        pos_domain = self.alphabet.spec("pos").args[0]
        positions_obs = pos_domain.normalize(state.positions)
        orientations_obs = quat_to_sixd(state.quats)

        if params.exteroception == "partial":
            return PartialObsFeatures(
                positions=positions_obs, orientations=orientations_obs
            )
        elif params.exteroception == "privileged":
            return PrivilegedObsFeatures(
                positions=positions_obs,
                orientations=orientations_obs,
                flat_norm_params=self.alphabet.flatten_params(
                    self.alphabet.normalize(state.pred_inst_params)
                ),
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    def _label_distances(self, state: EnvState) -> tuple[jax.Array, jax.Array]:
        """Distance from the nearest body to each `pos` and each `rot` instance.

        An instance is satisfied by *some* body, so the disjunction over bodies is a minimum here
        and needs no second form on the robustness side. The two minima are taken independently:
        the body nearest a `pos` instance need not be the one nearest a `rot` instance.

        The rotation test does not go through `rot_domain.distance`: `distance` compares two domain
        values, and a body's orientation is a quaternion, not one. Converting it back to RPY would
        push the state through a chart with a singularity to satisfy an interface. The guard below
        keeps this from drifting into a second derivation of the metric: if the domain stops
        declaring the geodesic angle, this fails loudly rather than measuring something else.
        """
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        if rot_domain.metric is not Metric.SO3_GEODESIC:
            raise ValueError(
                f"PosesEnv labels rotation by the geodesic angle on SO(3), but domain "
                f"{rot_domain.name!r} declares metric {rot_domain.metric}. A body carries a "
                "quaternion, so the label cannot follow the domain's metric automatically -- "
                "change both together or neither."
            )
        # (num_bodies, count) -> (count): leading axes broadcast, the body axis reduces.
        pos_dists = jnp.min(
            pos_domain.distance(
                state.pred_inst_params.pos.pos_0[None, :, :],
                state.positions[:, None, :],
            ),
            axis=0,
        )
        rot_angles = jnp.min(
            geodesic_angle(
                state.quats[:, None, :],
                rpy_to_quat(state.pred_inst_params.rot.rot_0)[None, :, :],
            ),
            axis=0,
        )
        return pos_dists, rot_angles

    @override
    def compute_propositions(self, state: EnvState, params: EnvParams) -> jax.Array:
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        pos_dists, rot_angles = self._label_distances(state)
        return self.pack_propositions(
            {
                "pos": pos_dists <= pos_domain.tol,
                "rot": rot_angles <= rot_domain.tol,
            }
        )

    @override
    def compute_robustness(self, state: EnvState, params: EnvParams) -> jax.Array:
        pos_domain = self.alphabet.spec("pos").args[0]
        rot_domain = self.alphabet.spec("rot").args[0]
        pos_dists, rot_angles = self._label_distances(state)
        # Each slot is its own predicate, so `pos` and `rot` get their own margins and the framework
        # never combines them: how a pose trades position against orientation is task semantics.
        return self.pack_robustness(
            {
                "pos": tolerance_margin(pos_dists, pos_domain.tol),
                "rot": tolerance_margin(rot_angles, rot_domain.tol),
            }
        )

    def get_renderer(
        self, params: EnvParams, **kwargs
    ) -> "BaseRenderer[ObsFeatures, ResetOptions]":
        from platoltl.environments.poses_env.renderer import Renderer

        return Renderer(params=params, alphabet=self.alphabet, **kwargs)
