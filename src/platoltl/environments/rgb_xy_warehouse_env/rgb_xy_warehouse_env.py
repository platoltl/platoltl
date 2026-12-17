"""An implementation of the RGB-XY Warehouse environment.

The environment simulates a point-mass agent moving in a 2D plane. The agent applies a
forward force aligned with its current heading and can control its angular velocity.
The world contains colored objects the agent can pick up (predicate `has(r,g,b)`) and
circle targets the agent can visit (predicate `xy(x,y)`).

All observations are in the world (global) frame. Agent orientation is exposed
explicitly as (sin(θ), cos(θ)).
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax

from platoltl.environments import environment, spaces
from platoltl.environments.environment import ResetOptions
from platoltl.environments.param_sampling import sample_separated_uniform
from platoltl.environments.predicates import Domain, PredicateSpec, inset_by_margin
from platoltl.environments.robustness import nearest_admitted_margin, tolerance_margin

if TYPE_CHECKING:
    from platoltl.environments.renderer.renderer import BaseRenderer

_EPS = 1e-8
# How far below zero the `has` margin is held while nothing is carried. Small enough that the
# potential barely moves across a pickup, nonzero so an object within reach cannot read as held.
_CARRY_MOAT = 1e-3
_MAX_SAMPLING_ITERS = 1000

_DO_NOTHING_INDEX = 0
_PICKUP_0_INDEX = 1
_PICKUP_1_INDEX = 2
_DROP_0_INDEX = 3
_DROP_1_INDEX = 4


@dataclass(frozen=True)
class EnvParams(environment.EnvParams):
    # World
    world_size: float
    # Two independent fractional margins off the world's walls, each the fraction of the world's
    # extent kept clear (0.25 draws from the middle 75%). `pos_margin` moves onto the `pos` domain
    # and keeps CIRCLE TARGETS off the edge so an agent can approach one from any side;
    # `spawn_margin` is where the agent and the objects start.
    pos_margin: float
    spawn_margin: float
    # Objects
    num_colors: int
    objects_per_color: int
    # Circle targets
    # Placement
    # Three separations live here and only the first is a claim about predicate parameters:
    # `circle_keepout` and `rgb_keepout` say how far apart two instances of `xy` / `has` must be to
    # be distinguishable, so they belong to those predicates' domains and this is only where their
    # numbers are written. `object_keepout_radius` is about the warehouse's furniture -- no
    # predicate names an object's position -- so it stays a plain world parameter.
    circle_keepout: float  # min dist between circles, and between agent and circles
    rgb_keepout: float  # min dist between two palette colours
    object_keepout_radius: (
        float  # min dist between objects, agent and objects, circles and objects
    )
    # Pickup mechanics
    pickup_radius: float
    circle_radius: float  # labelling tolerance for `xy`
    # Symmetric per-slot cooldown: any pickup OR drop locks that slot for this many steps
    # (protects a fresh grab from an immediate drop; rate-limits grab/drop thrash both ways).
    pickup_cooldown_steps: int
    # Grasp-affordance observation (rgb_lidar_grasp exteroception only)
    pickup_obs_range: float  # detection range for the next-pickup affordance feature
    # Lidar
    num_lidar_bins: int
    exp_gain: float
    # Physics
    dt: float
    drag: float
    max_speed: float
    max_force: float
    max_angular_velocity: float
    # Propositions
    rgb_tol: float  # labelling tolerance for `has`
    # Dynamics mode
    dynamics_mode: str  # "default" or "holonomic"
    holonomic_velocity_gain: float  # velocity scale for holonomic mode


class EnvState(eqx.Module):
    # Agent physics
    position: jax.Array  # (2,)
    velocity: jax.Array  # (2,)
    angle: jax.Array  # ()
    angular_velocity: jax.Array  # ()
    acceleration: jax.Array  # (2,)
    # Objects: num_objects = num_colors * objects_per_color
    object_positions: jax.Array  # (num_objects, 2)
    object_available: jax.Array  # (num_objects,) bool — False when carried
    object_color_idxs: jax.Array  # (num_objects,) int in [0, num_colors)
    object_rgbs: jax.Array  # (num_objects, 3) in [0, 1]
    # Carrying state — two independent slots
    carrying_obj_idxs: jax.Array  # (2,) int, -1 per slot if empty
    pickup_cooldown: jax.Array  # (2,) int, symmetric cooldown remaining per slot
    # Predicate instances, keyed by predicate: `.has.rgb_0` (count("has"), 3) and
    # `.xy.pos_0` (count("xy"), 2). The circle targets ARE `.xy.pos_0` — they used to be
    # duplicated into a `circle_centers` field, which is the two-derivations-of-one-layout
    # defect in miniature: two copies that could disagree with nothing to catch it.
    pred_inst_params: tuple


class RGBLidarObsFeatures(NamedTuple):
    position: jax.Array  # (2,) global, normalized to [-1, 1]
    velocity: jax.Array  # (2,) world frame, normalized by max_speed
    acceleration: jax.Array  # (2,) world frame, normalized by max_force
    angle_sincos: jax.Array  # (2,) [sin(θ), cos(θ)]
    angular_velocity: jax.Array  # (1,) normalized
    carrying_rgb: jax.Array  # (2, 3) RGB*2-1 per slot; [0,0,0] if slot empty
    is_carrying: jax.Array  # (2,) 1.0 per slot if occupied, 0.0 otherwise
    pickup_countdown: (
        jax.Array
    )  # (2,) per-slot cooldown remaining / cooldown_steps, in [0, 1]
    rgb_lidar: jax.Array  # (num_bins, 5): [r,g,b,intensity,detected] world-frame bins


class RGBLidarGraspObsFeatures(NamedTuple):
    position: jax.Array  # (2,) global, normalized to [-1, 1]
    velocity: jax.Array  # (2,) world frame, normalized by max_speed
    acceleration: jax.Array  # (2,) world frame, normalized by max_force
    angle_sincos: jax.Array  # (2,) [sin(θ), cos(θ)]
    angular_velocity: jax.Array  # (1,) normalized
    carrying_rgb: jax.Array  # (2, 3) RGB*2-1 per slot; [0,0,0] if slot empty
    is_carrying: jax.Array  # (2,) 1.0 per slot if occupied, 0.0 otherwise
    pickup_countdown: (
        jax.Array
    )  # (2,) per-slot cooldown remaining / cooldown_steps, in [0, 1]
    # Grasp affordance: the single available object PICKUP would grab (shared across slots).
    # All three blanked when nothing is in range OR both carry slots are full (can't grab).
    next_pickup_offset: (
        jax.Array
    )  # (2,) world-frame agent->object, /pickup_obs_range; 0 if blanked
    next_pickup_rgb: jax.Array  # (3,) object RGB*2-1; [0,0,0] if blanked
    next_pickup_ready: (
        jax.Array
    )  # (1,) 1.0 if within pickup_radius AND a slot is free, else 0.0
    rgb_lidar: jax.Array  # (num_bins, 5): [r,g,b,intensity,detected] world-frame bins


class PrivilegedRGBLidarObsFeatures(NamedTuple):
    position: jax.Array  # (2,)
    velocity: jax.Array  # (2,)
    acceleration: jax.Array  # (2,)
    angle_sincos: jax.Array  # (2,)
    angular_velocity: jax.Array  # (1,)
    carrying_rgb: jax.Array  # (2, 3)
    is_carrying: jax.Array  # (2,)
    pickup_countdown: jax.Array  # (2,)
    rgb_lidar: jax.Array  # (num_bins, 5)
    flat_norm_params: jax.Array  # (count("has")*3 + count("xy")*2,) flat


ObsFeatures = (
    RGBLidarObsFeatures | RGBLidarGraspObsFeatures | PrivilegedRGBLidarObsFeatures
)


class RGBLidarObsSpace(spaces.Struct):
    position: spaces.Box
    velocity: spaces.Box
    acceleration: spaces.Box
    angle_sincos: spaces.Box
    angular_velocity: spaces.Box
    carrying_rgb: spaces.Box
    is_carrying: spaces.Box
    pickup_countdown: spaces.Box
    rgb_lidar: spaces.Box
    shape: "RGBLidarObsSpace.Shape"

    class Shape(eqx.Module):
        position: tuple[int, ...]
        velocity: tuple[int, ...]
        acceleration: tuple[int, ...]
        angle_sincos: tuple[int, ...]
        angular_velocity: tuple[int, ...]
        carrying_rgb: tuple[int, ...]
        is_carrying: tuple[int, ...]
        pickup_countdown: tuple[int, ...]
        rgb_lidar: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = RGBLidarObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class RGBLidarGraspObsSpace(spaces.Struct):
    position: spaces.Box
    velocity: spaces.Box
    acceleration: spaces.Box
    angle_sincos: spaces.Box
    angular_velocity: spaces.Box
    carrying_rgb: spaces.Box
    is_carrying: spaces.Box
    pickup_countdown: spaces.Box
    next_pickup_offset: spaces.Box
    next_pickup_rgb: spaces.Box
    next_pickup_ready: spaces.Box
    rgb_lidar: spaces.Box
    shape: "RGBLidarGraspObsSpace.Shape"

    class Shape(eqx.Module):
        position: tuple[int, ...]
        velocity: tuple[int, ...]
        acceleration: tuple[int, ...]
        angle_sincos: tuple[int, ...]
        angular_velocity: tuple[int, ...]
        carrying_rgb: tuple[int, ...]
        is_carrying: tuple[int, ...]
        pickup_countdown: tuple[int, ...]
        next_pickup_offset: tuple[int, ...]
        next_pickup_rgb: tuple[int, ...]
        next_pickup_ready: tuple[int, ...]
        rgb_lidar: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = RGBLidarGraspObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class PrivilegedRGBLidarObsSpace(spaces.Struct):
    position: spaces.Box
    velocity: spaces.Box
    acceleration: spaces.Box
    angle_sincos: spaces.Box
    angular_velocity: spaces.Box
    carrying_rgb: spaces.Box
    is_carrying: spaces.Box
    pickup_countdown: spaces.Box
    rgb_lidar: spaces.Box
    flat_norm_params: spaces.Box
    shape: "PrivilegedRGBLidarObsSpace.Shape"

    class Shape(eqx.Module):
        position: tuple[int, ...]
        velocity: tuple[int, ...]
        acceleration: tuple[int, ...]
        angle_sincos: tuple[int, ...]
        angular_velocity: tuple[int, ...]
        carrying_rgb: tuple[int, ...]
        is_carrying: tuple[int, ...]
        pickup_countdown: tuple[int, ...]
        rgb_lidar: tuple[int, ...]
        flat_norm_params: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PrivilegedRGBLidarObsSpace.Shape(**shapes)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


ObsSpace = RGBLidarObsSpace | RGBLidarGraspObsSpace | PrivilegedRGBLidarObsSpace


class RGBXYWarehouseEnv(
    environment.Environment[
        EnvState, EnvState, EnvParams, ObsFeatures, ResetOptions, ObsSpace
    ]
):
    default_params = EnvParams(
        max_steps_in_episode=1000,
        exteroception="rgb_lidar_grasp",
        world_size=6.0,
        pos_margin=0.25,
        spawn_margin=0.25,
        num_colors=4,
        objects_per_color=2,
        circle_keepout=1.2,
        # Was a `_RGB_TOL` constant in the curriculum sampler, 14x the `rgb_tol` a few lines below
        # it under a name one letter apart -- a separation and a tolerance that only the numbers
        # told apart. Named for what it is, and declared beside the tolerance it must exceed.
        rgb_keepout=0.7,
        object_keepout_radius=0.8,
        pickup_radius=0.2,
        circle_radius=0.4,
        pickup_cooldown_steps=10,
        pickup_obs_range=0.6,
        num_lidar_bins=32,
        exp_gain=0.5,
        dt=0.05,
        drag=0.08,
        max_speed=3.0,
        max_force=2.0,
        max_angular_velocity=3.0,
        rgb_tol=0.05,
        dynamics_mode="holonomic",
        holonomic_velocity_gain=1.5,
    )

    @staticmethod
    @override
    def predicate_specs(params: EnvParams) -> tuple[PredicateSpec, ...]:
        """Two predicates: ``has(r, g, b)`` — carrying an object of that colour — and ``xy(x, y)``.

        ``has`` is real (``supply="num_colors"``): the coloured objects exist in a goal-less
        warehouse, so its parameters are read off them and a task cannot name more colours than the
        world stocks. Bounded, not equal — the warehouse always stocks ``num_colors`` colours
        whether the task names four or one.

        ``xy`` is artificial (``supply=None``): a target position is not a thing in the warehouse,
        only a way of naming a place, so its parameters define it and nothing bounds how many a task
        may name.

        ``cap``: two carry slots, so two different colours can be held at once; circles are
        non-overlapping, so the agent is in at most one.

        Declaration order (``has`` then ``xy``) fixes both the proposition order and the flat
        column order (``rgb`` then ``pos``).
        """
        rgb = Domain(
            "rgb",
            dim=3,
            low=0.0,
            high=1.0,
            tol=params.rgb_tol,
            # A colour cube has no wall to stand off from: `rgb` is not a place the agent moves
            # through, so no value in it is harder to reach than any other.
            margin=0.0,
            keepout=params.rgb_keepout,
        )
        pos = Domain(
            "pos",
            dim=2,
            low=-params.world_size / 2,
            high=params.world_size / 2,
            tol=params.circle_radius,
            margin=params.pos_margin,
            keepout=params.circle_keepout,
        )
        return (
            PredicateSpec("has", (rgb,), cap=2, supply="num_colors"),
            PredicateSpec("xy", (pos,), cap=1),
        )

    @override
    def _observation_space(self, params: EnvParams) -> ObsSpace:
        base_kwargs = {
            "position": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
            "velocity": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
            "acceleration": spaces.Box(
                low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32
            ),
            "angle_sincos": spaces.Box(
                low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32
            ),
            "angular_velocity": spaces.Box(
                low=-1.0, high=1.0, shape=(1,), dtype=jnp.float32
            ),
            "carrying_rgb": spaces.Box(
                low=-1.0, high=1.0, shape=(2, 3), dtype=jnp.float32
            ),
            "is_carrying": spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=jnp.float32),
            "pickup_countdown": spaces.Box(
                low=0.0, high=1.0, shape=(2,), dtype=jnp.float32
            ),
            "rgb_lidar": spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(int(params.num_lidar_bins), 5),
                dtype=jnp.float32,
            ),
        }
        if params.exteroception == "rgb_lidar":
            return RGBLidarObsSpace(**base_kwargs)
        elif params.exteroception == "rgb_lidar_grasp":
            return RGBLidarGraspObsSpace(
                **base_kwargs,
                next_pickup_offset=spaces.Box(
                    low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32
                ),
                next_pickup_rgb=spaces.Box(
                    low=-1.0, high=1.0, shape=(3,), dtype=jnp.float32
                ),
                next_pickup_ready=spaces.Box(
                    low=0.0, high=1.0, shape=(1,), dtype=jnp.float32
                ),
            )
        elif params.exteroception == "privileged_rgb_lidar":
            return PrivilegedRGBLidarObsSpace(
                **base_kwargs,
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
        cont_space = spaces.Box(
            low=jnp.array([-1.0, -1.0]),
            high=jnp.array([1.0, 1.0]),
            shape=(2,),
            dtype=jnp.float32,
        )
        disc_space = spaces.Discrete(n=5)
        return spaces.Composite(cont_space, disc_space)

    @override
    def _sample_reset(
        self,
        key: jax.Array,
        state: EnvState | None,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        key_angle, key_pos, key_rgb, key_palette = jax.random.split(key, 4)
        angle = jax.random.uniform(key_angle, shape=(), minval=-jnp.pi, maxval=jnp.pi)
        if params.dynamics_mode == "holonomic":
            angle = jnp.zeros(())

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
            pred_inst_params = self._sample_pred_inst_params(key_rgb)

        # The circles ARE the `xy` instances — one source, so nothing can disagree.
        circle_centers = pred_inst_params.xy.pos_0

        # Use object_rgbs from state if provided
        if (
            state is not None
            and hasattr(state, "object_rgbs")
            and state.object_rgbs is not None
        ):
            object_rgbs = state.object_rgbs
        else:
            # The world's palette. `has` is real and *bounded, not equal*: the warehouse always
            # stocks `num_colors` colours of object, and the alphabet names the leading
            # `count("has")` of them. The named colours come from the predicate instance params;
            # colours the task does not name are sampled free. When the alphabet names them all,
            # the free block is empty. (The curriculum builds this palette itself so it is shared
            # across the reset fan-out; this branch only serves a sampler-less reset.)
            num_named = self.alphabet.count("has")
            palette = jnp.concatenate(
                [
                    pred_inst_params.has.rgb_0,
                    jax.random.uniform(key_palette, (params.num_colors - num_named, 3)),
                ],
                axis=0,
            )
            object_rgbs = jnp.repeat(palette, params.objects_per_color, axis=0)

        # Sample non-overlapping positions for agent and objects (avoiding circles)
        num_objects = params.num_colors * params.objects_per_color
        positions = self._sample_positions(key_pos, params, circle_centers, num_objects)
        agent_pos = positions[0]
        object_positions = positions[1:]

        object_color_idxs = jnp.repeat(
            jnp.arange(params.num_colors, dtype=jnp.int32), params.objects_per_color
        )

        return EnvState(
            position=agent_pos,
            velocity=jnp.zeros(2),
            angle=angle,
            angular_velocity=jnp.zeros(()),
            acceleration=jnp.zeros(2),
            object_positions=object_positions,
            object_available=jnp.ones(num_objects, dtype=jnp.bool),
            object_color_idxs=object_color_idxs,
            object_rgbs=object_rgbs,
            carrying_obj_idxs=jnp.full(2, -1, dtype=jnp.int32),
            pickup_cooldown=jnp.zeros(2, dtype=jnp.int32),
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
        raise NotImplementedError(
            "Cheap reset is not implemented for RGBXYWarehouseEnv."
        )

    def _sample_pred_inst_params(self, key: jax.Array) -> tuple:
        """Draw a default set of predicate-instance parameters.

        Only for a sampler-less ``env.reset(key)``. The curriculum normally draws these itself —
        it is the layer that knows which parameters a task has pinned, and separation has to be
        solved against those all at once.
        """
        key_rgb, key_pos = jax.random.split(key)
        rgb, pos = self.alphabet.spec("has").args[0], self.alphabet.spec("xy").args[0]

        return self.alphabet.build_params(
            has={
                "rgb_0": sample_separated_uniform(
                    key_rgb,
                    rgb,
                    self.alphabet.count("has"),
                    what="object colours",
                )
            },
            xy={
                "pos_0": sample_separated_uniform(
                    key_pos,
                    pos,
                    self.alphabet.count("xy"),
                    what="circle centres",
                )
            },
        )

    def _sample_positions(
        self,
        key: jax.Array,
        params: EnvParams,
        circle_centers: jax.Array,
        num_objects: int,
    ) -> jax.Array:
        """Sample non-overlapping agent and object positions, avoiding circle centers.

        Returns positions of shape (1 + num_objects, 2): agent first, then objects.
        """
        num_to_place = 1 + num_objects
        # The box the spawn margin insets is the `xy` domain's own range -- the world -- rather
        # than `world_size / 2` computed here, which is the same wall derived a second time.
        pos_domain = self.alphabet.spec("xy").args[0]
        circle_keepout = pos_domain.keepout
        minval, maxval = inset_by_margin(
            pos_domain.low[0], pos_domain.high[0], params.spawn_margin
        )

        positions0 = jnp.zeros((num_to_place, 2), dtype=jnp.float32)

        def cond_fun(carry):
            key, positions, count, it = carry
            return jnp.logical_and(count < num_to_place, it < _MAX_SAMPLING_ITERS)

        def body_fun(carry):
            key, positions, count, it = carry
            key, sub = jax.random.split(key)
            proposal = jax.random.uniform(sub, (2,), minval=minval, maxval=maxval)

            # Check against already-placed positions (agent or objects). A plain norm: both
            # operands are world furniture rather than `xy` instances, and the threshold is an env
            # parameter, not a domain keepout. Only the circle check below compares declared domain
            # values, so only it goes through `Domain.distance`.
            idxs = jnp.arange(num_to_place)
            mask = idxs < count
            dists_placed = jnp.linalg.norm(positions - proposal, axis=1)
            ok_placed = jnp.all(
                jnp.logical_or(~mask, dists_placed >= params.object_keepout_radius)
            )

            # Check against circle centres. The agent must clear a circle by the same margin two
            # circles clear each other -- the `xy` keepout reused, not a number that happens to
            # match -- so it is read from the domain that owns it. Objects use the world's own
            # furniture separation.
            circle_thresh = jnp.where(
                count == 0, circle_keepout, params.object_keepout_radius
            )
            dists_circles = pos_domain.distance(circle_centers, proposal)
            ok_circles = jnp.all(dists_circles >= circle_thresh)

            ok = jnp.logical_and(ok_placed, ok_circles)
            positions = lax.cond(
                ok,
                lambda p: p.at[count].set(proposal),
                lambda p: p,
                positions,
            )
            count = count + jnp.where(ok, 1, 0)
            return key, positions, count, it + 1

        key, positions, count, it = lax.while_loop(
            cond_fun, body_fun, (key, positions0, jnp.int32(0), jnp.int32(0))
        )
        return positions

    @override
    def _step(
        self,
        key: jax.Array,
        state: EnvState,
        action: tuple[jax.Array, jax.Array],
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        cont_action, disc_action = action

        # Cooldown update (one per slot)
        pickup_cooldown = jnp.maximum(state.pickup_cooldown - 1, 0)

        # Dynamics
        if params.dynamics_mode == "default":
            force = jnp.clip(
                cont_action[0] * params.max_force, -params.max_force, params.max_force
            )
            angular_velocity = jnp.clip(
                cont_action[1] * params.max_angular_velocity,
                -params.max_angular_velocity,
                params.max_angular_velocity,
            )
            heading = jnp.array([jnp.cos(state.angle), jnp.sin(state.angle)])
            acceleration = heading * force

            velocity = state.velocity + acceleration * params.dt
            velocity = velocity * (1.0 - params.drag)
            speed = jnp.linalg.norm(velocity)
            scaling_factor = jnp.clip(params.max_speed / (speed + _EPS), 0.0, 1.0)
            velocity = jnp.where(
                speed > params.max_speed, velocity * scaling_factor, velocity
            )

            position = state.position + velocity * params.dt
            angle = self._wrap_angle(state.angle + angular_velocity * params.dt)
        elif params.dynamics_mode == "holonomic":
            velocity = cont_action * params.holonomic_velocity_gain
            position = state.position + velocity * params.dt
            velocity = jnp.zeros(2)
            angle = jnp.zeros(())
            angular_velocity = jnp.zeros(())
            acceleration = jnp.zeros(2)
        else:
            raise ValueError(f"Unknown dynamics_mode: {params.dynamics_mode}")

        # Slot 0: pickup / drop
        carrying_obj_idx_0, object_available, cooldown_0 = lax.cond(
            disc_action == _PICKUP_0_INDEX,
            lambda: self._handle_pickup(
                position,
                state.object_positions,
                state.object_available,
                state.carrying_obj_idxs[0],
                pickup_cooldown[0],
                params,
            ),
            lambda: (
                state.carrying_obj_idxs[0],
                state.object_available,
                pickup_cooldown[0],
            ),
        )
        carrying_obj_idx_0, object_positions, object_available, cooldown_0 = lax.cond(
            disc_action == _DROP_0_INDEX,
            lambda: self._handle_drop(
                position,
                state.object_positions,
                object_available,
                carrying_obj_idx_0,
                cooldown_0,
                params.pickup_cooldown_steps,
            ),
            lambda: (
                carrying_obj_idx_0,
                state.object_positions,
                object_available,
                cooldown_0,
            ),
        )

        # Slot 1: pickup / drop
        carrying_obj_idx_1, object_available, cooldown_1 = lax.cond(
            disc_action == _PICKUP_1_INDEX,
            lambda: self._handle_pickup(
                position,
                state.object_positions,
                object_available,
                state.carrying_obj_idxs[1],
                pickup_cooldown[1],
                params,
            ),
            lambda: (state.carrying_obj_idxs[1], object_available, pickup_cooldown[1]),
        )
        carrying_obj_idx_1, object_positions, object_available, cooldown_1 = lax.cond(
            disc_action == _DROP_1_INDEX,
            lambda: self._handle_drop(
                position,
                object_positions,
                object_available,
                carrying_obj_idx_1,
                cooldown_1,
                params.pickup_cooldown_steps,
            ),
            lambda: (
                carrying_obj_idx_1,
                object_positions,
                object_available,
                cooldown_1,
            ),
        )

        # The wall is the `xy` domain's own bound -- the domain IS the world -- not
        # `world_size / 2` recomputed here, which is that same wall derived a second time.
        terminated = jnp.any(
            jnp.abs(position) > jnp.asarray(self.alphabet.spec("xy").args[0].high)
        )

        next_state = EnvState(
            position=position,
            velocity=velocity,
            angle=angle,
            angular_velocity=angular_velocity,
            acceleration=acceleration,
            object_positions=object_positions,
            object_available=object_available,
            object_color_idxs=state.object_color_idxs,
            object_rgbs=state.object_rgbs,
            carrying_obj_idxs=jnp.array([carrying_obj_idx_0, carrying_obj_idx_1]),
            pickup_cooldown=jnp.array([cooldown_0, cooldown_1]),
            pred_inst_params=state.pred_inst_params,
        )
        return next_state, jnp.array(0.0), jnp.array(terminated), {}

    @staticmethod
    def _wrap_angle(angle: jax.Array) -> jax.Array:
        return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

    def _handle_pickup(
        self,
        position: jax.Array,
        object_positions: jax.Array,
        object_available: jax.Array,
        carrying_obj_idx: jax.Array,
        pickup_cooldown: jax.Array,
        params: EnvParams,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        dists = jnp.linalg.norm(object_positions - position, axis=1)
        # Only consider available objects
        dists_masked = jnp.where(object_available, dists, jnp.inf)
        closest_idx = jnp.argmin(dists_masked)
        closest_dist = dists[closest_idx]

        pickup_success = jnp.logical_and(
            jnp.logical_and(
                closest_dist < params.pickup_radius,
                object_available[closest_idx],
            ),
            jnp.logical_and(
                carrying_obj_idx == -1,
                pickup_cooldown == 0,  # noqa: PLR2004 (zero is a domain constant here)
            ),
        )
        new_carrying_obj_idx = jnp.where(pickup_success, closest_idx, carrying_obj_idx)
        new_object_available = lax.cond(
            pickup_success,
            lambda: object_available.at[closest_idx].set(False),
            lambda: object_available,
        )
        # Symmetric cooldown: a fresh grab locks the slot too, so it can't be
        # immediately dropped (rate-limits pick/drop thrash in both directions).
        new_pickup_cooldown = jnp.where(
            pickup_success, params.pickup_cooldown_steps, pickup_cooldown
        )
        return new_carrying_obj_idx, new_object_available, new_pickup_cooldown

    def _handle_drop(
        self,
        position: jax.Array,
        object_positions: jax.Array,
        object_available: jax.Array,
        carrying_obj_idx: jax.Array,
        current_cooldown: jax.Array,
        cooldown_steps: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        # Symmetric cooldown: a slot locked by a fresh grab (or prior drop) can't drop yet.
        drop_success = jnp.logical_and(carrying_obj_idx != -1, current_cooldown == 0)
        new_object_positions = lax.cond(
            drop_success,
            lambda: object_positions.at[carrying_obj_idx].set(position),
            lambda: object_positions,
        )
        new_object_available = lax.cond(
            drop_success,
            lambda: object_available.at[carrying_obj_idx].set(True),
            lambda: object_available,
        )
        new_carrying_obj_idx = jnp.where(drop_success, -1, carrying_obj_idx)
        new_pickup_cooldown = jnp.where(drop_success, cooldown_steps, current_cooldown)
        return (
            new_carrying_obj_idx,
            new_object_positions,
            new_object_available,
            new_pickup_cooldown,
        )

    @override
    def _compute_obs(self, state: EnvState, params: EnvParams) -> ObsFeatures:
        true_max_speed = self._get_true_max_speed(params)

        # Global-frame proprioception (no rotation). The agent drives in the space the `xy`
        # instances live in, so it is normalised by that domain rather than by a second copy of
        # its bounds spelled `world_size / 2`.
        position = self.alphabet.spec("xy").args[0].normalize(state.position)
        velocity = state.velocity / true_max_speed
        acceleration = state.acceleration / params.max_force
        angle_sincos = jnp.array([jnp.sin(state.angle), jnp.cos(state.angle)])
        angular_velocity = (
            state.angular_velocity / params.max_angular_velocity
        ).reshape(1)

        # Carrying state — one entry per slot
        is_carrying = (state.carrying_obj_idxs != -1).astype(jnp.float32)  # (2,)

        # Normalized per-slot pick/drop cooldown remaining in [0, 1]
        pickup_countdown = state.pickup_cooldown.astype(jnp.float32) / jnp.maximum(
            params.pickup_cooldown_steps, 1
        )

        def slot_rgb(slot_idx: int) -> jax.Array:
            idx = state.carrying_obj_idxs[slot_idx]
            return lax.cond(
                idx != -1,
                lambda: state.object_rgbs[idx] * 2.0 - 1.0,
                lambda: jnp.zeros(3),
            )

        carrying_rgb = jnp.stack([slot_rgb(0), slot_rgb(1)])  # (2, 3)

        # Object RGB lidar (world-frame bins: bin 0 = +x direction)
        rgb_lidar = self._compute_object_rgb_lidar(state, params)

        if params.exteroception == "rgb_lidar":
            return RGBLidarObsFeatures(
                position=position,
                velocity=velocity,
                acceleration=acceleration,
                angle_sincos=angle_sincos,
                angular_velocity=angular_velocity,
                carrying_rgb=carrying_rgb,
                is_carrying=is_carrying,
                pickup_countdown=pickup_countdown,
                rgb_lidar=rgb_lidar,
            )
        elif params.exteroception == "rgb_lidar_grasp":
            offset, rgb, ready = self._compute_pickup_affordance(state, params)
            return RGBLidarGraspObsFeatures(
                position=position,
                velocity=velocity,
                acceleration=acceleration,
                angle_sincos=angle_sincos,
                angular_velocity=angular_velocity,
                carrying_rgb=carrying_rgb,
                is_carrying=is_carrying,
                pickup_countdown=pickup_countdown,
                next_pickup_offset=offset,
                next_pickup_rgb=rgb,
                next_pickup_ready=ready,
                rgb_lidar=rgb_lidar,
            )
        elif params.exteroception == "privileged_rgb_lidar":
            # Flat privileged view of the instance parameters, in declaration order (`has` then
            # `xy`). Each argument is normalised by its own `Domain`, so this cannot drift from
            # the bounds the sampler drew against or the `Box` bounds declared above — the
            # hand-written `*2-1` / `/half` pair this replaces was a second, unchecked copy of
            # exactly those ranges.
            flat_norm_params = self.alphabet.flatten_params(
                self.alphabet.normalize(state.pred_inst_params)
            )
            return PrivilegedRGBLidarObsFeatures(
                position=position,
                velocity=velocity,
                acceleration=acceleration,
                angle_sincos=angle_sincos,
                angular_velocity=angular_velocity,
                carrying_rgb=carrying_rgb,
                is_carrying=is_carrying,
                pickup_countdown=pickup_countdown,
                rgb_lidar=rgb_lidar,
                flat_norm_params=flat_norm_params,
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    def _compute_object_rgb_lidar(
        self, state: EnvState, params: EnvParams
    ) -> jax.Array:
        """Compute per-bin [r, g, b, intensity, detected] of the most intense available object.

        Bins are in fixed world-frame orientation: bin 0 = +x direction.
        Returns (num_bins, 5).
        """
        pos = state.position
        bin_size = 2.0 * jnp.pi / params.num_lidar_bins

        # Direction from agent to each object (world frame)
        direction = state.object_positions - pos  # (num_objects, 2)
        dist = jnp.linalg.norm(direction, axis=1)  # (num_objects,)
        intensity = jnp.exp(-params.exp_gain * dist)  # (num_objects,)

        # Zero out intensity for unavailable objects (object_available is False when carried)
        intensity = jnp.where(state.object_available, intensity, 0.0)

        direction_norm = direction / (dist[:, None] + _EPS)
        # World-frame angle: arctan2(y, x), then map to [0, 2pi)
        angle_world = jnp.arctan2(direction_norm[:, 1], direction_norm[:, 0]) % (
            2.0 * jnp.pi
        )
        bin_idx = jnp.floor(angle_world / bin_size).astype(jnp.int32)  # (num_objects,)

        def max_intensity_in_bin(i: jax.Array) -> jax.Array:
            mask = bin_idx == i
            intensities_in_bin = jnp.where(mask, intensity, -1.0)
            max_obj_idx = jnp.argmax(intensities_in_bin)
            max_intensity = intensity[max_obj_idx]
            rgb = state.object_rgbs[max_obj_idx]
            detected = jnp.any(jnp.logical_and(mask, intensity > 0.0))
            normalized_rgb = rgb * 2.0 - 1.0
            normalized_intensity = max_intensity * 2.0 - 1.0
            return jnp.where(
                detected,
                jnp.array(
                    [
                        normalized_rgb[0],
                        normalized_rgb[1],
                        normalized_rgb[2],
                        normalized_intensity,
                        1.0,
                    ]
                ),
                jnp.zeros(5),
            )

        bins = jnp.arange(params.num_lidar_bins)
        return jax.vmap(max_intensity_in_bin)(bins)  # (num_bins, 5)

    def _compute_pickup_affordance(
        self, state: EnvState, params: EnvParams
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Grasp affordance for the single nearest AVAILABLE object (the one PICKUP grabs).

        Mirrors `_handle_pickup`'s color-blind nearest-available selection, so the feature
        describes exactly the object a grab would take. Shared across both carry slots (slot
        choice only gates success, never which object is targeted). Zeroed (blanked) when the
        nearest object is beyond pickup_obs_range, when no object is available, OR when both
        carry slots are full — in the last case a PICKUP into either slot would fail regardless
        of proximity, so the affordance is meaningless (mirrors the arm env zeroing its grasp
        obs while holding). Returns (offset (2,), rgb (3,), ready (1,)).
        """
        dists = jnp.linalg.norm(state.object_positions - state.position, axis=1)
        dists_masked = jnp.where(state.object_available, dists, jnp.inf)
        closest_idx = jnp.argmin(dists_masked)
        closest_dist = dists_masked[closest_idx]  # inf if no object is available

        # A PICKUP can only land in a free slot; with both full, blank the whole affordance.
        has_free_slot = jnp.any(state.carrying_obj_idxs == -1)
        visible = jnp.logical_and(closest_dist < params.pickup_obs_range, has_free_slot)
        offset_world = (
            state.object_positions[closest_idx] - state.position
        ) / params.pickup_obs_range
        offset = jnp.where(visible, offset_world, 0.0)
        rgb = jnp.where(visible, state.object_rgbs[closest_idx] * 2.0 - 1.0, 0.0)
        ready = (
            jnp.logical_and(closest_dist < params.pickup_radius, has_free_slot)
            .astype(jnp.float32)
            .reshape(1)
        )
        return offset, rgb, ready

    def _get_true_max_speed(self, params: EnvParams) -> jax.Array:
        steady_state_speed = (params.max_force * params.dt * (1.0 - params.drag)) / (
            params.drag + _EPS
        )
        return jnp.minimum(steady_state_speed, params.max_speed)

    def _has_true(self, state: EnvState) -> jax.Array:
        """`has_i`: True iff either slot carries an object whose RGB matches proposition i."""
        rgb_domain = self.alphabet.spec("has").args[0]
        has_pred_rgbs = state.pred_inst_params.has.rgb_0  # (num_has, 3)

        def slot_has(slot_idx: int) -> jax.Array:
            idx = state.carrying_obj_idxs[slot_idx]
            carrying = idx != -1
            carried_rgb = lax.cond(
                carrying,
                lambda: state.object_rgbs[idx],
                lambda: jnp.full(3, -1.0),  # sentinel: won't match any valid RGB
            )
            dists = rgb_domain.distance(has_pred_rgbs, carried_rgb)
            return jnp.logical_and(carrying, dists <= rgb_domain.tol)

        return jnp.logical_or(slot_has(0), slot_has(1))  # (num_has,)

    @override
    def compute_propositions(self, state: EnvState, params: EnvParams) -> jax.Array:
        xy_domain = self.alphabet.spec("xy").args[0]
        # xy_j: True iff the agent is within the `xy` domain's tolerance of the j-th instance
        dists_to_circles = xy_domain.distance(
            state.pred_inst_params.xy.pos_0, state.position
        )
        return self.pack_propositions(
            {"has": self._has_true(state), "xy": dists_to_circles <= xy_domain.tol}
        )

    @override
    def compute_robustness(self, state: EnvState, params: EnvParams) -> jax.Array:
        rgb_domain = self.alphabet.spec("has").args[0]
        xy_domain = self.alphabet.spec("xy").args[0]

        # `has(rgb)` declares only a colour, so its parameter selects objects: the margin is the
        # approach to the nearest still-available object of that colour, which is the one move the
        # agent can make towards carrying one.
        obj_dists = jnp.linalg.norm(
            state.object_positions - state.position, axis=1
        )  # (num_objects,)
        matches = (
            rgb_domain.distance(
                state.pred_inst_params.has.rgb_0[:, None, :], state.object_rgbs[None]
            )
            <= rgb_domain.tol
        )  # (num_has, num_objects)
        approach = nearest_admitted_margin(
            obj_dists[None, :],
            jnp.logical_and(matches, state.object_available[None, :]),
            params.pickup_radius,
        )
        # Reaching an object is not carrying it, so the approach margin is held strictly negative
        # until a slot actually holds one -- otherwise contact alone would read as `has` under
        # `H(0) = 1`. Small, so the potential stays continuous across the pickup.
        has_g = jnp.where(
            self._has_true(state), 1.0, jnp.minimum(approach, -_CARRY_MOAT)
        )

        xy_dists = xy_domain.distance(state.pred_inst_params.xy.pos_0, state.position)
        return self.pack_robustness(
            {"has": has_g, "xy": tolerance_margin(xy_dists, xy_domain.tol)}
        )

    @override
    def get_renderer(
        self, params: EnvParams, **kwargs
    ) -> "BaseRenderer[ObsFeatures, ResetOptions]":
        from platoltl.environments.rgb_xy_warehouse_env.renderer import Renderer

        return Renderer(params=params, alphabet=self.alphabet, **kwargs)
