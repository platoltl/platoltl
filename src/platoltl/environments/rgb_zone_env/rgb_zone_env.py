"""An implementation of the RGB zone environment.

The environment simulates a point-mass agent moving in a 2D plane. The agent applies a
forward force aligned with its current heading and can control its angular velocity. The
world contains RGB-colored zones that the agent can enter. The agent is equipped with
either a lidar sensor that detects the distance and RGB of the nearest zone of each
color in a set of evenly spaced angular bins, or privileged information of the RGBs
and relative positions of each zone.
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
from platoltl.environments.predicates import Domain, PredicateSpec, inset_by_margin
from platoltl.environments.rgb_zone_env.plotter import draw_trajectories
from platoltl.environments.robustness import nearest_admitted_margin

if TYPE_CHECKING:
    from platoltl.environments.renderer.renderer import BaseRenderer

_EPS = 1e-8
_MAX_SAMPLING_ITERS = 1000


@dataclass(frozen=True)
class EnvParams(environment.EnvParams):
    # World
    world_size: float
    # The fraction of the world's extent kept clear of the walls when placing the agent and the
    # colour zones (0.25 spawns in the middle 75%). Was `spawn_size: 5.0` against a `world_size` of
    # 6.6 -- the same 25%, spelled as a ratio of two constants nobody divides.
    spawn_margin: float
    # Zones
    zone_radius: float
    num_idxs: int  # I
    zones_per_idx: int  # N
    # Where zones are placed, in metres. No predicate names a zone's position -- `at` is about
    # colour -- so this is a property of the world, not of the alphabet, unlike `rgb_keepout`, which
    # lives on the `rgb` domain.
    keepout_radius: float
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
    rgb_tol: float  # labelling tolerance for `at`
    # How far apart two palette colours must be. Lived in the curriculum sampler as a `_RGB_TOL`
    # constant, 2.8x this file's `rgb_tol` under a near-identical name; the invariant that made the
    # two safe (a tolerance ball fits inside half the separation) could not be stated with them in
    # different files. `Domain` now checks it.
    rgb_keepout: float
    # Perceived-colour noise (Fig 1 "noisy" ablation). Per-step isotropic Gaussian
    # applied to the perceived zone colours: per-channel std = rgb_noise_sigma / sqrt(3)
    # so the RMS Euclidean displacement equals rgb_noise_sigma. 0.0 => clean (baseline).
    rgb_noise_sigma: float


class EnvState(eqx.Module):
    # Physics
    position: jax.Array  # shape: (2,)
    velocity: jax.Array  # shape: (2,)
    angle: jax.Array  # shape: ()
    angular_velocity: jax.Array  # float
    acceleration: jax.Array  # shape: (2,)
    # Zones (static for an episode)
    zone_centers: jax.Array  # shape: (N*I, 2)
    zone_idxs: jax.Array  # shape: (N*I,) in [0, I)
    zone_rgbs: jax.Array  # shape: (N*I, 3) in [0, 1] — TRUE (clean) zone colours
    # Perceived (noisy) zone colours: shape (N*I, 3) in [0, 1]. Equals zone_rgbs when
    # rgb_noise_sigma == 0. Observations and the (noisy) propositions read this field;
    # the clean-shadow scoring path reads the untouched zone_rgbs. NEVER overwrite
    # zone_rgbs with perceived colours — the shadow needs the clean ground truth.
    perceived_zone_rgbs: jax.Array  # shape: (N*I, 3) in [0, 1]
    # Predicate instances, keyed by predicate: `.at.rgb_0` is (count("at"), 3). The zone
    # palette REALISES these -- `at` is real, so a named colour must be in the world's stock --
    # but the world is wider than the alphabet: it always holds `num_idxs` colours.
    pred_inst_params: tuple


class LidarObsFeatures(NamedTuple):
    acceleration: jax.Array  # shape: (2,)
    velocity: jax.Array  # shape: (2,)
    angular_velocity: jax.Array  # shape: (1,)
    lidar: jax.Array  # shape: (I, num_bins)


class RGBLidarObsFeatures(NamedTuple):
    acceleration: jax.Array  # shape: (2,)
    velocity: jax.Array  # shape: (2,)
    angular_velocity: jax.Array  # shape: (1,)
    rgb_lidar: jax.Array  # shape: (num_bins, 5) -> (r,g,b,intensity,detected)


class PrivilegedObsFeatures(NamedTuple):
    acceleration: jax.Array  # shape: (2,)
    velocity: jax.Array  # shape: (2,)
    angular_velocity: jax.Array  # shape: (1,)
    privileged: jax.Array  # shape: (N*I, 6) -> (r,g,b,intensity,sin,cos)


class PrivilegedRGBLidarObsFeatures(NamedTuple):
    acceleration: jax.Array  # shape: (2,)
    velocity: jax.Array  # shape: (2,)
    angular_velocity: jax.Array  # shape: (1,)
    rgb_lidar: jax.Array  # shape: (num_bins, 5) -> (r,g,b,intensity,detected)
    # Packed flat by `Alphabet.flatten_params`: the normalised RGB each proposition names, in
    # alphabet declaration order. Split it back with `Alphabet.unflatten_params`.
    flat_norm_params: jax.Array


ObsFeatures = (
    LidarObsFeatures
    | RGBLidarObsFeatures
    | PrivilegedObsFeatures
    | PrivilegedRGBLidarObsFeatures
)


class LidarObsSpace(spaces.Struct):
    acceleration: spaces.Box
    velocity: spaces.Box
    angular_velocity: spaces.Box
    lidar: spaces.Box
    shape: "LidarObsSpace.Shape"

    class Shape(eqx.Module):
        acceleration: tuple[int, ...]
        velocity: tuple[int, ...]
        angular_velocity: tuple[int, ...]
        lidar: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = LidarObsSpace.Shape(**shapes)

        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class RGBLidarObsSpace(spaces.Struct):
    acceleration: spaces.Box
    velocity: spaces.Box
    angular_velocity: spaces.Box
    rgb_lidar: spaces.Box
    shape: "RGBLidarObsSpace.Shape"

    class Shape(eqx.Module):
        acceleration: tuple[int, ...]
        velocity: tuple[int, ...]
        angular_velocity: tuple[int, ...]
        rgb_lidar: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = RGBLidarObsSpace.Shape(**shapes)

        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class PrivilegedObsSpace(spaces.Struct):
    acceleration: spaces.Box
    velocity: spaces.Box
    angular_velocity: spaces.Box
    privileged: spaces.Box
    shape: "PrivilegedObsSpace.Shape"

    class Shape(eqx.Module):
        acceleration: tuple[int, ...]
        velocity: tuple[int, ...]
        angular_velocity: tuple[int, ...]
        privileged: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PrivilegedObsSpace.Shape(**shapes)

        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class PrivilegedRGBLidarObsSpace(spaces.Struct):
    acceleration: spaces.Box
    velocity: spaces.Box
    angular_velocity: spaces.Box
    rgb_lidar: spaces.Box
    flat_norm_params: spaces.Box
    shape: "PrivilegedRGBLidarObsSpace.Shape"

    class Shape(eqx.Module):
        acceleration: tuple[int, ...]
        velocity: tuple[int, ...]
        angular_velocity: tuple[int, ...]
        rgb_lidar: tuple[int, ...]
        flat_norm_params: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = PrivilegedRGBLidarObsSpace.Shape(**shapes)

        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


ObsSpace = (
    LidarObsSpace | RGBLidarObsSpace | PrivilegedObsSpace | PrivilegedRGBLidarObsSpace
)


class RGBZoneEnv(
    environment.Environment[
        EnvState, EnvState, EnvParams, ObsFeatures, ResetOptions, ObsSpace
    ]
):
    default_params = EnvParams(
        max_steps_in_episode=1000,
        exteroception="rgb_lidar",  # "lidar", "rgb_lidar", "privileged"
        world_size=6.6,
        spawn_margin=0.25,
        zone_radius=0.4,
        num_idxs=4,
        zones_per_idx=2,
        keepout_radius=0.55,
        num_lidar_bins=32,
        exp_gain=0.5,
        dt=0.05,
        drag=0.08,
        max_speed=3.0,
        max_force=2.0,
        max_angular_velocity=3.0,
        rgb_tol=0.25,
        rgb_keepout=0.7,
        rgb_noise_sigma=0.0,
    )

    @staticmethod
    @override
    def predicate_specs(params: EnvParams) -> tuple[PredicateSpec, ...]:
        """One predicate: ``at(r, g, b)``, true inside a zone whose colour matches within ``rgb_tol``.

        Real (``supply="num_idxs"``): the coloured zones exist in a goal-less RGBZoneEnv, so a
        task can only refer to as many colours as the world contains.

        ``supply`` bounds the alphabet; it does not size the world. The environment always composes
        ``num_idxs * zones_per_idx`` zones from its own parameters, whether a task names four ``at``
        instances or one.

        ``cap=1``: the colour balls are disjoint -- ``Domain`` enforces ``rgb_keepout > 2 *
        rgb_tol`` -- so the agent matches at most one colour at a time.
        """
        rgb = Domain(
            "rgb",
            dim=3,
            low=0.0,
            high=1.0,
            tol=params.rgb_tol,
            # A colour cube has no wall to stand off from: `rgb` is not a place the agent moves
            # through, so no value in it is harder to reach than any other. (This environment's
            # zones DO sit inside a spawn margin, but that is a property of the world it builds
            # around the colours, not of the colour domain -- see `spawn_margin`.)
            margin=0.0,
            keepout=params.rgb_keepout,
        )
        return (PredicateSpec("at", (rgb,), cap=1, supply="num_idxs"),)

    @override
    def _observation_space(self, params: EnvParams) -> ObsSpace:
        if params.exteroception == "lidar":
            return LidarObsSpace(
                acceleration=spaces.Box(
                    low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32
                ),
                velocity=spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
                angular_velocity=spaces.Box(
                    low=-1.0, high=1.0, shape=(1,), dtype=jnp.float32
                ),
                lidar=spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(
                        len(self.propositions),
                        int(params.num_lidar_bins),
                    ),
                    dtype=jnp.float32,
                ),
            )
        elif params.exteroception == "rgb_lidar":
            return RGBLidarObsSpace(
                acceleration=spaces.Box(
                    low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32
                ),
                velocity=spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
                angular_velocity=spaces.Box(
                    low=-1.0, high=1.0, shape=(1,), dtype=jnp.float32
                ),
                rgb_lidar=spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(
                        int(params.num_lidar_bins),
                        5,
                    ),
                    dtype=jnp.float32,
                ),
            )
        elif params.exteroception == "privileged":
            total_zones = params.num_idxs * params.zones_per_idx
            return PrivilegedObsSpace(
                acceleration=spaces.Box(
                    low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32
                ),
                velocity=spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
                angular_velocity=spaces.Box(
                    low=-1.0, high=1.0, shape=(1,), dtype=jnp.float32
                ),
                privileged=spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(
                        total_zones,
                        6,
                    ),
                    dtype=jnp.float32,
                ),
            )
        elif params.exteroception == "privileged_rgb_lidar":
            return PrivilegedRGBLidarObsSpace(
                acceleration=spaces.Box(
                    low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32
                ),
                velocity=spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=jnp.float32),
                angular_velocity=spaces.Box(
                    low=-1.0, high=1.0, shape=(1,), dtype=jnp.float32
                ),
                rgb_lidar=spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(int(params.num_lidar_bins), 5),
                    dtype=jnp.float32,
                ),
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
        return spaces.Box(
            low=jnp.array(
                [-params.max_force, -params.max_angular_velocity], dtype=jnp.float32
            ),
            high=jnp.array(
                [params.max_force, params.max_angular_velocity], dtype=jnp.float32
            ),
            shape=(2,),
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
        key_zones, key_pos, key_angle, key_pred_insts, key_noise, key_palette = (
            jax.random.split(key, 6)
        )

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
            pred_inst_params = self._sample_pred_inst_params(key_pred_insts)

        # If zone colours are passed via state, use them DIRECTLY (per-zone), so any
        # per-zone perturbation baked in by the sampler survives. Only fall back to
        # composing a fresh palette, where all zones of a colour index share the anchor.
        if (
            state is not None
            and hasattr(state, "zone_rgbs")
            and state.zone_rgbs is not None
        ):
            zone_rgbs = state.zone_rgbs  # (N*I, 3), per-zone (may carry offsets)
        else:
            zone_rgbs = jnp.repeat(
                self._compose_palette(key_palette, params, pred_inst_params),
                params.zones_per_idx,
                axis=0,
            )

        # Geometry only: the colours are already fixed above, so deriving them here as well
        # would be one layout with two derivations.
        centers, idxs = self._sample_zones(key_zones, params)
        agent_pos = self._sample_agent_position(key_pos, params, centers)

        velocity = jnp.zeros(2, dtype=jnp.float32)
        acceleration = jnp.zeros(2, dtype=jnp.float32)
        angle = jax.random.uniform(key_angle, shape=(), minval=-jnp.pi, maxval=jnp.pi)
        angular_velocity = jnp.zeros((), dtype=jnp.float32)

        # Draw the perceived (possibly noisy) colours for the initial observation. At
        # rgb_noise_sigma == 0 this is byte-identical to the clean zone_rgbs.
        perceived = self._perceive_rgbs(zone_rgbs, key_noise, params)

        return EnvState(
            position=agent_pos,
            velocity=velocity,
            angle=angle,
            angular_velocity=angular_velocity,
            acceleration=acceleration,
            zone_centers=centers,
            zone_idxs=idxs,
            zone_rgbs=zone_rgbs,
            perceived_zone_rgbs=perceived,
            pred_inst_params=pred_inst_params,
        )

    def _perceive_rgbs(
        self, rgbs: jax.Array, key: jax.Array, params: EnvParams
    ) -> jax.Array:
        """Apply per-step isotropic Gaussian perception noise to zone colours.

        Per-channel std = rgb_noise_sigma / sqrt(3) so the RMS Euclidean displacement
        of the (r, g, b) vector equals rgb_noise_sigma. The result is clipped to the
        valid [0, 1] colour cube. At rgb_noise_sigma == 0 this returns rgbs unchanged
        (the added zero-noise leaves the already-in-range colours untouched), so the
        clean baseline is preserved bit-for-bit.
        """
        std = params.rgb_noise_sigma / jnp.sqrt(3.0)
        noise = jax.random.normal(key, rgbs.shape) * std
        return jnp.clip(rgbs + noise, 0.0, 1.0)

    @override
    def _cheap_reset(
        self,
        key: jax.Array,
        state: EnvState,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        raise NotImplementedError("Cheap reset is not implemented for ZoneEnv.")

    def _compose_palette(
        self, key: jax.Array, params: EnvParams, pred_inst_params: tuple
    ) -> jax.Array:
        """The world's ``num_idxs`` zone colours, one per zone index, realising the ``at`` params.

        Sized by the world, not by the alphabet. ``at`` is real and bounded, not equal: the world
        always holds ``num_idxs`` colours of zone, and the alphabet names the leading ``count("at")``
        of them. The named colours come straight from the predicate instance parameters — naming
        ``at(1, 0, 0)`` is a claim the world must honour — and colours the task does not name are
        sampled free. `supply` validation guarantees the alphabet never asks for more colours than
        the world holds, so the free block is never negative.

        The curriculum composes the palette itself so it is shared across the reset fan-out; this
        only serves a sampler-less reset.
        """
        num_named = self.alphabet.count("at")
        return jnp.concatenate(
            [
                pred_inst_params.at.rgb_0,
                jax.random.uniform(key, (params.num_idxs - num_named, 3)),
            ],
            axis=0,
        )

    def _sample_zones(
        self, key: jax.Array, params: EnvParams
    ) -> tuple[jax.Array, jax.Array]:
        """Sample non-overlapping zone centres and their colour indices.

        Returns (centers:(Z,2), idxs:(Z,))
        """
        total_zones = params.num_idxs * params.zones_per_idx
        # The spawn box is the world inset by `spawn_margin`, then by one keepout radius so a zone
        # placed at the edge of it still fits inside. Two insets, two reasons: one is a choice
        # (keep things off the wall), the other is geometry (a disc has a radius).
        spawn_low, spawn_high = inset_by_margin(
            -params.world_size / 2, params.world_size / 2, params.spawn_margin
        )
        minval = spawn_low + params.keepout_radius
        maxval = spawn_high - params.keepout_radius
        keepout = params.keepout_radius

        centers0 = jnp.zeros((total_zones, 2), dtype=jnp.float32)
        idxs = jnp.repeat(
            jnp.arange(params.num_idxs, dtype=jnp.int32), params.zones_per_idx
        )

        def cond_fun(carry):
            key, centers, count, it = carry
            return jnp.logical_and(count < total_zones, it < _MAX_SAMPLING_ITERS)

        def body_fun(carry):
            key, centers, count, it = carry
            key, sub = jax.random.split(key)
            proposal = jax.random.uniform(sub, (2,), minval=minval, maxval=maxval)
            idxs = jnp.arange(total_zones)
            mask = idxs < count
            dists = jnp.linalg.norm(centers - proposal, axis=1)
            cond_ok = dists >= 2.0 * keepout
            all_ok = jnp.all(jnp.logical_or(~mask, cond_ok))
            centers = lax.cond(
                all_ok,
                lambda c: c.at[count].set(proposal),
                lambda c: c,
                centers,
            )
            count = count + jnp.where(all_ok, 1, 0)
            return key, centers, count, it + 1

        key, centers, count, it = lax.while_loop(
            cond_fun, body_fun, (key, centers0, jnp.int32(0), jnp.int32(0))
        )
        # fallback_centers = jnp.array(  # random but fixed fallback
        #     [
        #         [-1.60, -0.54],
        #         [0.82, 0.10],
        #         [-0.18, -1.12],
        #         [-1.91, 1.68],
        #         [1.58, 1.23],
        #         [1.82, -1.71],
        #         [-0.70, 0.58],
        #         [-0.49, 1.83],
        #     ]
        # )
        # centers = jnp.where(count < total_zones, fallback_centers, centers)
        return centers, idxs

    @eqx.filter_jit
    def _sample_agent_position(
        self,
        key: jax.Array,
        params: EnvParams,
        centers: jax.Array,
    ) -> jax.Array:
        # The spawn box is the world inset by `spawn_margin`, then by one keepout radius so a zone
        # placed at the edge of it still fits inside. Two insets, two reasons: one is a choice
        # (keep things off the wall), the other is geometry (a disc has a radius).
        spawn_low, spawn_high = inset_by_margin(
            -params.world_size / 2, params.world_size / 2, params.spawn_margin
        )
        minval = spawn_low + params.keepout_radius
        maxval = spawn_high - params.keepout_radius

        def agent_cond(carry):
            key, pos, it = carry
            dists = jnp.linalg.norm(centers - pos, axis=1)
            return jnp.logical_and(
                jnp.any(dists < params.keepout_radius * 2), it < _MAX_SAMPLING_ITERS
            )

        def agent_body(carry):
            key, _pos, it = carry
            key, sub = jax.random.split(key)
            pos = jax.random.uniform(sub, (2,), minval=minval, maxval=maxval)
            return key, pos, it + 1

        key_init, key = jax.random.split(key)
        init_pos = jax.random.uniform(key_init, (2,), minval=minval, maxval=maxval)
        key, pos, _ = lax.while_loop(
            agent_cond, agent_body, (key, init_pos, jnp.int32(0))
        )
        return pos

    def _sample_pred_inst_params(self, key: jax.Array) -> tuple:
        """Draw a default set of predicate-instance parameters.

        Only for a sampler-less ``env.reset(key)``. The curriculum normally draws these itself —
        it is the layer that knows which parameters a task has pinned, and separation has to be
        solved against those all at once.
        """
        return self.alphabet.build_params(
            at={
                "rgb_0": sample_separated_uniform(
                    key,
                    self.alphabet.spec("at").args[0],
                    self.alphabet.count("at"),
                    what="zone colours",
                )
            }
        )

    @override
    def _step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        force = jnp.clip(
            action[0] * params.max_force, -params.max_force, params.max_force
        )
        target_angular_velocity = jnp.clip(
            action[1] * params.max_angular_velocity,
            -params.max_angular_velocity,
            params.max_angular_velocity,
        )
        heading = jnp.array([jnp.cos(state.angle), jnp.sin(state.angle)])
        acceleration = heading * force

        velocity = state.velocity + acceleration * params.dt
        velocity *= 1.0 - params.drag

        speed = jnp.linalg.norm(velocity)
        scaling_factor = jnp.clip(params.max_speed / speed, 0.0, 1.0)
        velocity: jax.Array = jnp.where(
            speed > params.max_speed, velocity * scaling_factor, velocity
        )

        position = state.position + velocity * params.dt

        angle = self._wrap_angle(state.angle + target_angular_velocity * params.dt)
        angular_velocity = target_angular_velocity

        reward = jnp.zeros((), dtype=jnp.float32)
        half_size = params.world_size / 2.0
        terminated = jnp.any(jnp.abs(position) > half_size)

        # Redraw the perceived colours for this step (per-step Gaussian noise). The
        # clean zone_rgbs are carried through untouched for the clean-shadow scoring.
        perceived = self._perceive_rgbs(state.zone_rgbs, key, params)

        next_state = EnvState(
            position=position,
            velocity=velocity,
            angle=angle,
            angular_velocity=angular_velocity,
            acceleration=acceleration,
            zone_centers=state.zone_centers,
            zone_idxs=state.zone_idxs,
            zone_rgbs=state.zone_rgbs,
            perceived_zone_rgbs=perceived,
            pred_inst_params=state.pred_inst_params,
        )
        return next_state, reward, terminated, {}

    @staticmethod
    def _wrap_angle(angle: jax.Array) -> jax.Array:
        """Wrap angles to the (-pi, pi] interval."""
        return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi

    def _get_true_max_speed(self, params: EnvParams) -> jax.Array:
        """Calculate the true maximum speed considering drag."""
        steady_state_speed = (params.max_force * params.dt * (1.0 - params.drag)) / (
            params.drag + _EPS
        )
        return jnp.minimum(steady_state_speed, params.max_speed)

    @override
    def _compute_obs(self, state: EnvState, params: EnvParams) -> ObsFeatures:
        """Compute the observation for a given state."""
        # Create rotation matrix to transform from world to agent frame
        c, s = jnp.cos(state.angle), jnp.sin(state.angle)
        rot = jnp.array([[c, s], [-s, c]])

        # Rotate and normalize acceleration and velocity
        acceleration = jnp.dot(rot, state.acceleration) / params.max_force
        velocity = jnp.dot(rot, state.velocity) / self._get_true_max_speed(params)
        angular_velocity = state.angular_velocity / params.max_angular_velocity

        if params.exteroception == "lidar":
            lidar = self._compute_lidar(state, params)
            return LidarObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity.reshape(1),
                lidar=lidar,
            )
        elif params.exteroception == "rgb_lidar":
            rgb_lidar = self._compute_rgb_lidar(state, params)
            return RGBLidarObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity.reshape(1),
                rgb_lidar=rgb_lidar,
            )
        elif params.exteroception == "privileged":
            privileged = self._compute_privileged(state, params)
            return PrivilegedObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity.reshape(1),
                privileged=privileged,
            )
        elif params.exteroception == "privileged_rgb_lidar":
            rgb_lidar = self._compute_rgb_lidar(state, params)
            # Normalised by the `Domain` that declares the range, and packed flat like every
            # other environment -- the hand-written `* 2 - 1` was that domain written twice.
            flat_norm_params = self.alphabet.flatten_params(
                self.alphabet.normalize(state.pred_inst_params)
            )
            return PrivilegedRGBLidarObsFeatures(
                acceleration=acceleration,
                velocity=velocity,
                angular_velocity=angular_velocity.reshape(1),
                rgb_lidar=rgb_lidar,
                flat_norm_params=flat_norm_params,
            )
        else:
            raise ValueError(f"Unknown exteroception type: {params.exteroception}")

    def _compute_lidar(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Compute per-color lidar distances with evenly spaced bins around the agent.

        Returns an array of shape (I, num_bins) with distances in world units.
        """
        pos = state.position  # (2,)
        bin_size = 2.0 * jnp.pi / params.num_lidar_bins
        heading = jnp.array([jnp.cos(state.angle), jnp.sin(state.angle)])  # (2,)

        centers = state.zone_centers  # (N*I,2)
        idxs = state.zone_idxs  # (N*I,)

        def zone_sensor_binned(zone_pos: jax.Array) -> jax.Array:
            """Compute the sensor of a single zone.

            Returns: (num_bins,)"""

            direction = zone_pos - pos  # (2,)
            dist: float = jnp.linalg.norm(direction)  # ()
            sensor = jnp.exp(-params.exp_gain * dist)
            direction = direction / (dist + _EPS)  # (2,)
            dotp = jnp.dot(heading, direction)
            cross = jnp.cross(heading, direction)
            angle = jnp.arctan2(cross, dotp) % (2.0 * jnp.pi)
            bin_idx = jnp.floor(angle / bin_size).astype(jnp.int32)
            bin_angle = bin_size * bin_idx
            bins = jnp.zeros((params.num_lidar_bins,), dtype=jnp.float32)
            alias = (angle - bin_angle) / bin_size
            bins = bins.at[bin_idx].set(sensor)
            bins = bins.at[bin_idx + 1].set(sensor * alias)
            bins = bins.at[bin_idx - 1].set(sensor * (1.0 - alias))
            return bins

        sensors = jax.vmap(zone_sensor_binned, in_axes=0)(centers)  # (N*I, num_bins)

        def compute_color_lidar(color_id: jax.Array) -> jax.Array:
            """Compute lidar for a single color."""
            mask_color = idxs == color_id  # (N*I,)
            sensors_color = jnp.where(
                mask_color[:, None], sensors, 0.0
            )  # (N*I, num_bins)
            sensors_color = jnp.max(sensors_color, axis=0)  # (num_bins,)
            return sensors_color

        color_ids = jnp.arange(len(self.propositions), dtype=jnp.int32)
        lidar = jax.vmap(compute_color_lidar)(color_ids)  # (I, num_bins)
        return lidar

    def _compute_rgb_lidar(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Computes a single lidar with RGB and intensity of the most intense zone.

        Returns: (num_bins, 5) array (r, g, b, intensity, detected)
        """
        pos = state.position
        bin_size = 2.0 * jnp.pi / params.num_lidar_bins
        heading = jnp.array([jnp.cos(state.angle), jnp.sin(state.angle)])

        centers = state.zone_centers
        # Observations read the PERCEIVED (possibly noisy) colours.
        rgbs = state.perceived_zone_rgbs

        direction = centers - pos
        dist = jnp.linalg.norm(direction, axis=1)
        intensity = jnp.exp(-params.exp_gain * dist)

        direction_norm = direction / (dist[:, None] + _EPS)
        dotp = jnp.dot(direction_norm, heading)
        cross = jnp.cross(direction_norm, heading)
        angle = jnp.arctan2(cross, dotp) % (2.0 * jnp.pi)
        bin_idx = jnp.floor(angle / bin_size).astype(jnp.int32)

        # For each bin, find the zone with max intensity
        def max_intensity_in_bin(i):
            mask = bin_idx == i
            intensities_in_bin = jnp.where(mask, intensity, -1.0)
            max_idx = jnp.argmax(intensities_in_bin)
            max_intensity = intensity[max_idx]
            rgb = rgbs[max_idx]
            # If not detected, return zeros, otherwise return the values
            detected = jnp.any(mask)
            # Normalize rgb and intensity to [-1, 1]
            normalized_rgb = rgb * 2.0 - 1.0
            normalized_intensity = max_intensity * 2.0 - 1.0
            return jnp.where(
                detected,
                jnp.concatenate(
                    [normalized_rgb, jnp.array([normalized_intensity, 1.0])]
                ),
                jnp.zeros(5),
            )

        bins = jnp.arange(params.num_lidar_bins)
        return jax.vmap(max_intensity_in_bin)(bins)

    def _compute_privileged(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Computes privileged information for each zone.

        Returns: (N*I, 6) array (r, g, b, intensity, sin(angle), cos(angle))
        """
        pos = state.position
        heading = jnp.array([jnp.cos(state.angle), jnp.sin(state.angle)])

        centers = state.zone_centers
        # Observations read the PERCEIVED (possibly noisy) colours.
        rgbs = state.perceived_zone_rgbs

        direction = centers - pos
        dist = jnp.linalg.norm(direction, axis=1)
        intensity = jnp.exp(-params.exp_gain * dist)

        direction_norm = direction / (dist[:, None] + _EPS)
        dotp = jnp.dot(direction_norm, heading)
        cross = jnp.cross(direction_norm, heading)
        angle = jnp.arctan2(cross, dotp)

        sin_angle = jnp.sin(angle)
        cos_angle = jnp.cos(angle)

        # Normalize features to [-1, 1]
        normalized_rgbs = rgbs * 2.0 - 1.0
        normalized_intensity = intensity * 2.0 - 1.0

        privileged = jnp.concatenate(
            [
                normalized_rgbs,
                normalized_intensity[:, None],
                sin_angle[:, None],
                cos_angle[:, None],
            ],
            axis=1,
        )
        # Sort rows lexicographically by columns (column 0 primary, then 1, ...)
        # jnp.lexsort expects keys with the last row being the primary key, so reverse the transposed array.
        keys = privileged.T[::-1]
        order = jnp.lexsort(keys)
        privileged = privileged[order]
        return privileged

    @override
    def compute_propositions(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Compute propositions from the PERCEIVED (possibly noisy) zone colours.

        This is the label the policy is trained and terminated on — it reads the same
        perceived colours as the observation, keeping labels and observations coherent.
        """
        return self._compute_propositions_from_rgbs(
            state, params, state.perceived_zone_rgbs
        )

    @override
    def compute_propositions_clean(
        self, state: EnvState, params: EnvParams
    ) -> jax.Array:
        """Compute propositions from the TRUE (clean) zone colours.

        Used only by the clean-shadow LDBA for the Fig-1 "noisy" ablation to score
        success against ground truth while the noisy channel drives behaviour. Reduces
        to compute_propositions when rgb_noise_sigma == 0.
        """
        return self._compute_propositions_from_rgbs(state, params, state.zone_rgbs)

    def _zone_admission(
        self, state: EnvState, rgbs: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Zone distances `(total_zones,)` and the per-predicate colour mask `(num_at, total_zones)`.

        `at(rgb)` declares only a colour, so its parameter selects zones rather than naming a place:
        the colour ball says which zones count, the geometry says how far away they are.
        """
        # The distance does not go through a `Domain`, and cannot: RGBZone's alphabet is `at(rgb)`
        # alone, so the zone geometry is not a declared domain -- only the colour is. `zone_radius`
        # is an env parameter, not a domain tolerance. Do not change this to match the line below.
        dists = jnp.linalg.norm(state.zone_centers - state.position, axis=1)

        # Selection cutoff: a tolerance ball of the `rgb` domain's `tol`, measured the domain's own
        # way, around each predicate's anchor colour. The domain's `keepout > 2 * tol` check makes
        # the balls disjoint, so a colour matches at most one predicate and a label flip is a
        # false-negative rather than a category swap. Both that check and this read go through
        # `Domain.distance`, so they use one metric.
        rgb_domain = self.alphabet.spec("at").args[0]
        rgb_dist = rgb_domain.distance(
            state.pred_inst_params.at.rgb_0[:, None, :], rgbs[None, :, :]
        )  # (num_at, total_zones)
        return dists, rgb_dist <= rgb_domain.tol

    def _compute_propositions_from_rgbs(
        self, state: EnvState, params: EnvParams, rgbs: jax.Array
    ) -> jax.Array:
        """Compute which propositions are true, using the supplied zone colours."""
        dists, admitted = self._zone_admission(state, rgbs)
        inside = dists <= params.zone_radius  # (total_zones,)
        at_true = jnp.any(jnp.logical_and(admitted, inside[None, :]), axis=1)
        return self.pack_propositions({"at": at_true})

    @override
    def compute_robustness(self, state: EnvState, params: EnvParams) -> jax.Array:
        # Perceived colours, the same channel the label reads: shaping that pointed at zones the
        # policy is not scored on would be pulling against the reward it is trained on.
        dists, admitted = self._zone_admission(state, state.perceived_zone_rgbs)
        margins = nearest_admitted_margin(
            dists[None, :], admitted, params.zone_radius
        )  # (num_at,)
        return self.pack_robustness({"at": margins})

    def get_renderer(
        self, env_params: EnvParams, **kwargs
    ) -> "BaseRenderer[ObsFeatures, ResetOptions]":
        """Returns a renderer for the environment."""
        from .renderer import Renderer

        return Renderer(env_params, alphabet=self.alphabet, **kwargs)

    @override
    def plot_trajectories(
        self,
        trajs: EnvState,
        lengths: jax.Array,
        params: EnvParams,
        **plotting_kwargs,
    ) -> None:
        """Plots trajectories of environment states.

        Args:
            trajs: Batched EnvStates of shape (num_episodes, max_length, ...)
            lengths: Array of trajectory lengths of shape (num_episodes,)
            params: Environment parameters
            plotting_kwargs: Additional keyword arguments for the plotting function
        """
        num_episodes = lengths.shape[0]
        num_cols = plotting_kwargs.get("num_cols", min(4, num_episodes))
        num_rows = plotting_kwargs.get("num_rows", math.ceil(num_episodes / num_cols))
        save = plotting_kwargs.get("save", False)

        zone_positions = trajs.zone_centers[:, 0].tolist()
        zone_rgbs = trajs.zone_rgbs[:, 0].tolist()
        paths = [trajs.position[i, : lengths[i]].tolist() for i in range(num_episodes)]
        pred_inst_params = jax.tree.map(lambda x: x[:, 0], trajs.pred_inst_params)
        pred_inst_rgbs = pred_inst_params.at.rgb_0.tolist()

        draw_trajectories(
            zone_positions,
            zone_rgbs,
            paths,
            num_cols=num_cols,
            num_rows=num_rows,
            zone_radius=params.zone_radius,
            pred_inst_rgbs=pred_inst_rgbs,
            save=save,
        )
