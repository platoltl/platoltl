"""A learned `at(rgb)` labelling function on the `rgb_lidar` observation, and its env wrapper.

The labeller reads only what the policy observes: the per-bin lidar returns and the anchor colours
the task names. It replaces `compute_propositions` in training and evaluation;
`compute_propositions_clean` stays the simulator's oracle so clean scoring is unchanged.
"""

import dataclasses
import json
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.environment import EnvTransition
from platoltl.environments.param_sampling import apply_domain_offset, draw_with_pins
from platoltl.environments.rgb_zone_env.rgb_zone_env import (
    EnvParams,
    EnvState,
    RGBZoneEnv,
)
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState

_BIN_FEATURES = 5  # (r, g, b, intensity, detected), as `_compute_rgb_lidar` emits
_IN_FEATURES = _BIN_FEATURES + 3 + 3  # bin, anchor, bin colour minus anchor
_NO_DETECTION = -1e4


class LidarLabeller(eqx.Module):
    """Logit of `at(anchor)` from one lidar frame: a shared per-bin MLP, max over detected bins."""

    mlp: eqx.nn.MLP
    width: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(self, key: jax.Array, width: int = 64, depth: int = 2):
        self.width = width
        self.depth = depth
        self.mlp = eqx.nn.MLP(_IN_FEATURES, 1, width, depth, jax.nn.relu, key=key)

    def __call__(self, rgb_lidar: jax.Array, anchors: jax.Array) -> jax.Array:
        """`(num_bins, 5)` lidar and `(K, 3)` anchors in [0, 1] -> `(K,)` logits."""
        anchor_n = anchors * 2.0 - 1.0  # the lidar's colour normalisation

        def one_anchor(a):
            feats = jnp.concatenate(
                [
                    rgb_lidar,
                    jnp.broadcast_to(a, (rgb_lidar.shape[0], 3)),
                    rgb_lidar[:, :3] - a,
                ],
                axis=-1,
            )
            per_bin = jax.vmap(self.mlp)(feats)[:, 0]
            return jnp.max(jnp.where(rgb_lidar[:, 4] > 0.0, per_bin, _NO_DETECTION))

        return jax.vmap(one_anchor)(anchor_n)


def save_labeller(path: str | Path, model: LidarLabeller, cutoff: float, meta: dict):
    """Write `<path>.eqx` (weights) and `<path>.json` (architecture, cutoff, `meta`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path.with_suffix(".eqx"), model)
    header = {"width": model.width, "depth": model.depth, "cutoff": cutoff, **meta}
    path.with_suffix(".json").write_text(json.dumps(header, indent=2))


def load_labeller(path: str | Path) -> tuple[LidarLabeller, float, dict]:
    """Read what `save_labeller` wrote: `(model, cutoff, header)`."""
    path = Path(path)
    header = json.loads(path.with_suffix(".json").read_text())
    skeleton = LidarLabeller(jax.random.key(0), header["width"], header["depth"])
    model = eqx.tree_deserialise_leaves(path.with_suffix(".eqx"), skeleton)
    return model, float(header["cutoff"]), header


def decide(probs: jax.Array, cutoff: float) -> jax.Array:
    """`(K,)` bool: the most probable anchor at or above `cutoff`, if any (`at` has cap 1)."""
    passing = probs >= cutoff
    best = jnp.argmax(jnp.where(passing, probs, -1.0))
    return passing & (jnp.arange(probs.shape[0]) == best)


class LearnedLabellerWrapper(EnvWrapper):
    """Replaces an RGBZone-family env's `at` labels with a thresholded `LidarLabeller`.

    Overrides the step's `transition.propositions` and `compute_propositions` (read by the LDBA
    wrapper at reset). Observation, reward, robustness and `compute_propositions_clean` are the
    wrapped env's. Requires `rgb_lidar` exteroception and an alphabet of `at` alone.
    """

    labeller: LidarLabeller
    cutoff: float = eqx.field(static=True)

    def __init__(self, env, labeller: LidarLabeller, cutoff: float):
        names = tuple(p.name for p in env.alphabet.predicates)
        if names != ("at",):
            raise ValueError(
                f"LearnedLabellerWrapper labels `at` alone; this env declares {names}."
            )
        super().__init__(env)
        self.labeller = labeller
        self.cutoff = cutoff

    def _label(self, rgb_lidar: jax.Array, anchors: jax.Array) -> jax.Array:
        probs = jax.nn.sigmoid(self.labeller(rgb_lidar, anchors))
        return self._env.pack_propositions({"at": decide(probs, self.cutoff)})

    @eqx.filter_jit
    def step(self, key, state, action, params) -> EnvTransition:
        transition = super().step(key, state, action, params)
        base = _base_state(transition.state)
        return transition._replace(
            propositions=self._label(
                transition.observation.features.rgb_lidar,
                base.pred_inst_params.at.rgb_0,
            )
        )

    def compute_propositions(self, state, params) -> jax.Array:
        base = _base_state(state)
        rgb_lidar = self._env.compute_obs(base, params).features.rgb_lidar
        return self._label(rgb_lidar, base.pred_inst_params.at.rgb_0)


def _base_state(state):
    return state.unwrapped() if isinstance(state, WrapperState) else state


WORLD_RULE = 3  # `PoseMix` rule index of the uniform-world pose


class PoseMix(NamedTuple):
    """Mixture weights over pose rules; normalised at use."""

    edge: float = 0.4  # uniform in a band of +-`edge_width` around a random zone's edge
    edge_tight: float = 0.1  # the same, +-`edge_tight_width`
    disc: float = (
        0.25  # uniform over a disc of `disc_radius` around a random zone centre
    )
    world: float = 0.25  # uniform over the world square
    edge_width: float = 0.05
    edge_tight_width: float = 0.01
    disc_radius: float = 1.0


class LabellerSample(NamedTuple):
    """One synthetic pose with all `num_idxs` palette colours queried as anchors."""

    rgb_lidar: jax.Array  # (num_bins, 5)
    anchors: jax.Array  # (K, 3)
    label: jax.Array  # (K,) bool, clean `at` (true zone colours)
    oracle: jax.Array  # (K,) bool, the env's own label on the perceived colours
    signed_edge: (
        jax.Array
    )  # (K,) distance to the nearest zone admitted for that anchor, minus radius
    inside_other: jax.Array  # (K,) bool, inside a zone not admitted for that anchor
    component: jax.Array  # () int, index of the `PoseMix` rule that drew the pose


class World(NamedTuple):
    """A palette and zone layout, before offsets and perception noise."""

    palette: jax.Array  # (num_idxs, 3)
    centers: jax.Array  # (N*I, 2)
    idxs: jax.Array  # (N*I,)


def draw_world(env: RGBZoneEnv, params: EnvParams, key: jax.Array) -> World:
    """A palette as `RGBZoneEnvSampler` draws it and a layout from the env's `_sample_zones`.

    Requires the alphabet to name all `num_idxs` colours (`eval.alphabet=declared`), so every
    palette colour is a queryable anchor.
    """
    if env.alphabet.count("at") != params.num_idxs:
        raise ValueError(
            f"Synthetic labeller data queries every palette colour: build the env with "
            f"count('at') == num_idxs ({params.num_idxs}), got {env.alphabet.count('at')}."
        )
    k_pal, k_zones = jax.random.split(key)
    palette = draw_with_pins(
        k_pal, env.alphabet.spec("at").args[0], params.num_idxs, what="zone colours"
    )
    centers, idxs = env._sample_zones(k_zones, params)
    return World(palette, centers, idxs)


def synthetic_sample(
    env: RGBZoneEnv,
    params: EnvParams,
    key: jax.Array,
    world: World,
    sigma: float,
    delta: float,
    mix: PoseMix = PoseMix(),
) -> LabellerSample:
    """One pose in `world`, with offset `delta` and perception noise `sigma` drawn as an episode would.

    The per-zone offset follows `RGBZoneEnvSampler` and the noise `_perceive_rgbs`; the pose
    follows `mix`, not the spawn rule, so zone interiors and edges are covered.
    """
    rgb_domain = env.alphabet.spec("at").args[0]
    k_off, k_noise, k_comp, k_zone, k_r, k_th, k_world, k_head = jax.random.split(
        key, 8
    )
    palette, centers, idxs = world
    zone_rgbs = apply_domain_offset(
        k_off, jnp.repeat(palette, params.zones_per_idx, axis=0), rgb_domain, delta
    )
    noisy_params = dataclasses.replace(params, rgb_noise_sigma=sigma)
    perceived = env._perceive_rgbs(zone_rgbs, k_noise, noisy_params)

    weights = jnp.array([mix.edge, mix.edge_tight, mix.disc, mix.world])
    component = jax.random.choice(k_comp, 4, p=weights / jnp.sum(weights))
    center = centers[jax.random.randint(k_zone, (), 0, centers.shape[0])]
    u = jax.random.uniform(k_r)
    radius = jnp.select(
        [component == 0, component == 1],
        [
            params.zone_radius + (2.0 * u - 1.0) * mix.edge_width,
            params.zone_radius + (2.0 * u - 1.0) * mix.edge_tight_width,
        ],
        mix.disc_radius * jnp.sqrt(u),
    )
    theta = jax.random.uniform(k_th, minval=-jnp.pi, maxval=jnp.pi)
    near = center + radius * jnp.array([jnp.cos(theta), jnp.sin(theta)])
    half = params.world_size / 2.0
    anywhere = jax.random.uniform(k_world, (2,), minval=-half, maxval=half)
    position = jnp.where(component == WORLD_RULE, anywhere, near)

    state = EnvState(
        position=position,
        velocity=jnp.zeros(2),
        angle=jax.random.uniform(k_head, minval=-jnp.pi, maxval=jnp.pi),
        angular_velocity=jnp.zeros(()),
        acceleration=jnp.zeros(2),
        zone_centers=centers,
        zone_idxs=idxs,
        zone_rgbs=zone_rgbs,
        perceived_zone_rgbs=perceived,
        pred_inst_params=env.alphabet.build_params(at={"rgb_0": palette}),
    )
    dists, admitted = env._zone_admission(state, zone_rgbs)
    _, admitted_perceived = env._zone_admission(state, perceived)
    inside = dists <= params.zone_radius
    return LabellerSample(
        rgb_lidar=env._compute_rgb_lidar(state, params),
        anchors=palette,
        label=jnp.any(admitted & inside[None, :], axis=1),
        oracle=jnp.any(admitted_perceived & inside[None, :], axis=1),
        signed_edge=jnp.min(jnp.where(admitted, dists[None, :], jnp.inf), axis=1)
        - params.zone_radius,
        inside_other=jnp.any(~admitted & inside[None, :], axis=1),
        component=component,
    )
