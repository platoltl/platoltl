"""An implementation of the FalloutWorld environment.

The environment consists of a 2D grid world with a radiation field. The agent must
navigate the grid, as specified by LTL formulas, to visit target coordinates in a
certain order while avoiding specified radiation levels.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments import environment, spaces
from platoltl.environments.environment import ResetOptions
from platoltl.environments.fallout_world import radiation
from platoltl.environments.fallout_world.plotter import draw_trajectories
from platoltl.environments.param_sampling import sample_separated_uniform
from platoltl.environments.predicates import (
    Alphabet,
    Domain,
    Metric,
    PinDependency,
    PredicateSpec,
)
from platoltl.environments.robustness import nearest_admitted_margin, tolerance_margin

if TYPE_CHECKING:
    from platoltl.environments.renderer.renderer import BaseRenderer


@dataclass(frozen=True)
class EnvParams(environment.EnvParams):
    grid_size: int
    # --- radiation field generation ---
    # The band radiation thresholds are drawn from. Declared here rather than in the sampler
    # because it is the `thr` domain's extent -- `predicate_specs` reads these two fields, so the
    # range a threshold is drawn from and the range the model normalises it by are one number.
    threshold_min: float
    threshold_max: float
    # How far a forced cell clears its threshold. The one slack in the construction: it is what
    # makes "above" and "below" survive the smooth blending of overlapping mesas.
    margin: float
    # Ambient mesas, and the sub-threshold decoys that stop "is there a blob here" from answering
    # "is it hot". Both are fixed-size batches with per-element activation, not variable counts.
    max_blobs: int
    max_decoys: int
    blob_prob: float
    blob_size_min: float  # semi-major axis, in cells
    blob_size_max: float
    blob_aspect_min: float  # semi-major / semi-minor
    blob_aspect_max: float
    blob_plateau_min: float  # fraction of the ellipse that is flat top
    blob_plateau_max: float
    # Corrective kernels are drawn from a subrange of the ambient sizes, so a correction is not
    # visibly smaller than the blobs it hides among, and capped below the separation floor
    # (`coord`'s keepout, 5.0) so a kernel can never reach a neighbouring location.
    kernel_size_min: float
    kernel_size_max: float
    # Half the carved trough's flat width. The erosion radius protecting an above-threshold
    # location is derived from this (`2 *`) and must not become a parameter of its own.
    trough_half_width: float
    # Bounded retry before the generator gives up and raises. Reached only when the drawn locations
    # are geometrically unroutable, which is why it is small.
    max_reset_attempts: int
    # Half-width of the agent-centred crop under `topdown_ego` exteroception, in cells. Ignored by
    # `topdown`. The crop spans `2 * ego_radius + 1` cells per side.
    ego_radius: int


class EnvState(eqx.Module):
    position: jax.Array  # shape: (2,) (row, col)
    radiation: jax.Array  # shape: (G, G, 1) radiation level at each grid cell
    # shape: (num_world_bits,) bool -- which of this episode's locations are hot. Kept because
    # the field alone does not answer it: recovering it would mean re-reading `radiation` at each
    # location and re-comparing against each threshold, which is the derivation `sample_field`
    # already did. Read at every step by the sequence mask (`Alphabet.assignment_constraints`).
    world_type: jax.Array
    # Predicate instances
    pred_inst_params: tuple


class ObsFeatures(NamedTuple):
    # shape: (G, G, 2) agent pos and radiation level at each grid cell, both in world frame
    features: jax.Array


class TopdownEgoObsFeatures(NamedTuple):
    # shape: (G, G, 2) agent pos and radiation level at each grid cell, both in world frame
    features: jax.Array
    # shape: (2R+1, 2R+1, 2) radiation level and in-bounds mask, in the agent's frame. Carries no
    # agent channel: the agent is at the centre by construction. The world frame cannot express an
    # offset, so a cell's radiation reaches the policy indexed by its position relative to the
    # agent only here.
    ego: jax.Array


class TopdownEgoObsSpace(spaces.Struct):
    features: spaces.Box
    ego: spaces.Box
    shape: "TopdownEgoObsSpace.Shape"

    class Shape(eqx.Module):
        features: tuple[int, ...]
        ego: tuple[int, ...]

    def __init__(self, **kwargs):
        shapes = jax.tree.map(
            lambda s: s.shape, kwargs, is_leaf=lambda x: isinstance(x, spaces.Space)
        )
        self.shape = TopdownEgoObsSpace.Shape(**shapes)

        for k, v in kwargs.items():
            object.__setattr__(self, k, v)


class FalloutWorld(
    environment.Environment[
        EnvState,
        EnvState,
        EnvParams,
        ObsFeatures | TopdownEgoObsFeatures,
        ResetOptions,
        spaces.Box | TopdownEgoObsSpace,
    ]
):
    default_params = EnvParams(
        max_steps_in_episode=500,
        exteroception="topdown",  # topdown, topdown_ego
        grid_size=21,
        ego_radius=4,
        # The band the shipped curricula draw thresholds from: the enumerated grids span
        # 0.2..0.8 and the "continuous" ones spelled the same span as offset 0.5 / interval 0.6.
        # It lives here now, once, and the grid configs are checked against it rather than
        # restating it.
        threshold_min=0.2,
        threshold_max=0.8,
        margin=0.05,
        max_blobs=10,
        max_decoys=10,
        blob_prob=0.7,
        blob_size_min=2.5,
        blob_size_max=6.0,
        blob_aspect_min=1.0,
        blob_aspect_max=3.0,
        blob_plateau_min=0.3,
        blob_plateau_max=0.7,
        kernel_size_min=2.5,
        kernel_size_max=3.5,
        trough_half_width=1.0,
        max_reset_attempts=8,
    )
    # The one environment with a physical coupling between predicate types: radiation is a field
    # over the grid and the agent has a single position, so at a cell where `loc_i` holds the
    # radiation has whatever single value that cell carries. `{loc_i}` and `{loc_i, rad}` are
    # therefore not both achievable in one sampled world, even though both are in the semantic
    # universe -- which is what world types refine. Declared over predicate NAMES and in
    # the class, never in a config: a YAML must not be able to declare, omit or contradict a
    # physical fact, and a proposition literal would bake a location count into a class body.
    world_dependencies = (PinDependency(keys=("loc",), determined=("rad",)),)
    # numpy (not jnp): a class-body jnp.array would run a GPU device transfer at
    # import time, force-initialising JAX's GPU backend and (with preallocate=true)
    # grabbing the whole memory slab the moment `platoltl` is imported. Kept as a
    # host constant and converted with jnp.asarray at the use site (folds into the
    # jit trace).
    _index_to_action = np.array(
        [[0, 1], [1, 0], [0, -1], [-1, 0], [0, 0]], dtype=np.int32
    )  # right, down, left, up, stay

    def __init__(self, params: EnvParams, alphabet: Alphabet):
        # The grid is centred on a cell, so an even size has no centre. Checked here rather than in
        # `EnvParams` because it is a constraint the environment imposes, not a property of the
        # dataclass.
        if params.grid_size % 2 == 0:
            raise ValueError("grid_size must be odd.")
        super().__init__(params, alphabet)

    @staticmethod
    @override
    def predicate_specs(params: EnvParams) -> tuple[PredicateSpec, ...]:
        """Two predicates: ``rad(threshold)`` — over that radiation level — and ``loc(x, y)``.

        ``rad`` is real but singular (``supply=1``): the radiation field exists in a goal-less
        world, and there is exactly one threshold to have exceeded. ``loc`` is artificial
        (``supply=None``) — a location is a way of naming a cell, not an object sitting in one.

        The derived assignment set is the free product, so ``rad_0 & loc_i`` is in it. That is the
        correct semantic universe — the environment really can be at a location *and* over the
        threshold — and it is achievable in exactly the worlds whose ``(loc_i, rad_0)`` bit is set.
        Which worlds those are is a *world type*, not an alphabet question.

        ``thr``'s extent is the band thresholds are drawn from, not the ``[0, 1]`` the field ranges
        over. One declaration serves the draw and the normaliser; a wider declaration here would
        make the model normalise by a width no parameter spans.

        Both domains take ``tol=0``, for unrelated reasons. ``thr`` is not a ball: ``rad(t)`` is
        ``radiation >= t``, a half-space, so there is no tolerance to relax and no second instance
        to separate from (``supply=1``, hence ``keepout=None``). ``coord`` is a ball, but over the
        integer grid, where being in the cell is exact.

        ``coord`` is integral: its values are cells, so every draw lands on one and the enforced
        separation is the realised separation. The field generator budgets against that number, so
        the reset must not truncate a continuous draw instead.

        The keepout of 7.0 is chosen so the reachability carving of the radiation field almost never
        strands a below-threshold location behind the exclusion discs of above-threshold ones.
        It is a Manhattan separation, and what
        the carving budgets against is the Euclidean clearance it implies: on the integer lattice the
        tightest pair at Manhattan 7 is (4, 3), so the Euclidean floor is 5.0.
        """
        threshold = Domain(
            "thr",
            dim=1,
            low=params.threshold_min,
            high=params.threshold_max,
            tol=0.0,
            # The band is already the band: [threshold_min, threshold_max] is a declared range of
            # interesting thresholds, not a world with edges, so there is nothing to stand off from.
            margin=0.0,
        )
        cell = Domain(
            "coord",
            dim=2,
            low=0.0,
            high=float(params.grid_size - 1),
            tol=0.0,
            # The grid is the world here -- every cell is somewhere the agent can stand, and the
            # outer ring is no harder to reach than the middle. A margin would delete cells rather
            # than keep clear of a wall.
            margin=0.0,
            keepout=7.0,
            integral=True,
            # Moves are axis-aligned single steps, so the Manhattan distance between two cells is
            # the number of actions between them. Euclidean would understate a diagonal by up to
            # sqrt(2), pricing separation and robustness differently from how the agent pays.
            metric=Metric.MANHATTAN,
        )
        return (
            PredicateSpec("rad", (threshold,), cap=1, supply=1),
            PredicateSpec("loc", (cell,), cap=1),
        )

    @override
    def _observation_space(self, params: EnvParams) -> spaces.Box | TopdownEgoObsSpace:
        topdown = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(params.grid_size, params.grid_size, 2),
            dtype=jnp.float32,
        )
        if params.exteroception == "topdown":
            return topdown
        if params.exteroception == "topdown_ego":
            side = 2 * params.ego_radius + 1
            return TopdownEgoObsSpace(
                features=topdown,
                ego=spaces.Box(
                    low=0.0, high=1.0, shape=(side, side, 2), dtype=jnp.float32
                ),
            )
        raise ValueError(
            f"Unknown exteroception: {params.exteroception}. Expected 'topdown' or 'topdown_ego'."
        )

    @override
    def _action_space(self, params: EnvParams) -> spaces.Space:
        return spaces.Discrete(n=5)

    # --- layout the world generator and the labeller must agree on -----------------------------

    @property
    def _bit_layout(self) -> tuple[np.ndarray, np.ndarray]:
        """Per world-type bit: which location it is about, and which threshold.

        Read off ``Alphabet.world_bits`` rather than reconstructed as ``i * n_rad + j``: the
        alphabet owns the bit layout, and a local reconstruction would agree only for as long as
        ``rad`` had a single instance.
        """
        bits = self.alphabet.world_bits
        return (
            np.array(
                [self.alphabet.instance_index(k) for k, _ in bits], dtype=np.int32
            ),
            np.array(
                [self.alphabet.instance_index(d) for _, d in bits], dtype=np.int32
            ),
        )

    @override
    def world_type(self, state) -> jax.Array:
        """The bits the reset drew, carried on the state rather than re-read off the field."""
        return state.world_type

    @staticmethod
    def _cells(pred_inst_params) -> jax.Array:
        """The integer cells the location parameters name.

        A cast, not a truncation: ``coord`` is an integral domain, so a location parameter is
        already integer-valued and this only changes its dtype. It stays a single named helper
        because the generator places mesas at these cells and the labeller compares the agent's
        position against them, and those two must index the same way.

        It is stored as `float32` rather than `int32` because the parameters are one pytree the
        model reads, and an integer leaf would make it mixed-dtype for the sake of a field whose
        values happen to be whole numbers.
        """
        return pred_inst_params.loc.coord_0.astype(jnp.int32)

    @override
    def _sample_reset(
        self,
        key: jax.Array,
        state: EnvState | None,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        """Draw parameters, a spawn and a radiation field realising the requested world type.

        The retry wraps the whole body, not the field alone. Stranding -- a below-threshold
        location walled off by above-threshold ones -- is a property of where the locations landed,
        so redrawing the field cannot fix it. `_sample_reset` also cannot redraw pinned locations:
        `DefaultResetSampler` vmaps this over keys with the partial state held constant, so every
        world in a curriculum entry shares one set of parameters. Wrapping the body means the free
        case redraws everything and the pinned case redraws the spawn and the field, through one
        loop with no branch; both help, since the ambient draw decides which locations need carving
        and the spawn decides which pocket it starts in.

        Cost lands at precompute: training indexes a bank of stored states and never calls `reset`.
        """
        # No options means nothing constrains the world, so every bit is free -- an empty
        # `care`/`val` is the same call the six unpinned environments make. One draw, one path:
        # the constrained case differs only in which bits `care` has already spoken for.
        empty = jnp.zeros((self.alphabet.num_world_bits,), dtype=bool)
        care, val = (
            (empty, empty)
            if options is None
            else (options.world_care, options.world_val)
        )
        key, key_type = jax.random.split(key)
        world_type = self.draw_world_type(key_type, care, val)

        pinned = getattr(state, "pred_inst_params", None) if state is not None else None
        bit_loc, bit_threshold = self._bit_layout

        def attempt(carry):
            key, _, _, _, _, attempts = carry
            key, key_params, key_spawn, key_field = jax.random.split(key, 4)
            pred_inst_params = (
                pinned
                if pinned is not None
                else self._sample_pred_inst_params(key_params)
            )
            cells = self._cells(pred_inst_params)
            spawn = self._sample_spawn(key_spawn, pred_inst_params)
            field, ok = radiation.sample_field(
                key_field,
                params,
                cells,
                spawn,
                pred_inst_params.rad.thr_0[:, 0],
                bit_loc,
                bit_threshold,
                world_type,
            )
            return (key, pred_inst_params, spawn, field, ok, attempts + 1)

        init = attempt(
            (
                key,
                pinned if pinned is not None else self._sample_pred_inst_params(key),
                jnp.zeros((2,), jnp.int32),
                jnp.zeros((params.grid_size, params.grid_size), jnp.float32),
                jnp.zeros((), bool),
                jnp.int32(0),
            )
        )
        _, pred_inst_params, spawn, field, ok, attempts = jax.lax.while_loop(
            lambda c: ~c[4] & (c[5] < params.max_reset_attempts), attempt, init
        )
        field = eqx.error_if(
            field,
            ~ok,
            "FalloutWorld could not build a world of the requested type after "
            f"{params.max_reset_attempts} attempts. The usual cause is a set of locations that "
            "geometrically cannot be routed -- a below-threshold location enclosed by the "
            "protection discs of above-threshold ones. Raise `coord`'s keepout, lower the "
            "location count, or shrink `trough_half_width` (which shrinks the derived erosion).",
        )
        return EnvState(
            position=spawn,
            radiation=field[..., None],
            world_type=world_type,
            pred_inst_params=pred_inst_params,
        )

    def _sample_pred_inst_params(self, key: jax.Array) -> tuple:
        """Draw the radiation thresholds and the location cells.

        Over the environment's own alphabet, so both draws span their whole domain: this is the
        sampler-less `env.reset(key)` path, and nothing here should inherit a curriculum's held-out
        half of the cells. ``coord`` is integral, so the location draw lands on the lattice and the
        keepout it is given is the keepout the field generator gets -- see `predicate_specs`.
        """
        key_rad, key_loc = jax.random.split(key)
        thresholds = sample_separated_uniform(
            key_rad,
            self.alphabet.spec("rad").args[0],
            self.alphabet.count("rad"),
            what="radiation thresholds",
        )
        cells = sample_separated_uniform(
            key_loc,
            self.alphabet.spec("loc").args[0],
            self.alphabet.count("loc"),
            what="location cells",
        )
        return self.alphabet.build_params(
            rad={"thr_0": thresholds},
            loc={"coord_0": cells},
        )

    def _sample_spawn(self, key: jax.Array, pred_inst_params) -> jax.Array:
        """Draw the agent's spawn cell, separated from every location by the same keepout.

        Sharing the locations' keepout is deliberate: the spawn is forced *cold*, so it takes a
        subtractive kernel exactly like a below-threshold location, and a kernel that could reach a
        location's cell would undo that location's bit.
        """
        domain = self.alphabet.spec("loc").args[0]
        spawn = sample_separated_uniform(
            key,
            domain,
            1,
            fixed=pred_inst_params.loc.coord_0,
            what="agent spawn cell",
        )
        return spawn[0].astype(jnp.int32)

    @override
    def _cheap_reset(
        self,
        key: jax.Array,
        state: EnvState,
        params: EnvParams,
        options: ResetOptions | None = None,
    ) -> EnvState:
        raise NotImplementedError("Cheap reset is not implemented for FalloutWorld.")

    @override
    def _step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
        params: EnvParams,
    ) -> tuple[EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        pos = state.position + jnp.asarray(self._index_to_action)[action]  # (2,)
        pos = jnp.clip(pos, 0, params.grid_size - 1)  # no wrap around
        next_state = EnvState(
            position=pos,
            radiation=state.radiation,
            world_type=state.world_type,
            pred_inst_params=state.pred_inst_params,
        )
        return (
            next_state,
            jnp.zeros((), dtype=jnp.float32),
            jnp.zeros((), dtype=jnp.bool),
            {},
        )

    @override
    def _compute_obs(
        self, state: EnvState, params: EnvParams
    ) -> ObsFeatures | TopdownEgoObsFeatures:
        """Compute the observation: a one-hot agent channel and the radiation field, both world-frame.

        Under ``topdown_ego`` an agent-centred crop of the field is carried alongside, in the
        agent's frame.
        """
        agent_channel = jnp.zeros(
            (params.grid_size, params.grid_size, 1), dtype=jnp.float32
        )
        agent_channel = agent_channel.at[state.position[0], state.position[1], 0].set(
            1.0
        )
        obs = jnp.concatenate([agent_channel, state.radiation], axis=-1)
        if params.exteroception == "topdown":
            return ObsFeatures(features=obs)
        if params.exteroception == "topdown_ego":
            return TopdownEgoObsFeatures(
                features=obs,
                ego=self._ego_crop(state.position, state.radiation, params),
            )
        raise ValueError(
            f"Unknown exteroception: {params.exteroception}. Expected 'topdown' or 'topdown_ego'."
        )

    @staticmethod
    def _ego_crop(
        position: jax.Array, radiation: jax.Array, params: EnvParams
    ) -> jax.Array:
        """The (2R+1, 2R+1, 2) agent-centred crop: radiation, and an in-bounds mask.

        Off-grid cells read as radiation 0.0 with mask 0.0. The mask is a separate channel rather
        than a sentinel radiation value because 0.0 is a legal field level and a high sentinel
        would be indistinguishable from a hazard at some threshold. It states reachability in the
        agent's frame, which the world frame can only supply through the agent's absolute position.
        """
        r = params.ego_radius
        pad = ((r, r), (r, r), (0, 0))
        field = jnp.pad(radiation, pad)
        in_bounds = jnp.pad(jnp.ones_like(radiation), pad)
        # `position` indexes the unpadded grid, which is where the padded window of side 2R+1
        # starting at `position` is centred.
        size = (2 * r + 1, 2 * r + 1, 1)
        start = (position[0], position[1], 0)
        return jnp.concatenate(
            [
                jax.lax.dynamic_slice(field, start, size),
                jax.lax.dynamic_slice(in_bounds, start, size),
            ],
            axis=-1,
        )

    @override
    def compute_propositions(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Which propositions hold at the agent's current cell.

        ``>=``, not ``>``. The generator forces a location's cell to satisfy ``field >= threshold``
        for a set bit, so a strict comparison would disagree with the construction at the boundary
        the margin holds.
        """
        level = state.radiation[state.position[0], state.position[1], 0]
        rad_true = level >= state.pred_inst_params.rad.thr_0[:, 0]
        loc_true = jnp.all(
            state.position == self._cells(state.pred_inst_params), axis=1
        )

        return self.pack_propositions({"rad": rad_true, "loc": loc_true})

    @override
    def compute_robustness(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Margins in steps: how many moves short of satisfying each proposition the agent is.

        ``coord`` has no tolerance, so both margins come out in its own units, which the Manhattan
        metric makes the number of actions between two cells. ``rad(thr)`` names no place, so its
        parameter selects the cells whose field clears the threshold and the margin is the walk to
        the nearest of them -- zero, hence satisfied, on any cell that already clears it.
        """
        coord = self.alphabet.spec("loc").args[0]
        pos = state.position.astype(jnp.float32)

        loc_margins = tolerance_margin(
            coord.distance(
                self._cells(state.pred_inst_params).astype(jnp.float32), pos
            ),
            coord.tol,
        )

        grid = jnp.stack(
            jnp.meshgrid(
                jnp.arange(params.grid_size, dtype=jnp.float32),
                jnp.arange(params.grid_size, dtype=jnp.float32),
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 2)  # (grid_size ** 2, 2)
        hot = (
            state.radiation[..., 0].reshape(1, -1)
            >= state.pred_inst_params.rad.thr_0[:, :1]
        )  # (num_rad, grid_size ** 2)
        rad_margins = nearest_admitted_margin(
            coord.distance(grid, pos)[None, :],
            hot,
            coord.tol,
            # One step beyond the widest walk on the grid, so a threshold no cell clears cannot be
            # mistaken for the far corner.
            empty=-2.0 * (params.grid_size - 1) - 1.0,
        )

        return self.pack_robustness({"rad": rad_margins, "loc": loc_margins})

    @override
    def get_renderer(
        self, env_params: EnvParams, **kwargs
    ) -> "BaseRenderer[ObsFeatures, ResetOptions]":
        """Returns a renderer for the environment."""
        from .renderer import FalloutWorldRenderer

        return FalloutWorldRenderer(
            title="FalloutWorld",
            alphabet=self.alphabet,
            screen_size=600,
            grid_size=env_params.grid_size,
        )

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
        radiation_grids = np.array(trajs.radiation[:, 0])
        paths = [
            trajs.position[i, : lengths[i] + 1].tolist()
            for i in range(lengths.shape[0])
        ]
        cells = np.array(self._cells(trajs.pred_inst_params)[:, 0])
        thresholds = np.array(trajs.pred_inst_params.rad.thr_0[:, 0])

        draw_trajectories(
            radiation_grids,
            paths,
            list(cells),
            list(thresholds),
            params.grid_size,
            **plotting_kwargs,
        )
