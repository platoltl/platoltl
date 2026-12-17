"""Abstract base class for all platoltl environments.

Adapted from gymnax (https://github.com/RobertTLange/gymnax/blob/main/gymnax/environments/environment.py).
"""

import dataclasses
import os
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.predicates import Alphabet, PinDependency, PredicateSpec
from platoltl.environments.spaces import Space
from platoltl.ltl.logic.assignment import Assignment

if TYPE_CHECKING:
    from platoltl.environments.renderer.renderer import BaseRenderer

# Whether `map_assignment_to_index` verifies that the assignment it was handed actually exists.
# Read once at import (like PLATOLTL_DETERMINISTIC) -- it changes traced code, so flipping it
# mid-process would not re-dispatch already-compiled functions.
#
# Defaults to ON because the bug it catches is silent and unsound, and it sits on the per-step path
# where nothing else would ever notice. `eqx.error_if` compiles to a branch plus a host callback on
# the failing branch, so it is not free; set `PLATOLTL_CHECK_ASSIGNMENTS=0` for throughput runs whose
# alphabet is already exercised by tests.
CHECK_ASSIGNMENTS = os.environ.get("PLATOLTL_CHECK_ASSIGNMENTS", "1").lower() not in (
    "0",
    "false",
)


@dataclass(frozen=True)
class EnvParams:
    """Base class for environment parameters.

    Note: changing environment parameters will require recompilation of jitted functions.
    """

    max_steps_in_episode: int
    exteroception: str
    # Truncate after this many consecutive steps without task progress; `None` is off. Read by
    # the task wrappers that track progress. `max_steps_in_episode` stays the hard cap.
    progress_timeout: int | None = dataclasses.field(default=None, kw_only=True)


# Predicate-instance parameters: the per-predicate, per-argument container `Alphabet.params_type`
# generates (`params.has.rgb_0`, `params.on.obj_0`). An alias rather than a class -- there is
# nothing to wrap, and nothing may add a second copy of routing or layout the alphabet already
# fixes. Not `Alphabet.params_type` itself: that class is generated per alphabet, so there is no
# single static type to name here.
type PredInstParams = tuple


class ResetOptions(NamedTuple):
    """What a caller asks a reset for, beyond the predicate-instance parameters it pins.

    Declared once, for every environment. Parameters are sampled before the world and injected via
    `EnvState.pred_inst_params`, so a reset needs no per-environment interval fields.

    `world_care` / `world_val` are an axis-aligned region of world-type space, one bool per bit of
    `Alphabet.world_bits` (the facts a sampled world fixes that the semantic universe leaves open):
    bit `b` is constrained iff `world_care[b]`, and then to `world_val[b]`. Only FalloutWorld
    declares a `PinDependency` today, so for the other six both are always `shape (0,)` -- present
    rather than absent so the reset path has one shape everywhere instead of a branch per
    environment.

    A region, not a type: the reset draws the type inside it (`draw_world_type`). A task is realised
    by a set of worlds, so a caller naming a type would choose arbitrarily among them, and
    `DefaultResetSampler` vmaps one options object across the N worlds of a curriculum entry, where
    a named type would make all N identical on the axis the agent conditions on. Pinning stays
    expressible: `world_care` all-ones names a single type.
    """

    world_care: jax.Array
    world_val: jax.Array


class EnvObservation[TObsFeatures: NamedTuple](eqx.Module):
    """Environment observation. Can be extended by wrappers to add additional fields."""

    features: TObsFeatures
    # bool, whether the discrete sub-action affects the environment this step; None if it always
    # does. Wrappers that rebuild the observation must carry it through unchanged.
    discrete_mask: jax.Array | None


class EnvTransition[TEnvState: eqx.Module, TObsFeatures: NamedTuple](NamedTuple):
    """Environment transition."""

    state: TEnvState
    observation: EnvObservation[TObsFeatures]
    reward: jax.Array  # shape: ()
    terminated: jax.Array  # shape: () boolean
    truncated: jax.Array  # shape: () boolean
    terminal_observation: EnvObservation[TObsFeatures]  # used if done
    # shape: (num_propositions,) int32: index in propositions / -1 for padding
    propositions: jax.Array
    info: dict[Any, Any]

    @property
    def done(self) -> jax.Array:
        """Whether the episode is done (terminated or truncated)."""
        return jnp.logical_or(self.terminated, self.truncated)


class Environment[
    TEnvState: eqx.Module,
    TResetDescriptor: eqx.Module,
    TEnvParams,
    TObsFeatures: NamedTuple,
    TResetOptions: NamedTuple,
    TObspace: Space,
](eqx.Module):
    """Abstract base class for environments.

    `TResetDescriptor` is what a reset draws and a curriculum banks; `TEnvState` is what a step
    consumes. They coincide for an environment whose state is already the cheapest description of
    itself, and `materialise` maps one to the other.
    """

    default_params: TEnvParams
    # The single declaration everything below is derived from. Built outside the environment and
    # handed in; an env must never derive its own alphabet.
    alphabet: Alphabet
    # Maps indices in obs.propositions to names
    propositions: tuple[str, ...]
    assignments_array: jax.Array  # shape: (num_assignments, num_propositions) int32

    total_param_dim: int  # total (flattened) parameter dimension

    # Physical couplings between predicate types. Declared in the env class and never in a config:
    # a YAML must not be able to declare, omit or contradict a physical fact. Empty for every
    # environment with a single kind of world.
    world_dependencies: ClassVar[tuple[PinDependency, ...]] = ()

    def __init__(self, params: TEnvParams, alphabet: Alphabet):
        self.default_params = params
        self.alphabet = alphabet
        # The bound is joint: the alphabet asks for instances, the parameters say how many the world
        # supplies. Neither object can check it alone, and it must happen before anything derives
        # shapes from the counts.
        alphabet.validate_supply(params)
        self.propositions = alphabet.propositions
        self.total_param_dim = alphabet.total_param_dim
        self.assignments_array = self._compute_assignments_array()

    @staticmethod
    @abstractmethod
    def predicate_specs(params: Any) -> tuple[PredicateSpec, ...]:
        """The predicate types this environment can express.

        Names, argument domains, `cap` (how many instances hold at one instant) and `supply` (how
        many the world can offer at all). Each is a body-plan fact: it follows from what the
        environment physically is, not from any particular task.

        Counts are absent. How many instances of a type a task names is task spec: it comes from the
        curriculum config and reaches the environment inside the `Alphabet` it is constructed with.
        An env must not supply its own counts.

        Takes `params` because domain extents are physical (`world_size`, `grid_size`); the number
        of domains and their caps never depend on them.
        """

    @classmethod
    def make_params(cls, **overrides: Any) -> Any:
        """This environment's default parameters, with `overrides` applied.

        The alphabet's domains are derived from the parameters, so the parameters must be final
        before the alphabet is built. Mutating them afterwards (`dataclasses.replace` on the way out
        of the factory) leaves the two disagreeing.
        """
        defaults = cls.default_params  # type: ignore[attr-defined]
        unknown = set(overrides) - {f.name for f in dataclasses.fields(defaults)}
        if unknown:
            raise ValueError(
                f"{cls.__name__}: unknown env parameter(s) {sorted(unknown)}. "
                f"Known: {sorted(f.name for f in dataclasses.fields(defaults))}."
            )
        return type(defaults)(**(dataclasses.asdict(defaults) | overrides))

    def draw_world_type(
        self, key: jax.Array, care: jax.Array, val: jax.Array
    ) -> jax.Array:
        """Draw a world type honouring a task's constraint: pinned bits forced, the rest free.

        `care` / `val` are the subcube a task admits (see `Alphabet.assignment_constraints`), both
        of shape `(alphabet.num_world_bits,)`. The default draw is the whole of the semantics:

            b = val | (uniform_bits & ~care)

        With no dependencies both arrays are empty, so this returns an empty vector for six of the
        seven environments; the inertness comes from the algebra, not from a guard.

        Overridable because realisability is environment-owned and no declaration language carries
        it. With two ordered radiation thresholds `theta_0 < theta_1`, `bit(loc_i, rad_1)` implies
        `bit(loc_i, rad_0)`, so half the vectors name worlds that cannot exist, and `PinDependency`
        cannot know the thresholds are ordered. An environment with that structure overrides this to
        draw a level per key, making unrealisable vectors unrepresentable rather than filtered after
        the fact.
        """
        free = jax.random.bernoulli(key, shape=jnp.shape(care))
        return val | (free & ~care)

    def world_type(self, state) -> jax.Array:  # noqa: ARG002
        """The type of the world `state` is in, `(..., alphabet.num_world_bits)` bool.

        The read half of `draw_world_type`: what the reset settled, recovered at any later step so
        the agent can mask the sequences this world cannot realise. `state` may be a wrapper state
        -- `WrapperState.__getattr__` reaches the environment's own state -- and may carry a batch,
        which is why the shape is leading-axis agnostic.

        An environment with world bits must override this, because only it knows where it put them.
        The default serves the six with none: `num_world_bits` is 0, so the empty vector is the
        answer and needs no state.
        """
        return jnp.zeros((self.alphabet.num_world_bits,), dtype=bool)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=2)
    def reset(
        self,
        key: jax.Array,
        state: TEnvState | None,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ) -> tuple[TEnvState, EnvObservation[TObsFeatures]]:
        """Performs resetting of environment.

        Dependence on state is needed for some wrappers (e.g. CurriculumWrapper).
        """
        state = self.materialise(
            self._sample_reset(key, state, params, options), params
        )
        return state, self.compute_obs(state, params)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=2)
    def sample_reset(
        self,
        key: jax.Array,
        descriptor: TResetDescriptor | None,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ) -> TResetDescriptor:
        """Draw a reset descriptor: the episode's starting world described, not built.

        `descriptor` is the partially-filled descriptor its owner has already drawn (the
        predicate-instance parameters, from a `PredInstSampler`), or None to draw everything here.

        A curriculum banks what this returns, one entry per world, so a descriptor must stay small.
        Anything derivable from it belongs in `materialise`.
        """
        return self._sample_reset(key, descriptor, params, options)

    @abstractmethod
    def _sample_reset(
        self,
        key: jax.Array,
        descriptor: TResetDescriptor | None,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ) -> TResetDescriptor:
        """Environment-specific reset descriptor draw."""
        pass

    def materialise(  # noqa: ARG002
        self, descriptor: TResetDescriptor, params: TEnvParams
    ) -> TEnvState:
        """Expand a reset descriptor into the full environment state it describes.

        Identity where an environment's state is already the cheapest description of itself, which
        is every environment whose state is plain arrays. One carrying derived simulator state
        overrides this to rebuild that state from the descriptor.

        Sits on the per-step path: `AutoResetWrapper` resets branchlessly every step, so this cost
        is paid every step and not once per episode.
        """
        return descriptor  # type: ignore[return-value]

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=2)
    def cheap_reset(
        self,
        key: jax.Array,
        state: TEnvState,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ) -> tuple[TEnvState, EnvObservation[TObsFeatures]]:
        """Performs a cheap reset of the environment given the current state.
        Since JIT requires resetting on every step, this method can be used to implement
        a faster reset to improve performance. See AutoResetWrapper for further details.
        """

        state = self._cheap_reset(key, state, params, options)
        return state, self.compute_obs(state, params)

    @abstractmethod
    def _cheap_reset(
        self,
        key: jax.Array,
        state: TEnvState,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ) -> TEnvState:
        """Environment-specific cheap reset."""
        pass

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=2)
    def step(
        self,
        key: jax.Array,
        state: TEnvState,
        action: int | float | jax.Array,
        params: TEnvParams,
    ) -> EnvTransition[TEnvState, TObsFeatures]:
        """Performs step transitions in the environment."""
        next_state, reward, terminated, info = self._step(key, state, action, params)
        obs = self.compute_obs(next_state, params)
        propositions = self.compute_propositions(next_state, params)
        transition = EnvTransition(
            state=next_state,
            observation=obs,
            reward=reward,
            terminated=terminated,
            truncated=jnp.array(False, dtype=jnp.bool),
            terminal_observation=obs,
            propositions=propositions,
            info=info,
        )
        return jax.lax.stop_gradient(transition)

    @abstractmethod
    def _step(
        self,
        key: jax.Array,
        state: TEnvState,
        action: int | float | jax.Array,
        params: TEnvParams,
    ) -> tuple[TEnvState, jax.Array, jax.Array, dict[Any, Any]]:
        """Environment-specific step transition.
        Returns: next_state, reward, terminated, info"""
        pass

    def select_state[T](self, pred: jax.Array, on_true: T, on_false: T) -> T:
        """Select between two trees that carry this environment's state, on a scalar `pred`.

        Wrappers route every state-bearing select through here: `AutoResetWrapper`'s
        reset-vs-continue, the LDBA/curriculum wrappers' epsilon-vs-real transition. The default
        serves any state of plain arrays; an environment whose state carries leaves that a
        batched `lax.cond` cannot select (MJX warp `Data`) overrides it.
        """
        return jax.lax.cond(pred, lambda: on_true, lambda: on_false)

    def traj_state(self, state: Any) -> Any:
        """The slice of `state` an evaluation trajectory records per step.

        `state` may still carry wrapper levels above this environment's own state; the hook
        reduces whatever it is handed. The default records everything. An environment whose
        state holds leaves that cannot be stacked per episode (MJX warp `Data`'s shared contact
        pool), or that are wastefully large to record, overrides it; everything rendering and
        labelling read from a recorded state must survive the reduction.
        """
        return state

    def compute_obs(
        self, state: TEnvState, params: TEnvParams
    ) -> EnvObservation[TObsFeatures]:
        """Compute the observation for a given state."""
        return EnvObservation(
            features=self._compute_obs(state, params),
            discrete_mask=self._discrete_action_mask(state, params),
        )

    @abstractmethod
    def _compute_obs(self, state: TEnvState, params: TEnvParams) -> TObsFeatures:
        """Compute the environment-specific observation for a given state."""
        pass

    def _discrete_action_mask(
        self, state: TEnvState, params: TEnvParams
    ) -> jax.Array | None:
        """Whether the discrete sub-action affects this state, as a scalar bool.

        `None`, the default, means it always does. Returning False for a state declares the
        discrete sub-action inert there, and the policy neither scores nor explores it; an
        environment must not then let that action change anything.
        """
        return None

    @abstractmethod
    def compute_propositions(self, state: TEnvState, params: TEnvParams) -> jax.Array:
        """Computes atomic propositions from environment state.

        Returns: int32 array of shape (num_propositions,) where each entry is the index
        in self.propositions (or -1 for padding)."""
        pass

    def compute_propositions_clean(
        self, state: TEnvState, params: TEnvParams
    ) -> jax.Array:
        """Computes propositions from the clean/ground-truth state.

        For most environments this is identical to compute_propositions. Environments
        with a perceived-vs-true distinction (e.g. RGBZoneEnv's perception-noise
        ablation) override this to score against ground truth via a clean-shadow
        automaton while the perceived channel drives behaviour. The default delegates
        to compute_propositions so the clean shadow is a no-op unless overridden."""
        return self.compute_propositions(state, params)

    @abstractmethod
    def compute_robustness(self, state: TEnvState, params: TEnvParams) -> jax.Array:
        """Signed margin of every proposition's label test, in alphabet order.

        The continuous readout of `compute_propositions`: `label_from_margin(g)` must equal the
        truth vector that call produces, for every reachable state. Build `g` from the same mask,
        distance and tolerance the label reads (see `platoltl.environments.robustness`) and the two
        agree structurally.

        Returns: float32 array of shape (num_propositions,), positive where the proposition holds.
        """
        pass

    def pack_propositions(self, per_predicate: Mapping[str, jax.Array]) -> jax.Array:
        """Per-predicate truth blocks -> the `(num_propositions,)` index vector, -1 padded.

        A `compute_propositions` computes one boolean block per predicate type and passes them here
        rather than concatenating and masking itself: keying by predicate name takes the proposition
        order from the alphabet, so a predicate added to `predicate_specs` cannot land in the wrong
        index range.

        `per_predicate` must name every declared predicate exactly once; a missing or unknown key is
        an error rather than an implicit all-False block. Write "this predicate is never true" as
        `jnp.zeros(n, bool)`.
        """
        mask = jnp.concatenate(self._ordered_blocks(per_predicate, "pack_propositions"))
        indices = jnp.arange(self.alphabet.num_propositions, dtype=jnp.int32)
        return jnp.sort(jnp.where(mask, indices, -1), descending=True)

    def pack_robustness(self, per_predicate: Mapping[str, jax.Array]) -> jax.Array:
        """Per-predicate margin blocks -> the `(num_propositions,)` robustness vector.

        `pack_propositions`' continuous counterpart, under the same per-predicate keying and the
        same exhaustiveness check. No sorting and no padding: entry `i` is proposition `i`'s margin,
        so the label and the margin share one index space.
        """
        blocks = self._ordered_blocks(per_predicate, "pack_robustness")
        return jnp.concatenate(blocks).astype(jnp.float32)

    def _ordered_blocks(
        self, per_predicate: Mapping[str, jax.Array], method: str
    ) -> list[jax.Array]:
        """Per-predicate blocks in alphabet order, checked for completeness and shape."""
        declared = tuple(pred.name for pred in self.alphabet.predicates)
        if set(per_predicate) != set(declared):
            raise ValueError(
                f"{type(self).__name__}.{method} expects exactly the declared predicates "
                f"{list(declared)}, got {sorted(per_predicate)}."
            )
        blocks = []
        for name in declared:
            block = per_predicate[name]
            expected = (self.alphabet.count(name),)
            if jnp.shape(block) != expected:
                raise ValueError(
                    f"{type(self).__name__}.{method}: block {name!r} has shape "
                    f"{jnp.shape(block)}, expected {expected}."
                )
            blocks.append(block)
        return blocks

    def observation_space(self, params: TEnvParams | None = None) -> TObspace:
        """Observation space of the environment."""
        if params is None:
            params = self.default_params
        return self._observation_space(params)

    @abstractmethod
    def _observation_space(self, params: TEnvParams) -> TObspace:
        pass

    def action_space(self, params: TEnvParams | None = None) -> Space:
        """Action space of the environment."""
        if params is None:
            params = self.default_params
        return self._action_space(params)

    @abstractmethod
    def _action_space(self, params: TEnvParams) -> Space:
        pass

    def map_assignment_to_index(self, assignment: jax.Array) -> jax.Array:
        """Maps a proposition assignment to an index in the assignments array.

        Args:
            assignment: jax.Array of shape (num_propositions,) int32

        Returns:
            jax.Array of shape () int32: index in assignments array

        The failure this guards is silent. ``argmax`` over exact row matches returns 0 when nothing
        matches, and row 0 is the empty assignment, so an assignment the environment can emit but
        the alphabet omits reads as "nothing holds" and the automaton never advances. An assignment
        set that is too broad only costs memory; too narrow is unsound.
        """
        # (num_assignments,)
        assignment = jnp.sort(assignment, descending=True)
        matches = jnp.all(self.assignments_array == assignment, axis=1)
        index = jnp.argmax(matches)  # () int32
        if CHECK_ASSIGNMENTS:
            index = eqx.error_if(
                index,
                jnp.logical_not(jnp.any(matches)),
                f"{self.name}: computed an assignment that is not in the environment's assignment "
                "set. The alphabet under-approximates what the environment can emit, which would "
                "otherwise be silently read as the empty assignment. Widen the predicate caps.",
            )
        return index

    def _compute_assignments_array(self) -> jax.Array:
        """Returns the possible assignments in the environment in array form.

        Returns:
            jax.Array of shape (num_assignments, num_propositions) int32
        """
        assignments = -jnp.ones(
            (len(self.assignments), len(self.propositions)), dtype=jnp.int32
        )
        for i, assignment in enumerate(self.assignments):
            prop_indices = sorted(
                [self.propositions.index(p) for p in assignment], reverse=True
            )
            # padding
            prop_indices += [-1] * (len(self.propositions) - len(prop_indices))
            prop_indices = jnp.array(prop_indices, dtype=jnp.int32)
            assignments = assignments.at[i, :].set(prop_indices)
        return assignments

    @property
    def assignments(self) -> tuple[Assignment, ...]:
        """The possible assignments, derived from the alphabet.

        Not overridden per environment: the free product over per-predicate capacities is the one
        derivation.
        """
        return self.alphabet.assignments

    @property
    def name(self) -> str:
        """Environment name."""
        return type(self).__name__

    def unwrapped(self, state: Any) -> TEnvState:
        """Returns the unwrapped environment state."""
        return state

    @abstractmethod
    def get_renderer(
        self, params: TEnvParams, **kwargs
    ) -> "BaseRenderer[TObsFeatures, TResetOptions]":
        """Returns a renderer for the environment."""
        pass

    def plot_trajectories(
        self,
        trajs: TEnvState,
        lengths: jax.Array,
        params: TEnvParams,
        **plotting_kwargs,
    ) -> None:
        """Plots trajectories of environment states.

        Args:
            trajs: Batched EnvStates of shape (num_episodes, max_length, ...)
            lengths: Trajectory lengths (num_episodes,) int32
            params: Environment parameters
            plotting_kwargs: Additional keyword arguments for the plotting function
        """
        raise NotImplementedError(
            f"plot_trajectories not implemented for {self.name} environment."
        )
