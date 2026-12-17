from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tqdm.auto import tqdm

from platoltl.alg.common.samplers.goal import Goal, GoalSampler
from platoltl.alg.common.samplers.pred_inst_sampler import PredInstSampler
from platoltl.alg.common.samplers.reset_sampler import ResetSampler
from platoltl.environments.environment import EnvParams, ResetOptions
from platoltl.utils import eqx_utils


class PredInstCurriculumStage[TResetDescriptor: eqx.Module](eqx.Module):
    threshold: float

    def __init__(self, threshold: float | None):
        if threshold is None:
            threshold = jnp.inf
        self.threshold = threshold

    @abstractmethod
    def sample(self, key: jax.Array) -> tuple[Goal, TResetDescriptor]:
        pass


class PredInstRandomCurriculumStage[
    TResetDescriptor: eqx.Module,
    TEnvParams: EnvParams,
    TResetOptions: NamedTuple,
](PredInstCurriculumStage[TResetDescriptor]):
    """A curriculum stage for environments that use predicate instances.

    Sampling runs goal -> parameters -> world -> reset, in that order, because the authority
    gradient runs the same way: the task spec constrains the instance parameters, the parameters
    constrain how the world is composed, and only what nothing pins is free.

    The old order sampled a world configuration *first* and read the parameters back out of it,
    which could not express the constraint that makes any of this work -- a task naming
    `at(1.0, 0.0, 0.0)` needs the sampled world to actually contain a red object, or it is
    trivially impossible. Inverting it also removed a whole layer: the `ConfigSampler` that stood
    between the two was, for every environment in the tree, the predicate-instance sampler wearing
    a different hat, laundered through `*_limits` intervals that were degenerate at every
    construction site.

    The goal is sampled before the parameters but constrains them rather than depending on them,
    so there is no circularity: it never read the world configuration either.
    """

    goal_sampler: GoalSampler
    pred_inst_sampler: PredInstSampler
    reset_sampler: ResetSampler[TResetDescriptor, TEnvParams, TResetOptions]

    def __init__(
        self,
        goal_sampler: GoalSampler,
        pred_inst_sampler: PredInstSampler,
        reset_sampler: ResetSampler[TResetDescriptor, TEnvParams, TResetOptions],
        threshold: float | None,
    ):
        super().__init__(threshold)
        self.goal_sampler = goal_sampler
        self.pred_inst_sampler = pred_inst_sampler
        self.reset_sampler = reset_sampler

    def sample(self, key: jax.Array) -> tuple[Goal, TResetDescriptor]:
        """Sample a goal, the instance parameters realising it, and worlds honouring those."""
        # This function is not JIT-compatible due to Python objects in goal sampling
        # It's intended to be used for precomputation.
        key_graph, key_pred_inst, key_reset, key_type = jax.random.split(key, 4)

        # 1. Sample a goal. `fixed` is the seam for parameters the goal names concretely; nothing
        #    extracts those from a formula yet, so it is empty and every parameter is free.
        goal = self.goal_sampler.sample(key_graph)

        # 2. Sample the instance parameters, and a world composed to honour them.
        partial_env_state, pred_inst_params = self.pred_inst_sampler.sample(
            key_pred_inst
        )

        # The goal carries the raw parameters; a backbone normalises them only under
        # `normalize_goal_params`.
        goal = eqx.tree_at(
            lambda g: g.pred_inst_params,
            goal,
            pred_inst_params,
            is_leaf=lambda x: x is None,
        )

        # 3. Ask the goal which worlds can realise it. FORMULA -> CONSTRAINT -> TYPE: the formula
        #    is already fixed, so the constraint is read off it and the type is drawn inside it.
        #    Drawing a type first and rejecting formulas that clash accepts at `2 ** -k` for a
        #    k-location chain. Inert with no world bits -- the cube is empty, not skipped.
        alphabet = self.reset_sampler.env.alphabet
        care, val = goal.world_subcube(
            alphabet, np.random.default_rng(np.asarray(jax.random.key_data(key_type)))
        )

        # 4. Fan out to a collection of full environment states. This vmaps over keys only, so the
        #    parameters and any world composition that must honour them are shared across the N
        #    worlds; what nothing pins varies per world -- spawn positions, and the world type
        #    itself within the cube, which the reset draws per key.
        env_states = self.reset_sampler.sample(
            key_reset, partial_env_state, ResetOptions(world_care=care, world_val=val)
        )

        return goal, env_states


class PredInstMultiRandomStage[
    TResetDescriptor: eqx.Module,
    TEnvParams: EnvParams,
    TResetOptions: NamedTuple,
](PredInstCurriculumStage[TResetDescriptor]):
    """A combination of multiple PredInstRandomCurriculumStages with associated sampling probabilities."""

    stages: list[
        PredInstRandomCurriculumStage[TResetDescriptor, TEnvParams, TResetOptions]
    ]
    probs: jax.Array  # shape: (num_stages,)

    def __init__(
        self,
        stages: list[
            PredInstRandomCurriculumStage[TResetDescriptor, TEnvParams, TResetOptions]
        ],
        probs: list[float],
        threshold: float | None,
    ):
        super().__init__(threshold)
        self.stages = stages
        self.probs = jnp.array(probs, dtype=jnp.float32) / jnp.sum(
            jnp.array(probs, dtype=jnp.float32)
        )

    def sample(self, key: jax.Array) -> tuple[Goal, TResetDescriptor]:
        """Sample from one of the internal stages according to the probability distribution."""
        key_cat, key_sample = jax.random.split(key)

        # 1. Choose which stage to sample from
        stage_idx = jax.random.categorical(key_cat, jnp.log(self.probs))

        # 2. Sample from the chosen stage.
        # Use lax.switch for JIT-compatibility, but handle non-JIT (e.g., precomputation)
        # by checking if stage_idx is a concrete value.
        if isinstance(stage_idx, jax.Array) and stage_idx.shape == ():
            # This branch is taken during precomputation (non-JIT context)
            return self.stages[int(stage_idx)].sample(key_sample)
        else:
            # This branch is taken during training (JIT context)
            branches = [lambda k, s=s: s.sample(k) for s in self.stages]
            return jax.lax.switch(stage_idx, branches, key_sample)


class PredInstPrecomputedStage[TResetDescriptor: eqx.Module](
    PredInstCurriculumStage[TResetDescriptor]
):
    """A curriculum stage that precomputes, saves, and loads its samples."""

    samples: tuple[Goal, TResetDescriptor]
    num_samples: int

    def __init__(
        self,
        source_stage: PredInstCurriculumStage[TResetDescriptor],
        key: jax.Array,
        num_samples: int,
        path: Path | str | None = None,
        force_resample: bool = False,
        save_samples: bool = False,
    ):
        super().__init__(source_stage.threshold)
        self.num_samples = num_samples
        path_obj = Path(path) if path is not None else None

        if path_obj is not None and path_obj.exists() and not force_resample:
            print(f"Loading precomputed stage from {path}")
            # 1. Create a template with the correct structure and types by sampling once.
            template_key, _ = jax.random.split(key)
            single_sample_template = source_stage.sample(template_key)

            # 2. Create a batched template for loading the full dataset.
            batched_template = jax.tree.map(
                lambda x: jnp.zeros((num_samples,) + x.shape, dtype=x.dtype),
                single_sample_template,
            )

            # 3. Load the data using the batched template.
            self.samples = eqx_utils.load(path_obj, batched_template)
        else:
            keys = jax.random.split(key, num_samples)
            samples_list = [
                source_stage.sample(k) for k in tqdm(keys, desc="Precomputing samples")
            ]
            # Manually batch samples into a single pytree
            self.samples = jax.tree.map(lambda *x: jnp.stack(x), *samples_list)
            if save_samples and path_obj is not None:
                print(f"Saving precomputed samples to {path}")
                path_obj.parent.mkdir(parents=True, exist_ok=True)
                eqx_utils.save(path_obj, self.samples)

    @override
    @eqx.filter_jit
    def sample(self, key: jax.Array) -> tuple[Goal, TResetDescriptor]:
        """Randomly select one of the precomputed samples."""
        index = jax.random.randint(key, (), 0, self.num_samples)
        return jax.tree.map(lambda x: x[index], self.samples)


class PredInstCurriculum[TResetDescriptor: eqx.Module](eqx.Module):
    """A curriculum consisting of multiple stages."""

    stages: tuple[PredInstCurriculumStage[TResetDescriptor], ...]

    def __init__(self, stages: Sequence[PredInstCurriculumStage[TResetDescriptor]]):
        self.stages = tuple(stages)

    @eqx.filter_jit
    def sample(
        self, stage_idx: jax.Array, key: jax.Array
    ) -> tuple[Goal, TResetDescriptor]:
        """Sample from a specific stage in the curriculum."""
        branches = [lambda k, s=s: s.sample(k) for s in self.stages]
        return jax.lax.switch(stage_idx, branches, key)

    @eqx.filter_jit
    def threshold(self, stage_idx: jax.Array) -> jax.Array:
        """Get the threshold for a specific stage."""
        thresholds = jnp.array([s.threshold for s in self.stages], dtype=jnp.float32)
        return thresholds[stage_idx]
