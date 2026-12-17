from abc import abstractmethod
from collections.abc import Mapping
from typing import NamedTuple, override

import equinox as eqx
import jax

from platoltl.alg.common.samplers.pred_inst_sampler import PredInstSampler
from platoltl.alg.common.samplers.reset_sampler import ResetSampler
from platoltl.environments.environment import EnvParams, ResetOptions
from platoltl.environments.predicates import FixedParams


class EvalSampler[TResetDescriptor: eqx.Module](eqx.Module):
    """Abstract base class for a sampler for environment reset states and predicate instances during evaluation."""

    @abstractmethod
    def sample(self, key: jax.Array) -> tuple[TResetDescriptor, tuple]:
        """Sample the instance parameters and the environment state realising them."""
        pass


class RandomEvalSampler[
    TResetDescriptor: eqx.Module,
    TEnvParams: EnvParams,
    TResetOptions: NamedTuple,
](EvalSampler[TResetDescriptor]):
    """The evaluation twin of `PredInstRandomCurriculumStage`, minus the goal.

    Sampling runs parameters -> world -> reset, the same order and for the same reason as in
    training: the parameters are authoritative and the world is composed to honour them. The
    evaluation formulas are fixed rather than sampled, so there is no goal step here.

    What the goal would have supplied -- the region of world-type space the formula can be
    realised in -- is supplied instead by the caller, one sampler per formula, because the
    formula is known before the bank is built. Six of the seven environments have no world bits,
    so there the regions are empty vectors and this is training's every-bit-free draw.

    ``fixed`` is where a formula set's manually-specified instances arrive
    (`Alphabet.build_fixed`), and evaluation is the only place they can: a curriculum draws its
    formulas, so it has nothing to pin. Pins belong to the set, not to a formula within it --
    ``_pos_0_`` denotes one instance across the whole set, the same rule that makes the set's
    alphabet the union of what its formulas name. Every per-formula bank therefore pins alike, and a
    formula that never mentions a pinned instance has it in its world as a distractor at a stated
    place.
    """

    pred_inst_sampler: PredInstSampler
    reset_sampler: ResetSampler[TResetDescriptor, TEnvParams, TResetOptions]
    world_care: jax.Array
    world_val: jax.Array
    fixed: Mapping[str, FixedParams] | None

    def __init__(
        self,
        pred_inst_sampler: PredInstSampler,
        reset_sampler: ResetSampler[TResetDescriptor, TEnvParams, TResetOptions],
        world_care: jax.Array,
        world_val: jax.Array,
        fixed: Mapping[str, FixedParams] | None = None,
    ):
        self.pred_inst_sampler = pred_inst_sampler
        self.reset_sampler = reset_sampler
        self.world_care = world_care
        self.world_val = world_val
        self.fixed = fixed

    @eqx.filter_jit
    @override
    def sample(self, key: jax.Array) -> tuple[TResetDescriptor, tuple]:
        """Sample the instance parameters and the environment state realising them."""
        key_pred_inst, key_reset, key_region = jax.random.split(key, 3)

        partial_env_state, pred_inst_params = self.pred_inst_sampler.sample(
            key_pred_inst, self.fixed
        )
        # `(S, num_world_bits)`: one region of world-type space per branch the formula offers
        # (`formula_world_subcubes`). Picking per episode rather than per bank is what stops a
        # formula whose branches need mutually exclusive worlds from being evaluated on one of
        # them. With no world bits every region is the empty vector and this is a free index.
        region = jax.random.randint(key_region, (), 0, self.world_care.shape[0])
        env_state = self.reset_sampler.sample(
            key_reset,
            partial_env_state,
            ResetOptions(
                world_care=self.world_care[region], world_val=self.world_val[region]
            ),
        )

        return env_state, pred_inst_params


class PrecomputedEvalSampler[TResetDescriptor: eqx.Module](
    EvalSampler[TResetDescriptor]
):
    """An EvalSampler that, given a source sampler, precomputes its samples upon initialization."""

    samples: tuple[TResetDescriptor, tuple]
    num_samples: int

    def __init__(
        self,
        source_sampler: EvalSampler[TResetDescriptor],
        num_samples: int,
        key: jax.Array,
    ):
        self.num_samples = num_samples

        keys = jax.random.split(key, num_samples)
        self.samples = jax.vmap(source_sampler.sample)(keys)

    @property
    def precomputed_samples(self) -> tuple[TResetDescriptor, tuple]:
        """Returns the precomputed samples."""
        return self.samples

    @eqx.filter_jit
    @override
    def sample(self, key: jax.Array) -> tuple[TResetDescriptor, tuple]:
        """Randomly select one of the precomputed samples."""
        index = jax.random.randint(key, (), 0, self.num_samples)
        return jax.tree.map(lambda x: x[index], self.samples)
