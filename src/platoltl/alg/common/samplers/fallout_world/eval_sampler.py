from collections.abc import Mapping

import jax
from omegaconf import DictConfig

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.pred_inst_sampler import ArtificialPredInstSampler
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.environments.environment import Environment, ResetOptions
from platoltl.environments.fallout_world.fallout_world import EnvParams, EnvState
from platoltl.environments.predicates import FixedParams


def make(
    key: jax.Array,
    env: Environment,
    env_params: EnvParams,
    world_care: jax.Array,
    world_val: jax.Array,
    fixed: Mapping[str, FixedParams] | None,
    datasets: DictConfig,
    num_episodes: int,
) -> PrecomputedEvalSampler[EnvState]:
    """The eval sampler, over the environment being evaluated.

    It samples for that environment, so it is handed it: the cells a `loc` may name are the cells of
    that world.

    Its ``datasets`` are its own, and the difference from the curriculum's is the evaluation:
    ``parity: 1`` names the half of the world's cells training never saw, and an interleaved
    threshold grid names values between the trained ones. A dataset therefore restricts a sampler's
    copy of the alphabet rather than the environment's -- one world, two vocabularies.
    """
    pred_inst_sampler = ArtificialPredInstSampler[EnvState](
        alphabet=env.alphabet.with_datasets(datasets),
        state_type=EnvState,
    )

    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=1, env=env, env_params=env_params
    )

    return PrecomputedEvalSampler[EnvState](
        source_sampler=RandomEvalSampler[EnvState, EnvParams, ResetOptions](
            pred_inst_sampler=pred_inst_sampler,
            reset_sampler=reset_sampler,
            world_care=world_care,
            world_val=world_val,
            fixed=fixed,
        ),
        num_samples=num_episodes,
        key=key,
    )
