from collections.abc import Mapping

import jax
from omegaconf import DictConfig

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.pred_inst_sampler import ArtificialPredInstSampler
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.environments.environment import Environment
from platoltl.environments.poses_env.poses_env import (
    EnvParams,
    EnvState,
    ResetOptions,
)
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
