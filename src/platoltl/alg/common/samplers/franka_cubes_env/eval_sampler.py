"""Evaluation banks for `FrankaCubesEnv`, drawn from the same distribution as its curriculum."""

from collections.abc import Mapping

import jax
from omegaconf import DictConfig

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.franka_cubes_env.curriculum import (
    make_pred_inst_sampler,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.environments.franka_cubes_env.franka_cubes_env import (
    EnvParams,
    EnvState,
    FrankaCubesEnv,
    ResetDescriptor,
    ResetOptions,
)
from platoltl.environments.predicates import FixedParams


def make(  # noqa: PLR0913
    key: jax.Array,
    env: FrankaCubesEnv,
    env_params: EnvParams,
    world_care: jax.Array,
    world_val: jax.Array,
    fixed: Mapping[str, FixedParams] | None,
    datasets: DictConfig,
    num_episodes: int,
) -> PrecomputedEvalSampler[ResetDescriptor]:
    pred_inst_sampler = make_pred_inst_sampler(env, env_params, datasets)

    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=1, env=env, env_params=env_params
    )

    return PrecomputedEvalSampler[ResetDescriptor](
        source_sampler=RandomEvalSampler[ResetDescriptor, EnvParams, ResetOptions](
            pred_inst_sampler=pred_inst_sampler,
            reset_sampler=reset_sampler,
            world_care=world_care,
            world_val=world_val,
            fixed=fixed,
        ),
        num_samples=num_episodes,
        key=key,
    )
