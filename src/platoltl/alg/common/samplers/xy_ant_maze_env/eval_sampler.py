"""Evaluation banks for `XYAntMazeEnv`, drawn from the same distribution as its curriculum."""

from collections.abc import Mapping

import jax
from omegaconf import DictConfig

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.xy_ant_maze_env.curriculum import (
    make_pred_inst_sampler,
)
from platoltl.environments.environment import ResetOptions
from platoltl.environments.predicates import FixedParams
from platoltl.environments.xy_ant_maze_env.xy_ant_maze_env import (
    EnvParams,
    EnvState,
    ResetDescriptor,
    XYAntMazeEnv,
)


def make(  # noqa: PLR0913
    key: jax.Array,
    env: XYAntMazeEnv,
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
