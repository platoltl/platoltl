from collections.abc import Mapping

import jax
from omegaconf import DictConfig

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.rgb_xy_warehouse_env.curriculum import (
    make_pred_inst_sampler,
)
from platoltl.environments.predicates import FixedParams
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import (
    EnvParams,
    EnvState,
    ResetOptions,
    RGBXYWarehouseEnv,
)


def make(
    key: jax.Array,
    env: RGBXYWarehouseEnv,
    env_params: EnvParams,
    world_care: jax.Array,
    world_val: jax.Array,
    fixed: Mapping[str, FixedParams] | None,
    datasets: DictConfig,
    num_episodes: int,
) -> PrecomputedEvalSampler[EnvState]:
    pred_inst_sampler = make_pred_inst_sampler(env, env_params, datasets)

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
