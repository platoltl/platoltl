from collections.abc import Mapping

import jax
from omegaconf import DictConfig

from platoltl.alg.common.samplers.eval_sampler import (
    PrecomputedEvalSampler,
    RandomEvalSampler,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.rgb_zone_env.curriculum import make_pred_inst_sampler
from platoltl.environments.predicates import FixedParams
from platoltl.environments.rgb_zone_env.rgb_zone_env import (
    EnvParams,
    EnvState,
    ResetOptions,
    RGBZoneEnv,
)


def make(
    key: jax.Array,
    env: RGBZoneEnv,
    env_params: EnvParams,
    world_care: jax.Array,
    world_val: jax.Array,
    fixed: Mapping[str, FixedParams] | None,
    datasets: DictConfig,
    num_episodes: int,
    zone_rgb_offset: float = 0.0,
    state_type: type = EnvState,
) -> PrecomputedEvalSampler[EnvState]:
    pred_inst_sampler = make_pred_inst_sampler(
        env, env_params, datasets, zone_rgb_offset, state_type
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
