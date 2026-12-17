from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstCurriculum
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.rgb_xy_warehouse_env.pred_inst_sampler import (
    RGBXYWarehouseEnvSampler,
)
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import (
    EnvParams,
    EnvState,
    ResetOptions,
    RGBXYWarehouseEnv,
)

_SPEC = standard_curriculum.CurriculumSpec(
    reach_type_weights={"has": 1.0, "xy": 1.0},
    avoid_type_weights={"has": 1.0, "xy": 1.0},
)


def make_pred_inst_sampler(
    env: RGBXYWarehouseEnv,
    env_params: EnvParams,
    datasets: DictConfig,
) -> RGBXYWarehouseEnvSampler:
    """How this environment draws its instance parameters. Shared with the eval sampler.

    Training and evaluation must draw from the *same* distribution, so it is built once here
    rather than once per caller -- two derivations of one rule is what this overhaul removes.
    """
    return RGBXYWarehouseEnvSampler(
        alphabet=env.alphabet.with_datasets(datasets),
        num_colors=env_params.num_colors,
        objects_per_color=env_params.objects_per_color,
    )


def make(  # noqa: PLR0913
    env: RGBXYWarehouseEnv,
    env_params: EnvParams,
    datasets: DictConfig,
    path: str | Path | None = None,
    force_resample: bool = False,
    save_samples: bool = False,
    stages_to_include: list[int] | None = None,
    alg: str | None = None,
    test_mode: bool = False,
    test_num_samples: int | None = None,
    thresholds: float | Sequence[float] | None = None,
    reach_avoid_only: bool = False,
) -> PredInstCurriculum[EnvState]:
    """Build the standard curriculum for RGBXYWarehouseEnv over the environment it will train in.

    The environment is passed in rather than rebuilt here, and that is the whole reason this
    signature is short. The curriculum draws over `env.alphabet` and resets through `env.reset`, so
    a copy built from the same config is a *second* environment, free to differ from the one being
    trained in; and every env parameter the alphabet happens to depend on then needs its own key on
    the sampler config to reach it (`alphabet_counts` everywhere, plus `grid_size` in fallout),
    which is the same declaration written twice with nothing keeping the two in step.
    """
    pred_inst_sampler = make_pred_inst_sampler(env, env_params, datasets)

    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=100, env=env, env_params=env_params
    )

    if alg == "ltl2action":
        raise NotImplementedError(
            f"alg={alg!r} is not yet supported for RGBXYWarehouseEnv"
        )
    stage_configs = standard_curriculum.stage_configs(
        pred_inst_sampler=pred_inst_sampler,
        reset_sampler=reset_sampler,
        alg=alg,
        alphabet=env.alphabet,
        reach_avoid_only=reach_avoid_only,
        spec=_SPEC,
    )
    return standard_curriculum.build_curriculum(
        stage_configs,
        alphabet=env.alphabet,
        path=path,
        force_resample=force_resample,
        save_samples=save_samples,
        stages_to_include=stages_to_include,
        test_mode=test_mode,
        test_num_samples=test_num_samples,
        thresholds=thresholds,
    )
