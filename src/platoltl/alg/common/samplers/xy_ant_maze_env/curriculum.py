from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstCurriculum
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.alg.common.samplers.xy_ant_maze_env.pred_inst_sampler import (
    XYAntMazeEnvSampler,
)
from platoltl.environments.environment import ResetOptions
from platoltl.environments.xy_ant_maze_env.xy_ant_maze_env import (
    EnvParams,
    EnvState,
    ResetDescriptor,
    XYAntMazeEnv,
)

_SPEC = standard_curriculum.CurriculumSpec(
    reach_type_weights={"xy": 1.0},
    avoid_type_weights={"xy": 1.0},
)


def make_pred_inst_sampler(
    env: XYAntMazeEnv,
    env_params: EnvParams,
    datasets: DictConfig,
) -> XYAntMazeEnvSampler:
    """How this environment draws its goals. Shared with the eval sampler."""
    return XYAntMazeEnvSampler(
        alphabet=env.alphabet.with_datasets(datasets),
        wall_clearance=env_params.goal_wall_clearance,
    )


def make(  # noqa: PLR0913
    env: XYAntMazeEnv,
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
) -> PredInstCurriculum[ResetDescriptor]:
    """Build the standard curriculum for XYAntMazeEnv over the environment it will train in."""
    if alg == "ltl2action":
        raise NotImplementedError(f"alg={alg!r} is not yet supported for XYAntMazeEnv")
    pred_inst_sampler = make_pred_inst_sampler(env, env_params, datasets)
    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=100, env=env, env_params=env_params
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
