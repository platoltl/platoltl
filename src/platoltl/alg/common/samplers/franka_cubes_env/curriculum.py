import dataclasses
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from platoltl.alg.common.samplers.franka_cubes_env.pred_inst_sampler import (
    FrankaCubesEnvSampler,
)
from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstCurriculum
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.environments.franka_cubes_env.franka_cubes_env import (
    EnvParams,
    EnvState,
    FrankaCubesEnv,
    ResetDescriptor,
    ResetOptions,
)

# An equal share per predicate, spread over that predicate's instances -- so a predicate declaring
# fewer instances draws each one more often. Naming a predicate here requires the alphabet to count
# it above zero, which rules out a curriculum that drops one.
_SPEC = standard_curriculum.CurriculumSpec(
    reach_type_weights={"pos": 1.0, "rot": 1.0, "has": 1.0},
    avoid_type_weights={"pos": 1.0, "rot": 1.0, "has": 1.0},
)


def make_pred_inst_sampler(
    env: FrankaCubesEnv,
    env_params: EnvParams,
    datasets: DictConfig,
) -> FrankaCubesEnvSampler:
    """How this environment draws its instance parameters. Shared with the eval sampler.

    Training and evaluation must draw from the *same* distribution, so it is built once here
    rather than once per caller.
    """
    return FrankaCubesEnvSampler(
        alphabet=env.alphabet.with_datasets(datasets),
        num_colors=env_params.num_colors,
        cubes_per_color=env_params.cubes_per_color,
    )


def make(  # noqa: PLR0913
    env: FrankaCubesEnv,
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
    set_down_share: float = 0.0,
    set_down_strict: bool = True,
) -> PredInstCurriculum[ResetDescriptor]:
    """Build the standard curriculum for FrankaCubesEnv over the environment it will train in.

    The environment is passed in rather than rebuilt here: the curriculum draws over
    `env.alphabet` and resets through `env.reset`, so a copy built from the same config is a
    *second* environment, free to differ from the one being trained in. A positive
    `set_down_share` adds the set-down branch (release a held cube at a `pos` target) with that
    share of stages 5-7; `set_down_strict` keeps the hand inside the target until the release.
    """
    pred_inst_sampler = make_pred_inst_sampler(env, env_params, datasets)

    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=100, env=env, env_params=env_params
    )

    if alg == "ltl2action":
        raise NotImplementedError(
            f"alg={alg!r} is not yet supported for FrankaCubesEnv"
        )
    stage_configs = standard_curriculum.stage_configs(
        pred_inst_sampler=pred_inst_sampler,
        reset_sampler=reset_sampler,
        alg=alg,
        alphabet=env.alphabet,
        reach_avoid_only=reach_avoid_only,
        spec=_SPEC
        if set_down_share <= 0.0
        else dataclasses.replace(
            _SPEC,
            set_down=standard_curriculum.SetDownSpec(
                released="has",
                anchor="pos",
                share=set_down_share,
                strict=set_down_strict,
            ),
        ),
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
