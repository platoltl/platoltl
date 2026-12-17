from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstCurriculum
from platoltl.alg.common.samplers.pred_inst_sampler import ArtificialPredInstSampler
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.environments.environment import Environment, ResetOptions
from platoltl.environments.fallout_world.fallout_world import EnvParams, EnvState

# FalloutWorld is the one env whose predicate types are not interchangeable. `rad` is a threshold on
# a field that exists everywhere, so it makes a poor goal (there is nothing to navigate *to*) and a
# natural hazard; the locations are the ordinary targets. Rather than hand-partitioning the
# vocabulary as the old bespoke sampler did, the asymmetry is stated once here as weights and
# applied to the shared vocabulary.
_SPEC = standard_curriculum.CurriculumSpec(
    reach_type_weights={"rad": 0.2, "loc": 1.0},
    avoid_type_weights={"rad": 3.0, "loc": 1.0},
    # Holding a grid cell is far cheaper than holding a continuous position, and the episode
    # is much shorter, so the stay horizons scale down with it.
    num_stay=(5, 10),
)


def make(  # noqa: PLR0913
    env: Environment,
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
    """Build the standard curriculum for FalloutWorld over the environment it will train in.

    The environment is passed in rather than rebuilt here. The curriculum draws over `env.alphabet`
    and resets through `env.reset`, so a copy built from the same config would be a second
    environment free to differ from the one being trained in. The `coord` domain spans the world the
    run trains in, so a bare `Grid()` over it is every cell.

    Nothing here mentions world types, even though this is the only environment that has any. The
    constraint a goal places on the world is derived where the goal is sampled
    (`Goal.world_subcube`) and the type is drawn from it inside `reset`, both shared with the six
    environments that have zero bits.
    """
    pred_inst_sampler = ArtificialPredInstSampler[EnvState](
        alphabet=env.alphabet.with_datasets(datasets),
        state_type=EnvState,
    )

    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=100, env=env, env_params=env_params
    )

    if alg == "ltl2action":
        raise NotImplementedError(f"alg={alg!r} is not yet supported for FalloutWorld")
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
