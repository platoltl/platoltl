import hydra
from omegaconf import DictConfig

from platoltl import DATA_DIR
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculum,
)
from platoltl.alg.common.wrappers.pred_inst_eval_wrapper import PredInstEvalWrapper
from platoltl.alg.common.wrappers.utils import _shaping_kwargs
from platoltl.alg.ltl2action.wrappers.pred_inst_curriculum_wrapper import (
    PredInstFormulaClosureCurriculumWrapper,
)
from platoltl.alg.ltl2action.wrappers.pred_inst_eval_wrapper import (
    PredInstFormulaClosureEvalWrapper,
)
from platoltl.environments.environment import Environment, EnvParams
from platoltl.environments.wrappers.wrapper import EnvWrapper


def wrap_env(  # noqa: PLR0913
    env: Environment | EnvWrapper,
    cfg: DictConfig,
    base_env: Environment,
    env_params: EnvParams,
    training: bool,
) -> EnvWrapper | Environment:
    """The LTL2Action stack. See `platoltl.alg.common.wrappers.utils.wrap_env` for the arguments."""
    if env_params.progress_timeout is not None:
        raise ValueError(
            "env.progress_timeout is not implemented by the LTL2Action wrappers; leave it null "
            "for this backbone."
        )
    if training:
        if cfg.use_precomputed_curriculum and cfg.curriculum.path is not None:
            precomputed_curriculum_path = (
                f"{DATA_DIR}/{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}"
            )
            pred_inst_curriculum: PredInstCurriculum = hydra.utils.call(
                cfg.curriculum,
                base_env,
                env_params,
                path=precomputed_curriculum_path,
                alg=cfg.alg.name,
            )
            env = PredInstFormulaClosureCurriculumWrapper(
                env,
                pred_inst_curriculum,
                pooled_window=cfg.curriculum_wrapper.pooled_window,
                start_stage=cfg.curriculum_wrapper.get("start_stage", 1),
                adopt=cfg.curriculum_wrapper.adopt,
                min_coverage=cfg.curriculum_wrapper.min_coverage,
                **_shaping_kwargs(cfg),
            )
    else:
        env = PredInstEvalWrapper(env, sampler=None)
        env = PredInstFormulaClosureEvalWrapper(env)
    return env
