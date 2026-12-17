from typing import cast

import hydra
from omegaconf import DictConfig

from platoltl import DATA_DIR
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculum,
)
from platoltl.alg.common.wrappers.ldba_wrapper import LDBAWrapper
from platoltl.alg.common.wrappers.pred_inst_curriculum_wrapper import (
    PredInstCurriculumWrapper,
)
from platoltl.alg.common.wrappers.pred_inst_eval_wrapper import PredInstEvalWrapper
from platoltl.environments.environment import Environment, EnvParams
from platoltl.environments.rgb_zone_env.learned_labeller import (
    LearnedLabellerWrapper,
    load_labeller,
)
from platoltl.environments.wrappers.label_flip_wrapper import LabelFlipWrapper
from platoltl.environments.wrappers.wrapper import EnvWrapper


def _shaping_kwargs(cfg: DictConfig) -> dict:
    """The curriculum wrapper's shaping arguments, empty unless `reward_shaping` enables it.

    Only the training stack calls this. Shaping never reaches evaluation: an eval reward carrying
    a progression term would stop being the success indicator the metrics count.
    """
    shaping_cfg = cfg.get("reward_shaping", None)
    if shaping_cfg is None or not shaping_cfg.get("enabled", False):
        return {}
    mode = shaping_cfg.get("mode", "robustness")
    kwargs = {
        "shaping_enabled": True,
        "shaping_mode": mode,
        # From the RL algorithm rather than the shaping block, so the potential telescopes
        # against the discount the returns are actually computed with.
        "gamma": cfg.rl_alg.gamma,
    }
    if mode == "automaton":
        # Depth is the potential's only input, so the margin-based keys have nothing to set.
        return kwargs
    return kwargs | {
        "scale_reach": shaping_cfg.scale_reach,
        "scale_avoid": shaping_cfg.scale_avoid,
        "reach_same_seq": shaping_cfg.get("reach_same_seq", False),
        "conj_smoothing": shaping_cfg.get("conj_smoothing", 0.0),
        "disj_smoothing": shaping_cfg.get("disj_smoothing", 0.0),
        "cap_potentials": shaping_cfg.get("cap_potentials", False),
        # Both default off/neutral, so every config written before gating existed composes to the
        # conjunction it was tuned against.
        "persistence_gating": shaping_cfg.get("persistence_gating", False),
        "persistence_split": shaping_cfg.get("persistence_split", 0.5),
    }


def _with_label_noise(
    env: Environment | EnvWrapper, cfg: DictConfig
) -> Environment | EnvWrapper:
    """`env` under a `LabelFlipWrapper` at `cfg.label_noise.{p_fp,p_fn}`; unwrapped when both are 0."""
    noise_cfg = cfg.get("label_noise", None) or {}
    p_fp = float(noise_cfg.get("p_fp", 0.0))
    p_fn = float(noise_cfg.get("p_fn", 0.0))
    if p_fp == 0.0 and p_fn == 0.0:
        return env
    return LabelFlipWrapper(env, p_fp=p_fp, p_fn=p_fn)


def _with_learned_labeller(
    env: Environment | EnvWrapper, cfg: DictConfig
) -> Environment | EnvWrapper:
    """`env` labelled by the `LidarLabeller` at `DATA_DIR/<env>/labellers/<learned_labeller.name>`.

    Unwrapped when `learned_labeller.name` is unset. `learned_labeller.cutoff` overrides the
    calibrated cutoff stored with the model.
    """
    labeller_cfg = cfg.get("learned_labeller", None) or {}
    name = labeller_cfg.get("name", None)
    if name is None:
        return env
    model, cutoff, _ = load_labeller(DATA_DIR / cfg.env.name / "labellers" / name)
    if labeller_cfg.get("cutoff", None) is not None:
        cutoff = float(labeller_cfg.cutoff)
    return LearnedLabellerWrapper(env, model, cutoff)


def wrap_env(  # noqa: PLR0913
    env: Environment | EnvWrapper,
    cfg: DictConfig,
    base_env: Environment,
    env_params: EnvParams,
    training: bool,
) -> EnvWrapper | Environment:
    """Add this algorithm's curriculum (training) or evaluation/LDBA (evaluation) wrappers.

    `base_env` and `env_params` sit ahead of `training` because they can only be passed
    positionally: `hydra.utils.call` runs its keyword arguments through OmegaConf, which reads any
    dataclass -- and every `eqx.Module` is one -- as a structured config and rejects it
    (`KeyValidationError: Unsupported key type ...EnvState`). Positional arguments go straight to
    the target. The same applies to the `hydra.utils.call`s below and to the eval samplers.

    Args:
        env: the wrapper stack built so far. The returned stack wraps it.
        cfg: the run config.
        base_env: the *unwrapped* environment this run trains in, and `env_params` the parameters
            it was built with. The curriculum samples for that environment -- it draws over its
            alphabet and resets through it -- so it is handed the object rather than a config to
            rebuild one from, which is how a sampler's environment could differ from the one being
            trained in. It cannot be `env`: by the time training reaches here the stack already
            carries a `TimeLimitWrapper`, whose state is not the state the reset sampler produces.
        training: which of the two stacks to build.
    """
    if training:
        if cfg.use_precomputed_curriculum and cfg.curriculum.path is not None:
            precomputed_curriculum_path = (
                f"{DATA_DIR}/{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}"
            )
        else:
            precomputed_curriculum_path = None
        pred_inst_curriculum: PredInstCurriculum = hydra.utils.call(
            cfg.curriculum,
            base_env,
            env_params,
            path=precomputed_curriculum_path,
            alg=cfg.alg.name,
        )
        env = _with_learned_labeller(env, cfg)
        env = _with_label_noise(env, cfg)
        env = PredInstCurriculumWrapper(
            cast(Environment, env),
            pred_inst_curriculum,
            pooled_window=cfg.curriculum_wrapper.pooled_window,
            start_stage=cfg.curriculum_wrapper.get("start_stage", 1),
            adopt=cfg.curriculum_wrapper.adopt,
            min_coverage=cfg.curriculum_wrapper.min_coverage,
            **_shaping_kwargs(cfg),
        )
    else:
        # track_clean_labels drives the clean-shadow LDBA used by the Fig-1
        # noisy-label ablation (surfaces info["clean_reward"]); default off.
        track_clean_labels = bool(cfg.get("eval", {}).get("track_clean_labels", False))
        env = _with_learned_labeller(env, cfg)
        env = _with_label_noise(env, cfg)
        env = PredInstEvalWrapper(env, sampler=None)
        env = LDBAWrapper(env, track_clean_labels=track_clean_labels)
    return env
