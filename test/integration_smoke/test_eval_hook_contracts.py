from pathlib import Path
from typing import Any, cast

import hydra
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from platoltl.alg.common.wrappers.pred_inst_eval_wrapper import PredInstEvalWrapper
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from platoltl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from platoltl.eval.utils import set_eval_sampler
from platoltl.ltl.automata.rabinizer import RABINIZER_PATH
from platoltl.utils.hydra_utils import make_env

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = REPO_ROOT / "conf"

ACTIVE_CASES = [
    ("rgb_zone_env", "deep_ltl"),
    ("rgb_zone_env", "ltl_gnn"),
    ("rgb_zone_env", "ltl2action"),
    ("rgb_zone_env", "struct_ltl"),
]


class _DummySampler:
    pass


def _compose_eval_cfg(experiment: str, backbone: str):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.1", config_dir=str(CONF_DIR)):
        return compose(
            config_name="eval",
            overrides=[
                f"experiment={experiment}",
                f"envs/{experiment}/backbone={backbone}",
                "run=tmp_eval_hook_contracts",
                "eval.num_episodes=1",
            ],
        )


@pytest.mark.parametrize("experiment,backbone", ACTIVE_CASES)
def test_eval_hook_contracts_and_wrapper_stack(experiment: str, backbone: str):
    cfg = _compose_eval_cfg(experiment, backbone)

    env, env_params = make_env(cfg)
    eval_wrapped_env = hydra.utils.call(
        cfg.alg.wrap_env, env, cfg, env, env_params, training=False
    )
    eval_wrapped_env = TimeLimitWrapper(eval_wrapped_env)
    eval_wrapped_env = VectorizeWrapper(eval_wrapped_env)

    sampler = _DummySampler()
    eval_wrapped_env = set_eval_sampler(eval_wrapped_env, sampler)

    wrapped_any = cast(Any, eval_wrapped_env)
    assert isinstance(wrapped_any._env._env._env, PredInstEvalWrapper)
    assert wrapped_any._env._env._env.sampler is sampler

    if cfg.alg.name != "ltl2action" and not RABINIZER_PATH.exists():
        pytest.skip(f"Rabinizer binary not found at {RABINIZER_PATH}")

    formulas = [env.propositions[0]]
    processed = hydra.utils.call(
        cfg.alg.preprocess_formulas, formulas, eval_wrapped_env
    )
    assert processed is not None

    agent = hydra.utils.instantiate(cfg.alg.agent, object())
    assert agent is not None
