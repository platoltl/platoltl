"""Pretrain a predicate's learned robustness metric from scripted-expert time-to-go.

Collects expert rollouts in the deployment env, fits the time-to-go net and writes the artifact an
env's `<predicate>_metric_path` names. No RL: the expert is scripted.

    pixi run -e gpu python scripts/train/pretrain_robustness.py pretrain_robustness=x2_drones_env_pos
"""

import json
import logging
from pathlib import Path

import hydra
import jax
from omegaconf import DictConfig, OmegaConf

from platoltl import DATA_DIR
from platoltl.environments.learned_robustness import fit_time_to_go, save_time_to_go
from platoltl.utils.hydra_utils import make_env

logger = logging.getLogger(__name__)


@hydra.main(
    version_base="1.1", config_path="../../conf", config_name="pretrain_robustness"
)
def main(cfg: DictConfig) -> None:
    logger.info("JAX default backend: %s", jax.default_backend())
    env, params = make_env(cfg, concurrent_worlds=int(cfg.collect.chunk))
    domain = env.alphabet.spec(cfg.predicate).args[0]
    k_collect, k_fit = jax.random.split(jax.random.key(cfg.seed))

    # Positional: env objects cannot go through OmegaConf.
    data, stats = hydra.utils.call(cfg.collect, env, params, k_collect)
    logger.info("collection: %s", json.dumps(stats))
    fit_cfg = OmegaConf.to_container(cfg.fit)
    net, report = fit_time_to_go(k_fit, **data, **fit_cfg)
    logger.info("fit: %s", json.dumps(report))

    out = Path(cfg.out)
    if not out.is_absolute():
        out = DATA_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    save_time_to_go(
        out,
        net,
        {
            "in_size": int(data["features"].shape[1]),
            "width": fit_cfg["width"],
            "depth": fit_cfg["depth"],
            "feature_layout": hydra.utils.get_object(cfg.feature_layout),
            "deployment": hydra.utils.call(cfg.deployment, params, domain),
            "collect": {
                k: v
                for k, v in OmegaConf.to_container(cfg.collect).items()
                if k != "_target_"
            },
            "collect_stats": stats,
            "fit": fit_cfg,
            "fit_report": report,
            "seed": int(cfg.seed),
        },
    )
    logger.info("Saved %s metric to %s", cfg.predicate, out)


if __name__ == "__main__":
    main()
