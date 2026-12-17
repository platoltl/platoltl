"""Script to precompute curriculum stages and save them to disk.

This script iterates through each stage of a PredInstCurriculum, precomputes
the samples for that stage, and saves them to a unique file. This allows for
faster training startup and modular management of curriculum data.
"""

import logging
import time
from pathlib import Path

import hydra
import jax
from omegaconf import DictConfig

from platoltl import DATA_DIR
from platoltl.utils.hydra_utils import make_env

logger = logging.getLogger(__name__)

_DONE_SENTINEL = "_done"


@hydra.main(version_base="1.1", config_path="../conf", config_name="train")
def main(cfg: DictConfig):
    """Precomputes and saves curriculum stages."""
    logger.info("JAX default backend: %s", jax.default_backend())
    logger.info("Instantiating curriculum to generate and save samples...")
    start_time = time.time()

    base_save_path = Path(DATA_DIR) / cfg.env.name / cfg.curriculum.path / cfg.alg.name

    # The curriculum samples for an environment -- it draws over its alphabet and resets through it
    # -- so it is handed the one this config describes. Precomputing is the one entry point that
    # has no environment of its own, which is exactly why the samplers used to build their own:
    # one caller without an env made all of them rebuild one.
    # Precompute is CPU work and the sampled worlds are impl-independent, so an env whose config
    # defaults to the GPU-only warp impl is built on the jax impl here.
    if "mjx_impl" in cfg.env:
        cfg.env.mjx_impl = "jax"
    env, env_params = make_env(cfg)

    hydra.utils.call(
        cfg.curriculum,
        env,
        env_params,
        path=base_save_path,
        force_resample=cfg.force_resample,
        save_samples=True,
        alg=cfg.alg.name,
    )

    # Write sentinel only after all stages complete successfully.
    sentinel = base_save_path / _DONE_SENTINEL
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()

    end_time = time.time()
    logger.info(
        f"Sample generation and saving finished in {end_time - start_time:.2f} seconds."
    )
    logger.info(f"Samples saved with base path: {base_save_path}")


if __name__ == "__main__":
    main()
