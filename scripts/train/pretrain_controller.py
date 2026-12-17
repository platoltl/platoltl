"""Pretrain the low-level controller an environment's policy commands.

A controller task carries no LTL formula and no curriculum, so it does not go through `train.py`.
The config names the three env-specific pieces -- a task factory, the actor-critic to train, and
the writer that saves the deployable half of it -- and this script owns the wrapper stack, the
training call and the progress log.

    pixi run -e gpu python scripts/train/pretrain_controller.py pretrain=go1_rgb_zone_env
"""

import logging
import time
from collections.abc import Callable
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig

from platoltl import DATA_DIR
from platoltl.environments.wrappers import AutoResetWrapper, VectorizeWrapper
from platoltl.environments.wrappers.auto_reset_wrapper import ResetStrategy
from platoltl.rl.actor_critic import ActorCritic
from platoltl.rl.algorithm import RLAlgorithm

logger = logging.getLogger(__name__)


def make_callback(cfg: DictConfig, episode_length: int) -> Callable:
    """A progress line every `log_every` steps, reporting `cfg.log_metrics` beside the basics."""
    start = time.time()
    metric_names = list(cfg.get("log_metrics", []))

    def callback(metric: dict, model_params, seed, step) -> None:  # noqa: ARG001
        step = int(step)
        elapsed = time.time() - start
        sps = step / elapsed if elapsed > 0 else 0.0
        # Episode stats read only where an episode ended; every other entry is a running
        # partial. Truncation is not in `info`, so it is recovered from the step count, which
        # `AutoResetWrapper` truncates on with the same limit.
        lengths = np.asarray(metric["episode_length"])
        done = np.asarray(metric["terminated"]) | (lengths >= episode_length)
        returns = np.asarray(metric["episode_return"])[done]
        train = metric["train_metrics"]
        task_metrics = " ".join(
            f"{name} {float(np.mean(metric[name])):.3f}" for name in metric_names
        )
        logger.info(
            "step %d/%d (%.0f sps) | return %s | length %s | %s | entropy %.3f | ev %.3f",
            step,
            int(cfg.rl_alg.total_timesteps),
            sps,
            f"{returns.mean():.2f}" if returns.size else "-",
            f"{lengths[done].mean():.0f}" if returns.size else "-",
            task_metrics,
            float(np.mean(train["entropy"])),
            float(np.mean(train["explained_variance"])),
        )

    return callback


@hydra.main(
    version_base="1.1", config_path="../../conf", config_name="pretrain_controller"
)
def main(cfg: DictConfig) -> None:
    logger.info("JAX default backend: %s", jax.default_backend())

    task = hydra.utils.instantiate(cfg.task)
    env_params = task.default_params
    # No LTL wrapper and no curriculum, so the stack is the generic reset and batching only.
    # FULL_NO_STATE because a reset carries nothing forward from the episode that ended.
    env = VectorizeWrapper(
        AutoResetWrapper(
            task,
            reset_strategy=ResetStrategy.FULL_NO_STATE,
            auto_reset_options=None,
        )
    )

    key = jax.random.key(cfg.seed)
    key, model_key = jax.random.split(key)
    # Positional: `hydra.utils.instantiate` routes keyword arguments through OmegaConf, which
    # rejects a jax key.
    model: ActorCritic = hydra.utils.instantiate(cfg.model, model_key)
    rl_alg: RLAlgorithm = hydra.utils.instantiate(cfg.rl_alg)

    logger.info("Compiling...")
    start = time.time()
    callback = make_callback(cfg, env_params.max_steps_in_episode)
    log_every = int(cfg.log_every)
    args = (model, env, env_params, key, callback, log_every, jnp.array(cfg.seed))
    compiled = eqx.filter_jit(rl_alg.train).lower(*args).compile()
    logger.info("Compiled in %.1fs; training", time.time() - start)

    trained = jax.block_until_ready(compiled(*args))
    logger.info("Trained in %.1fs", time.time() - start)

    out = Path(cfg.out)
    if not out.is_absolute():
        out = DATA_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    # Positional for the model and the params: neither an `eqx.Module` nor a dataclass can go
    # through OmegaConf. The writer gets the params so the artifact records what it was trained on.
    hydra.utils.call(cfg.save, out, trained, env_params)
    logger.info("Saved controller to %s", out)


if __name__ == "__main__":
    main()
