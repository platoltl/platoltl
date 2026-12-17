"""Visualise trajectories of trained models on specified LTL formulas."""

import logging
import time
from functools import partial

import equinox as eqx
import hydra
import jax
import numpy as np
from jax import numpy as jnp
from jaxtyping import PyTree
from omegaconf import DictConfig, OmegaConf

from platoltl.environments.renderer.renderer import record_trajectories_parallel
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from platoltl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState
from platoltl.eval.utils import (
    build_eval_samplers,
    eval_concurrent_worlds,
    load_batched_models,
    make_eval_fn,
)
from platoltl.utils.hydra_utils import make_env

logger = logging.getLogger(__name__)


def record_video(
    cfg: DictConfig,
    env,
    env_params,
    trajs: PyTree,
    lengths: jax.Array,
    outcomes: jax.Array,
) -> None:
    """Writes the selected episodes to `cfg.record.path` as a single mp4."""
    # Renderers read only the base env state; the wrapper layers above it would just be dead
    # weight in the recording workers' pickles.
    while isinstance(trajs, WrapperState):
        trajs = trajs.state
    selected = np.arange(len(lengths))
    if cfg.record.successful_only:
        selected = selected[np.asarray(outcomes) > 0]
        if selected.size == 0:
            raise RuntimeError(
                "No episode satisfied the formula, so there is nothing to record. Raise "
                "eval.num_episodes, or set record.successful_only=false."
            )
    selected = selected[: cfg.record.num_episodes]
    logger.info(
        "Recording episodes %s of lengths %s",
        selected.tolist(),
        [int(lengths[i]) for i in selected],
    )
    trajs = jax.tree.map(lambda x: x[selected], trajs)
    lengths = lengths[selected]

    fps = cfg.record.fps
    if fps is None:
        steps_per_second = OmegaConf.select(cfg, "record.steps_per_second")
        if steps_per_second is None:
            if not hasattr(env_params, "dt"):
                raise ValueError(
                    f"{type(env_params).__name__} has no `dt`, so real-time playback cannot be "
                    "derived; set record.fps or record.steps_per_second."
                )
            steps_per_second = 1.0 / env_params.dt
        fps = cfg.record.frames_per_step * steps_per_second / cfg.record.speed
    renderer_kwargs = OmegaConf.to_container(cfg.render.renderer, resolve=True)
    if cfg.record.workers > 1:
        base_env = env
        while isinstance(base_env, EnvWrapper):
            base_env = base_env._env
        path = record_trajectories_parallel(
            base_env,
            env_params,
            renderer_kwargs,
            trajs,
            lengths,
            path=cfg.record.path,
            fps=fps,
            frames_per_step=cfg.record.frames_per_step,
            hold_frames=cfg.record.hold_frames,
            preset=cfg.record.preset,
            workers=cfg.record.workers,
        )
    else:
        renderer = env.get_renderer(env_params, **renderer_kwargs)
        path = renderer.record_trajectories(
            trajs,
            lengths,
            path=cfg.record.path,
            fps=fps,
            frames_per_step=cfg.record.frames_per_step,
            hold_frames=cfg.record.hold_frames,
            preset=cfg.record.preset,
        )
        renderer.close()
    logger.info("Wrote %s", path.resolve())


@hydra.main(version_base="1.1", config_path="../../conf", config_name="visualize_traj")
def main(cfg: DictConfig):
    logger.info("JAX default backend: %s", jax.default_backend())
    # build environment
    base_env, env_params = make_env(
        cfg, concurrent_worlds=eval_concurrent_worlds(cfg, return_trajs=True)
    )
    env = hydra.utils.call(
        cfg.alg.wrap_env, base_env, cfg, base_env, env_params, training=False
    )
    env = TimeLimitWrapper(env)
    env = VectorizeWrapper(env)

    # preprocess formulas
    assert len(cfg.formulas) == 1, (
        "Only one formula supported for trajectory visualization."
    )
    formulas: PyTree = hydra.utils.call(cfg.alg.preprocess_formulas, cfg.formulas, env)

    # build eval samplers
    key = jax.random.key(0)
    key, sampler_key = jax.random.split(key)
    eval_samplers = build_eval_samplers(sampler_key, cfg, base_env, env_params)

    # load models
    key, model_key = jax.random.split(key)
    models, _ = load_batched_models(cfg, env, env_params, key=model_key)

    # select single model from ensemble (while keeping batch dimension)
    params, static = eqx.partition(models, eqx.is_array)
    params = jax.tree.map(lambda x: x[cfg.eval.model_index], params)
    params = jax.tree.map(lambda x: x[None, ...], params)  # add batch dim
    model = eqx.combine(params, static)

    agent = hydra.utils.instantiate(cfg.alg.agent, model)

    # set up evaluator
    eval_fn = make_eval_fn(cfg, num_models=1, num_formulas=1, return_trajs=True)

    # evaluate
    key, eval_key = jax.random.split(key)
    logger.info("Starting evaluation...")
    start = time.time()
    returns, outcomes, lengths, trajs, *_ = eval_fn(
        agent,
        env,
        env_params,
        formulas,
        eval_key,
        eval_samplers,
    )  # shape: (1, 1, num_episodes)
    logger.info(f"Evaluation completed in {time.time() - start:.2f} seconds.")

    # plot trajectories
    trajs = jax.tree.map(partial(jnp.squeeze, axis=[0, 1]), trajs)
    lengths = jax.tree.map(partial(jnp.squeeze, axis=[0, 1]), lengths)
    outcomes = jnp.squeeze(outcomes, axis=(0, 1))

    if cfg.record.enabled:
        record_video(cfg, env, env_params, trajs, lengths, outcomes)

    # Select the last n trajectories to plot
    num_plots = cfg.plotting.cols * cfg.plotting.rows
    trajs = jax.tree.map(lambda x: x[-num_plots:], trajs)
    lengths = jax.tree.map(lambda x: x[-num_plots:], lengths)

    if cfg.replay:
        renderer = env.get_renderer(env_params)
        renderer.replay_trajectories(
            trajs,
            lengths,
            frames_per_step=cfg.render.frames_per_step,
            pause_between_episodes=cfg.render.pause_between_episodes,
        )
        renderer.close()

    if cfg.plot:
        env.plot_trajectories(
            trajs,
            lengths,
            env_params,
            num_cols=cfg.plotting.cols,
            num_rows=cfg.plotting.rows,
            save=cfg.plotting.save,
        )


if __name__ == "__main__":
    main()
