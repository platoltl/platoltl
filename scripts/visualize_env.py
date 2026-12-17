"""Script to visualize an environment using a renderer."""

import logging

import hydra
import jax
import jax.numpy as jnp
from omegaconf import DictConfig

from platoltl.environments import environment
from platoltl.environments.renderer.renderer import BaseRenderer
from platoltl.environments.wrappers.auto_reset_wrapper import (
    AutoResetWrapper,
    ResetStrategy,
)
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from platoltl.eval.utils import get_single_model, load_batched_models
from platoltl.utils.hydra_utils import make_env

logger = logging.getLogger(__name__)


@hydra.main(version_base="1.1", config_path="../conf", config_name="visualize_env")
def main(cfg: DictConfig):
    logger.info("JAX default backend: %s", jax.default_backend())

    base_env, env_params = make_env(cfg)
    env = TimeLimitWrapper(base_env)
    env = hydra.utils.call(
        cfg.alg.wrap_env,
        env,
        cfg,
        base_env,
        env_params,
        training=True,
    )
    env = AutoResetWrapper(
        env,
        reset_strategy=ResetStrategy.FULL_NO_STATE,
        auto_reset_options=None,
    )

    # With precomputed curriculum the env is wrapped with a curriculum wrapper, which
    # expects actions as (env_action, epsilon_action) and includes goal observations.
    use_epsilon_action = cfg.use_precomputed_curriculum

    if cfg.policy == "random":

        @jax.jit
        def random_policy(
            _obs: environment.EnvObservation, key: jax.Array
        ) -> jax.Array | tuple[jax.Array, jax.Array]:
            env_action = env.action_space(env_params).sample(key)
            if use_epsilon_action:
                epsilon_action = jnp.zeros((), dtype=jnp.int32)
                return env_action, epsilon_action
            else:
                return env.action_space(env_params).sample(key)

        policy = random_policy
    elif cfg.policy == "teleop":
        policy = None
    elif cfg.policy == "model":
        assert use_epsilon_action, (
            "Model policy only supports environments with precomputed resets (cfg.use_precomputed_curriculum=True)"
        )
        key = jax.random.key(0)
        models, _ = load_batched_models(cfg, env, env_params, key=key)

        # Select the parameters for the desired model seed
        model = get_single_model(models, cfg.model_index)

        @jax.jit
        def model_policy(
            obs: environment.EnvObservation, key: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            # Add a batch dimension to the observation
            batched_obs = jax.tree.map(lambda x: x[None, ...], obs)
            dist = model.get_action(batched_obs)
            if cfg.greedy:
                env_action, eps_action = dist.mode()
            else:
                env_action, eps_action = dist.sample(seed=key)
            if isinstance(env_action, tuple):
                env_action = (env_action[0].squeeze(0), env_action[1].squeeze(0))
            else:
                env_action = env_action.squeeze(0)
            return env_action, eps_action.squeeze(0)  # type: ignore

        policy = model_policy
    else:
        raise ValueError(f"Unsupported policy type: {cfg.policy}")

    renderer: BaseRenderer = env.get_renderer(env_params)
    renderer.run_render_loop(
        env,
        env_params,
        options=None,
        policy=policy,
        print_debug=cfg.print_debug,
        time_scale=cfg.get("time_scale", 1.0),
        use_epsilon_action=use_epsilon_action,
    )


if __name__ == "__main__":
    main()
