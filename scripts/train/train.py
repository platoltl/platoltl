"""Main training entry point.

Uses Hydra for configuration management. See conf/train.yaml, or run
`python train.py --help` for details.
"""

import datetime
import logging
import time
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from platoltl.environments.predicates import Alphabet
from platoltl.environments.spaces import Space
from platoltl.environments.wrappers import AutoResetWrapper, LogWrapper, VectorizeWrapper
from platoltl.environments.wrappers.auto_reset_wrapper import ResetStrategy
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from platoltl.eval.outcomes import classify_outcomes
from platoltl.rl.actor_critic import ActorCritic
from platoltl.rl.algorithm import RLAlgorithm
from platoltl.utils import eqx_utils
from platoltl.utils.hydra_utils import make_env
from platoltl.utils.run_artifacts import (
    check_seeds_not_already_trained,
    config_hash,
    model_filename,
    purge_seed_artifacts,
    wandb_group,
)

logger = logging.getLogger(__name__)


@hydra.main(version_base="1.1", config_path="../../conf", config_name="train")
def main(cfg: DictConfig):
    logger.info("JAX default backend: %s", jax.default_backend())

    # Hydra has chdir'd into runs/<suffix>/, so the run directory is the cwd. An
    # N-seed result may be several batches training into this same directory, so
    # refuse to clobber a completed batch, then clear any *crashed* batch's leftovers
    # for these seeds only. Both run before any expensive work (and before
    # wandb.init, which would otherwise race the purge over its own run dir).
    run_dir = Path.cwd()
    run_id = wandb_group(cfg) if cfg.wandb.use_wandb else None
    seed_start = int(cfg.get("seed_start", 0))
    batch_seeds = list(range(seed_start, seed_start + cfg.num_seeds))
    run_config_hash = config_hash(cfg)
    check_seeds_not_already_trained(run_dir, batch_seeds, expected_hash=run_config_hash)
    purge_seed_artifacts(run_dir, batch_seeds)

    base_env, env_params = make_env(
        cfg, concurrent_worlds=cfg.num_seeds * cfg.rl_alg.num_envs
    )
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
        reset_strategy=ResetStrategy.FULL,  # need full to pass curriculum info
        auto_reset_options=None,
    )
    env = LogWrapper(env)
    env = VectorizeWrapper(env)

    seeds = jnp.arange(seed_start, seed_start + cfg.num_seeds)
    keys = jax.vmap(jax.random.key)(seeds)
    split = jax.vmap(jax.random.split)(keys)
    keys, model_keys = split[:, 0], split[:, 1]

    make_models = eqx.filter_vmap(build_model, in_axes=(None, None, None, None, 0))
    models = make_models(
        cfg.model,
        env.observation_space(env_params).shape,
        env.action_space(env_params),
        env.alphabet,
        model_keys,
    )

    rl_alg: RLAlgorithm = hydra.utils.instantiate(cfg.rl_alg)
    train = eqx.filter_vmap(
        rl_alg.train, in_axes=(eqx.if_array(0), None, None, 0, None, None, 0)
    )
    train = eqx.filter_jit(train)

    if cfg.wandb.use_wandb:
        import wandb

        settings = wandb.Settings(silent=True)

        wandb_runs = [
            wandb.init(
                reinit="create_new",
                project=cfg.wandb.project,
                group=run_id,
                config=OmegaConf.to_container(cfg, resolve=True)
                | {"seed": seed_start + i},  # type: ignore
                name=f"{run_id}_{seed_start + i}",
                settings=settings,
            )
            for i in range(cfg.num_seeds)
        ]
    else:
        wandb_runs = None

    logger.info("Compiling training function...")
    start_time = time.time()
    cb = make_callback(cfg, wandb_runs)
    compiled = train.lower(
        models, env, env_params, keys, cb, cfg.save_freq, seeds
    ).compile()
    logger.info(f"Compilation completed in {time.time() - start_time:.2f} seconds")

    logger.info("Starting training")
    cb = make_callback(cfg, wandb_runs)
    models = jax.block_until_ready(
        compiled(models, env, env_params, keys, cb, cfg.save_freq, seeds)
    )
    end_time = time.time()
    logger.info(f"Training completed in {end_time - start_time:.2f} seconds")

    # One file per seed, so a later batch training into this same directory writes
    # disjoint filenames instead of overwriting this one. Eval globs them back into a
    # single batched model, so there is no merge step.
    #
    # Stores the array partition only (not the combined module), matching what the
    # checkpoint callback writes — so a final model and a checkpoint deserialise
    # against the same template.
    final_params, _ = eqx.partition(models, eqx.is_array)
    # The alphabet is recorded, not just the config hash: eval sizes its own alphabet to the
    # formula set, so a model is routinely loaded over a different one. A `pred_inst` model is
    # portable across alphabets and a `placeholder`/`naive` one is not, and without this the
    # latter's failure is a bare pair of shapes.
    alphabet_counts = dict(env.alphabet.counts_by_name)
    for i, seed in enumerate(batch_seeds):
        eqx_utils.save(
            model_filename(seed),
            jax.tree.map(lambda x, i=i: x[i], final_params),
            metadata={
                "seed": seed,
                "config_hash": run_config_hash,
                "alphabet_counts": alphabet_counts,
            },
        )
    logger.info(
        "Saved %d model(s) to %s",
        len(batch_seeds),
        ", ".join(model_filename(s) for s in batch_seeds),
    )

    if wandb_runs is not None:
        for run in wandb_runs:
            run.finish()


def _episode_stats(
    mask: jax.Array,
    outcomes: jax.Array,
    returns: jax.Array,
    lengths: jax.Array,
    crashes: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Outcome rates, mean return and mean length over the episodes selected by ``mask``.

    An empty selection reports NaN, which wandb draws as a gap rather than as a rate of zero.
    """
    n = jnp.sum(mask)
    mean = lambda x: jnp.where(n > 0, jnp.sum(jnp.where(mask, x, 0.0)) / n, jnp.nan)
    masks = classify_outcomes(outcomes, crashes)
    stats = {
        "success_rate": mean(masks.success),
        "timeout_rate": mean(masks.timeout),
        "violation_rate": mean(masks.violation),
        "avg_return": mean(returns),
        "avg_episode_length": mean(lengths),
        "num_episodes": n.astype(jnp.float32),
    }
    return stats if crashes is None else stats | {"crash_rate": mean(masks.crash)}


def make_callback(cfg: DictConfig, wandb_runs: list | None = None):
    """Create a callback function to log progress and save model checkpoints."""

    start_time = time.time()
    last_saved_idx: dict[int, int] = {}

    def callback(
        metric: dict[str, jax.Array],
        model_params: jax.Array,
        seed: jax.Array,
        step: jax.Array,
    ):
        # estimate remaining training time
        seconds = time.time() - start_time
        sps = step / seconds
        remaining = int((cfg.rl_alg.total_timesteps - step) / sps)
        remaining = str(datetime.timedelta(seconds=remaining))

        # episode statistics over the most recent window of completed episodes
        window = lambda key: metric[key][metric["done"]][
            -cfg.curriculum_wrapper.pooled_window :
        ]
        window_returns = window("episode_return")
        # The curriculum wrapper classifies the outcome itself; the reward sign only agrees
        # with it while nothing adds a shaping term to the return.
        window_outcomes = (
            window("signed_outcome")
            if "signed_outcome" in metric
            else jnp.sign(window_returns)
        )
        window_crashes = (
            window("env_terminated").astype(bool)
            if "env_terminated" in metric
            else None
        )
        if window_returns.size == 0:
            avg_returns = jnp.array(0.0)
            success_rate = jnp.array(0.0)
            timeout_rate = jnp.array(0.0)
            violation_rate = jnp.array(0.0)
            crash_rate = jnp.array(0.0)
            terminated_success_rate = jnp.array(0.0)
            avg_ep_length = jnp.array(0.0)
            avg_stage = jnp.array(-1.0)
            min_stage = jnp.array(-1.0)
            max_stage = jnp.array(-1.0)
            avg_sparse_returns = None
            task_metrics: dict[str, jax.Array] = {}
        else:
            window_lengths = window("episode_length")
            stats = _episode_stats(
                jnp.ones_like(window_outcomes, dtype=bool),
                window_outcomes,
                window_returns,
                window_lengths,
                window_crashes,
            )
            avg_returns = stats["avg_return"]
            success_rate = stats["success_rate"]
            timeout_rate = stats["timeout_rate"]
            violation_rate = stats["violation_rate"]
            crash_rate = stats.get("crash_rate", jnp.array(0.0))
            avg_ep_length = stats["avg_episode_length"]
            # Reward shaping adds a progression term to `avg_return`; the sparse return is the
            # one a shaped and an unshaped run can be compared on. Absent without shaping.
            avg_sparse_returns = (
                jnp.mean(window("sparse_episode_return"))
                if "sparse_episode_return" in metric
                else None
            )
            n_terminated = jnp.sum(window_outcomes != 0)
            terminated_success_rate = jnp.where(
                n_terminated > 0,
                jnp.sum(window_outcomes > 0) / n_terminated,
                jnp.array(0.0),
            )

            # Split by task type: at the mixed curriculum stages an overall success rate
            # cannot say whether reach-avoid, reach-stay or both are failing.
            task_metrics = {}
            if "is_reach_stay" in metric:
                is_stay = window("is_reach_stay").astype(bool)
                for name, mask in (("reach_avoid", ~is_stay), ("reach_stay", is_stay)):
                    task_metrics |= {
                        f"{k}_{name}": v
                        for k, v in _episode_stats(
                            mask,
                            window_outcomes,
                            window_returns,
                            window_lengths,
                            window_crashes,
                        ).items()
                    }

            window_stages = window("curriculum_stage")
            avg_stage = jnp.mean(window_stages)
            min_stage = jnp.min(window_stages)
            max_stage = jnp.max(window_stages)

        # log progress (include alpha/entropy/target_entropy when present in train_metrics)
        tm = metric.get("train_metrics", {})
        alpha = tm.get("alpha")
        entropy = tm.get("entropy")
        target_entropy = tm.get("target_entropy")
        extras = ""
        if avg_sparse_returns is not None:
            extras += f" | ret_sparse {float(avg_sparse_returns):.2f}"
        if alpha is not None:
            extras += f" | alpha {float(jnp.mean(alpha)):.4f}"
        if entropy is not None:
            extras += f" | H {float(jnp.mean(entropy)):.3f}"
        if target_entropy is not None:
            extras += f" | H_target {float(jnp.mean(target_entropy)):.3f}"
        for diag_key in (
            "approx_kl",
            "clip_fraction",
            "continuity_cost",
            "continuity_cost_mean_action",
        ):
            diag = tm.get(diag_key)
            if diag is not None:
                extras += f" | {diag_key} {float(jnp.nanmean(diag)):.4g}"
        if task_metrics and float(task_metrics["num_episodes_reach_stay"]) > 0:
            extras += (
                f" | SR ra/rs {float(task_metrics['success_rate_reach_avoid']):.2f}"
                f"/{float(task_metrics['success_rate_reach_stay']):.2f}"
            )
        logger.info(
            f"seed {seed} | step {step} | ret {avg_returns:.2f} | stage {avg_stage:.2f} ({min_stage:.2f}, {max_stage:.2f}) | sps {int(sps)} | eta {remaining}{extras}"
        )

        # save checkpoint
        checkpoint_freq = cfg.get("checkpoint_freq", None) or cfg.save_freq
        seed_key = int(seed)
        cur_idx = int(step) // int(checkpoint_freq)
        if cur_idx >= 1 and cur_idx > last_saved_idx.get(seed_key, 0):
            last_saved_idx[seed_key] = cur_idx
            folder = Path("checkpoints")
            folder.mkdir(parents=True, exist_ok=True)
            filename = folder / f"model_seed{seed}_step{step}.eqx"
            eqx_utils.save(filename, model_params)

        # log to wandb
        if wandb_runs is not None:
            wandb = wandb_runs[int(seed) - int(cfg.get("seed_start", 0))]
            log_dict = {
                "avg_return": float(avg_returns),
                "success_rate": float(success_rate),
                "timeout_rate": float(timeout_rate),
                "violation_rate": float(violation_rate),
                "crash_rate": float(crash_rate),
                "terminated_success_rate": float(terminated_success_rate),
                "avg_episode_length": float(avg_ep_length),
                "avg_curriculum_stage": float(avg_stage),
                "min_curriculum_stage": float(min_stage),
                "max_curriculum_stage": float(max_stage),
                "steps_per_second": int(sps),
            }
            if avg_sparse_returns is not None:
                log_dict["avg_sparse_return"] = float(avg_sparse_returns)
            log_dict |= {k: float(v) for k, v in task_metrics.items()}
            if "train_metrics" in metric:
                # nanmean so a metric left undefined on some of the rollouts in the
                # batch still reports over the rest
                log_dict |= {
                    k: float(jnp.nanmean(v)) for k, v in metric["train_metrics"].items()
                }
            wandb.log(log_dict, step=int(step))

        # log to csv
        return_values = metric["episode_return"][metric["done"]].tolist()
        lengths = metric["episode_length"][metric["done"]].tolist()
        stages = metric["curriculum_stage"][metric["done"]].tolist()
        timesteps = (
            metric["total_step"][metric["done"]] * cfg.rl_alg.num_envs
        ).tolist()
        df = pd.DataFrame(
            {
                "timestep": timesteps,
                "return": return_values,
                "length": lengths,
                "curriculum_stage": stages,
            }
        )
        df["seed"] = int(seed)
        df.to_csv(
            "logs.csv", mode="a", header=not Path("logs.csv").exists(), index=False
        )

    return callback


def build_model(
    model_cfg: DictConfig,
    obs_shape: tuple[int, ...],
    act_space: Space,
    alphabet: Alphabet,
    key: jax.Array,
) -> ActorCritic:
    model_fn = hydra.utils.instantiate(
        model_cfg,
        obs_shape=obs_shape,
        key=key,
        _partial_=True,
    )
    # Neither the space nor the alphabet may go through `hydra.utils.instantiate`: OmegaConf would
    # convert the space and outright reject the alphabet (a frozen dataclass). Both ride the
    # partial's call instead.
    model: ActorCritic = model_fn(act_space=act_space, alphabet=alphabet)
    return model


if __name__ == "__main__":
    main()
