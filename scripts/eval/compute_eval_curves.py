"""Compute evaluation curves by evaluating model checkpoints over time on a fixed set of
formulas. Saves results to a CSV file for later plotting (see scripts/plot/eval_curves.py).
"""

import csv
import logging
import os
import time

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
from jax.experimental import io_callback
from jaxtyping import PyTree
from omegaconf import DictConfig
from tqdm import tqdm

from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from platoltl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from platoltl.eval.outcomes import classify_outcomes
from platoltl.eval.utils import (
    build_eval_samplers,
    discover_checkpoints,
    eval_concurrent_worlds,
    get_formulas_tag,
    load_checkpoint_batch,
    make_eval_fn,
)
from platoltl.utils.hydra_utils import make_env

logger = logging.getLogger(__name__)


@hydra.main(version_base="1.1", config_path="../../conf", config_name="eval_curves")
def main(cfg: DictConfig):  # noqa: PLR0915
    logger.info("JAX default backend: %s", jax.default_backend())
    # build environment
    base_env, env_params = make_env(cfg, concurrent_worlds=eval_concurrent_worlds(cfg))
    env = hydra.utils.call(
        cfg.alg.wrap_env, base_env, cfg, base_env, env_params, training=False
    )
    env = TimeLimitWrapper(env)
    env = VectorizeWrapper(env)

    # preprocess formulas
    logger.info("Processing formulas...")
    formulas: PyTree = hydra.utils.call(cfg.alg.preprocess_formulas, cfg.formulas, env)
    logger.info(f"Processed {len(cfg.formulas)} formulas.")

    # build eval samplers
    key = jax.random.key(0)
    key, sampler_key = jax.random.split(key)
    eval_samplers = build_eval_samplers(sampler_key, cfg, base_env, env_params)

    # discover checkpoints (file paths only, no loading yet)
    step_to_files, make_model, seeds, sorted_steps = discover_checkpoints(
        cfg, env, env_params
    )
    num_curve_points = cfg.eval.num_curve_points
    if num_curve_points is not None and num_curve_points < len(sorted_steps):
        if num_curve_points < 2:  # noqa: PLR2004
            raise ValueError(
                f"eval.num_curve_points must be >= 2 (first and final checkpoint), got {num_curve_points}"
            )
        last = len(sorted_steps) - 1
        indices = sorted(
            {round(i * last / (num_curve_points - 1)) for i in range(num_curve_points)}
        )
        sorted_steps = [sorted_steps[i] for i in indices]
        logger.info(
            f"Thinned to {len(sorted_steps)} evenly spaced checkpoints: {sorted_steps}"
        )
    num_seeds = len(seeds)

    # set up evaluator
    eval_fn = make_eval_fn(
        cfg, num_seeds, num_formulas=len(cfg.formulas), return_trajs=False
    )

    # split checkpoints into memory-bounded batches
    checkpoints_per_batch = cfg.eval.checkpoints_per_batch
    if checkpoints_per_batch == "all":
        batches = [sorted_steps]
    else:
        batches = [
            sorted_steps[i : i + checkpoints_per_batch]
            for i in range(0, len(sorted_steps), checkpoints_per_batch)
        ]

    # evaluate batch by batch, loading and discarding params each time
    logger.info("Starting evaluation...")
    start = time.time()
    pbar = tqdm(total=len(sorted_steps), desc="Evaluating checkpoints", leave=False)

    def update_progress():
        pbar.update(1)  # important: do not return anything

    def make_eval_timestep(static):
        def eval_timestep(key, agent_params):
            agent = eqx.combine(agent_params, static)
            key, eval_key = jax.random.split(key)
            (
                returns,
                outcomes,
                lengths,
                _,
                continuity_cost,
                continuity_cost_mean_action,
                entropy,
                crashed,
                _,
            ) = eval_fn(
                agent,
                env,
                env_params,
                formulas,
                eval_key,
                eval_samplers,
            )  # shape: (num_seeds, num_formulas, num_episodes)
            io_callback(update_progress, None)
            return key, (
                returns,
                outcomes,
                lengths,
                continuity_cost,
                continuity_cost_mean_action,
                entropy,
                crashed,
            )

        return eval_timestep

    all_returns = []
    all_outcomes = []
    all_lengths = []
    all_continuity_cost = []
    all_continuity_cost_mean_action = []
    all_entropy = []
    all_crashed = []
    key, eval_key = jax.random.split(key)

    for batch_steps in batches:
        key, model_key = jax.random.split(key)
        models = load_checkpoint_batch(
            step_to_files, make_model, batch_steps, num_seeds, key=model_key
        )
        agents = hydra.utils.instantiate(cfg.alg.agent, models)
        params, static = eqx.partition(agents, eqx.is_array)

        eval_key, batch_key = jax.random.split(eval_key)
        (
            _,
            (
                batch_returns,
                batch_outcomes,
                batch_lengths,
                batch_continuity_cost,
                batch_continuity_cost_mean_action,
                batch_entropy,
                batch_crashed,
            ),
        ) = jax.lax.scan(make_eval_timestep(static), batch_key, params)
        # shape: (batch_n, num_seeds, num_formulas, num_episodes)
        jax.block_until_ready(batch_returns)
        all_returns.append(batch_returns)
        all_outcomes.append(batch_outcomes)
        all_lengths.append(batch_lengths)
        all_continuity_cost.append(batch_continuity_cost)
        all_continuity_cost_mean_action.append(batch_continuity_cost_mean_action)
        all_entropy.append(batch_entropy)
        all_crashed.append(batch_crashed)

    pbar.close()
    logger.info(f"Evaluation completed in {time.time() - start:.2f} seconds.")

    returns = jnp.concatenate(all_returns, axis=0)
    outcomes = jnp.concatenate(all_outcomes, axis=0)
    lengths = jnp.concatenate(all_lengths, axis=0)
    continuity_cost = jnp.concatenate(all_continuity_cost, axis=0)
    continuity_cost_mean_action = jnp.concatenate(
        all_continuity_cost_mean_action, axis=0
    )
    entropy = jnp.concatenate(all_entropy, axis=0)
    crashed = jnp.concatenate(all_crashed, axis=0)
    # shape: (num_checkpoints, num_seeds, num_formulas, num_episodes)
    save_results(
        cfg,
        returns,
        outcomes,
        lengths,
        continuity_cost,
        continuity_cost_mean_action,
        entropy,
        crashed,
        sorted_steps,
        seeds,
    )


def save_results(
    cfg: DictConfig,
    returns: jax.Array,
    outcomes: jax.Array,
    lengths: jax.Array,
    continuity_cost: jax.Array,
    continuity_cost_mean_action: jax.Array,
    entropy: jax.Array,
    crashed: jax.Array,
    checkpoint_steps: list[int],
    seeds: list[int],
):
    """Saves averaged results to a CSV file."""

    formulas_tag = get_formulas_tag()
    csv_path = f"runs/{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}/{cfg.model.backbone.prop_emb_label}/{cfg.rl_alg.name}/{cfg.run}/eval_results_checkpoints__{formulas_tag}.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    if len(seeds) != int(returns.shape[1]):
        raise ValueError(
            f"Got {len(seeds)} seed labels but results for {int(returns.shape[1])} "
            "models; the label list and the seed axis must correspond element-wise."
        )

    fieldnames = [
        "seed",
        "greedy",
        "timestep",
        "metric",
        "length",
        "crash_rate",
        "violation_rate",
        "timeout_rate",
        "success_length",
        "continuity_cost",
        "continuity_cost_mean_action",
        "entropy",
    ]

    rows = []
    for i, step in enumerate(checkpoint_steps):
        # Compute per-seed stats for this timestep
        # shapes: (num_checkpoints, num_seeds, num_formulas, num_episodes)
        r = returns[i]  # (num_seeds, num_formulas, num_episodes)
        out = outcomes[i]
        ep_len = lengths[i]
        cc = continuity_cost[i]
        cc_mean_action = continuity_cost_mean_action[i]
        ent = entropy[i]
        cr = crashed[i]

        mean_returns, mean_lengths = jax.tree.map(
            lambda x: x.mean(axis=-1).mean(axis=-1),
            (r, ep_len),
        )
        mean_continuity_cost = jnp.nanmean(cc, axis=-1).mean(axis=-1)  # (num_seeds,)
        mean_continuity_cost_mean_action = jnp.nanmean(cc_mean_action, axis=-1).mean(
            axis=-1
        )
        mean_entropy = jnp.nanmean(ent, axis=-1).mean(axis=-1)  # (num_seeds,)
        masks = classify_outcomes(out, cr)
        crash_rate = masks.crash.mean(axis=-1).mean(axis=-1)  # (num_seeds,)
        violation_rate = masks.violation.mean(axis=-1).mean(axis=-1)
        timeout_rate = masks.timeout.mean(axis=-1).mean(axis=-1)

        success_mask = r > 0  # (num_seeds, num_formulas, num_episodes)
        n_success = success_mask.sum(axis=(-2, -1)).astype(jnp.float32)  # (num_seeds,)
        sum_success_len = jnp.where(success_mask, ep_len.astype(jnp.float32), 0.0).sum(
            axis=(-2, -1)
        )
        success_length = jnp.where(n_success > 0, sum_success_len / n_success, jnp.nan)

        # CSV rows (per-seed). `seed` is a label, `pos` its slot along the seed axis —
        # a run trained as several seed batches need not have 0-based contiguous
        # seeds, so the two must not be conflated.
        for pos, seed in enumerate(seeds):
            rows.append(
                {
                    "seed": seed,
                    "greedy": bool(cfg.eval.greedy),
                    "timestep": step,
                    "metric": float(mean_returns[pos]),
                    "length": float(mean_lengths[pos]),
                    "crash_rate": float(crash_rate[pos]),
                    "violation_rate": float(violation_rate[pos]),
                    "timeout_rate": float(timeout_rate[pos]),
                    "success_length": float(success_length[pos]),
                    "continuity_cost": float(mean_continuity_cost[pos]),
                    "continuity_cost_mean_action": float(
                        mean_continuity_cost_mean_action[pos]
                    ),
                    "entropy": float(mean_entropy[pos]),
                }
            )

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Wrote results to {csv_path}")


if __name__ == "__main__":
    main()
