"""Evaluate trained models on a specified set of LTL formulas.

Evaluates all models on all formulas. Saves results to a CSV
file and prints to stdout. Use the batch_size config options
to trade off speed and memory usage during evaluation.
"""

import csv
import logging
import os
import time

import hydra
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from omegaconf import DictConfig

from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from platoltl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from platoltl.eval.outcomes import OutcomeMasks, classify_outcomes
from platoltl.eval.utils import (
    build_eval_samplers,
    eval_concurrent_worlds,
    get_formulas_tag,
    load_batched_models,
    make_eval_fn,
)
from platoltl.utils.hydra_utils import make_env
from platoltl.utils.stats import bootstrap_ci, format_ci

logger = logging.getLogger(__name__)


@hydra.main(version_base="1.1", config_path="../../conf", config_name="eval")
def main(cfg: DictConfig):
    logger.info("JAX default backend: %s", jax.default_backend())
    # build environment
    base_env, env_params = make_env(cfg, concurrent_worlds=eval_concurrent_worlds(cfg))
    env = hydra.utils.call(
        cfg.alg.wrap_env, base_env, cfg, base_env, env_params, training=False
    )
    env = TimeLimitWrapper(env)
    env = VectorizeWrapper(env)

    # preprocess formulas
    logger.info("Preprocessing formulas...")
    formulas: PyTree = hydra.utils.call(cfg.alg.preprocess_formulas, cfg.formulas, env)

    # build eval samplers (one per formula)
    key = jax.random.key(0)
    key, sampler_key = jax.random.split(key)
    eval_samplers = build_eval_samplers(sampler_key, cfg, base_env, env_params)

    # load models and instantiate agents
    key, model_key = jax.random.split(key)
    models, seeds = load_batched_models(cfg, env, env_params, key=model_key)
    agents = hydra.utils.instantiate(cfg.alg.agent, models)

    # set up evaluator
    eval_fn = make_eval_fn(
        cfg, len(seeds), num_formulas=len(cfg.formulas), return_trajs=False
    )

    # evaluate
    key, eval_key = jax.random.split(key)
    logger.info("Starting evaluation...")
    start = time.time()
    (
        returns,
        outcomes,
        lengths,
        _,
        continuity_cost,
        continuity_cost_mean_action,
        entropy,
        crashed,
        divergence,
    ) = eval_fn(
        agents,
        env,
        env_params,
        formulas,
        eval_key,
        eval_samplers,
    )  # shape: (num_seeds, num_formulas, num_episodes)
    jax.block_until_ready(returns)
    logger.info(f"Evaluation completed in {time.time() - start:.2f} seconds.")

    # log to stdout and save to CSV
    log_and_save_results(
        cfg,
        returns,
        outcomes,
        lengths,
        continuity_cost,
        continuity_cost_mean_action,
        entropy,
        crashed,
        env_params.max_steps_in_episode,
        seeds,
        divergence,
    )


DIVERGENCE_COLUMNS = (
    "perceived_success_rate",
    "false_accept_rate",
    "spurious_violation_rate",
    "missed_accept_rate",
    "clean_violation_rate",
    "missed_violation_rate",
    "label_fp_rate",
    "label_fn_rate",
    "ldba_fp_advance_rate",
    "ldba_fn_advance_rate",
    "ldba_mismatch_rate",
    "ldba_desync_frac",
)


def divergence_columns(
    divergence: dict[str, jax.Array], masks: OutcomeMasks, lengths: jax.Array
) -> dict[str, jax.Array]:
    """Per-seed `DIVERGENCE_COLUMNS` from `(num_seeds, num_episodes)` episode sums.

    Episode outcomes compare the perceived verdict (`masks`) with the clean automaton's
    (`clean_outcome`). Label rates are per proposition-step, over clean-false (`label_fp_rate`) or
    clean-true (`label_fn_rate`) propositions. The `ldba_*_advance`/`mismatch` rates are per step
    begun with both automata in the same state; `ldba_desync_frac` is the fraction of steps begun
    apart.
    """
    clean = divergence["clean_outcome"]
    total = lambda k: jnp.sum(divergence[k], axis=1).astype(jnp.float32)
    ratio = lambda num, den: num / jnp.maximum(den, 1.0)
    synced = total("ldba_synced")
    steps = jnp.sum(lengths, axis=1).astype(jnp.float32)
    return {
        "perceived_success_rate": jnp.mean(masks.success, axis=1),
        "false_accept_rate": jnp.mean(masks.success & (clean != 1), axis=1),
        "spurious_violation_rate": jnp.mean(masks.violation & (clean != -1), axis=1),
        "missed_accept_rate": jnp.mean((clean == 1) & ~masks.success, axis=1),
        "clean_violation_rate": jnp.mean(clean == -1, axis=1),
        "missed_violation_rate": jnp.mean((clean == -1) & ~masks.violation, axis=1),
        "label_fp_rate": ratio(total("label_fp"), total("label_neg")),
        "label_fn_rate": ratio(total("label_fn"), total("label_pos")),
        "ldba_fp_advance_rate": ratio(total("ldba_fp_advance"), synced),
        "ldba_fn_advance_rate": ratio(total("ldba_fn_advance"), synced),
        "ldba_mismatch_rate": ratio(total("ldba_mismatch"), synced),
        "ldba_desync_frac": ratio(steps - synced, steps),
    }


def log_and_save_results(  # noqa: PLR0913
    cfg: DictConfig,
    returns: jax.Array,
    outcomes: jax.Array,
    lengths: jax.Array,
    continuity_cost: jax.Array,
    continuity_cost_mean_action: jax.Array,
    entropy: jax.Array,
    crashed: jax.Array,
    max_steps: int,
    seeds: list[int],
    divergence: dict[str, jax.Array] | None = None,
):
    """Logs aggregated results per formula and saves per-seed results to a CSV file."""
    formulas_tag = get_formulas_tag()
    suffix = ""
    if cfg.env.get("max_steps_in_episode") is not None:
        suffix = f"__T{int(cfg.env.max_steps_in_episode)}"
    if cfg.eval.get("checkpoint_step") is not None:
        suffix += f"__ckpt{int(cfg.eval.checkpoint_step)}"
    if cfg.eval.get("results_suffix"):
        suffix += f"__{cfg.eval.results_suffix}"
    csv_path = f"runs/{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}/{cfg.model.backbone.prop_emb_label}/{cfg.rl_alg.name}/{cfg.run}/eval_results__{formulas_tag}{suffix}.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    if len(seeds) != int(returns.shape[0]):
        raise ValueError(
            f"Got {len(seeds)} seed labels but results for {int(returns.shape[0])} "
            "models; the label list and the batch axis must correspond element-wise."
        )

    fieldnames = [
        "seed",
        "greedy",
        "formula",
        "return",
        "length",
        "continuity_cost",
        "continuity_cost_mean_action",
        "entropy",
        "crash_rate",
        "timeout_rate",
        "violation_rate",
    ]
    if divergence is not None:
        fieldnames += list(DIVERGENCE_COLUMNS)

    rows = []
    for i, formula in enumerate(cfg.formulas):
        # Compute per-seed stats
        returns_i = returns[:, i]  # (num_seeds, num_episodes)
        outcomes_i = outcomes[:, i]  # (num_seeds, num_episodes)
        lengths_i = lengths[:, i]  # (num_seeds, num_episodes)
        continuity_cost_i = continuity_cost[:, i]  # (num_seeds, num_episodes)
        continuity_cost_mean_action_i = continuity_cost_mean_action[:, i]
        entropy_i = entropy[:, i]  # (num_seeds, num_episodes)
        crashed_i = crashed[:, i]  # (num_seeds, num_episodes)

        masks = classify_outcomes(outcomes_i, crashed_i)
        crash_rates = jnp.mean(masks.crash, axis=1)  # (num_seeds,)
        timeout_rates = jnp.mean(masks.timeout, axis=1)
        violation_rates = jnp.mean(masks.violation, axis=1)
        div_cols = (
            {}
            if divergence is None
            else divergence_columns(
                {k: v[:, i] for k, v in divergence.items()}, masks, lengths_i
            )
        )

        means = jnp.mean(returns_i, axis=1)  # (num_seeds,)
        cont_cost_means = jnp.nanmean(continuity_cost_i, axis=1)  # (num_seeds,)
        cont_cost_mean_action_means = jnp.nanmean(continuity_cost_mean_action_i, axis=1)
        entropy_means = jnp.nanmean(entropy_i, axis=1)  # (num_seeds,)

        success_mask = returns_i > 0  # (num_seeds, num_episodes)
        success_counts = jnp.sum(success_mask, axis=1)  # (num_seeds,)
        sum_lengths = jnp.sum(lengths_i * success_mask, axis=1)
        avg_lengths = jnp.where(
            success_counts > 0, sum_lengths / success_counts, max_steps
        )

        # Stdout logging (aggregate across seeds, 95% BCa bootstrap CI)
        sr_ci = bootstrap_ci(means)
        len_ci = bootstrap_ci(avg_lengths)
        logger.info("========================================")
        logger.info(f"Formula: {formula}")
        logger.info(f"SR/AV: {format_ci(sr_ci)}")
        logger.info(f"Length: {format_ci(len_ci)}")
        logger.info(f"Continuity cost: {format_ci(bootstrap_ci(cont_cost_means))}")
        logger.info(
            "Continuity cost (mean action): "
            f"{format_ci(bootstrap_ci(cont_cost_mean_action_means))}"
        )
        logger.info(f"Entropy: {format_ci(bootstrap_ci(entropy_means))}")
        logger.info(
            f"Crash: {format_ci(bootstrap_ci(crash_rates))} | "
            f"Timeout: {format_ci(bootstrap_ci(timeout_rates))} | "
            f"Violation: {format_ci(bootstrap_ci(violation_rates))}"
        )
        for k, v in div_cols.items():
            logger.info(f"{k}: {format_ci(bootstrap_ci(v))}")
        if sr_ci.degenerate:
            logger.warning(
                f"All {sr_ci.n} seeds returned an identical success rate; the CI is "
                "zero-width and overconfident, not precise."
            )

        # CSV rows (per-seed). `seed` is a label, `pos` its slot in the batch — with
        # multi-batch runs the seeds need not be 0-based or contiguous, so indexing
        # the arrays by the label would be wrong (and out of bounds for, say, a
        # directory holding only seeds 5-9).
        for pos, seed in enumerate(seeds):
            rows.append(
                {
                    "seed": seed,
                    "greedy": bool(cfg.eval.greedy),
                    "formula": formula,
                    "return": float(means[pos]),
                    "length": float(avg_lengths[pos]),
                    "continuity_cost": float(cont_cost_means[pos]),
                    "continuity_cost_mean_action": float(
                        cont_cost_mean_action_means[pos]
                    ),
                    "entropy": float(entropy_means[pos]),
                    "crash_rate": float(crash_rates[pos]),
                    "timeout_rate": float(timeout_rates[pos]),
                    "violation_rate": float(violation_rates[pos]),
                }
                | {k: float(v[pos]) for k, v in div_cols.items()}
            )

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Wrote results to {csv_path}")


if __name__ == "__main__":
    main()
