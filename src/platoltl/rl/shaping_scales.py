"""The scale reward shaping divides a predicate's margin by, refreshed between rollouts.

`PredInstCurriculumWrapper` maps a margin to a bounded robustness with ``ρ = g / (κ·g̃ + |g|)``.
This module owns the two factors, so PPO and SAC share one definition of them rather than each
carrying a copy that can drift:

* ``g̃`` -- the static scale, in the predicate's own units. Estimated once, from the first rollout
  in which the predicate is seen unsatisfied often enough to quantify, then frozen. Freezing is
  what keeps the potential a function of state: a scale that kept moving would make Φ depend on
  training history, and PBRS would no longer be policy-invariant.
* ``κ`` -- the dynamic factor, dimensionless and centred at 1, tracking how far the current
  policy typically sits from satisfying the predicate. Clipped, and frozen on a rollout with too
  few samples rather than chasing noise.

Both are frozen for the duration of a rollout, so every sample in it shares one scale. They live
on the wrapper state because that is what survives autoreset; the rows are identical across
environments and this module rewrites all of them together.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree


def update_shaping_scales(
    env_state: PyTree,
    g: jax.Array,
    pred_idx: jax.Array,
    *,
    quantile: float,
    ema_lambda: float,
    kappa_min: float,
    kappa_max: float,
    min_samples: int,
    calibrate_g_tilde: bool = True,
    calibrate_kappa: bool = True,
) -> PyTree:
    """`env_state` with `kappa`, `g_tilde` and `g_tilde_set` refreshed from one rollout.

    `g` is the rollout's margins flattened, `pred_idx` the predicate each one belongs to, in the
    same order. Only negative finite margins count: negative because those are the ones shaping
    acts on, and pooling satisfied ones would shrink the scale towards the tolerance ball's own
    radius; finite because a single `-inf` would carry the quantile to `inf` and freeze `g̃` there,
    sending ρ to 0 for the predicate and disabling its shaping for the rest of training.

    `ema_lambda = 0` pins κ at whatever it was initialised to, which is what leaves an
    unconfigured run unshaped.

    `calibrate_g_tilde=False` / `calibrate_kappa=False` skip the corresponding update, pinning
    the factor at its initial 1 for ablation; with g̃ pinned, κ tracks the raw margin quantile
    within its clip range.
    """
    if not (calibrate_g_tilde or calibrate_kappa):
        return env_state
    kappa, g_tilde, g_tilde_set = (
        env_state.kappa,
        env_state.g_tilde,
        env_state.g_tilde_set,
    )
    abs_g = jnp.abs(g)
    unsatisfied = jnp.logical_and(g < 0, jnp.isfinite(g))

    def per_predicate(
        idx: jax.Array, k: jax.Array, gt: jax.Array, is_set: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        mask = jnp.logical_and(unsatisfied, pred_idx == idx)
        enough = jnp.sum(mask) >= min_samples

        if calibrate_g_tilde:
            # The quantile ignores masked-out entries through NaN rather than a fill value, which
            # any finite choice of would enter the order statistic.
            gt_new = jnp.where(
                jnp.logical_and(enough, ~is_set),
                jnp.nanquantile(jnp.where(mask, abs_g, jnp.nan), quantile),
                gt,
            )
            set_new = jnp.logical_or(is_set, enough)
        else:
            gt_new, set_new = gt, is_set

        if calibrate_kappa:
            q = jnp.clip(
                jnp.nanquantile(jnp.where(mask, abs_g / gt_new, jnp.nan), quantile),
                kappa_min,
                kappa_max,
            )
            # EMA in log space, so the factor is smoothed multiplicatively -- κ is a scale, and a
            # halving and a doubling should move it by the same amount.
            smoothed = jnp.exp(
                (1.0 - ema_lambda) * jnp.log(k) + ema_lambda * jnp.log(q)
            )
            k_new = jnp.where(enough, jnp.clip(smoothed, kappa_min, kappa_max), k)
        else:
            k_new = k

        return k_new, gt_new, set_new

    # Row 0 is representative: every environment carries the same scales.
    new = jax.vmap(per_predicate)(
        jnp.arange(kappa.shape[-1]), kappa[0], g_tilde[0], g_tilde_set[0]
    )
    return eqx.tree_at(
        lambda s: (s.kappa, s.g_tilde, s.g_tilde_set),
        env_state,
        tuple(
            jnp.broadcast_to(value, old.shape)
            for value, old in zip(new, (kappa, g_tilde, g_tilde_set), strict=True)
        ),
    )


def report_scales(
    info: dict, train_metrics: dict, env_state: PyTree
) -> tuple[dict, dict]:
    """`(info, train_metrics)` with the margin samples traded for one scale metric per predicate.

    The samples are one entry per proposition per step and are consumed in-jit; leaving them in
    `info` would push a whole rollout's margins through the logging callback. What is worth
    logging is ``κ·g̃``, the divisor that actually enters ρ.

    A no-op when the rollout carries no shaping samples, so an unshaped run logs neither.
    """
    if "shaping_g" not in info:
        return info, train_metrics
    info = {k: v for k, v in info.items() if k not in ("shaping_g", "shaping_pred_idx")}
    # One key per predicate; the count is a trace-time constant, so it follows the environment.
    scales = jnp.mean(env_state.g_tilde * env_state.kappa, axis=0)
    train_metrics = train_metrics | {
        f"shaping_scale_p{n}": scales[n] for n in range(scales.shape[0])
    }
    return info, train_metrics
