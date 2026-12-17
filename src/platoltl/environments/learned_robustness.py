"""Robustness margins learned from a scripted expert's time-to-go.

A learned metric regresses ``T``, the seconds a predicate's expert takes from a state to first
satisfy the predicate, and reads the margin as ``g = 0`` where the label holds and ``-max(T̂, dt)``
elsewhere. The label still decides the sign, so ``label_from_margin(g)`` equals the label by
construction.

An artifact is written by `scripts/train/pretrain_robustness.py`. It records the deployment it was
collected under, and `load_time_to_go` refuses an environment whose deployment differs.
"""

import logging
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from platoltl.utils import eqx_utils

logger = logging.getLogger(__name__)

# Float deployment values are compared to this relative tolerance, so a value round-tripped through
# JSON or a config still matches.
_DEPLOYMENT_RTOL = 1e-6


class TimeToGoNet(eqx.Module):
    """Features -> predicted seconds to first satisfaction. Trained on ``T / t_norm``."""

    mlp: eqx.nn.MLP
    t_norm: float = eqx.field(static=True)

    def __call__(self, features: jax.Array) -> jax.Array:
        return self.mlp(features) * self.t_norm


def build_time_to_go_net(
    key: jax.Array, in_size: int, width: int, depth: int, t_norm: float
) -> TimeToGoNet:
    """The one construction path for a net, so training and loading cannot diverge."""
    mlp = eqx.nn.MLP(in_size, "scalar", width, depth, activation=jax.nn.silu, key=key)
    return TimeToGoNet(mlp=mlp, t_norm=t_norm)


def time_to_go_margin(t_hat: jax.Array, satisfied: jax.Array, dt: float) -> jax.Array:
    """``0`` where `satisfied`, else ``-max(t_hat, dt)``: strictly negative off the label."""
    return jnp.where(satisfied, 0.0, -jnp.maximum(t_hat, dt))


def fit_time_to_go(  # noqa: PLR0913
    key: jax.Array,
    features: np.ndarray,
    time_to_go: np.ndarray,
    roll_id: np.ndarray,
    step: np.ndarray,
    *,
    width: int,
    depth: int,
    t_norm: float,
    steps: int,
    batch: int,
    lr: float,
    holdout: float,
    log_every: int = 5000,
) -> tuple[TimeToGoNet, dict]:
    """Fit a net by MSE on ``time_to_go / t_norm`` and report held-out quality.

    The holdout is drawn by rollout, so held-out samples never share a trajectory with training
    ones. `step` orders samples within a rollout; the report's `frac_steps_decreasing` reads T̂
    along consecutive held-out steps of one rollout.
    """
    k_split, k_net, k_batch = jax.random.split(key, 3)
    rolls = np.unique(roll_id)
    rng = np.random.default_rng(np.asarray(jax.random.key_data(k_split)).ravel())
    held = np.isin(roll_id, rng.choice(rolls, int(holdout * len(rolls)), replace=False))
    x_tr, t_tr = jnp.asarray(features[~held]), jnp.asarray(time_to_go[~held] / t_norm)
    x_te, t_te = features[held], time_to_go[held]

    net = build_time_to_go_net(k_net, features.shape[1], width, depth, t_norm)
    opt = optax.adam(optax.cosine_decay_schedule(lr, steps))
    opt_state = opt.init(eqx.filter(net, eqx.is_array))

    @eqx.filter_jit
    def train_step(net, opt_state, key, x_tr, t_tr):
        idx = jax.random.randint(key, (batch,), 0, x_tr.shape[0])

        def loss_fn(net):
            return jnp.mean((jax.vmap(net.mlp)(x_tr[idx]) - t_tr[idx]) ** 2)

        loss, grads = eqx.filter_value_and_grad(loss_fn)(net)
        updates, opt_state = opt.update(grads, opt_state, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, updates), opt_state, loss

    predict = eqx.filter_jit(lambda net, x: jax.vmap(net)(x))

    def predict_np(net, x, chunk=1 << 18):
        return np.concatenate(
            [
                np.asarray(predict(net, jnp.asarray(x[i : i + chunk])))
                for i in range(0, len(x), chunk)
            ]
        )

    start = time.time()
    for i, k in enumerate(jax.random.split(k_batch, steps)):
        net, opt_state, loss = train_step(net, opt_state, k, x_tr, t_tr)
        if i % log_every == 0 or i == steps - 1:
            logger.info(
                "fit step %d/%d  train mse(norm) %.2e  %.0fs",
                i,
                steps,
                float(loss),
                time.time() - start,
            )

    err = predict_np(net, x_te) - t_te
    pred = err + t_te
    same = (roll_id[held][1:] == roll_id[held][:-1]) & (
        step[held][1:] == step[held][:-1] + 1
    )
    report = {
        "train_seconds": time.time() - start,
        "train_samples": int((~held).sum()),
        "heldout_samples": int(held.sum()),
        "heldout_r2": float(1 - np.sum(err**2) / np.sum((t_te - t_te.mean()) ** 2)),
        "heldout_rmse_s": float(np.sqrt(np.mean(err**2))),
        "frac_steps_decreasing": float(np.mean(np.diff(pred)[same] < 0)),
    }
    return net, report


def save_time_to_go(path: Path | str, net: TimeToGoNet, metadata: dict) -> None:
    """Write `net`'s weights and the metadata `load_time_to_go` rebuilds and checks it from.

    `metadata` must carry `in_size`, `width`, `depth`, `feature_layout` and `deployment`.
    """
    params, _ = eqx.partition(net, eqx.is_array)
    eqx_utils.save(path, params, metadata={**metadata, "t_norm": net.t_norm})


def _deployment_mismatches(saved: dict, expected: dict) -> list[str]:
    bad = []
    for name, want in expected.items():
        have = saved.get(name)
        if have is None:
            bad.append(f"{name}: artifact records none, deployment has {want}")
        elif not np.allclose(
            np.asarray(have, float),
            np.asarray(want, float),
            rtol=_DEPLOYMENT_RTOL,
            atol=0.0,
        ):
            bad.append(f"{name}: artifact {have}, deployment {want}")
    return bad


def load_time_to_go(
    path: Path | str, feature_layout: str, deployment: dict
) -> TimeToGoNet:
    """Rebuild a net saved by `save_time_to_go`, for an environment described by `deployment`.

    A relative path is taken against `DATA_DIR`. Raises unless the artifact's feature layout and
    every entry of `deployment` match what it was collected under: a mismatch silently scores
    states the net never saw.
    """
    # Imported here: `platoltl/__init__` imports the environments while defining `DATA_DIR`.
    from platoltl import DATA_DIR

    path = Path(path)
    if not path.is_absolute():
        path = DATA_DIR / path
    metadata = eqx_utils.load_metadata(path)
    if metadata.get("feature_layout") != feature_layout:
        raise ValueError(
            f"{path} was trained on feature layout {metadata.get('feature_layout')!r}, but this "
            f"build computes {feature_layout!r}. Retrain with scripts/train/pretrain_robustness.py."
        )
    bad = _deployment_mismatches(metadata["deployment"], deployment)
    if bad:
        raise ValueError(
            f"{path} was collected under a different deployment ({'; '.join(bad)}). Restore those "
            "environment parameters, or retrain with scripts/train/pretrain_robustness.py."
        )
    template = build_time_to_go_net(
        jax.random.key(0),
        metadata["in_size"],
        metadata["width"],
        metadata["depth"],
        metadata["t_norm"],
    )
    params, static = eqx.partition(template, eqx.is_array)
    return eqx.combine(eqx_utils.load(path, params), static)
