"""The X2 `pos` predicate's learned robustness: features, deployment record, and expert data.

Features are per (drone, instance): the drone's normalised position, 6D orientation and
heading-frame velocity over `max_lin_vel` -- the same values its observation reports -- and the
instance's normalised target. One net scores every drone; a `pos` instance's T̂ is the minimum
over drones, the robustness form of the label's "some drone within tol".
"""

import dataclasses
import logging
import time

import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments.predicates import Domain
from platoltl.environments.x2_drones_env.control import rotate_yaw_inverse, yaw
from platoltl.environments.x2_drones_env.expert import pos_expert_action
from platoltl.utils.rotation import quat_to_sixd

logger = logging.getLogger(__name__)

POS_FEATURE_LAYOUT = "x2-pos-v1"
BODY_FEATURE_DIM = 12
POS_FEATURE_DIM = BODY_FEATURE_DIM + 3


def body_features(
    positions, quats, velocities, pos_domain: Domain, max_lin_vel: float
) -> jax.Array:
    """``(..., 12)`` per-drone features from world-frame state, leading axes preserved."""
    return jnp.concatenate(
        [
            pos_domain.normalize(positions),
            quat_to_sixd(quats),
            rotate_yaw_inverse(yaw(quats), velocities) / max_lin_vel,
        ],
        axis=-1,
    )


def pos_features(state, pos_domain: Domain, max_lin_vel: float) -> jax.Array:
    """``(num_bodies, count, 15)``: every drone paired with every `pos` instance's target."""
    bodies = body_features(
        state.positions, state.quats, state.velocities, pos_domain, max_lin_vel
    )
    targets = pos_domain.normalize(state.pred_inst_params.pos.pos_0)
    b, c = bodies.shape[0], targets.shape[0]
    return jnp.concatenate(
        [
            jnp.broadcast_to(bodies[:, None], (b, c, BODY_FEATURE_DIM)),
            jnp.broadcast_to(targets[None], (b, c, 3)),
        ],
        axis=-1,
    )


def pos_deployment(params, pos_domain: Domain) -> dict:
    """The environment values a `pos` artifact's labels and features depend on."""
    return {
        "dt": params.dt,
        "max_lin_vel": params.max_lin_vel,
        "pos_tol": float(pos_domain.tol),
        "pos_low": np.asarray(pos_domain.low).tolist(),
        "pos_high": np.asarray(pos_domain.high).tolist(),
    }


def collect_pos_data(  # noqa: PLR0913
    env,
    params,
    key: jax.Array,
    *,
    num_rollouts: int,
    chunk: int,
    horizon: int,
    prefix_max: int,
    no_prefix_frac: float,
    ou_theta: float,
    ou_sigma: float,
    cruise_frac: float,
    near_frac: float,
    near_band: float,
    brake_accel: float,
    stop_gain: float,
) -> tuple[dict, dict]:
    """Expert time-to-go samples for drone 0, from perturbed starts.

    Each rollout runs a prefix of up to `prefix_max` steps -- an OU process on every drone's
    command, or with probability `cruise_frac` its initial command held -- then hands drone 0 to
    the braking expert toward instance 0. With probability `near_frac` drone 0 instead spawns
    within `near_band` beyond the ball with a random velocity up to `max_lin_vel`. A sample is
    every pre-step expert state up to the first entry, labelled with the seconds to that entry.
    Rollouts that terminate, start inside, or never enter within `horizon` contribute nothing.

    Returns ``(data, stats)``: `data` holds `features`, `time_to_go`, `roll_id`, `step` as numpy arrays.
    """
    pos_domain = env.alphabet.spec("pos").args[0]
    tol, dt = float(pos_domain.tol), params.dt
    total = prefix_max + horizon
    act_dim = params.num_bodies * 4

    def rollout(key):
        ks = jax.random.split(key, 11)
        state, _ = env.reset(ks[0], None, params)
        target = state.pred_inst_params.pos.pos_0[0]
        u = jax.random.normal(ks[1], (3,))
        u = u / jnp.linalg.norm(u)
        bound = pos_domain.high[0] - 0.5
        near_pos = jnp.clip(
            target + (tol + near_band * jax.random.uniform(ks[2])) * u, -bound, bound
        )
        vd = jax.random.normal(ks[3], (3,))
        near_vel = (
            vd / jnp.linalg.norm(vd) * params.max_lin_vel * jax.random.uniform(ks[4])
        )
        near = jax.random.uniform(ks[5]) < near_frac
        data = state.data
        qpos = data.qpos.at[0:3].set(jnp.where(near, near_pos, data.qpos[0:3]))
        qvel = data.qvel.at[0:3].set(jnp.where(near, near_vel, data.qvel[0:3]))
        state = dataclasses.replace(state, data=data.replace(qpos=qpos, qvel=qvel))

        no_prefix = jax.random.uniform(ks[6]) < no_prefix_frac
        prefix_len = jnp.where(
            no_prefix, 0, jax.random.randint(ks[7], (), 1, prefix_max + 1)
        )
        cruise = jax.random.uniform(ks[8]) < cruise_frac
        theta = jnp.where(cruise, 0.0, ou_theta)
        sigma = jnp.where(cruise, 0.0, ou_sigma)
        a0 = jax.random.uniform(ks[9], (act_dim,), minval=-1, maxval=1)
        noise = jax.random.normal(ks[10], (total, act_dim))

        def body(carry, inp):
            state, a_ou = carry
            t, eps = inp
            feat = body_features(
                state.positions[0],
                state.quats[0],
                state.velocities[0],
                pos_domain,
                params.max_lin_vel,
            )
            a_ou = jnp.clip(
                a_ou - theta * a_ou * dt + sigma * jnp.sqrt(dt) * eps, -1.0, 1.0
            )
            a_exp = pos_expert_action(state, target, 0, params, brake_accel, stop_gain)
            s2 = env.step(
                jax.random.key(0), state, jnp.where(t < prefix_len, a_ou, a_exp), params
            ).state
            d_after = jnp.linalg.norm(s2.positions[0] - target)
            term = jnp.any(
                env._wall_clearances(s2.positions) < 0.0
            ) | env._separation_breached(s2.positions, params)
            return (s2, a_ou), (feat, d_after, term)

        d0 = jnp.linalg.norm(state.positions[0] - target)
        _, (feat, d_after, term) = jax.lax.scan(
            body, (state, a0), (jnp.arange(total), noise)
        )
        return prefix_len, d0, pos_domain.normalize(target), feat, d_after, term

    run = jax.jit(jax.vmap(rollout))
    keys = jax.random.split(key, num_rollouts)
    start = time.time()
    parts = []
    for i in range(0, num_rollouts, chunk):
        parts.append(jax.device_get(run(keys[i : i + chunk])))
        logger.info(
            "collected %d/%d rollouts  %.1fs",
            min(i + chunk, num_rollouts),
            num_rollouts,
            time.time() - start,
        )
    prefix_len, d0, target_n, feat, d_after, term = (
        np.concatenate(x) for x in zip(*parts, strict=True)
    )
    elapsed = time.time() - start

    n = num_rollouts
    t_idx = np.arange(total)[None, :]
    first_term = np.where(term.any(1), term.argmax(1), total)
    d_takeover = np.where(
        prefix_len > 0, d_after[np.arange(n), np.maximum(prefix_len - 1, 0)], d0
    )
    prefix_term = first_term < prefix_len
    started_inside = ~prefix_term & (d_takeover <= tol)
    entry = (d_after <= tol) & (t_idx >= prefix_len[:, None])
    first_entry = np.where(entry.any(1), entry.argmax(1), total)
    ok = ~prefix_term & ~started_inside & entry.any(1) & (first_entry < first_term)

    mask = (
        ok[:, None] & (t_idx >= prefix_len[:, None]) & (t_idx <= first_entry[:, None])
    )
    roll_id, step = np.nonzero(mask)
    data = {
        "features": np.concatenate(
            [feat[roll_id, step], target_n[roll_id]], axis=1
        ).astype(np.float32),
        "time_to_go": ((first_entry[roll_id] - step + 1) * dt).astype(np.float32),
        "roll_id": roll_id,
        "step": step,
    }
    stats = {
        "rollouts": n,
        "collect_seconds": elapsed,
        "env_steps_per_s": n * total / elapsed,
        "prefix_terminated": int(prefix_term.sum()),
        "started_inside": int(started_inside.sum()),
        "ok": int(ok.sum()),
        "expert_failed": int((~prefix_term & ~started_inside & ~ok).sum()),
        "samples": len(roll_id),
    }
    return data, stats
