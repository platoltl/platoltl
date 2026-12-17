"""The Ant maze `xy` predicate's learned robustness: features, deployment record, and expert data.

Features are per instance: the partial observation's `position`, `heading`, `velocity`, `yaw_rate`
and `rays`, flattened in that order, then the instance's normalised goal. The velocity and ray
frames follow `command_frame`, so an artifact serves one frame only. One net scores every instance.
"""

import hashlib
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments.predicates import Domain
from platoltl.environments.xy_ant_maze_env import maze
from platoltl.environments.xy_ant_maze_env.expert import xy_expert_action

if TYPE_CHECKING:
    from platoltl.environments.xy_ant_maze_env.xy_ant_maze_env import (
        EnvParams,
        EnvState,
        ObsFeatures,
        XYAntMazeEnv,
    )

logger = logging.getLogger(__name__)

XY_FEATURE_LAYOUT = "xy-ant-maze-v1"
# Observation values ahead of the rays: position 2, heading 2, velocity 2, yaw rate 1.
_OBS_HEAD_DIM = 7
# Proposals per near start, and the clearance beyond `torso_radius` a proposal needs, in metres.
_NEAR_CANDIDATES = 16
_NEAR_CLEARANCE_MARGIN = 0.05
# Bytes of the controller file's SHA-256 a deployment records.
_DIGEST_BYTES = 8


def xy_feature_dim(num_rays: int) -> int:
    """Width of one instance's feature vector."""
    return _OBS_HEAD_DIM + num_rays + 2


def obs_features(obs: "ObsFeatures") -> jax.Array:
    """The partial observation's fields flattened, ``(7 + num_rays,)``; extra fields are ignored."""
    return jnp.concatenate(
        [obs.position, obs.heading, obs.velocity, obs.yaw_rate, obs.rays]
    )


def xy_features(
    env: "XYAntMazeEnv", state: "EnvState", params: "EnvParams"
) -> jax.Array:
    """``(count("xy"), xy_feature_dim)``: the observation paired with every instance's goal."""
    obs = obs_features(env.compute_obs(state, params).features)
    goals = env.alphabet.spec("xy").args[0].normalize(state.pred_inst_params.xy.xy_0)
    return jnp.concatenate(
        [jnp.broadcast_to(obs, (goals.shape[0], obs.shape[0])), goals], axis=-1
    )


def controller_digest(controller_path: str | None) -> list[int]:
    """Leading bytes of the controller file's SHA-256; the digest of no bytes when unset.

    A relative path is taken against `DATA_DIR`.
    """
    if controller_path is None:
        return list(hashlib.sha256(b"").digest()[:_DIGEST_BYTES])
    # Imported here: `platoltl/__init__` imports the environments while defining `DATA_DIR`.
    from platoltl import DATA_DIR

    path = Path(controller_path)
    if not path.is_absolute():
        path = DATA_DIR / path
    return list(hashlib.sha256(path.read_bytes()).digest()[:_DIGEST_BYTES])


def xy_deployment(params: "EnvParams", xy_domain: Domain) -> dict:
    """The environment values an `xy` artifact's labels and features depend on.

    Every value is numeric, as `load_time_to_go` compares them: `body_frame` encodes
    `command_frame`, and `controller_digest` identifies the controller weights.
    """
    return {
        "dt": params.dt,
        "max_lin_vel": params.max_lin_vel,
        "max_ang_vel": params.max_ang_vel,
        "body_frame": params.command_frame == "body",
        "xy_tol": float(xy_domain.tol),
        "xy_low": np.asarray(xy_domain.low).tolist(),
        "xy_high": np.asarray(xy_domain.high).tolist(),
        "num_rays": params.num_rays,
        "ray_range": params.ray_range,
        "torso_radius": params.torso_radius,
        "controller_digest": controller_digest(params.controller_path),
    }


def collect_xy_data(  # noqa: PLR0913
    env: "XYAntMazeEnv",
    params: "EnvParams",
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
    """Expert time-to-go samples toward instance 0, from perturbed starts.

    With probability `near_frac` the torso moves to a free point within `near_band` beyond the goal
    ball, keeping the reset's spawn when no proposal clears the walls. Each rollout then runs a
    prefix of up to `prefix_max` steps of an OU command (or, with probability `cruise_frac`, its
    initial command held), then the expert for up to `horizon` steps. A sample is every pre-step
    expert state up to the first entry, labelled with the seconds to that entry. Rollouts that
    terminate, start inside, or never enter contribute nothing.

    Returns ``(data, stats)``: `data` holds `features`, `time_to_go`, `roll_id`, `step` as numpy arrays.
    """
    xy_domain = env.alphabet.spec("xy").args[0]
    tol, dt = float(xy_domain.tol), params.dt
    total = prefix_max + horizon
    act_dim = env.action_space(params).shape[0]
    min_clear = params.torso_radius + _NEAR_CLEARANCE_MARGIN

    def rollout(key):
        ks = jax.random.split(key, 10)
        state, _ = env.reset(ks[0], None, params)
        goal = state.pred_inst_params.xy.xy_0[0]
        angles = jax.random.uniform(ks[1], (_NEAR_CANDIDATES,), maxval=2 * jnp.pi)
        radii = tol + near_band * jax.random.uniform(ks[2], (_NEAR_CANDIDATES,))
        cands = goal + radii[:, None] * jnp.stack(
            [jnp.cos(angles), jnp.sin(angles)], -1
        )
        clear = jax.vmap(maze.clearance)(cands) >= min_clear
        near = (jax.random.uniform(ks[3]) < near_frac) & jnp.any(clear)
        qpos = state.data.qpos
        qpos = qpos.at[0:2].set(jnp.where(near, cands[jnp.argmax(clear)], qpos[0:2]))
        state = eqx.tree_at(lambda s: s.data.qpos, state, qpos)

        no_prefix = jax.random.uniform(ks[4]) < no_prefix_frac
        prefix_len = jnp.where(
            no_prefix, 0, jax.random.randint(ks[5], (), 1, prefix_max + 1)
        )
        cruise = jax.random.uniform(ks[6]) < cruise_frac
        theta = jnp.where(cruise, 0.0, ou_theta)
        sigma = jnp.where(cruise, 0.0, ou_sigma)
        a0 = jax.random.uniform(ks[7], (act_dim,), minval=-1, maxval=1)
        noise = jax.random.normal(ks[8], (total, act_dim))

        def body(carry, inp):
            state, feat, a_ou = carry
            t, eps = inp
            a_ou = jnp.clip(
                a_ou - theta * a_ou * dt + sigma * jnp.sqrt(dt) * eps, -1.0, 1.0
            )
            a_exp = xy_expert_action(state, goal, params, brake_accel, stop_gain)
            tr = env.step(
                jax.random.key(0), state, jnp.where(t < prefix_len, a_ou, a_exp), params
            )
            d_after = jnp.linalg.norm(tr.state.position - goal)
            next_feat = obs_features(tr.observation.features)
            return (tr.state, next_feat, a_ou), (feat, d_after, tr.terminated)

        feat0 = obs_features(env.compute_obs(state, params).features)
        d0 = jnp.linalg.norm(state.position - goal)
        _, (feat, d_after, term) = jax.lax.scan(
            body, (state, feat0, a0), (jnp.arange(total), noise)
        )
        return prefix_len, d0, xy_domain.normalize(goal), feat, d_after, term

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
