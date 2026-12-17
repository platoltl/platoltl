"""The curriculum rung the population trains at, advanced between rollouts.

`PredInstCurriculumWrapper` draws each episode's task from a stage index it carries per
environment. Two decisions move that index, and both live here so PPO and SAC share one definition:

* the **frontier** -- the rung evidence is gathered at. It takes one step when the success rate of
  the episodes drawn there clears the stage's threshold over a full window of them, pooled across
  environments, and once a ``min_coverage`` fraction of environments have contributed an episode
  to that evidence.
* **adoption** -- every environment still behind the frontier takes one rung with probability
  ``adopt`` per update, and draws from it at its next reset.

The final stage has no rung above it. Given a ``final_threshold``, its gate stays on and each pass
increments ``final_stage_passes`` instead of the frontier; PPO reads that count to anneal its
entropy coefficient.

The frontier, the pass count and the evidence window are global. They live replicated on the
wrapper state because that is what survives autoreset; the rows are identical across environments
and this module rewrites all of them together. The adopted stage is per environment.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree

_ROLLOUT_KEYS = (
    "curriculum_episode_done",
    "curriculum_episode_stage",
    "curriculum_frontier_threshold",
)


def update_curriculum_progress(
    env_state: PyTree,
    info: dict,
    key: jax.Array,
    *,
    adopt: float,
    min_coverage: float,
    final_threshold: float | None = None,
) -> PyTree:
    """`env_state` with the frontier advanced and lagging environments migrated, from one rollout.

    `info` carries `curriculum_episode_done`, `curriculum_episode_stage` and
    `curriculum_frontier_threshold`, one entry per environment per step; `signed_outcome` supplies
    the outcome. Only episodes that both ended in this rollout and were drawn at the frontier count
    towards the advancement decision -- an episode drawn at a rung the population has left says
    nothing about the rung it is now trying to clear. The window must be full before it decides, so
    the rate that meets the threshold is always taken over `pooled_window` episodes.

    Advancement additionally requires a `min_coverage` fraction of environments to have completed
    an episode at the frontier since it last moved. The window fills in completion order, and a
    success ends an episode far sooner than a timeout does, so until the slow outcomes have had
    time to arrive the evidence is not a sample of the rung -- it is a sample of its successes.

    Migration is resolved against the frontier the rollout was collected under, so an environment
    never skips a rung: the one the frontier moves to this call is adopted from the next.

    At the final stage (infinite threshold) the gate uses `final_threshold`, and a pass increments
    `final_stage_passes` and clears the evidence as a promotion would. None leaves the final stage
    without a gate.
    """
    frontier = env_state.curriculum_frontier[0]
    threshold = info["curriculum_frontier_threshold"].reshape(-1)[0]
    final = jnp.isinf(threshold)
    if final_threshold is not None:
        threshold = jnp.where(final, final_threshold, threshold)
    num_envs = env_state.adopted_stage.shape[0]
    done = info["curriculum_episode_done"].reshape(-1)
    stage = info["curriculum_episode_stage"].reshape(-1)
    signed = info["signed_outcome"].reshape(-1)

    window = env_state.last_returns.shape[-1]
    index = env_state.returns_index[0]
    counted = jnp.logical_and(done, stage == frontier)
    total = jnp.sum(counted)
    # Entries land in collection order, which the flattened rollout is already in. A rollout can
    # hold more than `window` of them, so only the last `window` are written -- with the rest in
    # they would be duplicate scatter indices, and which one survived would be undefined.
    offset = jnp.cumsum(counted) - 1
    keep = jnp.logical_and(counted, offset >= total - window)
    slot = jnp.where(keep, (index + offset) % window, window)

    success = (signed == 1.0).astype(env_state.last_returns.dtype)
    returns = env_state.last_returns[0].at[slot].set(success, mode="drop")
    raw_returns = env_state.last_raw_returns[0].at[slot].set(signed, mode="drop")
    seen = env_state.current_stage_episodes[0] + total

    # The rollout is laid out (steps, environments), so the environment axis is the trailing one.
    contributed = jnp.logical_or(
        env_state.contributed_at_frontier,
        jnp.any(counted.reshape(-1, num_envs), axis=0),
    )

    # Unwritten slots hold zeros, so the window is required full rather than averaged over what it
    # holds -- a partial window would score the missing episodes as failures.
    passed = (
        (seen >= window)
        & (jnp.mean(contributed) >= min_coverage)
        & (jnp.mean(returns) >= threshold)
    )
    advance = passed & ~final

    behind = env_state.adopted_stage < frontier
    step_up = jnp.logical_and(
        behind, jax.random.uniform(key, env_state.adopted_stage.shape) < adopt
    )

    zeros = jnp.zeros_like(returns)
    updated = (
        frontier + advance,
        env_state.final_stage_passes[0] + (passed & final),
        jnp.where(passed, zeros, returns),
        jnp.where(passed, zeros, raw_returns),
        jnp.where(passed, 0, (index + total) % window),
        jnp.where(passed, 0, seen),
    )
    old = (
        env_state.curriculum_frontier,
        env_state.final_stage_passes,
        env_state.last_returns,
        env_state.last_raw_returns,
        env_state.returns_index,
        env_state.current_stage_episodes,
    )
    env_state = eqx.tree_at(
        lambda s: (
            s.curriculum_frontier,
            s.final_stage_passes,
            s.last_returns,
            s.last_raw_returns,
            s.returns_index,
            s.current_stage_episodes,
            s.contributed_at_frontier,
            s.adopted_stage,
        ),
        env_state,
        (
            *(
                jnp.broadcast_to(value, ref.shape).astype(ref.dtype)
                for value, ref in zip(updated, old, strict=True)
            ),
            # Coverage is evidence for one decision, so the next one starts with none of it.
            jnp.where(passed, False, contributed),
            env_state.adopted_stage + step_up.astype(env_state.adopted_stage.dtype),
        ),
    )
    return env_state


def final_stage_fraction(env_state: PyTree, final_stage_steps: int) -> jax.Array:
    """`min(final_stage_passes, final_stage_steps) / final_stage_steps`; 0 when `final_stage_steps`
    is 0."""
    if final_stage_steps == 0:
        return jnp.zeros((), jnp.float32)
    passes = jnp.minimum(env_state.final_stage_passes[0], final_stage_steps)
    return passes.astype(jnp.float32) / final_stage_steps


def report_progress(
    info: dict, train_metrics: dict, env_state: PyTree, final_stage_steps: int = 0
) -> tuple[dict, dict]:
    """`(info, train_metrics)` with the per-step advancement samples traded for the frontier rung.

    The samples are one entry per environment per step and are consumed in-jit. The frontier is
    reported one-based, matching `LogWrapper`'s `curriculum_stage`, plus the final-stage fraction
    when `final_stage_steps` is set, so it reads one past the final stage once every step is taken.

    A no-op when the rollout carries no advancement samples, so a run without the curriculum
    wrapper logs neither.
    """
    if "curriculum_episode_stage" not in info:
        return info, train_metrics
    info = {k: v for k, v in info.items() if k not in _ROLLOUT_KEYS}
    train_metrics = train_metrics | {
        "curriculum_frontier": jnp.mean(env_state.curriculum_frontier)
        + 1.0
        + final_stage_fraction(env_state, final_stage_steps)
    }
    return info, train_metrics
