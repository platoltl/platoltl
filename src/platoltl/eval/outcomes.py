from typing import NamedTuple

import jax
import jax.numpy as jnp


class OutcomeMasks(NamedTuple):
    """Boolean masks over episodes. The four are mutually exclusive and cover every episode."""

    success: jax.Array
    crash: jax.Array
    timeout: jax.Array
    violation: jax.Array


def step_outcome(
    success: jax.Array, violation: jax.Array, env_terminated: jax.Array
) -> jax.Array:
    """Signed task outcome of one training step: +1 success, -1 violation, 0 otherwise.

    A step the environment ends cannot succeed, matching `classify_outcomes`; a violation on it
    still reads -1.
    """
    return jnp.where(
        jnp.logical_and(success, ~env_terminated),
        1.0,
        jnp.where(violation, -1.0, 0.0),
    )


def classify_outcomes(
    outcomes: jax.Array, crashed: jax.Array | None = None
) -> OutcomeMasks:
    """Partition episodes into success / crash / timeout / violation.

    ``outcomes`` is the automaton's verdict per episode: +1 success, 0 unresolved, -1 violation.
    A crash takes precedence over it. Omit ``crashed`` only where the environment cannot crash,
    or the masks stop partitioning and a crash lands in whichever automaton class it fell into.
    """
    crash = (
        jnp.zeros(outcomes.shape, dtype=bool)
        if crashed is None
        else crashed.astype(bool)
    )
    survived = ~crash
    return OutcomeMasks(
        success=jnp.logical_and(survived, outcomes > 0),
        crash=crash,
        timeout=jnp.logical_and(survived, outcomes == 0),
        violation=jnp.logical_and(survived, outcomes < 0),
    )
