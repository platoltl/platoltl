"""Decorrelating the episode phase of a parallel environment pool.

Every environment resets together at t=0, and an episode that ends on the step limit is exactly
`max_steps_in_episode` long, so without intervention the pool's episode boundaries stay locked in
phase for the whole run. Anything reading a sliding window over completed episodes then sees bursts
of one outcome rather than a mixture.
"""

import dataclasses

import equinox as eqx
import jax
from jaxtyping import PyTree

from platoltl.environments.wrappers.wrapper import WrapperState


def stagger_initial_episodes(
    env_state: PyTree,
    key: jax.Array,
    max_steps_in_episode: int,
    progress_timeout: int | None = None,
) -> PyTree:
    """`env_state` with each environment's first episode cut short at a uniform random point.

    Applied once to the batched state a training loop's initial reset returns. Every wrapper level
    that counts steps is offset together, because each compares its own counter against
    `max_steps_in_episode`. The shortened first episodes reach the curriculum's evidence as
    timeouts, which holds advancement back rather than hurrying it.

    With a `progress_timeout`, every `steps_since_progress` counter is offset in `[0,
    progress_timeout)` as well, since either clock can end the first episode.
    """
    offsets = jax.random.randint(key, env_state.timestep.shape, 0, max_steps_in_episode)
    env_state = _offset_field(env_state, "timestep", offsets)
    if progress_timeout is None:
        return env_state
    # Folded rather than split, so the step-cap offsets stay what they are with the timeout off.
    stall_key = jax.random.fold_in(key, 1)
    stall = jax.random.randint(stall_key, env_state.timestep.shape, 0, progress_timeout)
    return _offset_field(env_state, "steps_since_progress", stall)


def _offset_field(node: PyTree, name: str, offsets: jax.Array) -> PyTree:
    """`node` with field `name` set to `offsets` at every wrapper level that declares one.

    Declared, not inherited: `WrapperState.__getattr__` forwards to the wrapped state, so an
    attribute test would report a counter at every level above the one that owns it.
    """
    if not isinstance(node, WrapperState):
        return node
    node = eqx.tree_at(
        lambda s: s.state, node, _offset_field(node.state, name, offsets)
    )
    if any(f.name == name for f in dataclasses.fields(node)):
        current = getattr(node, name)
        node = eqx.tree_at(
            lambda s: getattr(s, name), node, offsets.astype(current.dtype)
        )
    return node
