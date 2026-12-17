from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.environments.environment import EnvObservation, EnvTransition
from platoltl.environments.spaces import Space
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState


class TimeLimitState(WrapperState):
    timestep: jax.Array  # int


class TimeLimitWrapper[
    TEnvParams,
    TObsFeatures: NamedTuple,
    TResetOptions: NamedTuple,
    TObsSpace: Space,
](EnvWrapper[TEnvParams, TObsFeatures, TResetOptions, TObsSpace]):
    """Keeps track of the number of steps and truncates episodes that exceed the
    environment's time limit. An inner truncation passes through."""

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: TimeLimitState | None,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ) -> tuple[TimeLimitState, EnvObservation[TObsFeatures]]:
        re_state, obs = super().reset(key, state, params, options)
        return TimeLimitState(
            state=re_state, timestep=jnp.array(0, dtype=jnp.int32)
        ), obs

    @eqx.filter_jit
    def cheap_reset(
        self,
        key: jax.Array,
        state,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ):
        raise NotImplementedError()

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: TimeLimitState,
        action: int | float | jax.Array,
        params: TEnvParams,
    ) -> EnvTransition[TimeLimitState, TObsFeatures]:
        transition = super().step(key, state, action, params)
        next_state = TimeLimitState(
            timestep=state.timestep + 1,
            state=transition.state,
        )
        truncated: jax.Array = jnp.logical_or(
            transition.truncated,
            next_state.timestep >= params.max_steps_in_episode,  # type: ignore
        )
        return transition._replace(state=next_state, truncated=truncated)  # type: ignore


def truncate_on_stall(
    truncated: jax.Array, steps_since_progress: jax.Array, params
) -> jax.Array:
    """`truncated`, also set once `steps_since_progress` reaches `params.progress_timeout`.

    For the wrappers that know what task progress is; a `None` timeout leaves `truncated` as is.
    """
    if params.progress_timeout is None:
        return truncated
    return jnp.logical_or(truncated, steps_since_progress >= params.progress_timeout)
