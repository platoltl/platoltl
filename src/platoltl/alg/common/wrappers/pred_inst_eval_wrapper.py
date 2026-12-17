from typing import Any, NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.eval_sampler import EvalSampler
from platoltl.environments.environment import (
    Environment,
    EnvObservation,
    EnvParams,
    EnvTransition,
    PredInstParams,
)
from platoltl.environments.spaces import Space
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState


class PredInstEvalState(WrapperState):
    """State for the PredInstEvalWrapper."""

    pred_inst_idx: jax.Array  # index into the precomputed samples
    pred_inst_params: PredInstParams  # raw parameters for the predicate instances


class PredInstEvalWrapper[
    TEnvParams: EnvParams,
    TObsFeatures: NamedTuple,
    TResetOptions: NamedTuple,
    TObsSpace: Space,
](EnvWrapper[TEnvParams, TObsFeatures, TResetOptions, TObsSpace]):
    """A wrapper for evaluation with predicate instances.

    This wrapper is designed to be placed *before* the VectorizeWrapper. It uses an
    index from its state to look up a precomputed reset descriptor and predicate
    instance parameters from an EvalSampler, and materialises the descriptor into a state.
    """

    sampler: EvalSampler | None

    def __init__(
        self,
        env: EnvWrapper[TEnvParams, TObsFeatures, TResetOptions, TObsSpace]
        | Environment[Any, Any, TEnvParams, TObsFeatures, TResetOptions, TObsSpace],
        sampler: EvalSampler | None,
    ):
        super().__init__(env)
        self.sampler = sampler

    @eqx.filter_jit
    @override
    def reset(
        self,
        key: jax.Array,
        state: PredInstEvalState | None,
        params: TEnvParams,
        options: TResetOptions | None = None,
    ) -> tuple[PredInstEvalState, EnvObservation[TObsFeatures]]:
        # sample new predicate instance and collection of env states
        if self.sampler is None:
            raise ValueError("EvalSampler has not been set.")
        key, key_sample = jax.random.split(key)

        def sample_new(_):
            return self.sampler.sample(key_sample)  # type: ignore

        def use_precomputed(s):
            if s is None:
                # Return a dummy PyTree with the same structure as the real output.
                # This will never be called, and is only needed for JIT tracing.
                return jax.tree.map(
                    lambda x: jnp.zeros(x.shape[1:], dtype=x.dtype),
                    self.sampler.precomputed_samples,  # type: ignore
                )
            return jax.tree.map(
                lambda x: x[s.pred_inst_idx],  # type: ignore
                self.sampler.precomputed_samples,  # type: ignore
            )

        def get_precomputed_idx(s):
            if s is None:
                # Return a dummy value. This will not be used at runtime.
                return jnp.array(-1, dtype=jnp.int32)
            return s.pred_inst_idx

        # The condition for `jax.lax.cond` must be a JAX array.
        is_not_precomputed_reset = (
            state is None
            or not hasattr(self.sampler, "precomputed_samples")
            or state.pred_inst_idx == -1
        )

        descriptors, pred_inst_params = jax.lax.cond(
            is_not_precomputed_reset, sample_new, use_precomputed, operand=state
        )

        idx = jax.lax.cond(
            is_not_precomputed_reset,
            lambda _: jnp.array(-1, dtype=jnp.int32),
            get_precomputed_idx,
            operand=state,
        )

        # Sample one reset descriptor from the collection and build the state it describes
        key, key_env = jax.random.split(key)
        num_resets = jax.tree.leaves(descriptors)[0].shape[0]
        reset_idx = jax.random.randint(key_env, (), 0, num_resets)
        env_state = self._env.materialise(
            jax.tree.map(lambda x: x[reset_idx], descriptors), params
        )

        # Compute observation for the chosen state
        obs = self._env.compute_obs(env_state, params)

        # The index for this parallel environment remains constant
        new_wrapper_state = PredInstEvalState(
            state=env_state,
            pred_inst_idx=idx,
            pred_inst_params=pred_inst_params,
        )
        return new_wrapper_state, obs

    @eqx.filter_jit
    @override
    def step(
        self,
        key: jax.Array,
        state: PredInstEvalState,
        action: jax.Array,
        params: TEnvParams,
    ) -> EnvTransition[PredInstEvalState, TObsFeatures]:
        # Step the underlying environment
        transition = super().step(key, state, action, params)

        # Re-wrap the inner state into our wrapper state
        new_wrapper_state = PredInstEvalState(
            state=transition.state,
            pred_inst_idx=state.pred_inst_idx,
            pred_inst_params=state.pred_inst_params,
        )

        # Return a new transition with the correctly typed state
        return EnvTransition(
            state=new_wrapper_state,
            observation=transition.observation,
            reward=transition.reward,
            terminated=transition.terminated,
            truncated=transition.truncated,
            terminal_observation=transition.terminal_observation,
            propositions=transition.propositions,
            info=transition.info,
        )
