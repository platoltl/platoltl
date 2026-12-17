from abc import abstractmethod
from typing import NamedTuple, override

import equinox as eqx
import jax

from platoltl.environments.environment import Environment, EnvParams


class ResetSampler[
    TResetDescriptor: eqx.Module,
    TEnvParams: EnvParams,
    TResetOptions: NamedTuple,
](eqx.Module):
    """Base class for sampling a collection of environment reset descriptors.

    Descriptors, not states: what this returns is what a curriculum banks, and
    `Environment.materialise` is what turns one back into a state at reset time.
    """

    num_samples: int
    env: Environment
    env_params: TEnvParams

    def __init__(self, num_samples: int, env: Environment, env_params: TEnvParams):
        self.num_samples = num_samples
        self.env = env
        self.env_params = env_params

    @abstractmethod
    def sample(
        self,
        key: jax.Array,
        partial_descriptor: TResetDescriptor,
        env_config: TResetOptions,
    ) -> TResetDescriptor:
        """Sample a collection of reset descriptors."""
        pass


class DefaultResetSampler[
    TResetDescriptor: eqx.Module,
    TEnvParams: EnvParams,
    TResetOptions: NamedTuple,
](ResetSampler[TResetDescriptor, TEnvParams, TResetOptions]):
    """A default implementation that repeatedly calls the environment's descriptor draw."""

    @eqx.filter_jit
    @override
    def sample(
        self,
        key: jax.Array,
        partial_descriptor: TResetDescriptor,
        env_config: TResetOptions,
    ) -> TResetDescriptor:
        """Sample a collection of reset descriptors using vmap for performance."""
        keys = jax.random.split(key, self.num_samples)

        # Vectorize the draw over the random keys.
        # The other arguments are fixed for this collection of resets.
        vmap_sample = jax.vmap(
            self.env.sample_reset, in_axes=(0, None, None, None), out_axes=0
        )

        # `sample_reset` fills out the partial descriptor the caller owns, honouring the options.
        return vmap_sample(keys, partial_descriptor, self.env_params, env_config)
