from typing import override

import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.utils.network import (
    make_batched_linear,
    make_sparse_batched_linear,
)


# TODO: allow sub-MLPs of variable depth, activations, etc.
class BatchedLinear(CallableModule):
    """A layer that applies multiple independent linear transformations in a single call."""

    weight: Array
    bias: Array
    weight_mask: Array  # make static with filter_spec

    def __init__(self, sub_layers_config: list[dict], *, key: Array):
        """
        Initializes the BatchedLinear layer.

        Args:
            sub_layers_config: A list of dicts, each specifying a sub-layer.
                Required keys per dict: 'in_size', 'out_size'.
                Optional keys: 'weight_init', 'bias_init'.
            key: A JAX random key.
        """
        self.weight, self.bias, self.weight_mask = make_batched_linear(
            sub_layers_config, key=key
        )

    @override
    def __call__(self, x: Array, *, key: PRNGKeyArray | None = None) -> Array:
        """
        Applies the batched linear transformation.

        Args:
            x: The input array, expected to be a single vector of size `total_in_size`.
            key: Ignored, present for API compatibility.

        Returns:
            The output array of size `total_out_size`.
        """
        masked_weight = self.weight * self.weight_mask
        return jnp.matmul(x, masked_weight.T) + self.bias


class SparseBatchedLinear(BatchedLinear):
    """A layer that applies multiple independent linear transformations with shared inputs."""

    def __init__(
        self,
        sub_layers_config: list[dict],
        input_block_sizes: dict[str, int],
        *,
        key: Array,
    ):
        """
        Initializes the SparseBatchedLinear layer.

        Args:
            sub_layers_config: List of configs for each sub-layer.
            input_block_sizes: A dict mapping input block names to their sizes.
            key: A JAX random key.
        """
        self.weight, self.bias, self.weight_mask = make_sparse_batched_linear(
            sub_layers_config, input_block_sizes, key=key
        )
