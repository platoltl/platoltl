from collections.abc import Callable
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import Initializer

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.mlp import MLP


class PaddedMLP(CallableModule):
    """
    A wrapper for an MLP that handles padded inputs and outputs.

    This module allows MLPs of different sizes to be used in contexts
    that require a uniform function signature (e.g., inside `jax.vmap`
    or `jax.lax.switch`), by padding inputs and outputs to a fixed size.
    The internal MLP is defined by the real `in_size` and `out_size`,
    while the wrapper conforms to `padded_in_size` and `padded_out_size`.
    """

    mlp: MLP
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)
    padded_in_size: int = eqx.field(static=True)
    padded_out_size: int = eqx.field(static=True)

    def __init__(
        self,
        in_size: int,
        out_size: int,
        padded_in_size: int,
        padded_out_size: int,
        hidden_sizes: list[int],
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        weight_init: Initializer | None = jax.nn.initializers.orthogonal(),
        bias_init: Initializer | None = jax.nn.initializers.zeros,
        *,
        final_layer_activation: bool = True,
        key: jax.Array,
    ):
        """
        Initializes the PaddedMLP.

        Args:
            in_size: The real input size for the internal MLP.
            out_size: The real output size for the internal MLP.
            padded_in_size: The padded input size this wrapper will accept.
            padded_out_size: The padded output size this wrapper will return.
            hidden_sizes: Sizes of hidden layers for the internal MLP.
            activation: Activation function for the internal MLP.
            weight_init: Weight initializer for the internal MLP.
            bias_init: Bias initializer for the internal MLP.
            final_layer_activation: Whether to apply activation to the final layer.
            key: A JAX random key.
        """
        self.in_size = in_size
        self.out_size = out_size
        self.padded_in_size = padded_in_size
        self.padded_out_size = padded_out_size
        self.mlp = MLP(
            in_size=in_size,
            out_size=out_size,
            hidden_sizes=hidden_sizes,
            activation=activation,
            weight_init=weight_init,
            bias_init=bias_init,
            final_layer_activation=final_layer_activation,
            key=key,
        )

    def _call_single(self, x: jax.Array) -> jax.Array:
        """
        Performs a forward pass with padded input and output.
        """
        # Slice the padded input to get the real input.
        real_input = x[: self.in_size]

        # Apply the internal MLP.
        real_output = self.mlp(real_input)

        # Pad the real output to the padded output size.
        padded_output = (
            jnp.zeros((self.padded_out_size,)).at[: self.out_size].set(real_output)
        )
        return padded_output

    @override
    @eqx.filter_jit
    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Performs a vectorized forward pass on a batch of padded inputs.
        Assumes input `x` has a leading batch dimension.
        """
        # If the input is a single vector, process it directly.
        if x.ndim == 1:
            return self._call_single(x)
        # If the input is a batch of vectors, vmap the single-item logic.
        else:
            return jax.vmap(self._call_single)(x)
