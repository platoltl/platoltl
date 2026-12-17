from collections.abc import Callable
from typing import override

import equinox as eqx
import jax
from jax.nn.initializers import Initializer

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.layers.batched_linear import BatchedLinear


class BatchedMLP(CallableModule):
    """
    A Multi-Layer Perceptron that processes multiple independent sub-MLPs in parallel.

    This is achieved by using block-diagonal weight matrices in BatchedLinear layers,
    ensuring that data from one sub-MLP path does not mix with another.
    """

    layers: tuple[BatchedLinear, ...]
    activation: Callable[[jax.Array], jax.Array] = eqx.field(static=True)
    final_layer_activation: bool = eqx.field(static=True)

    def __init__(
        self,
        sub_mlp_configs: list[dict],
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        weight_init: Initializer | None = jax.nn.initializers.orthogonal(),
        bias_init: Initializer | None = jax.nn.initializers.zeros,
        *,
        final_layer_activation: bool = True,
        key: jax.Array,
    ):
        """
        Initializes the BatchedMLP.

        Args:
            sub_mlp_configs: A list of configurations, one for each sub-MLP.
                Each config dict must contain 'in_size', 'out_size', and 'hidden_sizes'.
            activation: The activation function to use between layers.
            weight_init: The weight initializer for all sub-layers.
            bias_init: The bias initializer for all sub-layers.
            final_layer_activation: Whether to apply activation to the final layer.
            key: A JAX random key.
        """
        # Determine the layer structure from the first sub-MLP config
        first_config = sub_mlp_configs[0]
        layer_sizes_structure = (
            [first_config["in_size"]]
            + first_config["hidden_sizes"]
            + [first_config["out_size"]]
        )
        num_batched_layers = len(layer_sizes_structure) - 1

        layers_list = []
        layer_keys = jax.random.split(key, num_batched_layers)

        for i in range(num_batched_layers):
            # For each BatchedLinear layer, create a config for each sub-MLP's corresponding linear layer
            sub_layers_config = []
            for mlp_config in sub_mlp_configs:
                mlp_layer_sizes = (
                    [mlp_config["in_size"]]
                    + mlp_config["hidden_sizes"]
                    + [mlp_config["out_size"]]
                )
                sub_layers_config.append(
                    {
                        "in_size": mlp_layer_sizes[i],
                        "out_size": mlp_layer_sizes[i + 1],
                        "weight_init": weight_init,
                        "bias_init": bias_init,
                    }
                )

            batched_layer = BatchedLinear(sub_layers_config, key=layer_keys[i])
            layers_list.append(batched_layer)

        self.layers = tuple(layers_list)
        self.activation = activation
        self.final_layer_activation = final_layer_activation

    @override
    @eqx.filter_jit
    def __call__(self, x: jax.Array) -> jax.Array:
        """Processes a single flattened input vector."""
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1 or self.final_layer_activation:
                x = self.activation(x)
        return x
