import math
from collections.abc import Callable
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.mlp import MLP


class ConvNet(CallableModule):
    """Convolutional neural network."""

    layers: list[nn.Conv2d]
    film_mlp: MLP | None
    activation: Callable[[jax.Array], jax.Array]
    final_layer_activation: bool
    output_size: int
    _siams: bool = eqx.field(static=True)

    def __init__(  # noqa: PLR0913
        self,
        obs_shape: tuple[int, int, int],
        channels: list[int],
        kernel_size: tuple[int, int] | list[tuple[int, int]],
        stride: tuple[int, int] | list[tuple[int, int]] | None = None,
        padding: int | str | list[int | str] = 0,
        dilation: int | list[int] = 1,
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        siams: bool = False,
        siams_film_hidden_sizes: list[int] | None = None,
        pred_size: int | None = None,
        *,
        final_layer_activation: bool = True,
        key: jax.Array,
    ):
        if siams_film_hidden_sizes is None:
            siams_film_hidden_sizes = []

        self._siams = siams

        if siams and pred_size is None:
            raise ValueError("siams=True requires pred_size.")

        h, w, c = obs_shape
        num_layers = len(channels)

        if isinstance(kernel_size, tuple):
            kernel_sizes = [kernel_size] * num_layers
        else:
            kernel_sizes = kernel_size

        if stride is None:
            strides_list = [(1, 1)] * num_layers
        elif isinstance(stride, tuple):
            strides_list = [stride] * num_layers
        else:
            strides_list = stride

        # Scalars broadcast over layers; anything else is taken per layer. `padding` admits a
        # string ("SAME"/"VALID") so a resolution-preserving stack does not have to restate the
        # half-kernel offset at every entry.
        paddings = (
            [padding] * num_layers if isinstance(padding, int | str) else list(padding)
        )
        dilations = (
            [dilation] * num_layers if isinstance(dilation, int) else list(dilation)
        )

        layer_channels = [c, *channels]
        layers = []

        for i in range(num_layers):
            key, subkey = jax.random.split(key)
            layers.append(
                nn.Conv2d(
                    in_channels=layer_channels[i],
                    out_channels=layer_channels[i + 1],
                    kernel_size=kernel_sizes[i],
                    stride=strides_list[i],
                    padding=paddings[i],
                    dilation=dilations[i],
                    key=subkey,
                )
            )

        self.layers = layers
        self.activation = activation
        self.final_layer_activation = final_layer_activation

        # Measured off the real stack rather than recomputed, so padding and dilation semantics
        # cannot drift from the convolution's own.
        shape = jax.eval_shape(
            lambda x: self._trunk(x), jax.ShapeDtypeStruct((c, h, w), jnp.float32)
        ).shape
        cnn_output_size = math.prod(shape)

        if siams:
            self.output_size = cnn_output_size
            _, film_key = jax.random.split(key)
            self.film_mlp = MLP(
                in_size=pred_size,
                out_size=2 * cnn_output_size,
                hidden_sizes=siams_film_hidden_sizes,
                activation=activation,
                final_layer_activation=False,
                key=film_key,
            )
        else:
            self.output_size = cnn_output_size + (
                pred_size if pred_size is not None else 0
            )
            self.film_mlp = None

    def _trunk(self, x: jax.Array) -> jax.Array:
        """Run the convolution stack over a CHW input, before the flatten."""
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1 or self.final_layer_activation:
                x = self.activation(x)
        return x

    def encode(self, image: jax.Array) -> jax.Array:
        """Run the convolution stack over one HWC image and flatten it.

        The image path alone: goal params, if any, are the caller's business.
        """
        x = jnp.transpose(image, (2, 0, 1))  # HWC to CHW
        return self._trunk(x.astype(jnp.float32)).flatten()

    @override
    @eqx.filter_jit
    def __call__(self, x, *, masked_goal_params: jax.Array | None = None):
        h = self.encode(x.features)

        if self._siams:
            pred = masked_goal_params.ravel().astype(jnp.float32)
            film_out = self.film_mlp(pred)
            gamma = film_out[: self.output_size]
            beta = film_out[self.output_size :]
            return gamma * h + beta

        if masked_goal_params is not None:
            h = jnp.concatenate([h, masked_goal_params.ravel().astype(jnp.float32)])
        return h
