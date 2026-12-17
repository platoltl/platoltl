from collections.abc import Callable
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import Initializer

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.utils.network import make_linear


class MLP(CallableModule):
    """Multi-layer perceptron (MLP) network.

    When siams=True, a FiLM MLP produces (gamma, beta) from masked_goal_params
    and applies them to the base-MLP output. Requires in_size and pred_size.

    When siams=False and pred_size is provided, masked_goal_params is
    concatenated to x before the first layer. in_size should be the base obs size.
    """

    layers: tuple[eqx.nn.Linear, ...]
    film_mlp: "MLP | None"
    activation: Callable[[jax.Array], jax.Array] = eqx.field(static=True)
    final_layer_activation: bool = eqx.field(static=True)
    output_size: int = eqx.field(static=True)
    _siams: bool = eqx.field(static=True)
    _pred_size: int = eqx.field(static=True)

    def __init__(  # noqa: PLR0913
        self,
        in_size: int | None = None,
        out_size: int | None = None,
        hidden_sizes: list[int] | None = None,
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        weight_init: Initializer | None = jax.nn.initializers.orthogonal(),
        bias_init: Initializer | None = jax.nn.initializers.zeros,
        siams: bool = False,
        siams_film_hidden_sizes: list[int] | None = None,
        pred_size: int | None = None,
        *,
        final_layer_activation: bool = True,
        key: jax.Array,
    ):
        if out_size is None:
            raise ValueError("out_size is required.")
        if in_size is None:
            raise ValueError("in_size is required.")
        if hidden_sizes is None:
            hidden_sizes = []
        if siams_film_hidden_sizes is None:
            siams_film_hidden_sizes = []

        self._siams = siams

        if siams:
            if pred_size is None:
                raise ValueError("siams=True requires pred_size.")
            base_in_size = in_size
            self._pred_size = pred_size
        else:
            base_in_size = in_size + (pred_size if pred_size is not None else 0)
            self._pred_size = pred_size if pred_size is not None else 0

        sizes = [base_in_size] + hidden_sizes + [out_size]
        n_layers = len(sizes) - 1
        if siams:
            all_keys = jax.random.split(key, n_layers + 1)
            linear_keys, film_key = all_keys[:n_layers], all_keys[-1]
        else:
            linear_keys = jax.random.split(key, n_layers)
            film_key = None
        self.layers = tuple(
            make_linear(
                sizes[i],
                sizes[i + 1],
                weight_init,
                bias_init,
                key=linear_keys[i],
            )
            for i in range(n_layers)
        )
        self.activation = activation
        self.final_layer_activation = final_layer_activation
        self.output_size = out_size

        if siams:
            self.film_mlp = MLP(
                in_size=pred_size,
                out_size=2 * out_size,
                hidden_sizes=siams_film_hidden_sizes,
                activation=activation,
                weight_init=weight_init,
                bias_init=bias_init,
                final_layer_activation=False,
                key=film_key,
            )
        else:
            self.film_mlp = None

    def _forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1 or self.final_layer_activation:
                x = self.activation(x)
        return x

    @override
    @eqx.filter_jit
    def __call__(self, x, *, masked_goal_params: jax.Array | None = None):
        if self._siams:
            h = self._forward(x)
            pred = masked_goal_params.ravel().astype(jnp.float32)
            film_out = self.film_mlp(pred)
            gamma = film_out[: self.output_size]
            beta = film_out[self.output_size :]
            return gamma * h + beta
        if masked_goal_params is not None:
            x = jnp.concatenate([x, masked_goal_params.ravel().astype(jnp.float32)])
        return self._forward(x)
