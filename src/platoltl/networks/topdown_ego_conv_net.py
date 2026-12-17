import dataclasses
from collections.abc import Mapping
from typing import Any, override

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.conv_net import ConvNet
from platoltl.networks.mlp import MLP


class TopdownEgoConvNet(CallableModule):
    """Two independent conv trunks over a world-frame image and an agent-centred crop.

    Works with any obs_shape (eqx.Module) that has `features` and `ego` fields, both HWC. The two
    flattened trunk outputs are concatenated; the streams never mix inside the network, so each
    spec is an ordinary `ConvNet` spec, given as the `world` and `ego` mappings.

    When siams=True, a FiLM MLP produces (gamma, beta) from masked_goal_params and applies them
    to the concatenated two-stream output. Requires pred_size. When siams=False and pred_size is
    provided, masked_goal_params is concatenated to the output instead.

    Requires the environment to emit the crop. Pair every config for this class with the
    exteroception mode that produces one.
    """

    world: ConvNet
    ego: ConvNet
    film_mlp: MLP | None
    output_size: int
    _siams: bool = eqx.field(static=True)

    def __init__(  # noqa: PLR0913
        self,
        obs_shape: eqx.Module,
        world: Mapping[str, Any],
        ego: Mapping[str, Any],
        pred_size: int | None = None,
        siams: bool = False,
        siams_film_hidden_sizes: list[int] | None = None,
        *,
        key: jax.Array,
    ):
        if siams_film_hidden_sizes is None:
            siams_film_hidden_sizes = []

        self._siams = siams

        if siams and pred_size is None:
            raise ValueError("siams=True requires pred_size.")

        if dataclasses.is_dataclass(obs_shape):
            shape_fields = {
                f.name: getattr(obs_shape, f.name)
                for f in dataclasses.fields(obs_shape)
            }
        else:
            # Hydra's instantiate converts eqx.Module to DictConfig; iterate as a mapping.
            shape_fields = {k: tuple(v) for k, v in obs_shape.items()}

        world_key, ego_key, film_key = jax.random.split(key, 3)
        self.world = ConvNet(
            obs_shape=tuple(shape_fields["features"]), **world, key=world_key
        )
        self.ego = ConvNet(obs_shape=tuple(shape_fields["ego"]), **ego, key=ego_key)

        combined_size = self.world.output_size + self.ego.output_size
        if siams:
            self.output_size = combined_size
            self.film_mlp = MLP(
                in_size=pred_size,
                out_size=2 * combined_size,
                hidden_sizes=siams_film_hidden_sizes,
                final_layer_activation=False,
                key=film_key,
            )
        else:
            self.output_size = combined_size + (
                pred_size if pred_size is not None else 0
            )
            self.film_mlp = None

    @override
    @eqx.filter_jit
    def __call__(self, x, *, masked_goal_params: jax.Array | None = None):
        h = jnp.concatenate([self.world.encode(x.features), self.ego.encode(x.ego)])

        if self._siams:
            pred = masked_goal_params.ravel().astype(jnp.float32)
            film_out = self.film_mlp(pred)
            gamma = film_out[: self.output_size]
            beta = film_out[self.output_size :]
            return gamma * h + beta

        if masked_goal_params is not None:
            h = jnp.concatenate([h, masked_goal_params.ravel().astype(jnp.float32)])
        return h
