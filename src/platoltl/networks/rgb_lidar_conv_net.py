import dataclasses
from collections.abc import Callable
from math import prod
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn

from platoltl.networks.callable_module import CallableModule
from platoltl.networks.mlp import MLP

_LIDAR_FIELD = "rgb_lidar"


class RGBLidarConvNet(CallableModule):
    """
    A network for environments with rgb_lidar exteroception.

    Works with any obs_shape (eqx.Module) that has an `rgb_lidar` field. All
    other fields are treated as proprioception and concatenated in declaration order.

    It consists of a 1D CNN for lidar data, an MLP for proprioceptive data,
    and a fusion MLP to combine their outputs.

    When siams=True, pred params are routed through a FiLM MLP that produces an
    affine transformation (gamma, beta) applied to the fused output. Requires
    pred_size and masked_goal_params kwarg at call time.
    """

    lidar_cnn: nn.Sequential
    proprio_mlp: MLP
    fusion_mlp: MLP
    film_mlp: MLP | None
    output_size: int
    _siams: bool = eqx.field(static=True)
    _pred_params_size: int = eqx.field(static=True)

    def __init__(  # noqa: PLR0913
        self,
        obs_shape: eqx.Module,
        channels: list[int],
        kernel_size: int,
        proprio_hidden_sizes: list[int],
        proprio_out_size: int,
        fusion_hidden_sizes: list[int],
        fusion_out_size: int,
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        siams: bool = False,
        siams_film_hidden_sizes: list[int] | None = None,
        pred_size: int | None = None,
        *,
        key: jax.Array,
    ):
        if siams_film_hidden_sizes is None:
            siams_film_hidden_sizes = []

        self._siams = siams

        if siams and pred_size is None:
            raise ValueError("siams=True requires pred_size to be provided.")

        if dataclasses.is_dataclass(obs_shape):
            shape_fields = {
                f.name: getattr(obs_shape, f.name)
                for f in dataclasses.fields(obs_shape)
            }
        else:
            # Hydra's instantiate converts eqx.Module to DictConfig; iterate as a mapping.
            shape_fields = {k: tuple(v) for k, v in obs_shape.items()}

        lidar_key, proprio_key, fusion_key, film_key = jax.random.split(key, 4)

        # 1. Lidar CNN
        num_bins, c = shape_fields[_LIDAR_FIELD]
        channels = [c, *channels]
        cnn_layers = []
        current_seq_len = num_bins
        for i in range(len(channels) - 1):
            lidar_key, subkey = jax.random.split(lidar_key)
            cnn_layers.append(
                nn.Conv1d(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    kernel_size=kernel_size,
                    padding=(kernel_size - 1) // 2,
                    padding_mode="CIRCULAR",
                    key=subkey,
                )
            )
            cnn_layers.append(nn.Lambda(activation))
            cnn_layers.append(nn.AvgPool1d(kernel_size=2, stride=2))
            current_seq_len //= 2

        self.lidar_cnn = nn.Sequential(cnn_layers)
        cnn_output_size = current_seq_len * channels[-1]

        # 2. Proprioception MLP
        # All fields except lidar, in declaration order.
        base_proprio_size = sum(
            prod(shape) for name, shape in shape_fields.items() if name != _LIDAR_FIELD
        )
        pred_params_size = pred_size if pred_size is not None else 0
        self._pred_params_size = pred_params_size

        proprio_in_size = (
            base_proprio_size if siams else base_proprio_size + pred_params_size
        )

        self.proprio_mlp = MLP(
            in_size=proprio_in_size,
            hidden_sizes=proprio_hidden_sizes,
            out_size=proprio_out_size,
            activation=activation,
            key=proprio_key,
        )

        # 3. Fusion MLP
        fusion_in_size = cnn_output_size + proprio_out_size
        self.fusion_mlp = MLP(
            in_size=fusion_in_size,
            hidden_sizes=fusion_hidden_sizes,
            out_size=fusion_out_size,
            activation=activation,
            key=fusion_key,
        )
        self.output_size = fusion_out_size

        # 4. FiLM MLP (siams only)
        if siams:
            self.film_mlp = MLP(
                in_size=pred_params_size,
                hidden_sizes=siams_film_hidden_sizes,
                out_size=2 * fusion_out_size,
                activation=activation,
                final_layer_activation=False,
                key=film_key,
            )
        else:
            self.film_mlp = None

    @override
    @eqx.filter_jit
    def __call__(self, x, *, masked_goal_params: jax.Array | None = None):
        # Lidar features
        lidar_feat = x.rgb_lidar.astype(jnp.float32)
        lidar_feat = jnp.transpose(lidar_feat, (1, 0))  # WC to CW
        lidar_out = self.lidar_cnn(lidar_feat).flatten()

        # Proprio: all fields except lidar, in NamedTuple declaration order.
        proprio_parts = [getattr(x, f).ravel() for f in x._fields if f != _LIDAR_FIELD]
        proprio_feat = jnp.concatenate(proprio_parts, axis=-1).astype(jnp.float32)

        if not self._siams and masked_goal_params is not None:
            proprio_feat = jnp.concatenate(
                [proprio_feat, masked_goal_params.ravel().astype(jnp.float32)]
            )

        proprio_out = self.proprio_mlp(proprio_feat)
        h = self.fusion_mlp(jnp.concatenate([lidar_out, proprio_out]))

        if self._siams:
            pred = masked_goal_params.ravel().astype(jnp.float32)
            film_out = self.film_mlp(pred)
            gamma = film_out[: self.output_size]
            beta = film_out[self.output_size :]
            return gamma * h + beta

        return h
