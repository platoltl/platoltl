from collections.abc import Callable

import jax
import jax.numpy as jnp
import pytest
from equinox import nn

from platoltl.environments.fallout_world.fallout_world import ObsFeatures
from platoltl.environments.rgb_zone_env.rgb_zone_env import (
    RGBLidarObsFeatures,
    RGBLidarObsSpace,
)
from platoltl.networks.callable_module import CallableModule
from platoltl.networks.conv_net import ConvNet
from test.conftest import make_shipped_env


class RGBLidarConvNet(CallableModule):
    layers: list[CallableModule]
    cnn_output_size: int

    def __init__(
        self,
        obs_shape: RGBLidarObsSpace.Shape,
        channels: list[int],
        kernel_size: int,
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        *,
        key: jax.Array,
    ):
        num_bins, c = obs_shape.rgb_lidar
        channels = [c, *channels]
        cnn_layers = []
        current_seq_len = num_bins
        for i in range(len(channels) - 1):
            key, subkey = jax.random.split(key)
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

        self.layers = cnn_layers
        self.cnn_output_size = current_seq_len * channels[-1]

    def __call__(self, x):
        lidar_feat = x.rgb_lidar.astype(jnp.float32)
        lidar_feat = jnp.transpose(lidar_feat, (1, 0))  # WC to CW
        for layer in self.layers:
            lidar_feat = layer(lidar_feat)
        return lidar_feat.flatten()


def test_rgb_lidar_conv_net():
    env, _ = make_shipped_env("RGBZoneEnv", exteroception="rgb_lidar")
    obs_space = env.observation_space()

    key = jax.random.key(0)
    cnn = RGBLidarConvNet(
        obs_shape=obs_space.shape,  # type: ignore
        channels=[32, 64],
        kernel_size=5,
        activation=jax.nn.relu,
        key=key,
    )
    x = RGBLidarObsFeatures(
        acceleration=jnp.ones(obs_space.shape.acceleration),
        velocity=jnp.ones(obs_space.shape.velocity),
        angular_velocity=jnp.ones(obs_space.shape.angular_velocity),
        rgb_lidar=jnp.ones(obs_space.shape.rgb_lidar),  # type: ignore
    )
    cnn_out = cnn(x)
    assert cnn_out.ndim == 1
    assert cnn_out.shape[0] == cnn.cnn_output_size
    assert cnn_out.shape[0] > 0


def test_cnn():
    env, _ = make_shipped_env("FalloutWorld")
    obs_space = env.observation_space()

    key = jax.random.key(0)
    cnn = ConvNet(
        obs_shape=obs_space.shape,  # type: ignore
        channels=[32, 64, 64],
        kernel_size=[(5, 5), (3, 3), (3, 3)],
        stride=[(2, 2), (1, 1), (1, 1)],
        activation=jax.nn.relu,
        key=key,
    )
    param_count = sum(
        x.size for x in jax.tree_util.tree_leaves(cnn) if hasattr(x, "size")
    )
    assert param_count > 0

    x = ObsFeatures(
        features=jnp.ones(obs_space.shape),  # type: ignore
    )
    cnn_out = cnn(x)
    assert cnn_out.ndim == 1
    assert cnn_out.shape[0] > 0


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # No padding: 21 -> 19 -> 17, matching the unpadded default.
        ({}, 17 * 17 * 4),
        # Same padding keeps every cell at a fixed index in the flatten.
        ({"padding": 1}, 21 * 21 * 4),
        ({"padding": "SAME"}, 21 * 21 * 4),
        # Per-layer: pad the first 3x3 only, so 21 -> 21 -> 19.
        ({"padding": [1, 0]}, 19 * 19 * 4),
        # Dilation 2 widens a 3x3 to a 5x5 footprint: 21 -> 17 -> 13.
        ({"dilation": 2}, 13 * 13 * 4),
    ],
)
def test_cnn_padding_and_dilation(kwargs, expected):
    """`output_size` must track padding and dilation, and match what `__call__` returns."""
    cnn = ConvNet(
        obs_shape=(21, 21, 2),
        channels=[8, 4],
        kernel_size=(3, 3),
        key=jax.random.key(0),
        **kwargs,
    )
    assert cnn.output_size == expected

    out = cnn(ObsFeatures(features=jnp.ones((21, 21, 2))))
    assert out.shape == (expected,)
