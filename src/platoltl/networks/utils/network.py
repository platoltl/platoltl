"""Utility functions for creating neural networks."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import Initializer


def make_linear(
    in_size: int,
    out_size: int,
    weight_init: Initializer | None,
    bias_init: Initializer | None,
    *,
    key: jax.Array,
) -> eqx.nn.Linear:
    key1, key2, key3 = jax.random.split(key, 3)
    layer = eqx.nn.Linear(in_size, out_size, key=key1)
    if weight_init is not None:
        new_weight = weight_init(key2, layer.weight.shape)
        layer = eqx.tree_at(lambda layer: layer.weight, layer, new_weight)
    if bias_init is not None and layer.bias is not None:
        new_bias = bias_init(key3, layer.bias.shape)
        layer = eqx.tree_at(lambda layer: layer.bias, layer, new_bias)
    return layer


def make_batched_linear(
    sub_layers_config: list[dict], *, key: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Creates the block-diagonal weight matrix and bias vector for a BatchedLinear layer.

    Args:
        sub_layers_config: A list of dicts, each with 'in_size', 'out_size',
                           'weight_init', and 'bias_init'.
        key: A JAX random key.

    Returns:
        A tuple containing the batched weight matrix, batched bias vector, and the boolean weight mask.
    """
    total_in_size = sum(c["in_size"] for c in sub_layers_config)
    total_out_size = sum(c["out_size"] for c in sub_layers_config)

    weight = jnp.zeros((total_out_size, total_in_size))
    bias = jnp.zeros((total_out_size,))
    weight_mask = jnp.zeros((total_out_size, total_in_size), dtype=bool)

    in_offset = 0
    out_offset = 0
    keys = jax.random.split(key, len(sub_layers_config))

    for i, config in enumerate(sub_layers_config):
        in_size, out_size = config["in_size"], config["out_size"]
        weight_init = config.get("weight_init", jax.nn.initializers.orthogonal())
        bias_init = config.get("bias_init", jax.nn.initializers.zeros)

        w_key, b_key = jax.random.split(keys[i])

        # Create sub-matrix and sub-vector
        sub_weight = weight_init(w_key, (out_size, in_size))
        sub_bias = bias_init(b_key, (out_size,))

        # Place them in the block-diagonal structure
        weight = weight.at[
            out_offset : out_offset + out_size, in_offset : in_offset + in_size
        ].set(sub_weight)
        bias = bias.at[out_offset : out_offset + out_size].set(sub_bias)
        weight_mask = weight_mask.at[
            out_offset : out_offset + out_size, in_offset : in_offset + in_size
        ].set(True)

        in_offset += in_size
        out_offset += out_size

    return weight, bias, weight_mask


def make_sparse_batched_linear(
    sub_layers_config: list[dict],
    input_block_sizes: dict[str, int],
    *,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Creates a sparse weight matrix and bias for a BatchedLinear layer with shared inputs.

    This is for the first layer of a fusion MLP, where each sub-MLP takes a shared
    input block (e.g., predicate type embedding) plus a selection of other input
    blocks (e.g., specific parameter embeddings).

    Args:
        sub_layers_config: List of configs for each sub-layer (sub-MLP). Each must
            contain 'out_size', 'weight_init', 'bias_init', and 'input_blocks'
            (a list of keys from input_block_sizes).
        input_block_sizes: A dict mapping input block names to their sizes.
        key: A JAX random key.

    Returns:
        A tuple containing the sparse weight matrix, batched bias vector, and the boolean weight mask.
    """
    # Calculate total sizes and offsets for the flat input vector
    total_in_size = sum(input_block_sizes.values())
    input_offsets = {}
    offset = 0
    for name, size in input_block_sizes.items():
        input_offsets[name] = offset
        offset += size

    total_out_size = sum(c["out_size"] for c in sub_layers_config)
    weight = jnp.zeros((total_out_size, total_in_size))
    bias = jnp.zeros((total_out_size,))
    weight_mask = jnp.zeros((total_out_size, total_in_size), dtype=bool)

    total_blocks = 0
    for config in sub_layers_config:
        total_blocks += len(config["input_blocks"])
    n_bias_keys = len(sub_layers_config)
    keys = jax.random.split(key, total_blocks + n_bias_keys)

    out_offset = 0
    block_key_idx = 0
    bias_key_idx = total_blocks  # bias keys placed after block keys

    for _, config in enumerate(sub_layers_config):
        out_size = config["out_size"]
        weight_init = config.get("weight_init", jax.nn.initializers.orthogonal())
        bias_init = config.get("bias_init", jax.nn.initializers.zeros)

        # Create bias for this sub-MLP
        b_key = keys[bias_key_idx]
        sub_bias = bias_init(b_key, (out_size,))
        bias = bias.at[out_offset : out_offset + out_size].set(sub_bias)
        bias_key_idx += 1

        # For each required input block, create and place a weight sub-matrix
        sub_in_offset = 0
        for block_name in config["input_blocks"]:
            block_size = input_block_sizes[block_name]
            w_key = keys[block_key_idx]
            block_key_idx += 1
            sub_weight = weight_init(w_key, (out_size, block_size))

            # Get the column offset for this block in the main weight matrix
            col_start = input_offsets[block_name]
            col_end = col_start + block_size

            # Place the sub-weight matrix
            weight = weight.at[
                out_offset : out_offset + out_size, col_start:col_end
            ].set(sub_weight)
            weight_mask = weight_mask.at[
                out_offset : out_offset + out_size, col_start:col_end
            ].set(True)

            sub_in_offset += block_size

        out_offset += out_size

    return weight, bias, weight_mask
