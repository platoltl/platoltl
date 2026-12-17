import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn


class SACCritic(eqx.Module):
    layers: tuple[nn.Linear, ...]
    norms: tuple[nn.LayerNorm, ...]
    out_layer: nn.Linear
    nr_atoms: int = eqx.field(static=True)

    def __init__(
        self,
        feature_dim: int,
        action_dim: int,
        hidden_sizes: list[int],
        nr_atoms: int,
        *,
        key: jax.Array,
    ):
        in_size = feature_dim + action_dim
        n_hidden = len(hidden_sizes)
        keys = jax.random.split(key, n_hidden + 1)
        layers = []
        norms = []
        prev_size = in_size
        for i, h in enumerate(hidden_sizes):
            layers.append(nn.Linear(prev_size, h, key=keys[i]))
            norms.append(nn.LayerNorm((h,)))
            prev_size = h
        self.layers = tuple(layers)
        self.norms = tuple(norms)
        self.out_layer = nn.Linear(prev_size, nr_atoms, key=keys[-1])
        self.nr_atoms = nr_atoms

    def __call__(self, features: jax.Array, action: jax.Array) -> jax.Array:
        x = jnp.concatenate([features, action])
        for layer, norm in zip(self.layers, self.norms, strict=False):
            x = jax.nn.silu(norm(layer(x)))
        return self.out_layer(x)


class VectorCritic(eqx.Module):
    """Double Q-network for SAC."""

    critic1: SACCritic
    critic2: SACCritic
    nr_atoms: int = eqx.field(static=True)

    def __init__(
        self,
        feature_dim: int,
        action_dim: int,
        hidden_sizes: list[int],
        nr_atoms: int,
        *,
        key: jax.Array,
    ):
        key1, key2 = jax.random.split(key)
        self.critic1 = SACCritic(
            feature_dim, action_dim, hidden_sizes, nr_atoms, key=key1
        )
        self.critic2 = SACCritic(
            feature_dim, action_dim, hidden_sizes, nr_atoms, key=key2
        )
        self.nr_atoms = nr_atoms

    def __call__(
        self, features: jax.Array, action: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Input: batched (features, action). Returns (q1, q2) each of shape (batch, nr_atoms)."""
        q1 = jax.vmap(self.critic1)(features, action)
        q2 = jax.vmap(self.critic2)(features, action)
        return q1, q2
