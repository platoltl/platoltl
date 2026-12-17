from abc import abstractmethod

import distrax
import equinox as eqx
import jax

# Above this, softplus is within float32 rounding of the identity, so the std head's raw
# output is passed through unchanged rather than saturating the softplus.
SOFTPLUS_IDENTITY_THRESHOLD = 20.0


def sigmoid_std(raw: jax.Array, std_range: tuple[float, float]) -> jax.Array:
    """Map a linear std-head output into `(low, high)` as `low + (high - low) * sigmoid(raw)`."""
    low, high = std_range
    return low + (high - low) * jax.nn.sigmoid(raw)


class Actor(eqx.Module):
    """Abstract base class for actors."""

    @abstractmethod
    def __call__(
        self,
        features: jax.Array,
        epsilon_mask: jax.Array,
        discrete_mask: jax.Array | None = None,
    ) -> distrax.Distribution:
        """Input shape: (batch_size, in_size).

        Input has to be batched because distrax distributions are not compatible with vmap.

        `discrete_mask` is (batch,) bool, False where the environment ignores the discrete
        sub-action; an actor without one to trade against a continuous action ignores it.
        """
        pass
