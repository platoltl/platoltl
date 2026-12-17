import distrax
import jax
import jax.numpy as jnp


class MaskedDiscreteJoint(distrax.Joint):
    """Joint over a (continuous, discrete) action pair whose discrete term is gated by a mask.

    Sampling is unaffected, so the environment still receives a discrete sub-action. Where the
    mask is False that draw contributes nothing to `log_prob` or `entropy`, so it emits no policy
    gradient and earns no entropy bonus.

    Not normalised where the mask is False: `log_prob` is the continuous marginal there. Callers
    must mask the rollout log_prob and the recomputed one alike, or the importance ratio between
    them is meaningless.
    """

    def __init__(
        self,
        continuous_dist: distrax.Distribution,
        discrete_dist: distrax.Distribution,
        discrete_mask: jax.Array,
    ):
        """
        Args:
            discrete_mask: (batch,) bool, True where the discrete sub-action affects the
                environment.
        """
        super().__init__((continuous_dist, discrete_dist))
        self.discrete_mask = discrete_mask

    def split_log_prob(
        self, value: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        """`(continuous, gated discrete)` terms of `log_prob`; see `factor_split`."""
        continuous_dist, discrete_dist = self.distributions
        continuous, discrete = value
        discrete_term = discrete_dist.log_prob(discrete)
        return (
            continuous_dist.log_prob(continuous),
            jnp.where(self.discrete_mask, discrete_term, 0.0),
        )

    def split_entropy(self) -> tuple[jax.Array, jax.Array]:
        """`(continuous, gated discrete)` terms of `entropy`; see `factor_split`."""
        continuous_dist, discrete_dist = self.distributions
        return (
            continuous_dist.entropy(),
            jnp.where(self.discrete_mask, discrete_dist.entropy(), 0.0),
        )

    def log_prob(self, value: tuple[jax.Array, jax.Array]) -> jax.Array:
        return sum(self.split_log_prob(value))

    def entropy(self) -> jax.Array:
        return sum(self.split_entropy())

    def _sample_n_and_log_prob(self, key: jax.Array, n: int):
        samples, _ = super()._sample_n_and_log_prob(key, n)
        return samples, self.log_prob(samples)
