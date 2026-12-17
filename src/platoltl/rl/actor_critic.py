from abc import abstractmethod

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree


class Backbone(eqx.Module):
    """Abstract base class for feature-extraction backbones (obs → embedding vector)."""

    feature_dim: int = eqx.field(static=True)

    @abstractmethod
    def compute_features(self, obs: PyTree) -> jax.Array:
        """Compute features from batched observations.

        Args:
            obs: Batched observations.

        Returns:
            Feature array of shape (batch_size, feature_dim).
        """
        pass


class ActorCritic(eqx.Module):
    @staticmethod
    def _resolve_epsilon_mask(obs: PyTree, features: jax.Array) -> jax.Array:
        epsilon_mask = getattr(obs, "epsilon_mask", None)
        if epsilon_mask is None:
            return jnp.zeros((features.shape[0],), dtype=bool)
        return epsilon_mask

    @staticmethod
    def _resolve_discrete_mask(obs: PyTree, features: jax.Array) -> jax.Array:
        """Batched mask whether the discrete sub-action affects the environment.

        All-True unless the environment declares otherwise, so an environment whose discrete
        action is always live needs no mask at all.
        """
        discrete_mask = getattr(obs, "discrete_mask", None)
        if discrete_mask is None:
            return jnp.ones((features.shape[0],), dtype=bool)
        return discrete_mask

    def __call__(self, obs: PyTree) -> tuple[distrax.Distribution, jax.Array]:
        """Forward pass through the actor and critic networks.

        Args:
            obs: Batched observations.

        Returns:
            A tuple of (action distribution, state value).
        """
        features = self._compute_common_features(obs)
        dist = self.get_action_from_features(obs, features)
        value = self._get_value(features)
        return dist, value

    def get_action(self, obs: PyTree) -> distrax.Distribution:
        """Get action distribution from the actor network.

        Args:
            obs: Batched observations.

        Returns:
            Batched action distribution.
        """
        return self.get_action_from_features(obs, self._compute_common_features(obs))

    def get_action_from_features(
        self, obs: PyTree, features: jax.Array
    ) -> distrax.Distribution:
        """Action distribution from features already computed for `obs`.

        Takes both because the action masks come from the observation while the heads read the
        features; callers that also need the value share the one feature pass.
        """
        return self._get_action(
            features,
            self._resolve_epsilon_mask(obs, features),
            self._resolve_discrete_mask(obs, features),
        )

    def get_value(self, obs: PyTree) -> jax.Array:
        """Get state value from the critic network.

        Args:
            obs: Batched observations.

        Returns:
            State values.
        """
        return self._get_value(self._compute_common_features(obs))

    def get_sparse_value(self, obs: PyTree) -> jax.Array:
        """State value under the sparse reward alone, which is what candidate sequences rank by.

        Falls back to `get_value`, so a model without a sparse head ranks by the ordinary value.
        Models that train one override this; under reward shaping the ordinary value carries the
        shaping bias and would rank sequences by how much progression credit they pay.
        """
        return self.get_value(obs)

    @abstractmethod
    def _get_action(
        self, features: jax.Array, epsilon_mask: jax.Array, discrete_mask: jax.Array
    ) -> distrax.Distribution:
        """Get action distribution from the actor network given features.

        Args:
            features: Batched features.
            epsilon_mask: Batched mask whether epsilon actions are enabled.
            discrete_mask: Batched mask whether the discrete sub-action affects the environment.

        Returns:
            Batched action distribution.
        """
        pass

    @abstractmethod
    def _get_value(self, features: jax.Array) -> jax.Array:
        """Get state value from the critic network.

        Args:
            features: Batched features.

        Returns:
            Batched state values.
        """
        pass

    @abstractmethod
    def _compute_common_features(self, obs: PyTree) -> jax.Array:
        """Compute common features from observations for actor and critic.

        Args:
            obs: Batched observations.

        Returns:
            Common features.
        """
        pass
