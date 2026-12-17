from collections.abc import Callable

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.nn.initializers import Initializer

from platoltl.networks.mlp import MLP
from platoltl.rl.actor.actor import SOFTPLUS_IDENTITY_THRESHOLD, Actor, sigmoid_std
from platoltl.rl.actor.utils.epsilon_distribution import EpsilonDistribution


class ContinuousActor(Actor):
    encoder: MLP
    action_mean: MLP
    action_std: MLP | None
    log_std: jax.Array | None
    sde_log_std: jax.Array | None
    epsilon_prob: MLP | None
    action_dim: int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)
    use_epsilon: bool = eqx.field(static=True)
    use_sde: bool = eqx.field(static=True)
    sde_feature_norm: bool = eqx.field(static=True)
    sde_use_expln: bool = eqx.field(static=True)
    sde_log_std_max: float | None = eqx.field(static=True)
    sde_learn_features: bool = eqx.field(static=True)
    # (low, high) bounds the state-dependent std to low + (high - low) * sigmoid(x); None keeps
    # softplus(output_activation(x)) + 1e-3.
    std_range: tuple[float, float] | None = eqx.field(static=True)

    def __init__(  # noqa: PLR0913
        self,
        in_size: int,
        action_dim: int,
        hidden_sizes: list[int],
        state_dependent_std: bool = True,
        use_epsilon: bool = True,
        use_sde: bool = False,
        sde_log_std_init: float = -2.0,
        sde_feature_norm: bool = False,
        sde_use_expln: bool = False,
        sde_log_std_max: float | None = None,
        sde_learn_features: bool = True,
        std_range: tuple[float, float] | None = None,
        hidden_activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        output_activation: Callable[[jax.Array], jax.Array] = jax.nn.tanh,
        weight_init: Initializer | None = jax.nn.initializers.orthogonal(),  # noqa
        bias_init: Initializer | None = jax.nn.initializers.zeros,
        *,
        key: jax.Array,
    ):
        enc_key, mean_key, std_key, eps_key = jax.random.split(key, 4)
        self.encoder = MLP(
            in_size,
            hidden_sizes[-1],
            hidden_sizes[:-1],
            hidden_activation,
            weight_init,
            bias_init,
            final_layer_activation=True,
            key=enc_key,
        )
        self.action_mean = MLP(
            hidden_sizes[-1],
            action_dim,
            [],
            output_activation,
            weight_init,
            bias_init,
            final_layer_activation=True,
            key=mean_key,
        )
        # Under gSDE the action std is the analytic marginal of the noise matrix, so the
        # action_std / log_std heads are unused in that mode.
        if use_sde:
            self.action_std = None
            self.log_std = None
            self.sde_log_std = jnp.full(
                (hidden_sizes[-1], action_dim), sde_log_std_init
            )
        elif state_dependent_std:
            # A bounded std head reads the linear output; otherwise the head shares the
            # mean head's output activation.
            self.action_std = MLP(
                hidden_sizes[-1],
                action_dim,
                [],
                output_activation,
                weight_init,
                bias_init,
                final_layer_activation=std_range is None,
                key=std_key,
            )
            self.log_std = None
            self.sde_log_std = None
        else:
            self.log_std = jnp.zeros((action_dim,))
            self.action_std = None
            self.sde_log_std = None
        if use_epsilon:
            self.epsilon_prob = MLP(
                hidden_sizes[-1],
                1,
                [],
                weight_init=weight_init,
                bias_init=bias_init,
                final_layer_activation=False,
                key=eps_key,
            )
        else:
            self.epsilon_prob = None
        self.action_dim = action_dim
        self.latent_dim = hidden_sizes[-1]
        self.use_epsilon = use_epsilon
        self.use_sde = use_sde
        self.sde_feature_norm = sde_feature_norm
        self.sde_use_expln = sde_use_expln
        self.sde_log_std_max = sde_log_std_max
        self.sde_learn_features = sde_learn_features
        if std_range is not None:
            low, high = (float(x) for x in std_range)
            if not 0.0 < low < high:
                raise ValueError(
                    f"std_range must satisfy 0 < low < high, got {tuple(std_range)}."
                )
            std_range = (low, high)
        self.std_range = std_range

    def _sde_latent(self, encoded: jax.Array) -> jax.Array:
        """gSDE noise latent z(s), with the two guards on the |z| channel applied.

        `sde_learn_features=False` stops the gradient, so the exploration std is learned
        only through the noise matrix; `sde_feature_norm` L2-normalizes z, which makes the
        action std independent of |z|. Callers must use this everywhere z enters gSDE, or
        the rollout and loss marginals diverge.
        """
        z = encoded
        if not self.sde_learn_features:
            z = jax.lax.stop_gradient(z)
        if not self.sde_feature_norm:
            return z
        norm = jnp.sqrt(jnp.sum(z**2, axis=-1, keepdims=True) + 1e-8)
        return z / norm

    def _sde_sigma(self) -> jax.Array:
        """gSDE noise std sigma_eps, shape (latent_dim, action_dim).

        `sde_log_std_max` clamps the log-std, applied before `sde_use_expln` switches the
        positive branch from exponential to logarithmic growth.
        """
        log_std = self.sde_log_std
        if self.sde_log_std_max is not None:
            log_std = jnp.minimum(log_std, self.sde_log_std_max)
        if self.sde_use_expln:
            return jnp.where(log_std <= 0, jnp.exp(log_std), jnp.log1p(log_std) + 1.0)
        return jnp.exp(log_std)

    def _sigma_hat(self, encoded: jax.Array) -> jax.Array:
        """gSDE action std: the marginal of mu(s) + z(s) @ theta over theta ~ N(0, sigma_eps^2).

        Diagonal, with variance_j = sum_i z_i^2 sigma_ij^2. Input and output are batched.
        """
        z = self._sde_latent(encoded)
        sigma_sq = self._sde_sigma() ** 2
        variance = (z**2) @ sigma_sq
        return jnp.sqrt(variance + 1e-8)

    def _encoded_mean_std(
        self, features: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Shared front half of the actor: (encoded, mean, std) from batched features."""
        encoded = jax.vmap(self.encoder)(features)
        mean = jax.vmap(self.action_mean)(encoded)
        if self.use_sde:
            std = self._sigma_hat(encoded)
        elif self.action_std is not None and self.std_range is not None:
            return (
                encoded,
                mean,
                sigmoid_std(jax.vmap(self.action_std)(encoded), self.std_range),
            )
        elif self.action_std is not None:
            std = jax.vmap(self.action_std)(encoded)
            std = jnp.where(
                std >= SOFTPLUS_IDENTITY_THRESHOLD, std, jax.nn.softplus(std)
            )
        else:
            std = jnp.exp(self.log_std)[None, :].reshape(mean.shape)  # type: ignore
        std += 1e-3  # numerical stability
        return encoded, mean, std

    def _finish(
        self,
        encoded: jax.Array,
        mean: jax.Array,
        std: jax.Array,
        continuous: jax.Array,
        eps_key: jax.Array | None,
        epsilon_mask: jax.Array | None,
    ) -> tuple[jax.Array, ...]:
        """Score a pre-reparametrized action under the same distribution `__call__` builds.

        Returns `(continuous, log_prob)`, or `(continuous, took_epsilon, log_prob)` when
        the epsilon head is active and a key and mask were supplied.
        """
        action_dist = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)
        if self.epsilon_prob is None or epsilon_mask is None or eps_key is None:
            return continuous, action_dist.log_prob(continuous)

        log_eps = jax.vmap(self.epsilon_prob)(encoded).squeeze(-1)
        eps_dist = EpsilonDistribution(action_dist, log_eps, epsilon_mask)
        took_epsilon = eps_dist.epsilon_dist.sample(seed=eps_key)
        return continuous, took_epsilon, eps_dist.log_prob((continuous, took_epsilon))

    def __call__(
        self,
        features: jax.Array,
        epsilon_mask: jax.Array,
        discrete_mask: jax.Array | None = None,  # noqa: ARG002
    ) -> distrax.Distribution:
        """Input shape: (batch_size, in_size).

        Input has to be batched because distrax distributions are not compatible with vmap.

        `discrete_mask` is ignored: this actor has no discrete sub-action.
        """
        encoded, mean, std = self._encoded_mean_std(features)
        action_dist = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)
        if self.epsilon_prob is None:
            return action_dist

        log_eps = jax.vmap(self.epsilon_prob)(encoded)
        return EpsilonDistribution(action_dist, log_eps.squeeze(-1), epsilon_mask)

    def sample_actions_with_noise(
        self,
        features: jax.Array,
        noise: jax.Array,
        eps_key: jax.Array | None = None,
        epsilon_mask: jax.Array | None = None,
        discrete_mask: jax.Array | None = None,  # noqa: ARG002
    ) -> tuple[jax.Array, ...]:
        """Reparametrize `mean + std * noise` from pre-sampled `(batch, action_dim)` noise.

        Holding `noise` across steps gives temporally correlated exploration. The log_prob
        comes from the same distribution the loss recomputes, so a held-noise action stays
        a valid marginal draw and the clipped ratio stays unbiased. `eps_key` drives the
        per-step epsilon decision and is never held.
        """
        encoded, mean, std = self._encoded_mean_std(features)
        return self._finish(
            encoded, mean, std, mean + std * noise, eps_key, epsilon_mask
        )

    def sample_sde_theta(self, key: jax.Array, batch: int) -> jax.Array:
        """Sample a per-env gSDE noise matrix theta ~ N(0, sigma_eps^2).

        Returns `(batch, latent_dim, action_dim)`. The caller holds theta across the repeat
        window and resamples it against the current sigma_eps.
        """
        sigma = self._sde_sigma()
        eps = jax.random.normal(key, (batch, sigma.shape[0], sigma.shape[1]))
        return sigma[None] * eps

    def sample_actions_with_sde(
        self,
        features: jax.Array,
        theta: jax.Array,
        eps_key: jax.Array | None = None,
        epsilon_mask: jax.Array | None = None,
        discrete_mask: jax.Array | None = None,  # noqa: ARG002
    ) -> tuple[jax.Array, ...]:
        """Reparametrize `mu(s) + z(s) @ theta` from a held `(batch, latent, action)` matrix.

        The log_prob comes from the analytic marginal N(mu, sigma_hat^2) that `__call__`
        returns under `use_sde`, so a held-theta action stays a valid draw from the policy
        the loss scores. Requires `use_sde=True`; the std is otherwise not the marginal.
        """
        encoded, mean, std = self._encoded_mean_std(features)
        continuous = mean + jnp.einsum("bl,bla->ba", self._sde_latent(encoded), theta)
        return self._finish(encoded, mean, std, continuous, eps_key, epsilon_mask)
