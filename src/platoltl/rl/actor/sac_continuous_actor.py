import math

import distrax
import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import nn

from platoltl.rl.actor.actor import Actor
from platoltl.rl.actor.utils.epsilon_distribution import (
    EPS_LOGIT_CLIP,
    MASK_FALSE_LOGIT,
    EpsilonDistribution,
)


class ScaledTanh(distrax.Bijector):
    """Elementwise y = scale * tanh(x), output in [-scale, scale].

    With scale > 1 and an env-side clip to [-1, 1], the actor output saturates at
    the env boundary while the reparametrization Jacobian (scale - 1/scale at the
    boundary for scale=1.2: ≈ 0.37) stays live — unlike plain Tanh, whose Jacobian
    vanishes at saturation.
    """

    def __init__(self, scale: float = 1.0):
        super().__init__(event_ndims_in=0)
        self._scale = float(scale)
        self._log_scale = math.log(self._scale)

    @property
    def scale(self) -> float:
        return self._scale

    def forward_log_det_jacobian(self, x: jax.Array) -> jax.Array:
        return self._log_scale + 2.0 * (math.log(2.0) - x - jax.nn.softplus(-2.0 * x))

    def forward_and_log_det(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self._scale * jnp.tanh(x), self.forward_log_det_jacobian(x)

    def inverse_and_log_det(self, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        x = jnp.arctanh(y / self._scale)
        return x, -self.forward_log_det_jacobian(x)


class TanhNormal(distrax.Transformed):
    """(Scaled-)tanh-squashed Normal with mode() = bijector(μ).

    distrax.Transformed refuses to implement mode() for bijectors whose Jacobian
    is not constant. Tanh / ScaledTanh are monotone, so mode is the forward image
    of the inner-distribution mean.
    """

    def mode(self) -> jax.Array:
        return self.bijector.forward(self.distribution.mean())


class SACContinuousActor(Actor):
    enc_layers: tuple[nn.Linear, ...]
    enc_norms: tuple[nn.LayerNorm, ...]
    mean_net: nn.Linear
    log_std_net: nn.Linear
    epsilon_net: nn.Linear | None

    action_dim: int = eqx.field(static=True)
    log_std_min: float = eqx.field(static=True)
    log_std_max: float = eqx.field(static=True)
    use_epsilon: bool = eqx.field(static=True)
    tanh_scale: float = eqx.field(static=True)
    squash: bool = eqx.field(static=True)

    def __init__(  # noqa: PLR0913
        self,
        in_size: int,
        action_dim: int,
        hidden_sizes: list[int],
        log_std_min: float = -5.0,
        log_std_max: float = 0.0,
        use_epsilon: bool = False,
        tanh_scale: float = 1.0,
        squash: bool = True,
        *,
        key: jax.Array,
    ):
        enc_key, mean_key, log_std_key, eps_key = jax.random.split(key, 4)
        sizes = [in_size, *hidden_sizes]
        enc_keys = jax.random.split(enc_key, len(sizes) - 1)
        self.enc_layers = tuple(
            nn.Linear(sizes[i], sizes[i + 1], key=enc_keys[i])
            for i in range(len(sizes) - 1)
        )
        self.enc_norms = tuple(nn.LayerNorm((h,)) for h in hidden_sizes)
        self.mean_net = nn.Linear(hidden_sizes[-1], action_dim, key=mean_key)
        self.log_std_net = nn.Linear(hidden_sizes[-1], action_dim, key=log_std_key)
        # Zero-init the ε-head's final linear layer (weight AND bias). The ε-head
        # receives gradient only on mask=True states; under default LeCun init,
        # ~5% of mask=True states would have |eps_logit| > 1 from pure init noise,
        # falsely tripping the confidence gate (see `sample_actions_with_noise`)
        # as "committed" before any learning. Zero-init guarantees eps_logit=0 →
        # p=0.5 uniformly at start → the ε-greedy floor reliably applies until
        # real gradient signal arrives.
        if use_epsilon:
            eps_net = nn.Linear(hidden_sizes[-1], 1, key=eps_key)
            zero_w = jnp.zeros_like(eps_net.weight)
            zero_b = jnp.zeros_like(eps_net.bias)
            self.epsilon_net = eqx.tree_at(
                lambda layer: (layer.weight, layer.bias), eps_net, (zero_w, zero_b)
            )
        else:
            self.epsilon_net = None
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.use_epsilon = use_epsilon
        self.tanh_scale = float(tanh_scale)
        self.squash = bool(squash)

    def _encode(self, x: jax.Array) -> jax.Array:
        for layer, norm in zip(self.enc_layers, self.enc_norms, strict=True):
            x = jax.nn.silu(norm(layer(x)))
        return x

    @property
    def total_action_dim(self) -> int:
        return self.action_dim + (1 if self.use_epsilon else 0)

    def _squash_bijector(self) -> distrax.Bijector:
        return distrax.Block(ScaledTanh(self.tanh_scale), ndims=1)

    def _build_action_dist(self, encoded: jax.Array) -> distrax.Distribution:
        mean = jax.vmap(self.mean_net)(encoded)
        log_std = jnp.clip(
            jax.vmap(self.log_std_net)(encoded), self.log_std_min, self.log_std_max
        )
        std = jnp.exp(log_std)
        base = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)
        if not self.squash:
            return base
        return TanhNormal(base, self._squash_bijector())

    def _get_dist_unbatched(self, features: jax.Array) -> distrax.Distribution:
        encoded = self._encode(features)
        mean = self.mean_net(encoded)
        log_std = jnp.clip(
            self.log_std_net(encoded), self.log_std_min, self.log_std_max
        )
        std = jnp.exp(log_std)
        base = distrax.MultivariateNormalDiag(loc=mean, scale_diag=std)
        if not self.squash:
            return base
        return TanhNormal(base, self._squash_bijector())

    def __call__(
        self,
        features: jax.Array,
        epsilon_mask: jax.Array,
        discrete_mask: jax.Array | None = None,  # noqa: ARG002
    ) -> distrax.Distribution:
        """`discrete_mask` is ignored: this actor has no discrete sub-action."""
        encoded = jax.vmap(self._encode)(features)
        action_dist = self._build_action_dist(encoded)
        if not self.use_epsilon:
            return action_dist
        eps_logit = jax.vmap(self.epsilon_net)(encoded).squeeze(-1)
        return EpsilonDistribution(action_dist, eps_logit, epsilon_mask)

    def mean_action(self, features: jax.Array) -> jax.Array:
        """Returns the modal continuous action [+ modal epsilon] for use in V(s) proxy.

        squash=True:  scale·tanh(mean).
        squash=False: mean (env clips).
        """
        encoded = jax.vmap(self._encode)(features)
        mean = jax.vmap(self.mean_net)(encoded)
        modal = self.tanh_scale * jnp.tanh(mean) if self.squash else mean
        if not self.use_epsilon:
            return modal
        eps_logit = jax.vmap(self.epsilon_net)(encoded).squeeze(-1)
        eps_modal = (eps_logit > 0).astype(jnp.float32)[:, None]
        return jnp.concatenate([modal, eps_modal], axis=-1)

    def sample_for_marginalised_loss(
        self, features: jax.Array, key: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Returns (continuous_actions, cont_log_probs, eps_logit) for marginalised loss.

        eps_logit is clipped to ±EPS_LOGIT_CLIP — same bound used everywhere the
        ε-head logit feeds into sigmoid/log_prob, to keep the Adam-variance NaN
        pathology under control on this sparse-gradient parameter.
        """
        encoded = jax.vmap(self._encode)(features)
        continuous, cont_log_probs = self._build_action_dist(
            encoded
        ).sample_and_log_prob(seed=key)
        eps_logit = jnp.clip(
            jax.vmap(self.epsilon_net)(encoded).squeeze(-1),
            -EPS_LOGIT_CLIP,
            EPS_LOGIT_CLIP,
        )
        return continuous, cont_log_probs, eps_logit

    def sample_actions_with_noise(
        self,
        features: jax.Array,
        noise: jax.Array,
        eps_key: jax.Array | None = None,
        epsilon_mask: jax.Array | None = None,
        epsilon_explore_floor: float = 0.0,
        epsilon_explore_confidence_threshold: float = 0.0,
    ) -> tuple[jax.Array, ...]:
        """Apply pre-sampled Gaussian noise for Noise Repetition.

        Separates noise sampling from the distribution forward pass so the same noise
        vector can be held constant for multiple steps (FlashSAC §4.3).

        Returns the log_prob of the sampled action computed using the stable pre-tanh
        formula (SpinningUp / SAC appendix C) to avoid atanh(±1) = NaN on stored actions.

        Args:
            features: (batch, feature_dim) backbone output.
            noise: (batch, action_dim) pre-sampled i.i.d. Gaussian noise — cached
                   across noise_repeat_steps steps in _collect_steps.
            eps_key: PRNG key for epsilon sampling (refreshed every step).
            epsilon_mask: (batch,) bool, whether epsilon transitions are available.

        Returns:
            use_epsilon=False: (continuous, log_prob)
            use_epsilon=True:  (continuous, eps_float, log_prob)
        """
        encoded = jax.vmap(self._encode)(features)
        mean = jax.vmap(self.mean_net)(encoded)
        log_std = jnp.clip(
            jax.vmap(self.log_std_net)(encoded), self.log_std_min, self.log_std_max
        )
        std = jnp.exp(log_std)
        x = mean + std * noise  # Gaussian sample (pre-squash when squash=True)

        # Pure Gaussian log-density.
        gaussian_lp = -0.5 * jnp.sum(
            ((x - mean) / std) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi), axis=-1
        )

        if self.squash:
            continuous = self.tanh_scale * jnp.tanh(x)
            # Stable Jacobian using pre-squash x (SAC appendix C / SpinningUp), avoids atanh.
            tanh_correction = jnp.sum(
                2.0 * (jnp.log(2.0) - x - jax.nn.softplus(-2.0 * x)), axis=-1
            )
            scale_correction = self.action_dim * math.log(self.tanh_scale)
            cont_log_prob = gaussian_lp + tanh_correction + scale_correction
        else:
            # Raw Gaussian: env-side clip handles boundedness; no Jacobian correction.
            continuous = x
            cont_log_prob = gaussian_lp

        if not self.use_epsilon or epsilon_mask is None or eps_key is None:
            return continuous, cont_log_prob

        eps_logit = jnp.clip(
            jax.vmap(self.epsilon_net)(encoded).squeeze(-1),
            -EPS_LOGIT_CLIP,
            EPS_LOGIT_CLIP,
        )
        gated_logit = jnp.where(epsilon_mask, eps_logit, MASK_FALSE_LOGIT)
        eps_probs = jax.nn.sigmoid(gated_logit)
        # ε-greedy rollout floor (confidence-gated): bias sampling toward p≥floor
        # only on mask=True states where the ε-head is still uncertain
        # (|eps_logit| < threshold). Once the head commits in either direction
        # the rollout respects the natural p. Loss/gradients use true eps_probs;
        # only the env-side action is biased. Default floor=0.0 or threshold=0.0
        # disables the mechanism. See SACConfig.epsilon_explore_floor and
        # epsilon_explore_confidence_threshold; relies on zero-init of the
        # ε-head's final linear layer to start uncertain everywhere.
        uncertain = jnp.abs(eps_logit) < epsilon_explore_confidence_threshold
        floor_active = epsilon_mask & uncertain
        eps_probs_for_sampling = jnp.where(
            floor_active, jnp.maximum(eps_probs, epsilon_explore_floor), eps_probs
        )
        eps_float = (
            jax.random.uniform(eps_key, shape=eps_probs.shape) < eps_probs_for_sampling
        ).astype(jnp.float32)
        # Joint log_prob: log P(ε) + (1−ε)·log π_cont(a) — uses true (un-floored) eps_probs
        bernoulli_lp = -jax.nn.softplus((1.0 - 2.0 * eps_float) * gated_logit)
        full_log_prob = bernoulli_lp + (1.0 - eps_float) * cont_log_prob
        return continuous, eps_float, full_log_prob

    def sample_and_log_prob(
        self,
        features: jax.Array,
        key: jax.Array,
        epsilon_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Sample actions and compute log-probabilities from batched features.

        Returns shape (batch, total_action_dim) — includes epsilon column when use_epsilon=True.
        """
        encoded = jax.vmap(self._encode)(features)
        action_dist = self._build_action_dist(encoded)
        if self.use_epsilon and epsilon_mask is not None:
            eps_logit = jax.vmap(self.epsilon_net)(encoded).squeeze(-1)
            eps_dist = EpsilonDistribution(action_dist, eps_logit, epsilon_mask)
            (continuous, eps_float), log_probs = eps_dist.sample_and_log_prob(seed=key)
            return jnp.concatenate([continuous, eps_float[:, None]], axis=-1), log_probs
        continuous, log_probs = action_dist.sample_and_log_prob(seed=key)
        return continuous, log_probs
