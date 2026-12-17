import jax
import jax.numpy as jnp
from distrax import Bernoulli, Distribution

from platoltl.rl.actor.utils.factor_split import split_entropy, split_log_prob

# Hard clip on the ε-head logit before the Bernoulli. The ε-specific Linear
# receives gradient only on mask=True states (frac_eps_mask_on ~ 1-8%), so Adam's
# variance running average decays toward 0 between rare updates; without a clip
# the next update can drive the logit unboundedly and explode log_prob into NaN.
# Bounding to ±10 still allows ~99.995% commit confidence (sigmoid(10) ≈ 1 −
# 4.5e-5) without saturating arithmetic.
EPS_LOGIT_CLIP = 10.0
# Effectively −∞ for the mask=False branch (sigmoid(-50) underflows to 0 in
# float32, so Bernoulli sampling is deterministic ε=0). Kept finite to avoid
# the 0·(-∞) = NaN arithmetic that distrax's logit-form log_prob would trigger
# under autodiff with the original -jnp.inf sentinel.
MASK_FALSE_LOGIT = -50.0


class EpsilonDistribution(Distribution):
    """Models a policy that first decides whether to execute an epsilon action, and then
    samples from a different action distribution if not.

    Note: this is not a valid distribution in the mathematical sense, since the sample
    function has to return a tuple of (action, took_epsilon). The calling code must
    handle this appropriately, and discard the action when took_epsilon is True.
    """

    def __init__(
        self,
        action_dist: Distribution,
        epsilon_log_prob: jax.Array,
        epsilon_mask: jax.Array,
    ):
        """
        Args:
            action_dist: The distribution to sample from when not taking an epsilon action.
            epsilon_log_prob: The raw logit for the Bernoulli ε-head. Clipped to
                ±EPS_LOGIT_CLIP before use.
            epsilon_mask: A boolean mask indicating if epsilon actions are permissible.
        """
        self.action_dist = action_dist
        clipped = jnp.clip(epsilon_log_prob, -EPS_LOGIT_CLIP, EPS_LOGIT_CLIP)
        logits = jnp.where(epsilon_mask, clipped, MASK_FALSE_LOGIT)
        self.epsilon_dist = Bernoulli(logits=logits)

    def _sample_n(self, key: jax.Array, n: int):
        action_key, eps_key = jax.random.split(key)
        actions = self.action_dist._sample_n(action_key, n)
        take_epsilon = self.epsilon_dist._sample_n(eps_key, n)
        return actions, take_epsilon

    def log_prob(self, value: tuple[jax.Array, jax.Array]):
        actions, take_epsilon = value
        return self.epsilon_dist.log_prob(take_epsilon) + (
            1 - take_epsilon
        ) * self.action_dist.log_prob(actions)

    def split_log_prob(self, value: tuple[jax.Array, jax.Array]):
        """`(held, fresh)` terms of `log_prob`; the epsilon decision is fresh. See `factor_split`."""
        actions, take_epsilon = value
        held, fresh = split_log_prob(self.action_dist, actions)
        keep = 1 - take_epsilon
        return keep * held, self.epsilon_dist.log_prob(take_epsilon) + keep * fresh

    def split_entropy(self):
        """`(held, fresh)` terms of `entropy`; the epsilon decision is fresh. See `factor_split`."""
        held, fresh = split_entropy(self.action_dist)
        not_eps_prob = self.epsilon_dist.prob(0)
        return not_eps_prob * held, self.epsilon_dist.entropy() + not_eps_prob * fresh

    def event_shape(self):
        return self.action_dist.event_shape(), ()

    def _sample_n_and_log_prob(self, key, n):
        action_key, eps_key = jax.random.split(key)
        env_samples, env_log_prob = self.action_dist._sample_n_and_log_prob(
            action_key, n
        )
        eps_samples, eps_log_prob = self.epsilon_dist._sample_n_and_log_prob(eps_key, n)
        log_prob = eps_log_prob + (1 - eps_samples) * env_log_prob
        return (env_samples, eps_samples), log_prob

    def entropy(self):
        eps_entropy = self.epsilon_dist.entropy()
        not_eps_prob = self.epsilon_dist.prob(0)
        return eps_entropy + not_eps_prob * self.action_dist.entropy()

    def mode(self):
        return self.action_dist.mode(), self.epsilon_dist.mode()
