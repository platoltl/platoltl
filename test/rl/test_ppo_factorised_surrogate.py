"""Under held noise the PPO surrogate scores each policy factor on the steps it is drawn.

The continuous sub-action is driven by the held noise and is scored only on draw steps. The
discrete sub-action and the epsilon decision are re-drawn every step, so every step scores them.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.rl.actor.composite_actor import CompositeActor
from platoltl.rl.actor.continuous_actor import ContinuousActor
from platoltl.rl.actor.utils.factor_split import split_entropy, split_log_prob
from platoltl.rl.ppo import PPO, PPOTransition

IN_SIZE = 6
CONT_DIM = 3
NUM_DISC = 2
K = 4
N = 2 * K
IS_DRAW = jnp.arange(N) % K == 0
DISC_MASK = jnp.array([True, True, False, True, True, True, True, False])


class _Model(eqx.Module):
    actor: eqx.Module

    def __call__(self, obs):
        features, eps_mask, disc_mask = obs
        return self.actor(features, eps_mask, disc_mask), jnp.zeros(features.shape[0])


def _ppo() -> PPO:
    return PPO(
        name="ppo",
        total_timesteps=N,
        num_envs=1,
        num_steps=N,
        num_minibatches=1,
        update_epochs=1,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        lr=1e-3,
        max_grad_norm=0.5,
        adam_eps=1e-5,
        noise_repeat_steps=K,
    )


@eqx.filter_jit
def _make(actor_kind: str, use_epsilon: bool) -> _Model:
    key = jax.random.PRNGKey(0)
    if actor_kind == "composite":
        actor = CompositeActor(
            in_size=IN_SIZE,
            continuous_action_dim=CONT_DIM,
            num_discrete_actions=NUM_DISC,
            hidden_sizes=[16, 16],
            use_epsilon=use_epsilon,
            key=key,
        )
    else:
        actor = ContinuousActor(
            in_size=IN_SIZE,
            action_dim=CONT_DIM,
            hidden_sizes=[16, 16],
            use_epsilon=use_epsilon,
            key=key,
        )
    return _Model(actor)


def _trajs(model: _Model, use_epsilon: bool) -> PPOTransition:
    features = jax.random.normal(jax.random.PRNGKey(1), (N, IN_SIZE))
    eps_mask = jnp.full((N,), use_epsilon)
    obs = (features, eps_mask, DISC_MASK)
    pi, value = model(obs)
    action = pi.sample(seed=jax.random.PRNGKey(2))
    zeros = jnp.zeros(N)
    return PPOTransition(
        terminated=zeros.astype(bool),
        truncated=zeros.astype(bool),
        action=action,
        value=value,
        sparse_value=value,
        reward=zeros,
        log_prob=split_log_prob(pi, action),
        obs=obs,
        terminal_obs=obs,
        info={},
        is_draw_step=IS_DRAW,
    )


@eqx.filter_jit
def _grads(model: _Model, trajs: PPOTransition, gae: jax.Array):
    diff, static = eqx.partition(model, eqx.is_inexact_array)
    grads, _ = eqx.filter_grad(_ppo()._loss_fn, has_aux=True)(
        diff, static, trajs, gae, jnp.zeros(N), jnp.zeros(N)
    )
    return grads.actor


def _held_advantage_pair() -> tuple[jax.Array, jax.Array]:
    """Two advantage vectors that agree on the draw steps and differ on the held ones."""
    gae = jax.random.normal(jax.random.PRNGKey(3), (N,))
    other = jnp.where(IS_DRAW, gae, -3.0 * gae + 1.0)
    return gae, other


def _close(a, b) -> bool:
    return all(
        jnp.allclose(x, y, atol=1e-6)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


@pytest.mark.parametrize("use_epsilon", [False, True])
def test_held_steps_train_the_discrete_head_and_not_the_continuous_one(use_epsilon):
    model = _make("composite", use_epsilon)
    trajs = _trajs(model, use_epsilon)
    gae, other = _held_advantage_pair()
    a, b = _grads(model, trajs, gae), _grads(model, trajs, other)

    assert not _close(a.disc_action_probs, b.disc_action_probs)
    assert _close(a.cont_action_mean, b.cont_action_mean)
    assert _close(a.cont_action_std, b.cont_action_std)


def test_held_steps_train_the_epsilon_head_and_not_the_continuous_one():
    model = _make("continuous", use_epsilon=True)
    trajs = _trajs(model, use_epsilon=True)
    gae, other = _held_advantage_pair()
    a, b = _grads(model, trajs, gae), _grads(model, trajs, other)

    assert not _close(a.epsilon_prob, b.epsilon_prob)
    assert _close(a.action_mean, b.action_mean)
    assert _close(a.action_std, b.action_std)


def test_a_purely_continuous_policy_ignores_held_steps():
    model = _make("continuous", use_epsilon=False)
    trajs = _trajs(model, use_epsilon=False)
    gae, other = _held_advantage_pair()
    assert _close(_grads(model, trajs, gae), _grads(model, trajs, other))


def test_a_masked_held_step_does_not_train_the_discrete_head():
    model = _make("composite", use_epsilon=False)
    trajs = _trajs(model, use_epsilon=False)
    gae = jax.random.normal(jax.random.PRNGKey(3), (N,))
    # Steps 2 and 7 are held and masked; swapping their advantages leaves the all-step
    # normalisation unchanged.
    swapped = gae.at[2].set(gae[7]).at[7].set(gae[2])
    a, b = _grads(model, trajs, gae), _grads(model, trajs, swapped)
    assert _close(a.disc_action_probs, b.disc_action_probs)


@pytest.mark.parametrize(
    ("actor_kind", "use_epsilon"),
    [
        ("composite", False),
        ("composite", True),
        ("continuous", False),
        ("continuous", True),
    ],
)
def test_the_split_sums_to_the_joint(actor_kind, use_epsilon):
    model = _make(actor_kind, use_epsilon)
    trajs = _trajs(model, use_epsilon)
    pi, _ = model(trajs.obs)
    assert jnp.allclose(
        sum(split_log_prob(pi, trajs.action)), pi.log_prob(trajs.action), atol=1e-5
    )
    assert jnp.allclose(sum(split_entropy(pi)), pi.entropy(), atol=1e-5)
