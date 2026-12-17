import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from platoltl.rl.ppo import PPO

BASE = {
    "name": "ppo",
    "total_timesteps": 100_000_000,
    "num_envs": 1024,
    "num_steps": 64,
    "num_minibatches": 16,
    "update_epochs": 4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_eps": 0.2,
    "ent_coef": 0.003,
    "vf_coef": 0.5,
    "lr": 5e-4,
    "max_grad_norm": 1.0,
    "adam_eps": 1e-8,
}


class _State(eqx.Module):
    final_stage_passes: jax.Array


def _passes(n: int) -> _State:
    return _State(final_stage_passes=jnp.full((4,), n, dtype=jnp.int32))


def test_constant_when_disabled():
    assert float(PPO(**BASE).ent_coef_schedule(None)) == pytest.approx(0.003)


@pytest.mark.parametrize(
    ("passes", "expected"), [(0, 0.003), (4, 0.0018), (10, 0.0), (13, 0.0)]
)
def test_each_final_stage_pass_takes_one_step_down_to_zero(passes, expected):
    alg = PPO(**BASE, ent_anneal_steps=10, ent_anneal_threshold=0.95)
    coef = float(alg.ent_coef_schedule(_passes(passes)))
    assert coef == pytest.approx(expected, abs=1e-9)


def test_steps_without_a_threshold_are_refused():
    with pytest.raises(ValueError, match="ent_anneal_threshold"):
        PPO(**BASE, ent_anneal_steps=10)
