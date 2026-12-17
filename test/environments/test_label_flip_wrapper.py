"""LabelFlipWrapper's flip channel and the LDBA wrapper's perceived-vs-clean divergence counters."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest
from omegaconf import OmegaConf

from platoltl.alg.common.wrappers.ldba_wrapper import LDBAWrapper
from platoltl.alg.common.wrappers.utils import _with_label_noise
from platoltl.environments.predicates import Alphabet
from platoltl.environments.wrappers import LabelFlipWrapper
from test.conftest import make_shipped_env

NUM_DRAWS = 20000


@pytest.fixture(scope="module")
def env():
    env, _ = make_shipped_env("RGBZoneEnv")
    return env


def _packed(true_indices: list[int], n: int) -> jax.Array:
    idx = sorted(true_indices, reverse=True) + [-1] * (n - len(true_indices))
    return jnp.array(idx, dtype=jnp.int32)


def _truth(propositions: jax.Array, n: int) -> jax.Array:
    """(..., n) bool from (..., n) packed indices."""
    return jnp.any(propositions[..., :, None] == jnp.arange(n), axis=-2)


def _flip_many(wrapper: LabelFlipWrapper, propositions: jax.Array) -> jax.Array:
    keys = jax.random.split(jax.random.key(0), NUM_DRAWS)
    return jax.vmap(wrapper.flip, in_axes=(0, None))(keys, propositions)


def _uncapped(env) -> SimpleNamespace:
    """`env`'s alphabet with every cap raised to the instance count, so no projection binds."""
    a = env.alphabet
    predicates = tuple(
        p._replace(cap=n) for p, n in zip(a.predicates, a.counts, strict=True)
    )
    return SimpleNamespace(
        alphabet=Alphabet(predicates, a.counts_by_name, a.dependencies)
    )


def test_realised_rates_match_targets_when_no_cap_binds(env):
    n = env.alphabet.num_propositions
    wrapper = LabelFlipWrapper(_uncapped(env), p_fp=0.1, p_fn=0.2)
    noisy = _truth(_flip_many(wrapper, _packed([0], n)), n)
    assert abs(float(jnp.mean(~noisy[:, 0])) - 0.2) < 0.015
    assert abs(float(jnp.mean(noisy[:, 1:])) - 0.1) < 0.01


def test_cap_holds_and_clean_true_instance_wins(env):
    n = env.alphabet.num_propositions
    assert env.alphabet.spec("at").cap == 1
    wrapper = LabelFlipWrapper(env, p_fp=0.5, p_fn=0.0)

    from_true = _flip_many(wrapper, _packed([0], n))
    assert bool(jnp.all(from_true == _packed([0], n)))

    from_empty = _truth(_flip_many(wrapper, _packed([], n)), n)
    per_draw = jnp.sum(from_empty, axis=1)
    assert int(per_draw.max()) == 1
    assert abs(float(jnp.mean(per_draw)) - (1 - 0.5**n)) < 0.015
    # Each instance takes the single slot equally often.
    share = jnp.mean(from_empty, axis=0) / jnp.mean(per_draw)
    assert float(jnp.max(jnp.abs(share - 1 / n))) < 0.02


def test_certain_false_negative_clears_every_label(env):
    n = env.alphabet.num_propositions
    wrapper = LabelFlipWrapper(env, p_fp=0.0, p_fn=1.0)
    assert bool(jnp.all(_flip_many(wrapper, _packed([0], n)) == -1))


def test_wrapper_inserted_only_for_nonzero_rates(env):
    assert _with_label_noise(env, OmegaConf.create({})) is env
    zero = OmegaConf.create({"label_noise": {"p_fp": 0.0, "p_fn": 0.0}})
    assert _with_label_noise(env, zero) is env
    wrapped = _with_label_noise(env, OmegaConf.create({"label_noise": {"p_fn": 0.1}}))
    assert isinstance(wrapped, LabelFlipWrapper)
    assert (wrapped.p_fp, wrapped.p_fn) == (0.0, 0.1)


def test_rates_outside_unit_interval_rejected(env):
    with pytest.raises(ValueError, match="p_fp"):
        LabelFlipWrapper(env, p_fp=-0.1, p_fn=0.0)


# ------------------------------------------------------------ divergence counters
def _divergence(env, cur, cur_clean, noisy_next, clean_next, noisy, clean, eps=False):
    n = env.alphabet.num_propositions
    wrapper = LDBAWrapper(env, track_clean_labels=True)
    state = SimpleNamespace(
        ldba_state=jnp.array(cur), ldba_state_clean=jnp.array(cur_clean)
    )
    as_step = lambda s, acc: (jnp.array(s), jnp.array(acc))
    out = wrapper._label_divergence(
        state,  # type: ignore[arg-type]
        _packed(noisy, n),
        _packed(clean, n),
        as_step(*noisy_next),
        as_step(*clean_next),
        jnp.array(eps),
    )
    return {k: int(v) for k, v in out.items()}


EVENTS = ("ldba_fp_advance", "ldba_fn_advance", "ldba_mismatch")


@pytest.mark.parametrize(
    ("cur", "cur_clean", "noisy_next", "clean_next", "expected"),
    [
        (0, 0, (0, False), (0, False), None),  # both stay
        (0, 0, (1, False), (0, False), "ldba_fp_advance"),
        (0, 0, (0, True), (0, False), "ldba_fp_advance"),  # acceptance counts as moving
        (0, 0, (0, False), (1, False), "ldba_fn_advance"),
        (0, 0, (1, False), (2, False), "ldba_mismatch"),
        (0, 0, (1, False), (1, False), None),  # same move
        (0, 1, (2, False), (1, False), None),  # already desynced
    ],
)
def test_automaton_events(env, cur, cur_clean, noisy_next, clean_next, expected):
    out = _divergence(env, cur, cur_clean, noisy_next, clean_next, [0], [0])
    assert out["ldba_synced"] == int(cur == cur_clean)
    assert {k for k in EVENTS if out[k]} == ({expected} if expected else set())


def test_label_counts_and_epsilon_mask(env):
    n = env.alphabet.num_propositions
    out = _divergence(env, 0, 0, (0, False), (0, False), noisy=[1], clean=[0])
    assert (out["label_fp"], out["label_fn"]) == (1, 1)
    assert (out["label_pos"], out["label_neg"]) == (1, n - 1)
    eps = _divergence(env, 0, 0, (0, False), (0, False), [1], [0], eps=True)
    assert all(eps[k] == 0 for k in ("label_fp", "label_fn", "label_pos", "label_neg"))
