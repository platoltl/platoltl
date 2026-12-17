"""`normalize_goal_params` normalises every goal parameter a backbone reads, and is off by default.

Each backbone is built twice from one key. With the flag on and raw parameters it must match the
default build fed parameters normalised by hand; and the default build must tell raw from
normalised, or the comparison would pass with the parameters never reaching the features.
"""

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize
from hydra.utils import instantiate

from platoltl.alg.common.samplers.goal import ReachAvoidGoal
from platoltl.alg.common.wrappers.pred_inst_curriculum_wrapper import (
    SequenceObservation,
)
from platoltl.alg.ltl2action.closure.goal import FormulaObservationGoal
from platoltl.ltl.automata.rabinizer import RABINIZER_PATH
from platoltl.utils.hydra_utils import make_env

# rgb_zone_env ships all four backbones; `naive` is the env-net (dense params) path, `plato` the
# per-predicate embedding path.
EXPERIMENT = "rgb_zone_env"
CASES = [
    ("struct_ltl", "plato"),
    ("ltl_gnn", "plato"),
    ("ltl2action", "plato"),
    ("struct_ltl", "naive"),
    ("ltl_gnn", "naive"),
    ("ltl2action", "naive"),
    ("deep_ltl", "naive"),
]
BATCH = 2


def _random_params(alphabet, key):
    """Parameters drawn uniformly inside each domain's declared range, batched."""
    blocks = []
    for i, (pred, n) in enumerate(
        zip(alphabet.predicates, alphabet.counts, strict=True)
    ):
        values = []
        for domain in pred.args:
            key, sub = jax.random.split(key)
            values.append(
                jax.random.uniform(
                    sub,
                    (BATCH, n, domain.dim),
                    minval=jnp.asarray(domain.low),
                    maxval=jnp.asarray(domain.high),
                )
            )
        blocks.append(alphabet.arg_types[i](*values))
    return alphabet.params_type(*blocks)


@pytest.mark.slow
@pytest.mark.parametrize("backbone,prop_emb", CASES)
def test_the_flag_normalises_every_goal_parameter_the_backbone_reads(
    backbone: str, prop_emb: str
):
    if backbone != "ltl2action" and not RABINIZER_PATH.exists():
        pytest.skip(f"Rabinizer binary not found at {RABINIZER_PATH}")
    with initialize(version_base="1.1", config_path="../../../../conf"):
        cfg = compose(
            config_name="train",
            overrides=[
                f"experiment={EXPERIMENT}",
                f"envs/{EXPERIMENT}/backbone={backbone}",
                f"envs/{EXPERIMENT}/prop_emb={prop_emb}",
            ],
        )
    env, env_params = make_env(cfg)
    alphabet = env.alphabet

    def build(**flag):
        return instantiate(
            cfg.model.backbone,
            obs_shape=env.observation_space(env_params).shape,
            key=jax.random.PRNGKey(0),
            env_net=cfg.model.env_net,
            _partial_=True,
            **flag,
        )(alphabet=alphabet)

    default, on = build(), build(normalize_goal_params=True)
    assert default.normalize_goal_params is False

    p = alphabet.propositions
    formulas = [f"F {p[0]}", f"F ({p[1]} & F {p[0]})"]
    processed = hydra.utils.call(cfg.alg.preprocess_formulas, formulas, env)
    _, env_obs = jax.vmap(env.reset, in_axes=(0, None, None))(
        jax.random.split(jax.random.PRNGKey(1), BATCH), None, env_params
    )

    def obs(params):
        if backbone == "ltl2action":
            graph = jax.tree.map(lambda x: x[:, 0], processed.graphs)
            goal = FormulaObservationGoal(pred_inst_params=params, graph=graph)
        else:
            seq = jax.tree.map(lambda x: x[:, 0, 0], processed[1])
            goal = ReachAvoidGoal(pred_inst_params=params, seq=seq)
        return SequenceObservation.from_obs(env_obs, goal, jnp.zeros(BATCH, bool))

    raw = _random_params(alphabet, jax.random.PRNGKey(2))
    normalised = alphabet.normalize(raw)
    features = eqx.filter_jit(lambda m, o: m.compute_features(o))

    np.testing.assert_allclose(
        features(on, obs(raw)), features(default, obs(normalised)), atol=1e-6
    )
    assert not np.allclose(
        features(default, obs(raw)), features(default, obs(normalised))
    ), "the goal parameters do not reach the features, so the comparison is vacuous"
