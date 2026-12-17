"""A parameter-driven model's shapes must not depend on how big the alphabet is.

Eval sizes its alphabet from its own formula set, so the counts a model meets there are not the
counts it trained at. That only works if nothing in the parameter tree is count-sized -- and this
is measured here rather than argued from the code, because it was argued once already and was
wrong by exactly one leaf: a `(num_propositions + 1, E)` table that `pred_inst` never indexes,
kept for the epsilon row parked in its last position. StructLTL was fixed; the two graph
backbones kept the table for another commit, and nothing failed, because no test built a model
twice.

The placeholder half is asserted too, and asserted to be count-DEPENDENT. It is what makes the
portable half mean something: a check that passes at both counts because it is looking at leaves
that could never differ would look identical to this one.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from hydra import compose, initialize
from hydra.utils import instantiate

from platoltl.utils.hydra_utils import make_env

# rgb_zone_env is the one environment that ships all four backbones, so the whole comparison runs
# over one alphabet (`at`) and one env net. 4 is what its world supplies and so the most the
# alphabet may ask for; the pair is (2, 4) rather than (2, 5) for that reason.
EXPERIMENT = "rgb_zone_env"
PARAM_BACKBONES = ["ltl_gnn", "ltl2action", "struct_ltl"]
ALL_BACKBONES = [*PARAM_BACKBONES, "deep_ltl"]
# The parameter-driven proposition embeddings: an MLP per predicate, and a bin table per predicate.
PARAM_MODES = ["plato", "discrete"]
# Built for real: its bin table is generated host-side, so it cannot be built under a trace.
UNTRACEABLE_MODES = {"discrete"}


def _leaf_shapes(
    backbone: str, prop_emb: str, count: int
) -> dict[str, tuple[int, ...]]:
    with initialize(version_base="1.1", config_path="../../../../conf"):
        cfg = compose(
            config_name="train",
            overrides=[
                f"experiment={EXPERIMENT}",
                f"envs/{EXPERIMENT}/backbone={backbone}",
                f"envs/{EXPERIMENT}/prop_emb={prop_emb}",
                f"env.alphabet_counts.at={count}",
            ],
        )
    env, env_params = make_env(cfg)
    assert env.alphabet.num_propositions == count, (
        "the override did not reach the alphabet, so this measures nothing"
    )
    build = lambda: instantiate(
        cfg.model.backbone,
        obs_shape=env.observation_space(env_params).shape,
        key=jax.random.PRNGKey(0),
        env_net=cfg.model.env_net,
        _partial_=True,
    )(alphabet=env.alphabet)
    built = build() if prop_emb in UNTRACEABLE_MODES else eqx.filter_eval_shape(build)
    leaves, _ = jax.tree_util.tree_flatten_with_path(
        eqx.filter(built, _is_inexact_leaf)
    )
    shapes = {jax.tree_util.keystr(path): leaf.shape for path, leaf in leaves}
    assert shapes, (
        "no float leaf passed the filter, so any comparison of these is vacuous"
    )
    return shapes


def _is_inexact_leaf(x) -> bool:
    """A float array, concrete or abstract."""
    return eqx.is_inexact_array(x) or (
        isinstance(x, jax.ShapeDtypeStruct) and jnp.issubdtype(x.dtype, jnp.inexact)
    )


@pytest.mark.parametrize("prop_emb", PARAM_MODES)
@pytest.mark.parametrize("backbone", PARAM_BACKBONES)
def test_a_parameterised_model_has_the_same_shapes_at_any_count(
    backbone: str, prop_emb: str
):
    small = _leaf_shapes(backbone, prop_emb, 2)
    large = _leaf_shapes(backbone, prop_emb, 4)
    differing = {
        k: (small[k], large.get(k))
        for k in small | large
        if small.get(k) != large.get(k)
    }
    assert not differing, (
        f"{backbone}/{prop_emb} is pinned to its training alphabet by {sorted(differing)}: "
        f"{differing}"
    )


@pytest.mark.parametrize("backbone", ALL_BACKBONES)
def test_a_placeholder_model_is_pinned_to_its_count(backbone: str):
    """The contrast, and the reason the test above is not vacuous.

    A `naive` model reads a real proposition table and feeds the env net a dense params block, both
    sized to the count -- so it cannot be scored under a differently-sized alphabet, which is what
    `eval.alphabet=declared` exists for.
    """
    small = _leaf_shapes(backbone, "naive", 2)
    large = _leaf_shapes(backbone, "naive", 4)
    assert any(small.get(k) != large.get(k) for k in small | large)
