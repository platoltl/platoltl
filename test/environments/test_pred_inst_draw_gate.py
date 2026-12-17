"""Step-2 gate: what a drawn task, and the world drawn for it, must satisfy.

`test_predicates.py` and `test_environment_alphabet.py` check the *declaration*; this checks the
draw, through each environment's shipped `eval_sampler.make` -- the one place parameters and a
world are produced together, in the order the overhaul inverted (parameters first, world composed
to honour them). Everything here is asserted from a real reset rather than from a primitive called
with test-chosen arguments, which is the only way the env-side half of a sampler can be seen at all.

The property with teeth is realisability: a task must not be silently impossible. It splits the
way the two kinds of predicate do.

* An artificial predicate (`supply=None`) has nothing in the world to match -- its parameters
  *are* the target -- so realisable means the parameters are in-domain, and `low`/`high` is the
  bound that decides it. Not `draw_low`/`draw_high`: the margin is a preference about where a
  free draw lands, and reading feasibility off it would make a legitimately-nameable target near a
  wall raise as impossible.
* A real predicate (`supply` set) names something that exists whether or not the task mentions
  it, so realisable means the world actually contains a matching object, within the labelling
  tolerance the same `Domain` declares. That is a claim only the composite samplers can honour, and
  the failure it prevents is quiet: an unmatched colour scores zero forever and reads as a weak
  policy.

FalloutWorld's `rad` is real and deliberately excluded from that second check: whether the
threshold is exceeded at a given cell is a property of the world *type*, which varies per reset by
design, so "always realisable" would be the wrong assertion. Its realisability is the world-type
machinery's, checked in `test_world_types.py` and `test_goal_world_constraint.py`, and enforced by
`FalloutWorld._sample_reset` raising unless the field it built matches the type it was asked for.
"""

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import platoltl
from platoltl.environments.environment import Environment
from platoltl.environments.fallout_world.fallout_world import FalloutWorld
from platoltl.environments.poses_env.poses_env import PosesEnv
from platoltl.environments.predicates import Alphabet, Domain
from platoltl.environments.registration import env_class
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import (
    RGBXYWarehouseEnv,
)
from platoltl.environments.rgb_zone_env.rgb_zone_env import RGBZoneEnv
from test.conftest import (
    declare_new_env_class_traced,
    make_shipped_env,
    shipped_alphabet_counts,
)

ENV_CLASSES = (
    PosesEnv,
    RGBZoneEnv,
    RGBXYWarehouseEnv,
    FalloutWorld,
)

# Enough draws for a rejection-sampled separation to have been exercised many times over, few
# enough that every environment's worth stays a unit test.
NUM_EPISODES = 32

# float32 slack: a separation is compared against the same float the draw enforced, and a geodesic
# angle goes through two trig conversions on the way.
EPS = 1e-4

# Where a *real* predicate's matching objects live in the world state. Keyed by (env, predicate)
# because it is a fact about the environment's body, not about the alphabet -- the alphabet says
# `supply="num_colors"`, and only the env knows that the colours it supplies are `zone_rgbs`.
# FalloutWorld's `rad` is absent on purpose; see the module docstring.
REAL_OBJECTS = {
    ("RGBZoneEnv", "at"): lambda state: state.zone_rgbs,
    ("RGBXYWarehouseEnv", "has"): lambda state: state.object_rgbs,
}


def _env_id(cls) -> str:
    return cls.__name__


@pytest.fixture(scope="module", params=ENV_CLASSES, ids=_env_id)
def drawn(request):
    """`(env, states, params)` for `NUM_EPISODES` draws through the environment's own sampler.

    Built with every domain unrestricted (`None`), which is the `continuous` configuration all but
    one environment ships with and a legitimate one for that one: an integral domain draws on its
    lattice either way. A dataset would only narrow what is drawn, so the unrestricted draw is the
    one that exercises the most of each domain.
    """
    env_cls = request.param
    # Every environment in one module is that many env classes, not a training loop recompiling.
    declare_new_env_class_traced(Environment.reset)
    declare_new_env_class_traced(Environment.sample_reset)
    env, env_params = make_shipped_env(env_cls.__name__)

    package = env_cls.__module__.rsplit(".", 2)[-2]
    make = importlib.import_module(
        f"platoltl.alg.common.samplers.{package}.eval_sampler"
    ).make

    # One region, nothing pinned: the shape `formula_world_subcubes` returns for an unconstrained
    # formula, and the empty vector for the environments with no world bits.
    unconstrained = jnp.zeros((1, env.alphabet.num_world_bits), dtype=bool)
    sampler = make(
        jax.random.key(0),
        env,
        env_params,
        unconstrained,
        unconstrained,
        None,
        dict.fromkeys(env.alphabet.domains),
        NUM_EPISODES,
    )
    states, params = sampler.precomputed_samples
    return env, states, params


def _slots(alphabet: Alphabet, params):
    """Every `(predicate, domain, values)` triple in a draw, with the episode axis kept.

    Iterating the alphabet rather than the container is what keeps a test from encoding a second
    copy of the layout: the values come out of `params` by the same predicate/slot keys the
    declaration uses, so a renamed slot fails here rather than quietly reading the wrong block.
    """
    for i, pred in enumerate(alphabet.predicates):
        block = params[i]
        for slot, domain in zip(pred.slot_names, pred.args, strict=True):
            yield pred, domain, np.asarray(getattr(block, slot))


def test_every_drawn_param_is_realisable_in_its_domain(drawn) -> None:
    """Item 3, and the artificial half of item 1: in `[low, high]`, the feasibility bound."""
    env, _, params = drawn
    for pred, domain, values in _slots(env.alphabet, params):
        low = np.asarray(domain.low)
        high = np.asarray(domain.high)
        assert (values >= low - EPS).all() and (values <= high + EPS).all(), (
            f"{env.name}.{pred.name}: a drawn value is outside domain {domain.name!r} "
            f"[{domain.low}, {domain.high}]"
        )


def test_a_free_draw_also_honours_the_domains_margin(drawn) -> None:
    """The complement, and the reason the test above must NOT use these bounds.

    `margin` is a default on drawing, so a *free* draw does stay inside `draw_low`/`draw_high` --
    but that is a distribution promise, not a feasibility one. Pinning both, separately, is what
    stops the weaker bound from being quietly substituted for the stronger one later.
    """
    env, _, params = drawn
    for pred, domain, values in _slots(env.alphabet, params):
        low = np.asarray(domain.draw_low)
        high = np.asarray(domain.draw_high)
        assert (values >= low - EPS).all() and (values <= high + EPS).all(), (
            f"{env.name}.{pred.name}: a free draw left {domain.name!r}'s margin band"
        )


def _min_separation(domain: Domain, values: np.ndarray) -> float:
    """Smallest distance between two distinct instances, measured the domain's own way."""
    a = jnp.asarray(values)[:, None, :]
    b = jnp.asarray(values)[None, :, :]
    d = np.asarray(domain.distance(a, b))
    return float(d[~np.eye(len(values), dtype=bool)].min())


def test_instances_of_one_predicate_are_separated(drawn) -> None:
    """Item 4, end to end: the separation the domain declares survives the whole draw.

    Measured through `Domain.distance`, so orientations are compared as geodesic angles
    rather than as Euclidean distances between Euler triples -- the seam where a norm on RPY calls
    two nearly-identical orientations maximally far apart.
    """
    env, _, params = drawn
    for pred, domain, values in _slots(env.alphabet, params):
        count = values.shape[1]
        keepout = domain.require_keepout(count)
        if keepout == 0.0:
            continue
        worst = min(_min_separation(domain, values[e]) for e in range(values.shape[0]))
        assert worst >= keepout - EPS, (
            f"{env.name}.{pred.name}: two instances are {worst} apart in {domain.name!r}, "
            f"which asks for {keepout}"
        )


def test_every_real_instance_has_a_matching_object_in_the_world(drawn) -> None:
    """Item 1, the half that only a composed world can answer.

    An artificial predicate cannot fail this -- there is nothing to match -- so an environment that
    lost its `REAL_OBJECTS` entry would pass by testing nothing. The lookup therefore raises on a
    real predicate it does not know about, rather than skipping it.
    """
    env, states, params = drawn
    for pred, domain, values in _slots(env.alphabet, params):
        if pred.supply is None:
            continue
        if (env.name, pred.name) not in REAL_OBJECTS:
            assert (env.name, pred.name) == ("FalloutWorld", "rad"), (
                f"{env.name}.{pred.name} is a real predicate with no world objects declared; "
                "either it has objects to match, or its realisability is world-type dependent "
                "and belongs with the world-type tests."
            )
            continue
        # `(episodes, 1, num_objects, dim)`: the reset fans one goal out into N worlds, and this
        # bank asks for one.
        world = jnp.asarray(REAL_OBJECTS[(env.name, pred.name)](states))
        world = world.reshape(values.shape[0], -1, domain.dim)
        # (episodes, instances, objects) -> the nearest object to each named instance.
        nearest = np.asarray(
            domain.distance(jnp.asarray(values)[:, :, None, :], world[:, None, :, :])
        ).min(axis=-1)
        assert (nearest <= domain.tol + EPS).all(), (
            f"{env.name}: a named {pred.name} instance is {nearest.max()} from the nearest "
            f"object, past {domain.name!r}'s tolerance of {domain.tol}; no task naming it "
            "could ever be satisfied"
        )


# --- the fixed/free boundary --------------------------------------------------------------------
#
# Only the two composite samplers place a pin into a draw longer than the alphabet (a world's whole
# stock); the other five inherit `ArtificialPredInstSampler`'s single copy, whose primitives are
# covered in `test/curriculum/test_param_sampling.py` and whose placement rule is covered in
# `test/environments/test_fixed_params.py`. Testing all seven here would be five restatements of
# one code path.


COMPOSITE = {"RGBZoneEnv": "at", "RGBXYWarehouseEnv": "has"}

# Far more mutually-separated colours than a unit RGB cube can hold at either environment's
# keepout: the 8 corners plus the centre is about where it runs out.
IMPOSSIBLE_STOCK = 64


def _composite(env_name: str, stock: int | None = None):
    """`(env, env_params, sampler, predicate)` for an env that composes a world around a real one.

    ``stock`` overrides how much of the real predicate's kind the *world* holds -- the env param
    the predicate names as its ``supply`` -- leaving the alphabet's count alone. Those are the two
    quantities `PredicateSpec` keeps apart, and the draw is sized by the world's, so this is the
    lever that makes a stocking demand infeasible without touching the task spec.
    """
    predicate = COMPOSITE[env_name]
    counts = shipped_alphabet_counts()[env_name]
    supply = env_class(env_name).predicate_specs(env_class(env_name).make_params())
    supply = next(p.supply for p in supply if p.name == predicate)
    overrides = {} if stock is None else {supply: stock}
    env, env_params = platoltl.make(env_name, counts, **overrides)
    package = type(env).__module__.rsplit(".", 2)[-2]
    make_sampler = importlib.import_module(
        f"platoltl.alg.common.samplers.{package}.curriculum"
    ).make_pred_inst_sampler
    sampler = make_sampler(env, env_params, dict.fromkeys(env.alphabet.domains))
    return env, env_params, sampler, predicate


@pytest.mark.parametrize("env_name", sorted(COMPOSITE))
def test_a_pinned_instance_is_kept_verbatim_and_the_stock_is_drawn_around_it(
    env_name: str,
) -> None:
    """The world's stock is separated against what the task pinned, as well as against itself.

    Both groups come out of one joint draw. Drawing the named values first and the remainder
    afterwards is a greedy split: the remainder can be stranded with nowhere legal left, and the
    two groups end up with different distributions.

    The pin is deliberately on the last named instance rather than the first, because a
    composite sampler places it into a draw longer than the alphabet (the world's whole stock) and
    that is where an index recovered from draw order would land it at 0 and go unnoticed.
    """
    env, env_params, sampler, predicate = _composite(env_name)
    spec = env.alphabet.spec(predicate)
    domain = spec.args[0]
    stock = int(getattr(env_params, spec.supply))
    index = env.alphabet.count(predicate) - 1

    # A legal pin: one corner of the domain, which is in `[low, high]` but *outside* the margin band
    # -- exactly the value the containment tests above insist stays nameable.
    fixed = env.alphabet.build_fixed(
        {predicate: {index: list(np.atleast_1d(domain.low))}}
    )
    state, params = sampler.sample(jax.random.key(0), fixed)
    named = np.asarray(getattr(params, predicate)[0])

    assert np.allclose(named[index], np.asarray(domain.low), atol=EPS), (
        f"{env_name}: the pinned {predicate} instance was redrawn, or landed somewhere other "
        f"than instance {index}"
    )
    # The named instances are a prefix of the world's whole stock, so it is the stock -- not just
    # the alphabet's slice of it -- that has to clear the pin.
    world = np.asarray(REAL_OBJECTS[(env_name, predicate)](state)).reshape(
        -1, domain.dim
    )
    palette = np.unique(world.round(6), axis=0)
    assert len(palette) == stock
    assert _min_separation(domain, palette) >= domain.require_keepout(stock) - EPS


@pytest.mark.parametrize("env_name", sorted(COMPOSITE))
def test_a_world_that_cannot_be_stocked_raises_rather_than_crowding(
    env_name: str,
) -> None:
    """Exhaustion fails loudly rather than returning a stock that violates its own separation.

    Asking a unit RGB cube for far more mutually-separated colours than it holds is the composite
    sampler's version of the primitive case in `test/curriculum/test_param_sampling.py`; what it
    adds is that the demand arrives from an environment's own parameters rather than from a
    hand-built domain. Returning the values it managed to place would hand back a world that
    breaks the separation guarantee its own labeller depends on.
    """
    _, _, sampler, _ = _composite(env_name, stock=IMPOSSIBLE_STOCK)
    with pytest.raises(Exception, match="sample_separated"):
        jax.block_until_ready(sampler.sample(jax.random.key(0)))
