import dataclasses
import logging
from typing import Any

import jax
from omegaconf import DictConfig, OmegaConf

from platoltl.environments.environment import Environment, EnvParams
from platoltl.environments.registration import counts_for_formulas, env_class
from platoltl.environments.registration import make as make_env_by_name

logger = logging.getLogger(__name__)


def register_custom_resolvers():
    activation_functions = {
        "relu": jax.nn.relu,
        "tanh": jax.nn.tanh,
        "sigmoid": jax.nn.sigmoid,
    }
    OmegaConf.register_new_resolver("act", lambda name: activation_functions[name])


#: Keys under `env:` that are *structural* -- they say which environment to build and over what
#: vocabulary -- rather than `EnvParams` fields. Everything else under `env:` is a parameter.
_STRUCTURAL_ENV_KEYS = frozenset({"name", "alphabet_counts"})


def _hashable(value: Any) -> Any:
    """Recursively replace lists with tuples."""
    return tuple(_hashable(v) for v in value) if isinstance(value, list) else value


def resolve_env_param_overrides(env_config: DictConfig) -> dict[str, Any]:
    """Resolve `EnvParams` keyword overrides from the environment config.

    Returns every key under ``env`` except the structural ones -- ``name`` (selects the class)
    and ``alphabet_counts`` (the alphabet the env is built over) -- as a plain ``{field: value}``
    bag suitable for
    ``platoltl.make(name, counts, **overrides)``. This lets any ``EnvParams`` field be set from
    config generically, so no call site has to enumerate the knobs it forwards.

    Deliberately a *denylist*. An allowlist would mean restating `EnvParams`' field list in this
    module, i.e. a second derivation of it that drifts the moment a field is added -- this
    codebase's recurring defect. The denylist's failure mode is a stray `env:` key reaching
    ``Environment.make_params``, whose own guard rejects it by name and lists the valid fields.

    Sequence values become tuples: `EnvParams` is a static argument to every jitted environment
    call, so a list-valued field is unhashable and fails at trace time rather than here.
    """
    container = OmegaConf.to_container(env_config, resolve=True)
    assert isinstance(container, dict)
    return {
        k: _hashable(v) for k, v in container.items() if k not in _STRUCTURAL_ENV_KEYS
    }


#: Value of `eval.alphabet` that sizes the alphabet to the formula set rather than using the counts
#: declared under `env`. Absent (`train`, precompute, `visualize_env`) means declared.
ALPHABET_FROM_FORMULAS = "formulas"
ALPHABET_DECLARED = "declared"


def resolve_alphabet_counts(
    cfg: DictConfig, param_overrides: dict[str, Any]
) -> tuple[dict[str, int], str]:
    """The alphabet counts to build over, and a word for where they came from.

    `eval.alphabet` chooses between two sources:

    * ``declared`` (the default, and the only option outside eval) -- `env.alphabet_counts`
      verbatim. Training must use this: the curriculum on disk was sampled over exactly that
      alphabet, and its manifest now says so.
    * ``formulas`` -- the smallest alphabet that can express every proposition `cfg.formulas` names.
      A formula set already states which instances it refers to, so a count declaration beside it
      would be a second derivation of one fact -- and several shipped sets name instances the
      training alphabet does not have, so they are only evaluable this way.

    This changes what a formula set measures, not only how big the world is. A set naming only
    `_pos_0_` is evaluated in a one-object world, and that number is not comparable with one from a
    six-object training world. Use ``declared`` for a cross-set comparison.

    A `placeholder`/`naive` model's parameter shapes scale with the count, so it admits a derived
    alphabet only as far as the one it trained over: eval builds it at training width and feeds it
    the smaller alphabet, and a set deriving *more* instances than it trained on is refused.
    """
    mode = cfg.get("eval", {}).get("alphabet", ALPHABET_DECLARED)
    if mode not in (ALPHABET_DECLARED, ALPHABET_FROM_FORMULAS):
        raise ValueError(
            f"`eval.alphabet` must be {ALPHABET_DECLARED!r} or {ALPHABET_FROM_FORMULAS!r}, "
            f"got {mode!r}."
        )

    if mode == ALPHABET_DECLARED:
        counts = OmegaConf.to_container(cfg.env.alphabet_counts, resolve=True)
        assert isinstance(counts, dict)
        return counts, ALPHABET_DECLARED

    formulas = cfg.get("formulas")
    if formulas is None:
        raise ValueError(
            f"`eval.alphabet` is {ALPHABET_FROM_FORMULAS!r}, but this config selects no "
            "`formulas` to size the alphabet from."
        )
    # The set's pins size the alphabet too: a pinned instance no formula mentions still has to
    # exist for the pin to land on. `build_fixed` then re-checks them against the finished
    # alphabet, which is what catches a pin the derived counts do not cover.
    derived = counts_for_formulas(
        cfg.env.name, formulas, cfg.get("fixed_params"), **param_overrides
    )
    return derived, f"derived from {len(formulas)} formulas"


def make_env(
    cfg: DictConfig, concurrent_worlds: int | None = None
) -> tuple[Environment, EnvParams]:
    """Construct the environment described by `cfg.env`.

    Every entry point goes through here rather than calling `platoltl.make` itself, because the
    environment's two constructor arguments come from two different places -- the class name and
    the alphabet counts -- and assembling them per script is how the two drift apart.

    `cfg.env` is the *whole* input: there is no second channel for parameter *values*. Anything an
    `EnvParams` field should be set to is set as `env.<field>`, wherever it comes from.

    `concurrent_worlds` is not a value but the entry point's execution width: the most env worlds
    it steps in one vmapped computation (seeds * envs in training, episodes * batch chunks in
    eval). It becomes the `warp_worlds` override on an env that has the field, sizing the derived
    warp `naconmax` to the run; an explicit `env.warp_worlds` or `env.naconmax` wins, and an env
    without the field ignores it.

    Parameter overrides are applied inside `platoltl.make`, before the alphabet is built. The
    predicate domains derive their extents from the parameters, so replacing a parameter afterwards
    (`dataclasses.replace` on the returned `EnvParams`) leaves the environment's vocabulary
    describing a world it is not in.

    Returns:
        A tuple of the environment instance and the parameters it was built with.
    """
    overrides = resolve_env_param_overrides(cfg.env)
    if concurrent_worlds is not None and "warp_worlds" not in overrides:
        defaults = env_class(cfg.env.name).default_params  # type: ignore[attr-defined]
        if any(f.name == "warp_worlds" for f in dataclasses.fields(defaults)):
            overrides["warp_worlds"] = concurrent_worlds
    counts, source = resolve_alphabet_counts(cfg, overrides)

    # Logged, never left implicit: with a derived alphabet the size of the world is a property of
    # the formula set, so a reader comparing two eval numbers must be able to see it.
    logger.info(f"Building {cfg.env.name} over alphabet counts ({source}): {counts}")
    logger.info(f"Env params from config: {overrides}")

    return make_env_by_name(cfg.env.name, counts, **overrides)
