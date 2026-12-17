import logging
import os
import time
from functools import cache
from pathlib import Path

import jax
import pytest
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]

# Persistent XLA cache shared by every worker and worktree. Every compile is cached, since the
# suite's compiles are mostly small. `JAX_COMPILATION_CACHE_DIR` overrides the location.
XLA_CACHE_DIR = Path(
    os.environ.get("JAX_COMPILATION_CACHE_DIR")
    or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "platoltl"
    / "pytest-xla"
)
XLA_CACHE_MAX_AGE_DAYS = 14
jax.config.update("jax_compilation_cache_dir", str(XLA_CACHE_DIR))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


def pytest_configure(config):
    """Delete cache entries written over `XLA_CACHE_MAX_AGE_DAYS` ago, once per session (not per
    xdist worker). JAX's own eviction needs `filelock`, which the environment does not carry."""
    if hasattr(config, "workerinput") or not XLA_CACHE_DIR.is_dir():
        return
    cutoff = time.time() - XLA_CACHE_MAX_AGE_DAYS * 86400
    for entry in XLA_CACHE_DIR.iterdir():
        try:
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink()
        except FileNotFoundError:
            pass


@pytest.fixture(scope="session", autouse=True)
def log_jax_backend():
    logging.getLogger(__name__).info("JAX default backend: %s", jax.default_backend())


@pytest.fixture(scope="module", autouse=True)
def rearm_trace_canaries():
    """Zero every `eqx.debug.assert_max_traces` counter at the start of each test module.

    The counters are per process, and an xdist worker runs many modules, so without this a module
    trips on traces its predecessors caused. Within a module the canaries keep full strength.
    """
    from equinox.debug._max_traces import _traces

    for tag in list(_traces.keys()):
        _traces[tag] = 0


@cache
def shipped_alphabet_counts() -> dict[str, dict[str, int]]:
    """`{env name: alphabet counts}` as declared in `conf/envs/*/env/*.yaml`.

    Read from the configs, not restated here: hard-coded counts stop testing the shipped
    environment the moment someone changes one. Keyed by `env.name`, so the class-name-to-config-dir
    mapping (`PosesEnv` -> `poses_env`) is derived from the configs too.
    """
    counts = {}
    for path in sorted((REPO_ROOT / "conf" / "envs").glob("*/env/*.yaml")):
        cfg = OmegaConf.load(path)
        counts[cfg.env.name] = OmegaConf.to_container(cfg.env.alphabet_counts)  # type: ignore[union-attr]
    return counts


@cache
def shipped_experiment_defaults() -> dict[str, dict[str, str]]:
    """`{config directory: {config group: chosen config}}` from `conf/experiment/<env>.yaml`.

    The experiment config is what a training run actually composes, so it -- not a table written
    into a test -- is the authority on which curriculum, env and eval sampler each environment
    ships with. A test that names the config itself is testing a config nothing runs the moment the
    default moves.
    """
    defaults: dict[str, dict[str, str]] = {}
    for path in sorted((REPO_ROOT / "conf" / "experiment").glob("*.yaml")):
        chosen = {}
        for entry in OmegaConf.load(path).defaults:  # type: ignore[union-attr]
            if isinstance(entry, str):  # `_self_`
                continue
            ((group, name),) = entry.items()
            chosen[group.rsplit("/", 1)[-1]] = name
        defaults[path.stem] = chosen
    return defaults


def make_shipped_env(name: str, **param_overrides):
    """The environment `name` over the alphabet it actually ships with."""
    import platoltl

    return platoltl.make(name, shipped_alphabet_counts()[name], **param_overrides)


def declare_new_env_class_traced(method) -> None:
    """Zero the `assert_max_traces` counter on an `Environment` method (e.g. `reset`).

    The counter is one per process, not one per environment, so it conflates a training loop
    recompiling -- the defect it catches -- with a module building a second env class or a second
    static params set, which is not one. `rearm_trace_canaries` handles module boundaries; this
    handles a second env class or params set within a module.

    Calling this says "the trace I am about to cause is a new env class or params set". It re-arms
    the canary at full strength afterwards, so a recompile inside the test still trips it.
    """
    from equinox.debug._max_traces import _AssertMaxTraces, _traces

    while not isinstance(method, _AssertMaxTraces):
        method = method.__wrapped__
    _traces[method.tag] = 0


def rgb_zone_pipeline(datasets=None):
    """`(env, env_params, pred_inst_sampler)` for RGBZoneEnv, built the way the configs build it.

    Shared by the three test modules that need this front-end. Goes through
    `curriculum.make_pred_inst_sampler`, the factory training and evaluation both use, so the thing
    under test is the thing that ships and no caller has to restate the grid and samplers.
    """
    from platoltl.alg.common.samplers.rgb_zone_env.curriculum import (
        make_pred_inst_sampler,
    )
    from platoltl.environments.datasets import Grid

    env, env_params = make_shipped_env("RGBZoneEnv")
    if datasets is None:
        datasets = {"rgb": [Grid(n=5)]}
    return env, env_params, make_pred_inst_sampler(env, env_params, datasets)
