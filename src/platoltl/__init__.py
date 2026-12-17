"""Public API for the platoltl package."""

import logging
import os
from pathlib import Path

# Silence JAX's per-backend probe chatter (e.g. "Unable to initialize backend 'tpu': Failed to open
# libtpu.so") that it logs at INFO every time it picks a platform. It only surfaces once something
# configures logging at INFO -- Hydra does, so every train/eval run shows it. Set before any backend
# initialises.
#
# WARNING and not higher: the next notice up is "An NVIDIA GPU may be present but a CUDA-enabled
# jaxlib is not installed. Falling back to cpu", which in a GPU env is a real misconfiguration -- a
# training run that silently lands on CPU is ~50x slower with no other signal. In the CPU env that
# notice is expected, and is suppressed there by `JAX_PLATFORMS=cpu` in that env's pixi activation
# (which stops the CUDA probe entirely) rather than by muting the logger for everyone.
logging.getLogger("jax._src.xla_bridge").setLevel(logging.WARNING)


def _initialized_accelerator_backends() -> frozenset[str]:
    """Names of JAX accelerator (non-CPU) backends currently initialised.

    Reads a JAX internal (`jax._src.xla_bridge._backends`) because there is no
    stable public "is the backend initialised?" API that doesn't itself force
    initialisation. Wrapped defensively: if the internal moves in a future JAX,
    this returns an empty set and the import guard degrades to a silent no-op
    (a safeguard that bricks `import platoltl` would be worse than the bug it
    guards against).
    """
    try:
        from jax._src import xla_bridge

        backends = getattr(xla_bridge, "_backends", None)
        if not backends:
            return frozenset()
        return frozenset(
            name for name in backends if name not in ("cpu", "interpreter")
        )
    except Exception:
        return frozenset()


def _accelerator_import_guard_error(
    before: frozenset[str], after: frozenset[str]
) -> str | None:
    """Return an error message iff importing platoltl initialised a GPU backend.

    Pure function (the testable core of the import guard): compares the set of
    initialised accelerator backends from before vs. after the package import.
    A non-empty diff means platoltl's own import touched the GPU.
    """
    newly = after - before
    if not newly:
        return None
    names = ", ".join(sorted(newly))
    return (
        f"Importing platoltl initialised a JAX accelerator backend ({names}) at "
        "import time. Importing platoltl must NOT touch the GPU: with XLA "
        "preallocation enabled, the importing process grabs the entire GPU "
        "memory slab the moment `import platoltl` runs, starving any child process "
        "it later spawns. Find the offending eager GPU op — typically a module- "
        "or class-level `jnp.*` / device transfer evaluated at import — and make "
        "it lazy: keep a host-side `np.array` constant and convert with "
        "`jnp.asarray` at the use site so it folds into the jit trace. Set "
        "PLATOLTL_DISABLE_IMPORT_GUARD=1 to bypass this check."
    )


_IMPORT_GUARD_DISABLED = os.environ.get(
    "PLATOLTL_DISABLE_IMPORT_GUARD", ""
).strip().lower() in ("1", "true", "yes")
_accel_backends_before_import = (
    frozenset() if _IMPORT_GUARD_DISABLED else _initialized_accelerator_backends()
)

from platoltl.environments.registration import make  # noqa: E402
from platoltl.utils.hydra_utils import register_custom_resolvers  # noqa: E402

register_custom_resolvers()

if not _IMPORT_GUARD_DISABLED:
    _guard_error = _accelerator_import_guard_error(
        _accel_backends_before_import, _initialized_accelerator_backends()
    )
    if _guard_error is not None:
        raise RuntimeError(_guard_error)

# Resolve the workspace root where `data/` (precomputed curricula) and
# `dependencies/` (Rabinizer 4) live. Three cases:
#   1. `PLATOLTL_ROOT` env var set → use it. Explicit override for deployments
#      where the workspace lives elsewhere.
#   2. Editable install → `Path(__file__).parents[2]` lands at the repo root
#      (because __file__ is at `<repo>/src/platoltl/__init__.py`).
#   3. Non-editable install →
#      `__file__` is in site-packages; `.parents[2]` lands at `<env>/lib/python3.12/`,
#      which has no `data/` or `dependencies/`. Fall back to `Path.cwd()`, which is
#      the repo root at script-start time (before Hydra chdir).
_env_root = os.environ.get("PLATOLTL_ROOT")
if _env_root:
    _root = Path(_env_root).resolve()
else:
    _file_root = Path(__file__).parents[2]
    if (_file_root / "pyproject.toml").exists():
        _root = _file_root
    else:
        _root = Path.cwd().resolve()

DATA_DIR = _root / "data"
DEPENDENCIES_DIR = _root / "dependencies"

__all__ = ["make", "DATA_DIR", "DEPENDENCIES_DIR"]
