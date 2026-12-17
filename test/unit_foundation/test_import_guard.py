"""Tests for the import-time GPU-init guard in `platoltl.__init__`.

The guard catches poorly-written source that touches the GPU at import time
(e.g. a module/class-level `jnp.array`), which — with XLA preallocation — makes
the importing process grab the whole GPU slab and starve any child it spawns.
"""

import platoltl


def test_no_new_accelerator_backend_passes():
    assert platoltl._accelerator_import_guard_error(frozenset(), frozenset()) is None


def test_preexisting_backend_is_not_flagged():
    # GPU backend already live before our import (e.g. train.py used JAX first):
    # not platoltl's fault, so the before/after diff must ignore it.
    assert (
        platoltl._accelerator_import_guard_error(frozenset({"cuda"}), frozenset({"cuda"}))
        is None
    )


def test_newly_initialized_backend_is_flagged():
    msg = platoltl._accelerator_import_guard_error(frozenset(), frozenset({"cuda"}))
    assert msg is not None
    assert "cuda" in msg
    assert "PLATOLTL_DISABLE_IMPORT_GUARD" in msg


def test_message_lists_all_new_backends():
    msg = platoltl._accelerator_import_guard_error(
        frozenset({"cpu"}), frozenset({"cpu", "cuda", "rocm"})
    )
    assert msg is not None
    assert "cuda" in msg and "rocm" in msg


def test_importing_platoltl_did_not_initialize_gpu():
    # On any env: importing platoltl must not have lit up an accelerator backend.
    # Vacuous on CPU (no GPU to init) but a real tripwire on the gpu envs.
    assert (
        platoltl._accelerator_import_guard_error(
            frozenset(), platoltl._initialized_accelerator_backends()
        )
        is None
    )
