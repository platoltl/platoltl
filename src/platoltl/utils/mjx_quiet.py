"""Import MuJoCo MJX with its startup noise suppressed.

Importing ``mujoco.mjx`` prints two ``Failed to import warp`` lines for an optional backend this
project does not use, and MJX logs ``Using JAX default device`` on the root logger once per model
or data transfer. This module drops both, then re-exports ``mjx``. Import it as ``from
platoltl.utils.mjx_quiet import mjx`` (rather than ``from mujoco import mjx``) so the suppression
always runs first, whichever module loads MJX.
"""

import contextlib
import io
import logging


class _DeviceNoticeFilter(logging.Filter):
    """Drops MJX's device-resolution notice, which repeats per model and data transfer."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("Using JAX default device")


# MJX logs through the root logger itself, so the filter belongs there rather than on a named
# logger. Filters added here survive Hydra's `dictConfig`, which replaces handlers but not filters.
logging.getLogger().addFilter(_DeviceNoticeFilter())

# The warp notices are bare `print` calls made while `mujoco.mjx.warp` is imported.
with contextlib.redirect_stdout(io.StringIO()):
    from mujoco import mjx  # noqa: F401

__all__ = ["mjx"]
