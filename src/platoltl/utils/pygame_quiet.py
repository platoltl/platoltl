"""Import pygame with its startup noise suppressed.

Importing pygame normally prints a "Hello from the pygame community" banner to
stdout and emits two import-time warnings: an ``avx2`` ``RuntimeWarning`` and a
``pkg_resources`` deprecation ``UserWarning``. This module sets the banner-
suppression env var and installs scoped warning filters *before* importing
pygame, then re-exports it. Import pygame via ``from platoltl.utils.pygame_quiet
import pygame`` (rather than ``import pygame`` directly) so the suppression
always runs first, whichever renderer loads it.
"""

import os
import warnings

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r".*avx2.*", category=RuntimeWarning)
    warnings.filterwarnings(
        "ignore", message=r".*pkg_resources is deprecated.*", category=UserWarning
    )
    import pygame  # noqa: F401
    from pygame import gfxdraw  # noqa: F401

__all__ = ["gfxdraw", "pygame"]
