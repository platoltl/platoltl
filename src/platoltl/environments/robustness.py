"""Signed margins: the continuous readout of a predicate's label.

A label is ``L = H(g)`` with ``H(0) = 1``, so ``g`` is the margin by which the label's own test
passes -- one field, two readouts that cannot disagree. An environment's ``compute_robustness``
builds ``g`` from the same mask, distance and tolerance its ``compute_propositions`` reads; that is
what makes the invariant structural rather than coincidental.

Robustness is a spatial prior. ``g`` is a distance the agent can reduce by moving, never a general
measure of how nearly a formula holds. Predicates whose parameters name a place take
:func:`tolerance_margin` directly; predicates whose parameters select scene objects mask the scene
and take :func:`nearest_admitted_margin`, which is the same statement as their label's "any admitted
site within tolerance".
"""

import jax
import jax.numpy as jnp

#: Margin for a proposition no site can satisfy. Constant, so the potential built from it has no
#: gradient to follow, and finite, because a telescoping potential difference turns an infinity into
#: a NaN. Envs whose margins are in raw units pass their own, more negative, value.
UNSATISFIABLE_MARGIN = -1.0


def tolerance_margin(distance: jax.Array, tol: float) -> jax.Array:
    """Signed margin of ``distance <= tol``: positive inside the ball, zero on its surface.

    Divided by ``tol``, so the margin is in ball-radii and predicates over different domains are
    comparable before any further normalisation. ``tol = 0`` is a domain whose values are exact --
    a cell on an integer grid -- where there is no radius to divide by and the margin is the negated
    distance in the domain's own units.

    ``tol`` is a static float, never traced: the branch is resolved at trace time.
    """
    if tol > 0.0:
        return (tol - distance) / tol
    return -distance


def nearest_admitted_margin(
    distances: jax.Array,
    admitted: jax.Array,
    tol: float,
    empty: float = UNSATISFIABLE_MARGIN,
) -> jax.Array:
    """Margin to the nearest admitted site, reducing the trailing axis.

    ``admitted`` masks the sites a proposition's parameters select, and broadcasts against
    ``distances``. The maximum margin over admitted sites is the minimum distance over them, which
    is the label's "any admitted site within ``tol``" read as a margin rather than a truth value.

    ``empty`` is the margin when the mask admits nothing. It is applied to the reduced result, not
    used to fill rejected sites: filling with any finite value lets a rejected site win the maximum
    whenever every admitted one is further away than that value.
    """
    margins = tolerance_margin(distances, tol)
    best = jnp.max(jnp.where(admitted, margins, -jnp.inf), axis=-1)
    return jnp.where(jnp.any(admitted, axis=-1), best, empty)


def label_from_margin(g: jax.Array) -> jax.Array:
    """``H(g)``, the label a margin implies: ``g >= 0``.

    ``H(0) = 1`` -- the usual reading of satisfaction under a non-strict tolerance test, and what
    keeps a ``tol = 0`` predicate satisfiable at all. The one place the step function is written.
    """
    return g >= 0.0
