"""Shared robustness operators for P2BRS shaping.

Every backbone's potential is built from these functions, so a change here changes the shaping
semantics everywhere at once.
"""

import jax
import jax.numpy as jnp


def bounded_robustness(g: jax.Array, kappa: jax.Array, g_tilde: jax.Array) -> jax.Array:
    """Signed margin ``g`` mapped to a bounded robustness ``ρ ∈ (-1, 1)``.

    ``ρ = g / (κ·g̃ + |g|)``, so ``ρ = -0.5`` at ``g = -κ·g̃``. Smooth, monotone and
    sign-preserving, which is what keeps ``H(ρ)`` the label ``H(g)`` is; saturating, which is
    what keeps the potential inside the ``α·γ < 1`` envelope. Dividing each predicate's margin
    by its own scale is what makes a min across predicates a comparison of like with like.

    ``±∞`` takes its limit ``sign(g)``; the quotient itself would be ``±∞/∞ = NaN`` and poison
    the shaped reward. Environments report an unsatisfiable proposition as a finite floor, so
    this guards that convention rather than a live path.
    """
    rho = g / (kappa * g_tilde + jnp.abs(g))
    return jnp.where(jnp.isinf(g), jnp.sign(g), rho)


def smooth_and(signed: jax.Array, smoothing: float) -> jax.Array:
    """Conjunction over signed literal robustnesses, blending the hard min with a product.

    The hard minimum reports only the worst literal, so progress on any other literal moves
    nothing. The product term is a bounded t-norm over the violated literals, which every
    literal contributes to.

    Blended only where the conjunction is violated. On the satisfied side the minimum is the
    margin to violation, which is the quantity the sequence is judged by, so it stays exact.
    ``smoothing == 0`` is the hard minimum everywhere.

    ``signed`` must lie in ``[-1, 1]``; outside it the product's factors change sign and the
    result stops agreeing with the minimum's.
    """
    hard = jnp.min(signed)
    if smoothing == 0.0:
        return hard
    prod = jnp.prod(1.0 - jax.nn.relu(-signed)) - 1.0  # in [-1, 0]
    blended = (1.0 - smoothing) * hard + smoothing * prod
    return jnp.where(hard < 0.0, blended, hard)


def smooth_or(clause_vals: jax.Array, smoothing: float) -> jax.Array:
    """Disjunction over clause robustnesses, blending the hard max with an inverted product.

    The mirror of `smooth_and`: blended only where every clause is negative, exact once one
    clause is satisfied. ``smoothing == 0`` is the hard maximum everywhere.
    """
    hard = jnp.max(clause_vals)
    if smoothing == 0.0:
        return hard
    inv_prod = -jnp.prod(-clause_vals)
    blended = (1.0 - smoothing) * hard + smoothing * inv_prod
    return jnp.where(hard < 0.0, blended, hard)


def clause_robustness(
    idx_row: jax.Array,
    neg_row: jax.Array,
    rho: jax.Array,
    smoothing: float,
    persistent: jax.Array | None = None,
    split: float = 0.5,
) -> jax.Array:
    """Robustness of one clause: a conjunction over its literals, negatives flipped.

    ``idx_row`` holds proposition indices into ``rho``; slots outside ``[0, len(rho))`` --
    padding (-1) and the epsilon marker (one past the last proposition) -- take ``+1``, the
    identity of a bounded conjunction, so an empty or shorter clause reads as satisfied rather
    than dragging the minimum down.

    ``persistent`` turns this into the **gated** conjunction. It is a per-proposition boolean
    (``Alphabet.persistent_of_proposition``); ``None`` is the plain conjunction and the gating
    below is then not traced at all. A clause's persistent literals -- the ones whose
    satisfaction survives the motion needed to satisfy the rest -- are staged ahead of the
    others: until every one of them holds, the rest contribute nothing.

    Each group owns half the *unsatisfied* range, meeting at ``-split``, so the staging adds
    no step of its own::

        head  < 0             ->  -split + (1 - split) * head   in [-1, -split]
        head >= 0  > tail     ->  split * tail                  in [-split, 0)
        head >= 0, tail >= 0  ->  the plain conjunction         in [0, 1]

    Continuous for every ``split`` in ``(0, 1)`` -- the head's best value ``-split`` is the
    tail's worst, and the tail phase reaches 0 exactly where the plain conjunction does.
    Disjoint ordered slices are the point: were both groups given the full range, completing
    the head would drop the potential from 0 to -1, inflating the very defect being removed.
    ``split`` also allocates gradient between the phases: the head's scales ``(1 - split)``
    and the tail's ``split``.

    Only the *unsatisfied* range is staged, because that is the only thing staging is about:
    once the whole clause holds there is nothing left to order, and the clause reports the
    plain conjunction's own robustness.

    Sign is exact -- the result is ``>= 0`` iff head and tail both are, i.e. iff the plain
    conjunction is satisfied -- which is what keeps ``H(rho)`` the label ``H(g)`` is.

    The split is on the predicate alone and ignores the literal's sign, so a negated literal
    goes in the tail like any other non-persistent one.

    **Gating applies only where both groups are non-empty**, falling back to the plain
    conjunction otherwise. Both fallbacks carry weight, for opposite reasons: with no
    persistent literal there is nothing to stage, and gating an entirely persistent clause
    would squeeze it into ``[-1, -split]`` and scale its gradient by ``(1 - split)`` --
    penalising the bare single-literal task that the staging exists to promote.
    """
    valid = jnp.logical_and(idx_row >= 0, idx_row < rho.shape[0])
    literals = rho[jnp.where(valid, idx_row, 0)]
    signed = jnp.where(neg_row, -literals, literals)
    ungated = smooth_and(jnp.where(valid, signed, 1.0), smoothing)
    if persistent is None:
        return ungated

    is_head = jnp.logical_and(valid, persistent[jnp.where(valid, idx_row, 0)])
    is_tail = jnp.logical_and(valid, ~is_head)
    head = smooth_and(jnp.where(is_head, signed, 1.0), smoothing)
    tail = smooth_and(jnp.where(is_tail, signed, 1.0), smoothing)
    after_head = jnp.where(tail < 0.0, split * tail, ungated)
    gated = jnp.where(head < 0.0, -split + (1.0 - split) * head, after_head)
    staged = jnp.logical_and(jnp.any(is_head), jnp.any(is_tail))
    return jnp.where(staged, gated, ungated)
