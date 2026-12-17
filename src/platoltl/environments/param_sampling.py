"""Primitives for sampling predicate-instance parameters, and for fitting a world around them.

Two stages, in the order a sampler runs them:

1. Draw the free parameters, honouring any the task has already pinned -- the priority cascade:
   manually-specified parameters are locked, everything else (free instance parameters and the
   world's unnamed objects alike) is drawn jointly against them.
   :func:`sample_separated` draws from the domain's finite dataset (a colour palette);
   :func:`sample_separated_uniform` draws from the whole :class:`Domain` (positions, angles).
   They share one acceptance rule, in :func:`_rejection_draw`, and :func:`draw_separated` picks
   between them by asking the domain whether it has a dataset. :func:`draw_with_pins` is the one a
   sampler calls: `draw_separated` plus the placement of the pinned instances.
2. Fit the world to them -- :func:`apply_domain_offset` displaces each object off the parameter it
   realises, so "the object at ``at(1.0, 0.0, 0.0)``" need not be that colour to the last digit.

The parameter is authoritative: it is the centre, and the object is displaced from it, never the
reverse.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from platoltl.environments.predicates import Domain, FixedParams

# A per-candidate test a free draw must pass, on top of separation: one drawn value in, a scalar
# boolean out. It must not depend on which values have already been accepted, or the one-pass
# dataset draw stops being exhaustive.
AcceptFn = Callable[[jax.Array], jax.Array]


def uniform_in(
    key: jax.Array, domain: Domain, shape: tuple[int, ...] = ()
) -> jax.Array:
    """Uniform values in ``domain``'s draw region, shaped ``(*shape, domain.dim)``.

    The one place "a value drawn from this domain" is defined. An integral domain draws lattice
    points here; a caller must not draw continuously and round afterwards, which would enforce
    separation on values it then moves.

    The region is ``domain.draw_low``/``draw_high`` -- the domain inset by its own ``margin`` --
    which is why this takes no scaling argument. A margin is a property of the space, so it lives on
    the space, never as a per-call multiplier.
    """
    lo = jnp.asarray(domain.draw_low)
    hi = jnp.asarray(domain.draw_high)
    if domain.integral:
        # `draw_low`/`draw_high` are already lattice points (`Domain` rounds the margin inward), so
        # this is a cast and a `+1` for the exclusive upper bound, not a second rounding.
        return jax.random.randint(
            key,
            (*shape, domain.dim),
            lo.astype(jnp.int32),
            hi.astype(jnp.int32) + 1,
        ).astype(jnp.float32)
    return jax.random.uniform(key, (*shape, domain.dim), minval=lo, maxval=hi)


def sample_separated(
    key: jax.Array,
    domain: Domain,
    num_free: int,
    fixed: jax.Array | None = None,
    *,
    accept: AcceptFn | None = None,
    what: str = "values",
) -> jax.Array:
    """Draw ``num_free`` of the domain's dataset, separated from each other and from ``fixed``.

    The primitive behind the cascade: ``fixed`` holds the values already committed to (parameters a
    task named concretely), and the draw fills the remainder around them. Callers partition the
    result afterwards -- which drawn values name predicate instances and which are objects the task
    never mentions is bookkeeping, not a sampling distinction.

    The free values are drawn jointly in one pass, not in successive rounds. Successive rounds are
    greedy: an early round claims separation space regardless of what a later round needs, so it can
    leave an infeasible remainder where a joint draw succeeds. One pass also removes ordering bias
    between the groups.

    Returns the ``(num_free, dim)`` free draws only; ``fixed`` is the caller's already.

    Exhaustion raises (via ``eqx.error_if``) rather than falling back to an unseparated draw, which
    would return a world violating its own separation guarantee. This runs at precompute time.

    Neither the separation nor the candidate values are arguments: both are the domain's, so a
    caller cannot pair a space with a property of a different one. `Domain.with_dataset` is where
    the palette is chosen.
    """
    pool = domain.dataset_array
    if pool is None:
        raise ValueError(
            f"sample_separated: domain {domain.name!r} has no dataset to draw from. Attach one "
            "with `Alphabet.with_datasets`, or call `sample_separated_uniform` to draw from the "
            "whole domain."
        )
    num_candidates = pool.shape[0]
    shuffled = pool[jax.random.permutation(key, num_candidates)]
    keepout = domain.require_keepout(_num_points(num_free, fixed))

    # One pass over the shuffled pool is exhaustive: acceptance is monotone -- a candidate rejected
    # against the accepted set stays rejected as that set only grows, and `accept` does not consult
    # that set at all -- so revisiting a row under the same shuffle can never accept it.
    free_values, num_valid, total = _rejection_draw(
        propose=lambda _key, it: shuffled[it],
        domain=domain,
        key=key,
        dtype=pool.dtype,
        num_free=num_free,
        keepout=keepout,
        fixed=fixed,
        max_iters=num_candidates,
        accept=accept,
    )
    return eqx.error_if(
        free_values,
        num_valid < total,
        f"sample_separated: could not place {num_free} {what} at least {keepout} apart from each "
        f"other and from {total - num_free} already-fixed value(s) after exhausting a pool of "
        f"{num_candidates}. The separation constraint is infeasible for this dataset -- widen it, "
        f"lower Domain {domain.name!r}'s keepout, or pin fewer values.",
    )


def sample_separated_uniform(
    key: jax.Array,
    domain: Domain,
    num_free: int,
    fixed: jax.Array | None = None,
    *,
    accept: AcceptFn | None = None,
    partial: tuple[jax.Array, jax.Array] | None = None,
    max_iters: int = 10_000,
    what: str = "values",
) -> jax.Array:
    """:func:`sample_separated`'s unrestricted twin: draw from all of ``domain``, not a dataset.

    Same contract -- ``fixed`` is honoured, the free draws are mutually separated, exhaustion
    raises. Used where the parameter space has no palette to enumerate (positions, angles) rather
    than a discrete set of values (colours). "Unrestricted" rather than "continuous": over an
    integral domain this draws lattice points, which is still the whole domain.

    ``partial`` is a ``(values, mask)`` pair aligned with the free rows: dimensions the mask
    selects are overwritten into every candidate for that row before it is tested, so a free draw
    can be pinned in part. See :func:`_rejection_draw` for the alignment rule.

    "All of ``domain``" means all of its draw region -- the domain inset by its ``margin``. A pinned
    value in the margin band is still accepted: the margin shapes the draw, not what a task may
    name.

    Exhaustion here is ``max_iters`` rejected proposals rather than a dataset consumed, so it is a
    probabilistic verdict; at 10k proposals the feasible region is empty in practice.
    """
    keepout = domain.require_keepout(_num_points(num_free, fixed))

    def propose(subkey: jax.Array, _it: jax.Array) -> jax.Array:
        return uniform_in(subkey, domain)

    free_values, num_valid, total = _rejection_draw(
        propose=propose,
        domain=domain,
        key=key,
        dtype=jnp.float32,
        num_free=num_free,
        keepout=keepout,
        fixed=fixed,
        max_iters=max_iters,
        accept=accept,
        partial=partial,
    )
    return eqx.error_if(
        free_values,
        num_valid < total,
        f"sample_separated_uniform: could not place {num_free} {what} at least {keepout} apart "
        f"from each other and from {total - num_free} already-fixed value(s) within domain "
        f"{domain.name!r}'s draw region [{domain.draw_low}, {domain.draw_high}] after {max_iters} "
        f"proposals. Lower the domain's keepout, widen the domain, lower its margin "
        f"({domain.margin}, which shrinks the full range [{domain.low}, {domain.high}] to the "
        "region above), or pin fewer values."
        + (
            " The caller also supplied an `accept` filter, which may itself have emptied the "
            "region."
            if accept is not None
            else ""
        )
        + (
            " Some free draws carry partially pinned dimensions, which further constrain where "
            "they can land."
            if partial is not None
            else ""
        ),
    )


def draw_separated(
    key: jax.Array,
    domain: Domain,
    num_free: int,
    fixed: jax.Array | None = None,
    *,
    accept: AcceptFn | None = None,
    partial: tuple[jax.Array, jax.Array] | None = None,
    what: str = "values",
) -> jax.Array:
    """Draw from the domain's dataset if it has one, else from the whole domain.

    The choice a sampler faces, in one place, decided by asking the domain rather than by whether
    the caller happens to hold a pool.

    "Draw from the whole domain" means a domain with no dataset, never a lattice fine enough to look
    like one -- a grid whose points tile the domain is the domain written twice.

    ``partial`` (per-dimension pins on the free rows) is refused on a dataset domain: membership of
    a half-specified value is undefined, overwriting a pool candidate's dimensions produces values
    outside the pool, and a per-row overwrite breaks the monotonicity that makes the one-pass pool
    draw exhaustive. Pin the whole value or none of it.

    The two branches treat the margin differently. The unrestricted branch draws inside ``margin``
    because it must choose a region and that is the one the domain declares. The dataset branch does
    not, because a dataset is an explicit set of values. The margin reaches a dataset earlier
    instead, as the box a generator derives its defaults from
    (`platoltl.environments.datasets`), so a generator that states an offset may reach past it.
    Shrinking an enumerated pool at draw time would clip or drop values a config named, which
    `Domain.with_dataset` also refuses.
    """
    if domain.dataset is None:
        return sample_separated_uniform(
            key, domain, num_free, fixed, accept=accept, partial=partial, what=what
        )
    if partial is not None:
        raise ValueError(
            f"draw_separated: domain {domain.name!r} restricts values to a dataset, and a "
            "partially pinned value cannot be drawn from one -- the realised value would not be a "
            "dataset member. Pin the whole value or none of it."
        )
    return sample_separated(key, domain, num_free, fixed, accept=accept, what=what)


def draw_with_pins(
    key: jax.Array,
    domain: Domain,
    num_values: int,
    fixed: FixedParams | None = None,
    *,
    accept: AcceptFn | None = None,
    what: str = "values",
) -> jax.Array:
    """``num_values`` values, with ``fixed``'s pins at the instances they name.

    The cascade's top tier, and the only place a pinned instance's position in the output is
    decided. `draw_separated` returns the free draws alone -- it is told what to avoid, not where
    the avoided things live -- so a sampler must call this rather than placing the two groups
    itself; a pin on ``_pos_3_`` belongs at index 3, not at the head of the output.

    ``num_values`` may exceed the pin mask's length. That is the real-predicate case: a warehouse
    stocks ``num_colors`` colours of which the alphabet names the first few, so the pins address a
    prefix of a longer draw. The extra rows are free, and drawn jointly with the rest.

    The whole draw is one pass against the pins, never pins-then-remainder: separation is a property
    of the finished set, and a greedy first round claims space the second round cannot find.

    A partially pinned instance (some dimensions null in the config) is a free draw with those
    dimensions overwritten into every candidate before it is tested, so separation -- and any
    ``accept`` filter -- holds on the realised value. Only a fully pinned instance bypasses
    ``accept``: there the whole value is the task's commitment, whereas a partial pin leaves
    dimensions for the draw to choose.
    """
    if fixed is None:
        return draw_separated(key, domain, num_values, accept=accept, what=what)
    if len(fixed.mask) > num_values:
        raise ValueError(
            f"A pin mask {len(fixed.mask)} long was given for a draw of {num_values} "
            f"{what}; a pin must name a value the draw produces."
        )

    pinned_idx = np.asarray(fixed.full_indices, dtype=np.int32)
    free_idx = np.setdiff1d(np.arange(num_values, dtype=np.int32), pinned_idx)
    pinned = jnp.asarray([fixed.values[i] for i in pinned_idx]).reshape(
        len(pinned_idx), domain.dim
    )

    partial = None
    if fixed.partial_indices:
        # Aligned with `free_idx`, which is how `_rejection_draw` fills its output rows.
        dim_mask = np.zeros((len(free_idx), domain.dim), dtype=bool)
        part_values = np.zeros((len(free_idx), domain.dim), dtype=np.float32)
        for row, index in enumerate(free_idx):
            if index < len(fixed.mask):
                dim_mask[row] = fixed.mask[index]
                part_values[row] = fixed.values[index]
        partial = (jnp.asarray(part_values), jnp.asarray(dim_mask))

    free = draw_separated(
        key, domain, len(free_idx), pinned, accept=accept, partial=partial, what=what
    )
    out = jnp.zeros((num_values, domain.dim), dtype=free.dtype)
    return out.at[pinned_idx].set(pinned.astype(free.dtype)).at[free_idx].set(free)


def _num_points(num_free: int, fixed: jax.Array | None) -> int:
    """How many values will end up mutually separated -- the free draws plus the pinned ones."""
    return num_free + (0 if fixed is None else int(fixed.shape[0]))


def _check_fixed(fixed: jax.Array, domain: Domain) -> jax.Array:
    """Pinned values are checked by the same rule a dataset is: in the domain, and of it.

    A pinned parameter and a dataset value are the same kind of thing -- a value a task names -- so
    a task naming ``at(1.2, 0, 0)`` in a unit RGB cube, or a colour outside a four-colour palette,
    is unsatisfiable the same way `Domain.with_dataset` refuses at the other door. Both doors must
    apply the rule or the restriction means different things depending on which side a value
    entered from.

    An `eqx.error_if` rather than a Python raise: pinned values arrive traced, under `jit`, unlike a
    dataset, which is built once in Python.
    """
    if fixed.shape[0] == 0:
        return fixed
    low = jnp.asarray(domain.low, dtype=fixed.dtype)
    high = jnp.asarray(domain.high, dtype=fixed.dtype)
    fixed = eqx.error_if(
        fixed,
        ~jnp.all((fixed >= low) & (fixed <= high)),
        f"A pinned value lies outside domain {domain.name!r}, which spans [{domain.low}, "
        f"{domain.high}]. The task names a value the environment cannot realise.",
    )
    dataset = domain.dataset_array
    if dataset is not None:
        member = jnp.all(
            jnp.any(
                jnp.all(jnp.isclose(fixed[:, None, :], dataset[None, :, :]), axis=-1),
                axis=1,
            )
        )
        fixed = eqx.error_if(
            fixed,
            ~member,
            f"A pinned value is not in domain {domain.name!r}'s dataset of "
            f"{dataset.shape[0]} value(s). The task names a value this sampler's restriction "
            "excludes, so no world it composes can realise it.",
        )
    return fixed


def _check_partial(
    partial: tuple[jax.Array, jax.Array], domain: Domain
) -> tuple[jax.Array, jax.Array]:
    """Partially pinned dimensions get the same in-domain check as a full pin.

    Only the bounds check: the realised value is part draw, so dataset membership has no meaning
    here, and `draw_separated` refuses the combination upstream.
    """
    values, mask = partial
    if values.shape[0] == 0:
        return partial
    low = jnp.asarray(domain.low, dtype=values.dtype)
    high = jnp.asarray(domain.high, dtype=values.dtype)
    values = eqx.error_if(
        values,
        ~jnp.all(((values >= low) & (values <= high)) | ~mask),
        f"A pinned dimension lies outside domain {domain.name!r}, which spans [{domain.low}, "
        f"{domain.high}]. The task names a value the environment cannot realise.",
    )
    return values, mask


def _rejection_draw(
    *,
    propose,
    domain: Domain,
    key: jax.Array,
    dtype,
    num_free: int,
    keepout: float,
    fixed: jax.Array | None,
    max_iters: int,
    accept: AcceptFn | None = None,
    partial: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, int]:
    """The one acceptance rule, shared by the pool and uniform draws.

    Both variants differ only in where a candidate comes from, so the separation test, the ``fixed``
    seeding and the exhaustion accounting live here once.

    The ``domain`` is taken whole rather than as a ``(distance, dim)`` pair: splitting them would
    let a caller pass a distance function measuring one space and an accumulator shaped for another.
    ``keepout`` arrives separately because the caller has already resolved it against the point
    count and needs the same number for its error message.

    ``accept`` is a further per-candidate test the free draws must pass -- a constraint no domain
    can express, such as one predicate's values having to be jointly realisable with another's. It
    is not applied to ``fixed``: a pin is the task's commitment, and dropping one silently would
    answer a different task than the one asked.

    ``partial`` is a ``(values, mask)`` pair, each ``(num_free, dim)``, row-aligned with the output:
    accepted free draws fill output rows in order, so row ``k``'s masked dimensions are overwritten
    into every candidate proposed for the ``k``-th free value. The overwrite happens before the
    separation test and before ``accept`` -- both must judge the realised value, or the finished set
    could violate its own guarantee once the pins are applied.

    Returns ``(free_values, num_accepted, total_required)``; the caller owns the error message
    because only the caller knows what exhaustion means for its candidate source.
    """
    dim = domain.dim
    if fixed is None:
        fixed = jnp.zeros((0, dim), dtype=dtype)
    else:
        fixed = _check_fixed(fixed, domain)
    if partial is not None:
        partial = _check_partial(partial, domain)
    num_fixed = int(fixed.shape[0])
    total = num_fixed + num_free
    if total == 0:
        # A predicate counted 0 asks for no values at all. The loop below would not execute, but
        # it is still traced, and its scatter into an empty buffer fails at trace time.
        empty = jnp.zeros((0, dim), dtype=dtype)
        return empty, jnp.int32(0), 0

    def cond_fun(state):
        _, _, num_sampled, it = state
        return jnp.logical_and(num_sampled < total, it < max_iters)

    def body_fun(state):
        key, sampled, num_sampled, it = state
        key, subkey = jax.random.split(key)
        candidate = propose(subkey, it)
        if partial is not None:
            part_values, part_mask = partial
            slot = num_sampled - num_fixed
            candidate = jnp.where(
                part_mask[slot], part_values[slot].astype(candidate.dtype), candidate
            )

        dists = domain.distance(sampled, candidate)
        occupied = jnp.arange(total) < num_sampled
        is_valid = jnp.all(jnp.logical_or(~occupied, dists >= keepout))
        if accept is not None:
            is_valid = jnp.logical_and(is_valid, accept(candidate))

        sampled = jax.lax.cond(
            is_valid,
            lambda x: x.at[num_sampled].set(candidate),
            lambda x: x,
            sampled,
        )
        return key, sampled, num_sampled + jnp.where(is_valid, 1, 0), it + 1

    # `fixed` seeds the accepted set, so the free draws are separated from it and from each other by
    # the same test; `num_fixed == 0` is the low end of that rule, not a special case.
    init_sampled = jnp.concatenate(
        [fixed.astype(dtype), jnp.zeros((num_free, dim), dtype=dtype)], axis=0
    )

    _, sampled, num_valid, _ = jax.lax.while_loop(
        cond_fun, body_fun, (key, init_sampled, jnp.int32(num_fixed), jnp.int32(0))
    )
    return sampled[num_fixed:], num_valid, total


def apply_domain_offset(
    key: jax.Array, values: jax.Array, domain: Domain, delta: float
) -> jax.Array:
    """Displace each row of ``values`` by an isotropic ball offset of radius ``<= delta``.

    How a world's object may differ from the parameter it realises: an object need only be near
    ``at(1.0, 0.0, 0.0)``. A random direction on the unit sphere scaled by a magnitude
    ``~ Uniform(0, delta)``, clipped to the domain.

    Clipping is a contraction toward the domain, so the realised displacement never exceeds
    ``delta``, and an object stays within any tolerance the proposition is evaluated at.

    ``delta <= 0`` returns ``values`` untouched and consumes no randomness -- the identity case, and
    the default for every environment that has not opted in.

    Assumes a Euclidean domain. The ``norm`` below builds an isotropic direction in the domain's
    coordinates; it is not a distance, so it does not route through :meth:`Domain.distance`. On a
    non-Euclidean domain the offset would not be isotropic in that domain's metric. Unreached today:
    offsets exist for real predicates, and the only non-Euclidean domain is PosesEnv's artificial
    ``rot``. Generalise when a real predicate first declares a non-Euclidean domain.
    """
    if delta <= 0.0:
        return values
    key_dir, key_mag = jax.random.split(key)
    directions = jax.random.normal(key_dir, values.shape)
    directions = directions / (
        jnp.linalg.norm(directions, axis=-1, keepdims=True) + 1e-8
    )
    magnitudes = jax.random.uniform(
        key_mag, values.shape[:-1], minval=0.0, maxval=delta
    )
    low = jnp.asarray(domain.low, dtype=values.dtype)
    high = jnp.asarray(domain.high, dtype=values.dtype)
    return jnp.clip(values + directions * magnitudes[..., None], low, high)
