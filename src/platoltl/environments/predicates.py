"""Declarative predicate alphabets for platoltl environments.

An environment's *alphabet* is the set of predicate instances a task may refer to. This module
lets an env declare it as data -- domains, predicate signatures, per-predicate instance counts --
and derives everything downstream from that one declaration:

* the proposition names (``_has_0_``, ``_xy_3_``, ...),
* the possible assignments (which propositions may hold simultaneously),
* the predicate-keyed parameter container the env stores and the model reads,
* the flat ``(num_props, total_param_dim)`` view the non-plato baselines and renderers need,
* per-argument normalisation.

Each of these has exactly one owner here. Deriving any of them a second time elsewhere is the
defect this layer exists to prevent.
"""

import copy
import copyreg
import functools
import itertools
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from platoltl.ltl.logic.assignment import Assignment
from platoltl.utils.rotation import geodesic_angle, rpy_to_quat

if TYPE_CHECKING:
    from platoltl.ltl.logic.boolean_parser import BooleanNode

# The assignment list sizes `assignments_array`, the LTL2Action closure table, and the min-DNF
# search at curriculum build, so an unbounded `cap` (making the product 2**n) is unaffordable.
MAX_ASSIGNMENTS = 8192


# One value has nothing to be separated from; two is where a keepout starts to mean something.
_MIN_POINTS_NEEDING_SEPARATION = 2

# An SO(3) domain stores roll, pitch, yaw.
_RPY_DIM = 3

# A box axis has two faces, so a per-face margin declares two fractions for it.
_FACES_PER_AXIS = 2


class Metric(StrEnum):
    """How distance is measured in a domain -- the metric ``tol`` and ``keepout`` presuppose.

    A tag rather than a callable, so a `Domain` stays hashable, comparable and printable.

    Governs distance only, never scaling: normalisation is the affine ``[low, high] -> [-1, 1]``
    map in every metric.
    """

    EUCLIDEAN = "euclidean"
    # Sum of per-axis absolute differences. The step count on a grid whose moves are axis-aligned.
    MANHATTAN = "manhattan"
    # Geodesic angle on SO(3), in radians, between two RPY triples. Distances are in [0, pi].
    SO3_GEODESIC = "so3_geodesic"


def inset_by_margin(
    low: float, high: float, margin: float | tuple[float, float]
) -> tuple[float, float]:
    """``[low, high]`` with the fraction ``margin`` of its extent removed.

    A scalar is symmetric: half of it comes off each face, so ``0.25`` leaves the middle 75%. A
    ``(low_face, high_face)`` pair removes each fraction from its own face, so the scalar ``m`` is
    the pair ``(m / 2, m / 2)``.

    What a fractional margin means, defined once. `Domain.margin` and an environment's
    ``spawn_margin`` are independent numbers but the same operation, so both come through here.
    """
    lo_frac, hi_frac = (
        (margin / 2.0, margin / 2.0) if isinstance(margin, int | float) else margin
    )
    extent = high - low
    return low + lo_frac * extent, high - hi_frac * extent


def as_per_face(
    value: float | Sequence[float] | Sequence[Sequence[float]], dim: int, what: str
) -> tuple[tuple[float, float], ...]:
    """A margin declaration normalised to one ``(low_face, high_face)`` fraction pair per axis.

    Three forms, disambiguated by nesting: a scalar applies to every face, a ``dim``-long sequence
    of scalars is per-axis symmetric, and a ``dim``-long sequence of pairs is per-face.
    """
    if isinstance(value, int | float):
        return ((float(value) / 2.0, float(value) / 2.0),) * dim
    rows = list(value)
    if len(rows) != dim:
        raise ValueError(f"{what} has {len(rows)} entries but dim is {dim}.")
    out = []
    for axis, row in enumerate(rows):
        if isinstance(row, int | float):
            out.append((float(row) / 2.0, float(row) / 2.0))
            continue
        faces = tuple(float(v) for v in row)
        if len(faces) != _FACES_PER_AXIS:
            raise ValueError(
                f"{what}: axis {axis} has {len(faces)} face fractions; a per-face margin is "
                "(low_face, high_face)."
            )
        out.append(faces)
    return tuple(out)


def _draw_bounds(
    name: str,
    lows: tuple[float, ...],
    highs: tuple[float, ...],
    margins: tuple[tuple[float, float], ...],
    integral: bool,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """``margin`` resolved into the box a draw actually uses -- computed once, at construction.

    Stored rather than recomputed from the fraction: on an integral domain the two are not the
    same box, since the inset ends may hold no lattice points.

    Rounding is inward, so the realised margin is never smaller than the declared one.
    """
    draw_low, draw_high = [], []
    for axis, (lo, hi, faces) in enumerate(zip(lows, highs, margins, strict=True)):
        if min(faces) < 0.0 or sum(faces) >= 1.0:
            raise ValueError(
                f"Domain {name!r}: axis {axis} declares margin face fractions {faces}; each must "
                "be >= 0 and the two must sum to below 1, or no draw region is left. A margin is "
                "the FRACTION of that axis's extent kept clear of the bound, not a distance -- an "
                "absolute inset would be in the domain's units."
            )
        dlo, dhi = inset_by_margin(lo, hi, faces)
        if integral:
            dlo, dhi = float(math.ceil(dlo)), float(math.floor(dhi))
        if dlo > dhi:
            raise ValueError(
                f"Domain {name!r}: margin={faces} leaves axis {axis} of [{lo}, {hi}] with nothing "
                f"to draw from ([{dlo}, {dhi}]). "
                + (
                    "An integral axis needs at least one lattice point inside the margin."
                    if integral
                    else "Lower the margin."
                )
            )
        draw_low.append(dlo)
        draw_high.append(dhi)
    return tuple(draw_low), tuple(draw_high)


@dataclass(frozen=True)
class Domain:
    """The space one predicate *argument* is drawn from.

    Owns the argument's dimensionality, its valid range, and therefore its normaliser. The range is
    reused four ways: normalisation, sampler bounds, privileged-observation ``Box`` bounds, and
    parameter binning extents.

    It owns two distances, which are different quantities and must not be conflated:

    * ``tol`` -- the labelling tolerance, inflating the point a parameter names into a ball the
      agent can be inside. ``compute_propositions`` reads it, and reads it as a CLOSED ball
      (``distance <= tol``), so a label holds at zero margin and ``tol=0`` still admits the point
      itself.
    * ``keepout`` -- the minimum separation between two instances drawn in this domain. Must
      exceed ``2 * tol`` so tolerance balls stay disjoint; overlapping balls would let more
      instances hold at once than the predicate's ``cap`` permits.

    ``tol`` and ``margin`` are required with no default: ``0`` is a legitimate value for each but
    is an assertion, and omitting one would be silent. ``keepout=None`` is legitimate for a domain
    that never places two instances at once; it raises at the first draw needing it rather than at
    construction, so generic call sites need not branch on instance count.

    Sharing a ``Domain`` between two predicates asserts that their arguments mean the same thing.
    Never infer sharing from equal dims.

    Normalisation is dim-preserving and invertible (affine ``[low, high] -> [-1, 1]``).
    Dim-changing transforms, such as an angle to ``(sin, cos)``, are model-side encodings and do
    not belong in an env-side declaration.

    ``integral`` makes the domain integer-valued: every draw lands on a lattice point, and
    ``low``/``high`` must themselves be integers. Values stay integer-valued ``float32``.

    ``margin`` is the fraction of an axis's extent a *draw* keeps clear of that axis's bounds. It
    is declared as a scalar (symmetric on every axis: ``0.25`` draws from the middle 75%), a
    ``dim``-long sequence (per-axis, still symmetric), or a ``dim``-long sequence of
    ``(low_face, high_face)`` pairs, and is stored in the last of those forms. A face fraction is
    of the whole extent, so the scalar ``m`` stores as ``(m / 2, m / 2)``. A margin never restricts
    what a task may name -- it bounds the uniform draw and the defaults a dataset generator
    derives, and nothing else. `with_dataset` and pinned-parameter validation answer to
    ``low``/``high`` alone.

    ``draw_low``/``draw_high`` are the margin resolved once; every draw reads them rather than
    re-deriving from the fraction (see :func:`_draw_bounds`).

    ``dataset`` is an optional finite set of values this domain is restricted to. It is never a
    constructor argument: it arrives through :meth:`with_dataset`, which validates it. The dataset
    is sampler-scoped, not environment identity -- training and evaluation attach different
    datasets to the same domain, which is what a seen/unseen split is.

    Stored as a tuple of tuples, not an array, so ``Domain`` stays a non-array pytree leaf and
    ``eqx.filter_jit`` can treat a whole ``Alphabet`` as static and hash it. :meth:`dataset_array`
    is the jax view, built at the use site.
    """

    name: str
    dim: int
    low: tuple[float, ...]
    high: tuple[float, ...]
    tol: float
    keepout: float | None
    metric: Metric
    integral: bool
    margin: tuple[tuple[float, float], ...]
    draw_low: tuple[float, ...]
    draw_high: tuple[float, ...]
    dataset: tuple[tuple[float, ...], ...] | None

    def __init__(  # noqa: PLR0913
        self,
        name: str,
        dim: int,
        low: float | Sequence[float],
        high: float | Sequence[float],
        tol: float,
        margin: float | Sequence[float] | Sequence[Sequence[float]],
        keepout: float | None = None,
        metric: Metric = Metric.EUCLIDEAN,
        integral: bool = False,
    ):
        if dim <= 0:
            raise ValueError(f"Domain {name!r}: dim must be > 0, got {dim}.")
        lows = as_per_axis(low, dim, f"Domain {name!r}: low")
        highs = as_per_axis(high, dim, f"Domain {name!r}: high")
        for axis, (lo, hi) in enumerate(zip(lows, highs, strict=True)):
            if not hi > lo:
                raise ValueError(
                    f"Domain {name!r}: axis {axis} has high={hi} <= low={lo}; the range must be "
                    "non-empty for normalisation to be invertible."
                )
        if tol < 0.0:
            raise ValueError(f"Domain {name!r}: tol must be >= 0, got {tol}.")
        if keepout is not None and not keepout > 2.0 * tol:
            raise ValueError(
                f"Domain {name!r}: keepout={keepout} must exceed 2 * tol={2.0 * tol} so that two "
                "instances' tolerance balls stay disjoint; overlapping balls would let more "
                "instances hold simultaneously than the predicate's cap allows. Note that keepout "
                "is a FULL separation, not a radius."
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "dim", dim)
        object.__setattr__(self, "low", lows)
        object.__setattr__(self, "high", highs)
        if metric is Metric.SO3_GEODESIC:
            if dim != _RPY_DIM:
                raise ValueError(
                    f"Domain {name!r}: metric {metric} measures the angle between two RPY triples, "
                    f"so dim must be {_RPY_DIM}, got {dim}."
                )
            # Geodesic distance on SO(3) is bounded by pi, so a larger separation is achieved by
            # no pair of orientations and the rejection loop would spin to exhaustion.
            if keepout is not None and keepout > math.pi:
                raise ValueError(
                    f"Domain {name!r}: keepout={keepout} exceeds pi, the largest possible geodesic "
                    "angle on SO(3); no pair of orientations can be that far apart."
                )
            if tol >= math.pi:
                raise ValueError(
                    f"Domain {name!r}: tol={tol} is at least pi, so every orientation would lie "
                    "within tolerance of every target and the predicate would always hold."
                )
        if integral:
            for axis, (lo, hi) in enumerate(zip(lows, highs, strict=True)):
                if lo != round(lo) or hi != round(hi):
                    raise ValueError(
                        f"Domain {name!r}: integral=True but axis {axis} spans "
                        f"[{lo}, {hi}], which is not a range of lattice points. An integral "
                        "domain's bounds are themselves values it can take."
                    )
        object.__setattr__(self, "tol", float(tol))
        object.__setattr__(self, "keepout", None if keepout is None else float(keepout))
        object.__setattr__(self, "metric", metric)
        object.__setattr__(self, "integral", bool(integral))
        margins = as_per_face(margin, dim, f"Domain {name!r}: margin")
        object.__setattr__(self, "margin", margins)
        draw_low, draw_high = _draw_bounds(name, lows, highs, margins, integral)
        object.__setattr__(self, "draw_low", draw_low)
        object.__setattr__(self, "draw_high", draw_high)
        object.__setattr__(self, "dataset", None)

    # --- finite datasets --------------------------------------------------------------------

    def with_dataset(self, values) -> "Domain":
        """This domain restricted to the finite set ``values``, validated on receipt.

        The single door a dataset comes through, so these checks cover every generator.

        A dataset need not exhaust the domain -- a coarse sub-lattice, a held-out half, a
        four-colour palette are all legitimate. A value outside the domain raises rather than
        being clipped, which would silently move it. The one exception is float representation
        error: a value within a relative tolerance of a bound is snapped to that bound.

        Raises:
            ValueError: on the wrong shape, a value outside the domain, a non-integer value in an
                integral domain, or a duplicated row.
        """
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.dim:  # noqa: PLR2004
            raise ValueError(
                f"Domain {self.name!r}: a dataset is (N, {self.dim}) -- N values in the domain -- "
                f"but got shape {arr.shape}."
            )
        if arr.shape[0] == 0:
            raise ValueError(
                f"Domain {self.name!r}: the dataset is empty, so no value could ever be drawn. "
                "Declare no dataset at all to draw from the whole domain."
            )
        lows = np.asarray(self.low)
        highs = np.asarray(self.high)
        # Per-axis and relative, so one rule covers a unit RGB cube and a 21-cell grid alike.
        atol = np.maximum(highs - lows, 1.0) * 1e-6
        below, above = arr < lows - atol, arr > highs + atol
        if below.any() or above.any():
            axis = int(np.argmax((below | above).any(axis=0)))
            bad = arr[(below | above)[:, axis], axis]
            raise ValueError(
                f"Domain {self.name!r}: the dataset names {len(bad)} value(s) outside the domain "
                f"on axis {axis}, which spans [{lows[axis]}, {highs[axis]}]: e.g. {bad[0]}. The "
                "generator and the environment disagree about the space; fix the generator."
            )
        arr = np.clip(arr, lows, highs)
        if self.integral and not np.array_equal(arr, np.round(arr)):
            bad = arr[(arr != np.round(arr)).any(axis=1)]
            raise ValueError(
                f"Domain {self.name!r}: integral=True, but the dataset names {len(bad)} "
                f"non-lattice value(s), e.g. {bad[0].tolist()}. Every value of an integral domain "
                "is a lattice point, so a generator producing anything else names a value the "
                "environment cannot realise."
            )
        rows = tuple(tuple(float(v) for v in row) for row in arr)
        if len(set(rows)) != len(rows):
            dupes = len(rows) - len(set(rows))
            raise ValueError(
                f"Domain {self.name!r}: the dataset repeats {dupes} value(s), which biases the "
                "draw and wastes separation attempts."
            )
        out = copy.copy(self)
        object.__setattr__(out, "dataset", rows)
        return out

    @property
    def dataset_array(self) -> jax.Array | None:
        """The dataset as an ``(N, dim)`` array, or ``None`` if the domain is unrestricted.

        Built here rather than stored, which keeps every ``jnp`` call at use time; a module- or
        class-level ``jnp.array`` claims a GPU slab at import.
        """
        if self.dataset is None:
            return None
        return jnp.asarray(self.dataset, dtype=jnp.float32)

    def require_keepout(self, num_points: int) -> float:
        """The separation to enforce when placing ``num_points`` instances in this domain.

        Undeclared (``None``) is only an error once at least two points must be placed, so a
        single-instance domain may legitimately declare nothing. Checking here rather than in
        ``__init__`` keeps generic draw sites free of an instance-count branch.
        """
        if num_points < _MIN_POINTS_NEEDING_SEPARATION:
            return 0.0
        if self.keepout is None:
            raise ValueError(
                f"Domain {self.name!r}: placing {num_points} instances needs a separation, but "
                "the domain declares `keepout=None`. Declare a keepout (> 2 * tol) on the domain, "
                "or draw at most one instance from it."
            )
        return self.keepout

    def distance(self, a: jax.Array, b: jax.Array) -> jax.Array:
        """Distance between values in this domain, reducing the trailing (``dim``) axis.

        The single site that knows how far apart two values in this domain are. Every separation
        test and every tolerance test must come through here.

        Leading axes broadcast, so ``(N, dim)`` against ``(dim,)`` gives ``(N,)``.
        """
        match self.metric:
            case Metric.EUCLIDEAN:
                return jnp.linalg.norm(a - b, axis=-1)
            case Metric.MANHATTAN:
                return jnp.sum(jnp.abs(a - b), axis=-1)
            case Metric.SO3_GEODESIC:
                return geodesic_angle(rpy_to_quat(a), rpy_to_quat(b))
        raise ValueError(f"Domain {self.name!r}: unhandled metric {self.metric!r}.")

    def normalize(self, x: jax.Array) -> jax.Array:
        """Affine ``[low, high] -> [-1, 1]``, applied over the trailing (``dim``) axis.

        The bounds are static Python floats, never traced: ``EnvParams`` is a plain frozen
        dataclass, so under ``eqx.filter_jit`` its non-array leaves are compile-time constants and
        this folds away.
        """
        low = jnp.asarray(self.low, dtype=x.dtype)
        high = jnp.asarray(self.high, dtype=x.dtype)
        return 2.0 * (x - low) / (high - low) - 1.0

    def denormalize(self, x: jax.Array) -> jax.Array:
        """Inverse of :meth:`normalize`."""
        low = jnp.asarray(self.low, dtype=x.dtype)
        high = jnp.asarray(self.high, dtype=x.dtype)
        return (x + 1.0) / 2.0 * (high - low) + low


def as_per_axis(
    value: float | Sequence[float], dim: int, what: str
) -> tuple[float, ...]:
    """A scalar or a per-axis sequence, normalised to a ``dim``-long tuple.

    Public because a dataset generator faces the same scalar-or-sequence choice for its
    ``offset``/``interval`` that a `Domain` faces for ``low``/``high``.
    """
    if isinstance(value, int | float):
        return (float(value),) * dim
    out = tuple(float(v) for v in value)
    if len(out) != dim:
        raise ValueError(f"{what} has {len(out)} entries but dim is {dim}.")
    return out


class PredicateSpec(NamedTuple):
    """A predicate *type*: its name, its ordered argument domains, and its capacity.

    ``args`` is ordered, not a set, so argument binding is expressible: ``on(a, b)`` and
    ``under(b, a)`` share domains but bind oppositely. A domain may repeat within one signature
    (``on: (obj, obj)``).

    ``cap`` is the maximum number of instances of this predicate that hold simultaneously -- a
    property of the environment's body plan, not of the alphabet, so it survives a change of
    alphabet while the instance count does not.

    ``supply`` is the maximum number of instances that may exist in the alphabet at all, and
    distinguishes the two kinds of predicate:

    * ``None`` -- artificial. The predicate denotes nothing in the world; its parameters define it
      and the world holds no corresponding object. Nothing bounds the count.
    * a ``str`` -- real, bounded by an environment parameter (``at`` by ``num_idxs``, ``has`` by
      ``num_colors``).
    * an ``int`` -- real, bounded by a literal (FalloutWorld's ``rad`` by ``1``).

    ``cap`` and ``supply`` are different quantities: one bounds how many instances hold at an
    instant, the other how many exist. Do not conflate them.

    ``supply`` is a validation bound, not a sampling instruction. The world is composed from the
    environment's own parameters and never shrunk to match the alphabet.

    ``persistent`` says the predicate's satisfaction *survives the motion needed to satisfy the
    rest of a clause it appears in*: a held cube travels with the gripper, so ``has`` is
    persistent; a grasp-centre pose is abandoned the moment the arm moves on, so ``pos`` is not.
    It is what reward shaping's gated conjunction stages on -- see
    ``JaxClauseReachAvoidSequence._clause_robustness``.

    Like ``cap``, it is a fact about the environment's body plan rather than about any alphabet or
    task, which is why it is declared in the environment class body and never in a config: a
    config must not be able to declare, omit or contradict a physical fact about the environment,
    the same rule ``PinDependency`` states for the same reason.
    """

    name: str
    args: tuple[Domain, ...]
    cap: int
    # Defaults to the unbounded (artificial) case: most predicates in this codebase are artificial,
    # and an undeclared bound only means "unchecked", never a wrong check.
    supply: str | int | None = None
    # Defaults off: persistence is the exception, and a predicate wrongly declared persistent would
    # stage a whole clause behind something that does not in fact survive the rest of it.
    persistent: bool = False

    @property
    def arity(self) -> int:
        return len(self.args)

    @property
    def slot_names(self) -> tuple[str, ...]:
        """Argument slot names: a domain's name plus its index among arguments of that domain.

        The suffix is always present, including for the arity-1 case::

            has: (rgb,)       -> ("rgb_0",)
            at:  (rgb, pos)   -> ("rgb_0", "pos_0")
            on:  (obj, obj)   -> ("obj_0", "obj_1")

        Suffixing unconditionally keeps a slot's name independent of its siblings: under a
        conditional rule, giving ``on`` a second ``obj`` argument would rename the first slot.

        The index counts arguments sharing that domain, not absolute position, so appending an
        argument never renumbers the existing ones.
        """
        seen: dict[str, int] = {}
        names: list[str] = []
        for domain in self.args:
            k = seen.get(domain.name, 0)
            seen[domain.name] = k + 1
            names.append(f"{domain.name}_{k}")
        return tuple(names)


class PinDependency(NamedTuple):
    """A physical coupling: fixing the ``keys`` predicates' truth fixes the ``determined`` ones'.

    The refinement is per-world -- both ``{loc_i}`` and ``{loc_i, rad}`` are in the semantic
    universe, but only one is achievable in a given sampled world -- which is what world types
    record.

    Declared over predicate names, never proposition literals, and in the environment class rather
    than a config. A proposition literal would bake an instance count into a class body; a config
    must not be able to declare, omit or contradict a physical fact about the environment.
    """

    keys: tuple[str, ...]
    determined: tuple[str, ...]


@functools.cache
def _make_params_type(predicate_names: tuple[str, ...]) -> type[tuple]:
    """Build the outer, predicate-keyed level of the parameter container.

    Only the predicate names matter here -- argument slots live one level down, in
    :func:`_make_inner_types` -- so two alphabets over the same predicates share this class even if
    their signatures differ.

    ``params.has.rgb_0`` / ``params.on.obj_1``: keyed by predicate, then by argument slot, with no
    shared row space, hence no offsets, membership tables or ordering convention. Each predicate
    stores ``(count, arity x dim)``.

    Memoisation is load-bearing. A fresh class per call would make two structurally identical
    parameter pytrees compare unequal by treedef, breaking ``jax.tree.map`` against the
    curriculum's rebuilt ``batched_template`` and across independent env constructions.
    """
    return _make_named_tuple("PredInstParams", predicate_names)


@functools.cache
def _make_inner_types(
    predicate_names: tuple[str, ...],
    slot_names: tuple[tuple[str, ...], ...],
) -> tuple[type[tuple], ...]:
    """The per-predicate argument containers, memoised for the same reason as the outer one."""
    return tuple(
        _make_named_tuple(f"{name.capitalize()}Params", slots)
        for name, slots in zip(predicate_names, slot_names, strict=True)
    )


def _rebuild_named_tuple(
    type_name: str, fields: tuple[str, ...], values: tuple
) -> tuple:
    """Unpickle hook: rebuilds through the memoised factory, so instances arriving in another
    process share one class (and one treedef) with any built there directly."""
    return _make_named_tuple(type_name, fields)(*values)


@functools.cache
def _make_named_tuple(type_name: str, fields: tuple[str, ...]) -> type[tuple]:
    cls = NamedTuple(type_name, [(f, jax.Array) for f in fields])  # type: ignore[misc]
    # A dynamically created class cannot be pickled by reference; instances pickle through the
    # factory instead.
    copyreg.pickle(
        cls, lambda obj: (_rebuild_named_tuple, (type_name, fields, tuple(obj)))
    )
    return cls


def _validate_predicates(predicates: tuple[PredicateSpec, ...]) -> None:
    if not predicates:
        raise ValueError("An alphabet must declare at least one predicate.")

    names = [p.name for p in predicates]
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"Duplicate predicate names in the alphabet: {dupes}.")

    # A slot name is its domain's name, so two domains sharing a name would make slot -> domain
    # ambiguous and silently merge two different meanings.
    by_name: dict[str, Domain] = {}
    for pred in predicates:
        for domain in pred.args:
            other = by_name.setdefault(domain.name, domain)
            if other != domain:
                raise ValueError(
                    f"Two different domains are both named {domain.name!r} ({other} vs {domain}). "
                    "Domain names must be unique across the alphabet -- sharing a name asserts the "
                    "arguments mean the same thing."
                )
        if pred.cap < 1:
            raise ValueError(
                f"Predicate {pred.name!r}: cap must be >= 1, got {pred.cap}. A predicate that can "
                "never hold does not belong in the alphabet."
            )
        if isinstance(pred.supply, int) and pred.supply < 1:
            raise ValueError(
                f"Predicate {pred.name!r}: supply must be >= 1, got {pred.supply}. A predicate the "
                "world can never supply does not belong in the alphabet."
            )


def proposition_name(predicate: str, instance: int) -> str:
    """``('pos', 3) -> '_pos_3_'`` -- the one place the proposition spelling is written.

    Read back by `counts_from_formulas` via `_PROPOSITION_PATTERN`, which lives beside it.
    """
    return f"_{predicate}_{instance}_"


#: The same spelling as a pattern: a leading/trailing-underscore atom whose tail is an instance
#: index. Matched against a raw formula string rather than a parsed one; safe because no other LTL
#: token can take this shape.
_PROPOSITION_PATTERN = re.compile(r"_([A-Za-z][A-Za-z0-9]*)_(\d+)_")


class FixedParams(NamedTuple):
    """The instances of one predicate a task pins, and the values it pins them to.

    Both arrays are the predicate's full instance count long, and the mask is per dimension:
    ``mask[i][d]`` says whether dimension ``d`` of instance ``i`` is pinned and ``values[i][d]``
    what to. A row may be pinned in part -- ``[null, null, 0.025]`` in a config fixes ``z`` and
    leaves ``x``/``y`` to the draw. A pin belongs at the index the task names it by -- ``_pos_3_``
    is instance 3 -- so a shorter representation holding only the pinned rows would force the
    sampler to recover that index from draw order, which it cannot.

    Plain Python tuples rather than arrays: a pin comes from a config, so it is concrete before
    tracing, and staying hashable lets a sampler carry one as a static field.

    Entries the mask does not select are zeros and are never read.
    """

    values: tuple[tuple[float, ...], ...]
    mask: tuple[tuple[bool, ...], ...]

    @property
    def indices(self) -> tuple[int, ...]:
        """Instances with at least one pinned dimension, ascending."""
        return tuple(i for i, dims in enumerate(self.mask) if any(dims))

    @property
    def full_indices(self) -> tuple[int, ...]:
        """Instances pinned in every dimension, ascending."""
        return tuple(i for i, dims in enumerate(self.mask) if all(dims))

    @property
    def partial_indices(self) -> tuple[int, ...]:
        """Instances pinned in some dimensions but not all, ascending."""
        return tuple(
            i for i, dims in enumerate(self.mask) if any(dims) and not all(dims)
        )


def normalize_fixed_params(
    spec: Mapping[str, Mapping[Any, Sequence[float | None]]] | None,
) -> dict[str, dict[int, tuple[float | None, ...]]]:
    """A ``{predicate: {instance: value}}`` config block in its one canonical form.

    A config's instance keys arrive as strings from YAML while an index is an integer, and two
    callers need the converted form: `counts_from_formulas` and `Alphabet.build_fixed`.

    A ``null`` entry in a value leaves that dimension to the draw -- ``[null, null, 0.025]`` pins
    ``z`` alone. A value of nothing but nulls pins nothing and is rejected; remove the entry.

    Nothing here knows about a particular alphabet; that check belongs to whoever has one.
    """
    if not spec:
        return {}
    out: dict[str, dict[int, tuple[float | None, ...]]] = {}
    for name, pins in spec.items():
        if not isinstance(pins, Mapping):
            raise ValueError(
                f"`fixed_params[{name!r}]` must map an instance index to a value, got "
                f"{pins!r}. The index is which instance is pinned -- `{{0: [1.0, 0.0]}}` pins "
                f"{proposition_name(str(name), 0)}."
            )
        by_index: dict[int, tuple[float | None, ...]] = {}
        for raw_index, value in pins.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                raise ValueError(
                    f"`fixed_params[{name!r}]` is keyed by instance index; got key "
                    f"{raw_index!r}, which is not an integer."
                ) from None
            if index < 0:
                raise ValueError(
                    f"`fixed_params[{name!r}]` names instance {index}; an instance index is "
                    "non-negative."
                )
            converted = tuple(None if v is None else float(v) for v in value)
            if converted and all(v is None for v in converted):
                raise ValueError(
                    f"`fixed_params[{name!r}]` pins instance {index} to {list(value)}, which "
                    "is null in every dimension and so pins nothing; remove the entry."
                )
            by_index[index] = converted
        out[str(name)] = by_index
    return out


def counts_from_formulas(
    predicates: Sequence[PredicateSpec],
    formulas: Iterable[str],
    fixed_params: Mapping[str, Mapping[Any, Sequence[float | None]]] | None = None,
) -> dict[str, int]:
    """The smallest counts that admit every proposition ``formulas`` names, and every pin.

    ``max_index + 1`` per predicate type, unioned over the set; a type the formulas never mention
    gets ``0``, which `Alphabet` requires to be present explicitly. Not ``|mentioned|``: a set
    naming ``_pos_0_`` and ``_pos_5_`` yields 6 instances, four of them unnamed distractors,
    because the index in the name is the instance's identity.

    ``fixed_params`` is unioned in on the same rule -- a set may pin a distractor it never refers
    to, and an alphabet sized off the formulas alone would have no instance for it to be.

    Raises:
        ValueError: if a formula or a pin names a proposition of an undeclared predicate. Failing
            here keeps the typo from surfacing downstream as a missing key in an automaton's atom
            map.
    """
    counts = {pred.name: 0 for pred in predicates}
    for formula in formulas:
        for match in _PROPOSITION_PATTERN.finditer(formula):
            name, index = match.group(1), int(match.group(2))
            if name not in counts:
                raise ValueError(
                    f"Formula {formula!r} names proposition {match.group(0)!r}, but "
                    f"{name!r} is not a declared predicate; declared: {sorted(counts)}."
                )
            counts[name] = max(counts[name], index + 1)
    for name, pins in normalize_fixed_params(fixed_params).items():
        if name not in counts:
            raise ValueError(
                f"`fixed_params` pins predicate {name!r}, which is not declared; declared: "
                f"{sorted(counts)}."
            )
        for index in pins:
            counts[name] = max(counts[name], index + 1)
    return counts


def _resolve_counts(
    predicates: tuple[PredicateSpec, ...], counts: Mapping[str, int]
) -> list[int]:
    names = [p.name for p in predicates]
    missing = sorted(set(names) - set(counts))
    extra = sorted(set(counts) - set(names))
    if missing or extra:
        raise ValueError(
            f"`counts` must name exactly the declared predicates {sorted(names)}; "
            f"missing={missing}, unknown={extra}."
        )
    resolved = []
    for pred in predicates:
        n = int(counts[pred.name])
        if n < 0:
            raise ValueError(f"Predicate {pred.name!r}: count must be >= 0, got {n}.")
        resolved.append(n)
    return resolved


def _validate_dependencies(
    dependencies: tuple[PinDependency, ...], names: list[str]
) -> None:
    for dep in dependencies:
        unknown = sorted((set(dep.keys) | set(dep.determined)) - set(names))
        if unknown:
            raise ValueError(
                f"Dependency {dep} names predicates {unknown} that this alphabet does not declare; "
                f"it declares {sorted(names)}."
            )
        if not dep.keys or not dep.determined:
            raise ValueError(
                f"Dependency {dep} must name at least one key and one determined predicate."
            )


@dataclass(frozen=True)
class Alphabet:
    """The predicate instances a task may refer to, and everything derived from them.

    ``predicates`` is a tuple and owns proposition order; ``counts`` is a mapping and owns sizes.
    Nothing leans on dict insertion order. Since the alphabet is a per-predicate count, each
    predicate's propositions are contiguous, so every per-predicate view is a static slice rather
    than a gather.
    """

    predicates: tuple[PredicateSpec, ...]
    counts: tuple[int, ...] = field(default=())
    dependencies: tuple[PinDependency, ...] = field(default=())

    def __init__(
        self,
        predicates: Sequence[PredicateSpec],
        counts: Mapping[str, int],
        dependencies: Sequence[PinDependency] = (),
    ):
        predicates = tuple(predicates)
        dependencies = tuple(dependencies)
        _validate_predicates(predicates)
        resolved = _resolve_counts(predicates, counts)
        _validate_dependencies(dependencies, [p.name for p in predicates])

        object.__setattr__(self, "predicates", predicates)
        object.__setattr__(self, "counts", tuple(resolved))
        object.__setattr__(self, "dependencies", dependencies)

        size = 1
        for pred, n in zip(predicates, resolved, strict=True):
            size *= sum(math.comb(n, k) for k in range(min(pred.cap, n) + 1))
        if size > MAX_ASSIGNMENTS:
            names = [p.name for p in predicates]
            caps = {p.name: p.cap for p in predicates}
            raise ValueError(
                f"This alphabet yields {size} assignments (limit {MAX_ASSIGNMENTS}). Assignment "
                f"count sizes `assignments_array`, the LTL2Action closure table and the min-DNF "
                f"search, so it must stay bounded. Counts={dict(zip(names, resolved, strict=True))}, "
                f"caps={caps}."
            )

    def __hash__(self) -> int:
        """Memoised, because the alphabet is an ``lru_cache`` key in the sampler's inner loop.

        The dataclass-generated hash walks the whole predicate-spec tree on every call. The object
        is immutable, so the value is computed once; equality is untouched.
        """
        return self._hash

    @functools.cached_property
    def _hash(self) -> int:
        return hash((self.predicates, self.counts, self.dependencies))

    # --- derived: propositions -------------------------------------------------------------

    @functools.cached_property
    def propositions(self) -> tuple[str, ...]:
        """``('_has_0_', ..., '_has_3_', '_xy_0_', ...)`` in predicate declaration order.

        One uniform ``_<predicate>_<n>_`` form, so name -> predicate is a single rule. There is no
        singleton spelling for a predicate with one instance.
        """
        return tuple(
            proposition_name(pred.name, i)
            for pred, n in zip(self.predicates, self.counts, strict=True)
            for i in range(n)
        )

    @property
    def num_propositions(self) -> int:
        return sum(self.counts)

    @functools.cached_property
    def _offsets(self) -> tuple[int, ...]:
        out, acc = [], 0
        for n in self.counts:
            out.append(acc)
            acc += n
        return tuple(out)

    def index_of(self, predicate: str) -> int:
        for i, pred in enumerate(self.predicates):
            if pred.name == predicate:
                return i
        raise KeyError(
            f"Unknown predicate {predicate!r}; the alphabet declares "
            f"{[p.name for p in self.predicates]}."
        )

    def spec(self, predicate: str) -> PredicateSpec:
        return self.predicates[self.index_of(predicate)]

    def count(self, predicate: str) -> int:
        return self.counts[self.index_of(predicate)]

    @functools.cached_property
    def counts_by_name(self) -> dict[str, int]:
        """``counts`` keyed by predicate name -- the form it was declared in.

        ``counts`` itself is a tuple, aligned with ``predicates``, which owns the order. This is
        the shape a config, a curriculum manifest or an error message wants.
        """
        return {
            pred.name: n for pred, n in zip(self.predicates, self.counts, strict=True)
        }

    @functools.cached_property
    def domains(self) -> dict[str, "Domain"]:
        """The alphabet's distinct argument domains, keyed by name, in declaration order.

        Distinct by name: `_validate_predicates` has established that one name means one domain,
        so a domain shared between two predicates appears once. A domain name is therefore the
        right key for anything configured per-space -- a dataset, a bin width -- where a predicate
        name would describe the same space twice.
        """
        out: dict[str, Domain] = {}
        for pred in self.predicates:
            for domain in pred.args:
                out.setdefault(domain.name, domain)
        return out

    def with_datasets(
        self, datasets: Mapping[str, Sequence[Callable] | None]
    ) -> "Alphabet":
        """This alphabet with a finite dataset attached to each named domain.

        ``datasets`` maps a domain name to a pipeline of generators, or to ``None`` for "draw from
        the whole domain". Each generator is a callable ``(domain, values) -> values``; the first
        receives ``None`` and produces a set, later ones filter it. `platoltl.environments.datasets`
        supplies the ones the configs name, but a generator is any callable, so adding one is a
        config line rather than a change here.

        The mapping must name exactly the alphabet's domains. Omitting one would silently mean
        "continuous", which is a real configuration and so must be written (``null``); an unknown
        name is an error rather than an ignored key, which is how a stale config survives a
        renamed domain.

        The keys are domain names, not predicate names, so one restriction cannot cover two
        domains that a predicate happens to share.

        Returns a new alphabet; the environment's own is untouched, because training and
        evaluation attach different datasets to the same environment.
        """
        domains = self.domains
        missing = sorted(set(domains) - set(datasets))
        extra = sorted(set(datasets) - set(domains))
        if missing or extra:
            raise ValueError(
                f"`datasets` must name exactly this alphabet's domains {sorted(domains)}; "
                f"missing {missing}, unknown {extra}. Write `null` for a domain that is drawn "
                "from continuously -- an omitted domain would be the same thing silently."
            )
        restricted: dict[str, Domain] = {}
        for name, domain in domains.items():
            stages = datasets[name]
            if stages is None:
                restricted[name] = domain
                continue
            stages = list(stages)
            if not stages:
                raise ValueError(
                    f"Domain {name!r}: empty generator pipeline. Write `null` to draw from the "
                    "whole domain; an empty list would otherwise be an empty dataset."
                )
            values = None
            for stage in stages:
                values = stage(domain, values)
            restricted[name] = domain.with_dataset(values)

        predicates = tuple(
            pred._replace(args=tuple(restricted[d.name] for d in pred.args))
            for pred in self.predicates
        )
        return Alphabet(predicates, self.counts_by_name, self.dependencies)

    def prop_slice(self, predicate: str) -> slice:
        """The contiguous proposition-index range owned by ``predicate``."""
        i = self.index_of(predicate)
        start = self._offsets[i]
        return slice(start, start + self.counts[i])

    def propositions_for(self, predicate: str) -> tuple[str, ...]:
        return self.propositions[self.prop_slice(predicate)]

    @functools.cached_property
    def _instance_index(self) -> dict[str, int]:
        return {
            prop: i
            for pred in self.predicates
            for i, prop in enumerate(self.propositions_for(pred.name))
        }

    def instance_index(self, proposition: str) -> int:
        """Position of ``proposition`` among its OWN predicate's instances.

        ``_loc_3_ -> 3`` regardless of how many ``rad`` propositions precede it. Lives here with
        every other layout fact so no caller reconstructs the offset from ``prop_slice``.
        """
        try:
            return self._instance_index[proposition]
        except KeyError:
            raise KeyError(
                f"{proposition!r} is not a proposition of this alphabet; it has "
                f"{list(self.propositions)}."
            ) from None

    @functools.cached_property
    def predicate_of_proposition(self) -> tuple[int, ...]:
        """Predicate index of each proposition: ``(0, 0, 0, 1, 1)`` for counts ``(3, 2)``.

        The key anything normalised per predicate TYPE indexes by -- reward shaping's robustness
        scale, say. Derived from ``counts``, so a predicate whose count changes cannot leave a
        second copy of this layout behind.
        """
        return tuple(i for i, n in enumerate(self.counts) for _ in range(n))

    @functools.cached_property
    def persistent_of_proposition(self) -> tuple[bool, ...]:
        """``PredicateSpec.persistent`` broadcast to each proposition of that predicate.

        Persistence is declared per predicate TYPE, but reward shaping asks the question per
        LITERAL -- a clause names ``_has_0_``, not ``has`` -- so the flag is laid out over the same
        vocabulary as ``predicate_of_proposition`` and read with the same index. Derived rather
        than stored, so a predicate whose count changes cannot leave a stale copy behind.

        All-``False`` for every alphabet that declares nothing, which is what leaves the gated
        conjunction inert by default.
        """
        return tuple(
            pred.persistent
            for pred, n in zip(self.predicates, self.counts, strict=True)
            for _ in range(n)
        )

    # --- validation against a world ---------------------------------------------------------

    def validate_supply(self, env_params) -> None:
        """Check every *real* predicate's count against what the world can supply.

        Called by ``Environment.__init__``: the bound is a joint property of the alphabet (which
        asks) and the environment parameters (which answer), so neither object can check it alone.
        Predicates with ``supply=None`` are artificial and unbounded, so they are skipped.

        The failure this prevents is silent -- an alphabet declaring ``_at_5_`` against four zone
        colours yields a proposition nothing can satisfy, so tasks mentioning it score zero
        without crashing.
        """
        for pred, n in zip(self.predicates, self.counts, strict=True):
            if pred.supply is None:
                continue
            if isinstance(pred.supply, int):
                limit, source = pred.supply, "a fixed supply"
            else:
                if not hasattr(env_params, pred.supply):
                    raise ValueError(
                        f"Predicate {pred.name!r} declares supply={pred.supply!r}, but the "
                        f"environment parameters have no such field. The name must match an "
                        f"environment parameter exactly."
                    )
                limit = int(getattr(env_params, pred.supply))
                source = f"env param {pred.supply}={limit}"
            if n > limit:
                raise ValueError(
                    f"Predicate {pred.name!r}: the alphabet asks for {n} instances but the world "
                    f"supplies at most {limit} ({source}). The extra instances would name objects "
                    f"that do not exist, so any task mentioning them would be unsatisfiable. "
                    f"Reduce the count, or configure the environment to supply more."
                )

    # --- derived: assignments --------------------------------------------------------------

    @functools.cached_property
    def assignments(self) -> tuple[Assignment, ...]:
        """Every set of propositions that may hold simultaneously.

        The free product of each predicate's capacity-bounded subsets::

            A = product over p of  sum over k in 0..min(cap_p, n_p) of  C(n_p, k)

        Soundness is asymmetric. Too broad is only costly (a more verbose min-DNF, bigger graph
        buffers); too narrow is unsound, because ``map_assignment_to_index`` is an ``argmax`` over
        exact row matches, so an omitted assignment maps to index 0 with no error. When in doubt,
        over-approximate.

        This is the semantic universe -- the union over all worlds, which is what the automaton
        needs. Refinements holding only within a single sampled world are a per-world concern; see
        :attr:`world_bits`.

        Returned as a tuple so it can be passed straight to the ``lru_cache``-d
        :func:`compute_sat` without every caller re-wrapping it.
        """
        per_pred: list[list[frozenset[str]]] = []
        for pred, n in zip(self.predicates, self.counts, strict=True):
            props = self.propositions_for(pred.name)
            subsets = [
                frozenset(combo)
                for k in range(min(pred.cap, n) + 1)
                for combo in itertools.combinations(props, k)
            ]
            per_pred.append(subsets)
        out: list[Assignment] = []
        for combo in itertools.product(*per_pred):
            merged: frozenset[str] = frozenset()
            for part in combo:
                merged |= part
            out.append(Assignment(merged))
        return tuple(out)

    # --- derived: satisfying sets -----------------------------------------------------------

    @functools.cached_property
    def _declared_sat(self) -> dict["BooleanNode", frozenset[Assignment]]:
        """Permanent :meth:`sat` results for the formulas :meth:`declare_formulas` was given."""
        return {}

    @functools.cached_property
    def _declared_rows(self) -> dict[frozenset[Assignment], frozenset[int]]:
        """Permanent :meth:`sat_rows` results for those same formulas' satisfying sets."""
        return {}

    def declare_formulas(self, formulas: "Sequence[BooleanNode]") -> None:
        """Memoise :meth:`sat` and :meth:`sat_rows` permanently for a known vocabulary.

        These memos serve two key populations with opposite lifetimes: a declared, finite
        vocabulary that is rescanned in its entirety, and coupled-draw nodes built fresh per
        sample. A single LRU serves both badly -- the ephemeral population evicts the stable one,
        and since the stable one is rescanned end to end, every lookup then misses. Sizing comes
        from the vocabulary instead.

        Idempotent and additive across calls: one :class:`Alphabet` is shared by every stage of a
        curriculum, so the declared set accumulates to the union of their vocabularies. Eager
        rather than lazy because ``_filter_groups`` touches the whole vocabulary on the first
        sample anyway.
        """
        # The plain forms, not the LRU ones: pushing a whole vocabulary through the ephemeral
        # tier would evict across the very cache that exists for the coupled nodes.
        for formula in formulas:
            if formula in self._declared_sat:
                continue
            models = self._compute_sat(formula)
            self._declared_sat[formula] = models
            if models not in self._declared_rows:
                self._declared_rows[models] = self._compute_sat_rows(models)

    def sat(self, formula: "BooleanNode") -> frozenset[Assignment]:
        """The assignments in this alphabet's universe satisfying ``formula``.

        Prefer this over calling :func:`compute_sat` directly: it supplies the universe, so a
        caller cannot derive against the wrong one.

        Two-tier: a permanent dict for the declared vocabulary (see :meth:`declare_formulas`) and a
        small LRU behind it for everything undeclared -- chiefly the coupled-draw nodes, which are
        fresh objects per sample and would grow the dict without bound. The LRU only has to cover
        locality within a sample.
        """
        models = self._declared_sat.get(formula)
        return self._sat_lru(formula) if models is None else models

    def _compute_sat(self, formula: "BooleanNode") -> frozenset[Assignment]:
        """:meth:`sat` with no memoisation at all."""
        from platoltl.ltl.logic.utils import compute_sat

        return compute_sat(formula, self.assignments)

    # Keyed on the alphabet as well as the formula because it is an unbound function shared by
    # every instance. :class:`Node` hashes by identity, so this tier only ever holds the ephemeral
    # population; the declared one is a plain dict above.
    @functools.lru_cache(maxsize=1024)  # noqa: B019
    def _sat_lru(self, formula: "BooleanNode") -> frozenset[Assignment]:
        """:meth:`sat` for a formula that was never declared.

        Keyed on the alphabet, not on its assignment tuple: hashing that tuple costs one hash per
        assignment per lookup, which outweighs the sat computation being cached. :meth:`__hash__`
        is memoised for the same reason.
        """
        return self._compute_sat(formula)

    def sat_rows(self, assignments: frozenset[Assignment]) -> frozenset[int]:
        """The rows of ``assignments`` in this alphabet's enumeration.

        Cached on the satisfying set, so hashing each :class:`Assignment` and looking up its row
        happens once per distinct set rather than once per candidate step.

        Two-tier for the same reason as :meth:`sat`; these keys are :meth:`sat`'s values, so they
        inherit its populations.
        """
        rows = self._declared_rows.get(assignments)
        return self._sat_rows_lru(assignments) if rows is None else rows

    @functools.lru_cache(maxsize=1024)  # noqa: B019
    def _sat_rows_lru(self, assignments: frozenset[Assignment]) -> frozenset[int]:
        """:meth:`sat_rows` for a set that no declared formula produced."""
        return self._compute_sat_rows(assignments)

    def _compute_sat_rows(self, assignments: frozenset[Assignment]) -> frozenset[int]:
        """:meth:`sat_rows` with no memoisation at all."""
        return frozenset(self.assignment_index(a) for a in assignments)

    @functools.cached_property
    def _assignment_index(self) -> dict[Assignment, int]:
        return {a: i for i, a in enumerate(self.assignments)}

    def assignment_index(self, assignment: Assignment) -> int:
        """Row of ``assignment`` in :attr:`assignments`, and hence in every derived table.

        Tables keyed this way (:attr:`assignment_constraints`) are indexed by position, so a caller
        holding an :class:`Assignment` needs the inverse enumeration. Raises on a miss rather than
        defaulting to 0, which would be the silent aliasing :attr:`assignments` warns about.
        """
        try:
            return self._assignment_index[assignment]
        except KeyError:
            raise KeyError(
                f"{set(assignment.true_propositions)} is not an assignment of this alphabet, "
                f"which has {len(self.assignments)} over {list(self.propositions)}."
            ) from None

    # --- derived: world types ---------------------------------------------------------------

    @functools.cached_property
    def world_bits(self) -> tuple[tuple[str, str], ...]:
        """The world-type bit layout: one bit per (key proposition, determined proposition) pair.

        A world type records the facts a sampled world fixes that the semantic universe leaves
        open. :class:`PinDependency` says fixing the ``keys`` propositions' truth fixes the
        ``determined`` ones', so the open facts are "given ``loc_3`` holds, does ``rad_0``?" -- one
        boolean per pair. The type is that bit vector, never an enumeration over ``2 ** num_bits``
        type identities.

        Obtain a bit's position only from :meth:`world_bit_index`; a caller must not recompute
        ``i * num_determined + j``.

        Degenerate counts need no special case: a bit is a pair, so if either side has zero
        instances the product is empty and every downstream operation is the empty one.
        """
        return tuple(
            (key_prop, det_prop)
            for dep in self.dependencies
            for key_pred in dep.keys
            for key_prop in self.propositions_for(key_pred)
            for det_pred in dep.determined
            for det_prop in self.propositions_for(det_pred)
        )

    @functools.cached_property
    def num_world_bits(self) -> int:
        """Width of the world-type vector. ``0`` when nothing is pinned (six of seven envs)."""
        return len(self.world_bits)

    @functools.cached_property
    def _world_bit_index(self) -> dict[tuple[str, str], int]:
        return {pair: i for i, pair in enumerate(self.world_bits)}

    def world_bit_index(self, key_prop: str, determined_prop: str) -> int:
        """Position of the ``(key, determined)`` bit in the world-type vector."""
        try:
            return self._world_bit_index[(key_prop, determined_prop)]
        except KeyError:
            raise KeyError(
                f"{(key_prop, determined_prop)} is not a world-type bit of this alphabet; it has "
                f"{self.num_world_bits} bits over {list(self.world_bits)}."
            ) from None

    @functools.cached_property
    def assignment_constraints(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-assignment world-type subcube, as ``(care, val)`` of shape ``(A, num_world_bits)``.

        Assignments are complete valuations (they are the automaton's letters), so an assignment
        containing ``loc_3`` pins the ``(loc_3, rad_0)`` bit to whether it also contains ``rad_0``;
        an assignment without ``loc_3`` says nothing about that bit.

        ``care[a, b]`` -- does assignment ``a`` constrain bit ``b``; ``val[a, b]`` -- to what.
        Together they name an axis-aligned subcube of the type space. The algebra is closed under
        conjunction (``care |``, ``val |``), and runs unconditionally for every environment: with no
        dependencies the arrays are ``(A, 0)``, ``care.any()`` is ``False``, and nothing is rejected.

        Disjunction is not closed -- a union of subcubes is not a subcube -- so a caller combining
        alternatives must commit to one witness assignment rather than intersecting the constraints
        they agree on. Joining over-approximates, admitting a formula that is unsatisfiable in a
        type it then permits you to draw.

        NumPy, not JAX: this is static layout computed at construction, and a class-level ``jnp``
        array would force a device transfer (with preallocation on, the whole memory slab) the
        moment an alphabet is built. Convert at the use site.
        """
        care = np.zeros((len(self.assignments), self.num_world_bits), dtype=bool)
        val = np.zeros_like(care)
        for a, assignment in enumerate(self.assignments):
            true_props = assignment.true_propositions
            for b, (key_prop, det_prop) in enumerate(self.world_bits):
                if key_prop in true_props:
                    care[a, b] = True
                    val[a, b] = det_prop in true_props
        return care, val

    # --- derived: parameter storage --------------------------------------------------------

    @functools.cached_property
    def params_type(self) -> type[tuple]:
        """The predicate-keyed parameter container class for this alphabet."""
        return _make_params_type(self._type_key[0])

    @functools.cached_property
    def _type_key(self) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]:
        return (
            tuple(p.name for p in self.predicates),
            tuple(p.slot_names for p in self.predicates),
        )

    @functools.cached_property
    def arg_types(self) -> tuple[type[tuple], ...]:
        """The per-predicate argument containers, parallel to ``predicates``."""
        return _make_inner_types(self._type_key[0], self._type_key[1])

    def build_params(self, **by_predicate: Mapping[str, jax.Array] | tuple) -> tuple:
        """Assemble a parameter container from per-predicate blocks.

        ``alphabet.build_params(has={"rgb_0": rgbs}, xy={"pos_0": centers})``. Shapes are checked
        against ``(count, domain.dim)`` so a transposed or mis-sized block fails at construction
        rather than surviving into a silently-wrong embedding.
        """
        outer = self.params_type
        blocks = []
        for pred, n in zip(self.predicates, self.counts, strict=True):
            if pred.name not in by_predicate:
                raise ValueError(
                    f"Missing parameters for predicate {pred.name!r}; expected blocks for "
                    f"{[p.name for p in self.predicates]}."
                )
            given = by_predicate[pred.name]
            inner_cls = self.arg_types[self.index_of(pred.name)]
            if isinstance(given, Mapping):
                unknown = sorted(set(given) - set(pred.slot_names))
                if unknown:
                    raise ValueError(
                        f"Predicate {pred.name!r} has slots {list(pred.slot_names)}; got unknown "
                        f"{unknown}."
                    )
                values = [given[slot] for slot in pred.slot_names]
            else:
                values = list(given)
            if len(values) != pred.arity:
                raise ValueError(
                    f"Predicate {pred.name!r} has arity {pred.arity}; got {len(values)} blocks."
                )
            for slot, domain, value in zip(
                pred.slot_names, pred.args, values, strict=True
            ):
                expected = (n, domain.dim)
                if tuple(jnp.shape(value)) != expected:
                    raise ValueError(
                        f"{pred.name}.{slot}: expected shape {expected} "
                        f"(count x {domain.name}.dim), got {tuple(jnp.shape(value))}."
                    )
            blocks.append(inner_cls(*values))
        return outer(*blocks)

    def build_fixed(
        self, spec: Mapping[str, Mapping[Any, Sequence[float | None]]] | None
    ) -> dict[str, FixedParams]:
        """`build_params`' counterpart for pins: a config block checked against this alphabet.

        ``alphabet.build_fixed({"pos": {0: [1.0, 0.0]}})`` -> ``{"pos": FixedParams(...)}``, with
        `values` and `mask` this alphabet's ``count("pos")`` long. A ``null`` in a value leaves
        that dimension free, so ``{0: [null, null, 0.025]}`` pins instance 0's ``z`` alone. Only
        the predicates the spec mentions appear in the result; a predicate with no pin is a fully
        free draw.

        The checks here are ones a sampler cannot make: it runs under `jit`, where a mistyped
        predicate or an out-of-range instance surfaces as a shape error or as a pin landing
        silently elsewhere.

        What a pin may be is not checked here: `param_sampling._check_fixed` tests it against the
        domain's extent and its dataset, at the draw, where a dataset has been attached. A pin
        outside a domain's ``margin`` is allowed -- the margin shapes a draw, and only
        ``low``/``high`` bound a task.

        Raises:
            ValueError: if the spec names an undeclared predicate, an instance this alphabet does
                not have, or a value of the wrong width.
        """
        out: dict[str, FixedParams] = {}
        for name, pins in normalize_fixed_params(spec).items():
            if name not in self.counts_by_name:
                raise ValueError(
                    f"`fixed_params` pins predicate {name!r}, which is not declared; declared: "
                    f"{sorted(self.counts_by_name)}."
                )
            pred = self.spec(name)
            if pred.arity != 1:
                raise ValueError(
                    f"`fixed_params` pins {name!r}, which has arity {pred.arity}. A pin states one "
                    f"value per instance, so it can only name a unary predicate; {name!r} would "
                    f"need one per slot ({list(pred.slot_names)})."
                )
            count = self.count(name)
            dim = pred.args[0].dim
            values = [(0.0,) * dim] * count
            mask = [(False,) * dim] * count
            for index, value in sorted(pins.items()):
                if index >= count:
                    raise ValueError(
                        f"`fixed_params` pins {proposition_name(name, index)}, but this alphabet "
                        f"has {count} {name!r} instance(s). Either the alphabet is sized from "
                        "`env.alphabet_counts` (`eval.alphabet=declared`) and does not declare "
                        "enough, or the pin names an instance nothing refers to."
                    )
                if len(value) != dim:
                    raise ValueError(
                        f"`fixed_params` pins {proposition_name(name, index)} to {list(value)}, "
                        f"which has {len(value)} value(s); domain {pred.args[0].name!r} has "
                        f"dim {dim}."
                    )
                values[index] = tuple(0.0 if v is None else v for v in value)
                mask[index] = tuple(v is not None for v in value)
            out[name] = FixedParams(values=tuple(values), mask=tuple(mask))
        return out

    def normalize(self, params: tuple) -> tuple:
        """Map every argument block through its domain's normaliser, preserving structure."""
        outer = self.params_type
        blocks = []
        for i, pred in enumerate(self.predicates):
            inner_cls = self.arg_types[i]
            block = params[i]
            blocks.append(
                inner_cls(
                    *[
                        domain.normalize(value)
                        for domain, value in zip(pred.args, block, strict=True)
                    ]
                )
            )
        return outer(*blocks)

    # --- derived: the one packed view ------------------------------------------------------

    def flatten_params(self, params: tuple) -> jax.Array:
        """Pack every argument block, ravelled and concatenated, into ``(flat_param_size,)``.

        This is the privileged observation's layout, and it is defined here only: an environment's
        ``_compute_obs`` and its renderer must both go through this pair rather than concatenating
        and slicing by hand. ``unflatten_params`` is the exact inverse.
        """
        return jnp.concatenate([value.ravel() for block in params for value in block])

    def unflatten_params(self, flat: jax.Array) -> tuple:
        """Inverse of ``flatten_params``: split a packed vector back into predicate-keyed blocks.

        Renderers need this because a privileged observation carries the packed vector rather than
        the pytree. Deriving the split from the vector's length is not possible in general -- it
        would assume the per-predicate counts are equal, which the declaration does not require.
        """
        if flat.shape[-1:] != (self.flat_param_size,):
            raise ValueError(
                f"expected a packed vector of width {self.flat_param_size}, got shape {flat.shape}"
            )
        blocks = []
        acc = 0
        for i, (pred, n) in enumerate(zip(self.predicates, self.counts, strict=True)):
            values = []
            for domain in pred.args:
                size = n * domain.dim
                values.append(flat[acc : acc + size].reshape(n, domain.dim))
                acc += size
            blocks.append(self.arg_types[i](*values))
        return self.params_type(*blocks)

    # --- derived: the one padded view ------------------------------------------------------

    @functools.cached_property
    def dense_columns(self) -> dict[str, tuple[int, int]]:
        """``slot name -> (start, stop)`` in the flat ``total_param_dim`` view.

        One column block per distinct slot name, in first-appearance order (predicate declaration
        order, then argument order). Predicates that do not use a slot read as zeros there.

        Because a slot is named ``<domain>_<k>``, the merge key is (domain, index): the k-th
        argument drawn from a given domain occupies one block whichever predicate wrote it, so
        ``holding.obj_0`` reuses ``on.obj_0``'s columns instead of claiming its own.

        Sharing a column does not imply sharing a role: ``on(a, b)`` and ``under(b, a)`` put
        semantically opposite objects in ``obj_0``. Acceptable here and only here -- this is a lossy
        padded encoding for the flat-concat baselines and the renderers, and storage stays
        predicate-keyed -- but it is weaker than ``Domain``'s guarantee that sharing a domain
        asserts the arguments mean the same thing.
        """
        out: dict[str, tuple[int, int]] = {}
        acc = 0
        for pred in self.predicates:
            for slot, domain in zip(pred.slot_names, pred.args, strict=True):
                if slot not in out:
                    out[slot] = (acc, acc + domain.dim)
                    acc += domain.dim
        return out

    @property
    def total_param_dim(self) -> int:
        return sum(stop - start for start, stop in self.dense_columns.values())

    @property
    def flat_param_size(self) -> int:
        """Length of the privileged observation: every block, ravelled, concatenated.

        Not ``num_propositions * total_param_dim``, which is the padded dense view. An
        environment's ``Box`` shape must come from here so it cannot drift from what its
        ``_compute_obs`` builds.
        """
        return sum(
            n * sum(domain.dim for domain in pred.args)
            for pred, n in zip(self.predicates, self.counts, strict=True)
        )

    def to_dense(self, params: tuple) -> jax.Array:
        """``(num_propositions, total_param_dim)``, zero-padded.

        The only place padding is materialised. It exists for the flat-concat baselines (which
        ravel the whole array and so need a fixed width) and for the renderers; nothing in the plato
        path uses it. A derived view, not a storage convention.
        """
        width = self.total_param_dim
        rows = []
        for i, (pred, n) in enumerate(zip(self.predicates, self.counts, strict=True)):
            block = jnp.zeros((n, width))
            for slot, value in zip(pred.slot_names, params[i], strict=True):
                start, stop = self.dense_columns[slot]
                block = block.at[:, start:stop].set(value)
            rows.append(block)
        return jnp.concatenate(rows, axis=0)
