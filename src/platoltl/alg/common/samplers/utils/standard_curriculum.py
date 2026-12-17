"""The standard (universal) Boolean curriculum, shared by every predicate-instance env.

One 7-stage ladder serves all environments and both Boolean backbones. What used to be
six bespoke per-env curriculum designs is now one design plus a small per-env
:class:`CurriculumSpec` — arities, weights, hold lengths — so an environment declares
*data*, never sampling code.

The ladder adds exactly one thing per rung, and stage indices are stable across
environments (a stage that collapses into a copy of its predecessor is still emitted, so
``stages_to_include``, precompute paths and checkpoints keep one meaning everywhere):

===== =============== ======= ======== ====== ============ ==========
stage adds            depth   reach    avoid  ``avoid_prob`` threshold
===== =============== ======= ======== ====== ============ ==========
1     reach, narrow   1       props    —      0            0.95
2     reach, wide     1       V_RA     —      0            0.95
3     avoid, narrow   1       V_RA     V_AN   0.5          0.95
4     avoid, wide     1       V_RA     V_AW   0.7          0.95
5     depth           (1, 2)  V_RA     V_AW   0.7          0.95
6     reach-stay      (1, 2)  V_RA/V_RS V_AW/V_AN 0.7/0.2  0.95
7     final           (1, 2)  V_RA/V_RS V_AW/V_AW 0.7/0.5  terminal
===== =============== ======= ======== ====== ============ ==========

Design rules that are load-bearing rather than incidental:

* ``avoid_prob`` never reaches 1.0 (0.7 is the ceiling). Every stage keeps a
  no-avoid share so a bare ``F a`` — the commonest eval shape there is — stays in
  distribution instead of becoming a formula the policy has not seen since stage 2.
* Avoids come before depth. Depth multiplies whatever a single step already does, so
  a chain of steps the policy cannot individually solve teaches nothing.
* Depth is introduced as ``(1, 2)``, never pure 2, so the depth-1 competence built
  over stages 1-4 keeps being rehearsed rather than going stale.
* Reach-stay appears in every environment. ``FG``-shaped eval formulas are a large
  fraction of hold steps in the infinite formula sets, and an environment whose
  curriculum has no reach-stay stage is training for a distribution it is not evaluated
  on.
* Persistent safety (``G !p``) is absent, left to compositional
  generalisation from the per-step avoids.

``reach_avoid_only`` drops stages 6 and 7, ending the ladder at stage 5, which becomes
terminal and takes the final stage's ``final_samples_factor`` sample count. It suits an
environment not evaluated on persistence: recurrence (``GF``) is already covered, each
visit being one reach-avoid step, and it is ``FG`` that needs the hold the reach-stay
stages train. Stages 1-5 keep their indices, so ``stages_to_include`` still means one
thing; stage 5's sample count does not, so a reach-avoid-only curriculum needs its own
``path`` rather than sharing the standard one's bank.

The vocabularies are eight groups drawn from one :class:`FormulaCache`, with per-slot
weights (see :data:`REACH_GROUP_WEIGHTS` / :data:`AVOID_GROUP_WEIGHTS`):

* ``V_RA`` — reach-avoid reach: ``props``, ``conj2``, ``conj3``, ``mixed2``, ``mixed3``
  (+ ``disj_pure``, ``disj_mixed`` for graph backbones only).
* ``V_RS`` — reach-stay reach: ``props``, ``conj2``, ``conj3``, ``mixed2``, ``nots``
  (+ ``disj_pure`` for graph backbones). ``nots`` is reach-stay-only: ``F ¬p`` is
  trivially true at reset, while ``FG ¬p`` is a real task. ``disj_mixed`` is excluded
  because the min-DNF complement of a disjunction-of-conjunctions is what sets the graph
  buffer width, and admitting it roughly doubles every stage's buffers.
* ``V_AN`` / ``V_AW`` — narrow / wide avoids: ``props``, ``conj2``
  (+ ``disj_pure``, ``disj_mixed`` when wide). Avoids are defined on *constraint
  strength*, not on symmetry with the reach vocabulary: a long conjunction is a weak
  avoid (rarely true, so rarely binding), whereas a disjunction is a strong one.

Disjunctive reaches are graph-only — StructLTL's ``preprocess_formulas`` splits a
disjunctive reach into separate single-clause sequences, so it never sees one at eval —
while disjunctive avoids are shared by both backbones.

Stages 5-7 mix reach *shape* at the sequence level, because eval formulas are
shape-homogeneous far more often than independent per-step draws would produce:

* ``coupled-F`` / ``coupled-U`` — :class:`OrderedVisitCoupling` chains reproducing the
  two eval LDBA families for ordered single-prop targets. Only present where the
  environment's assignments make cross-proposition conjunctions satisfiable (derived from
  the cache, never declared).
* ``homogeneous`` — one reach group drawn per *sequence*, so a chain is all bare props,
  or all conjunctions, …
* ``hetero`` — the legacy independent per-step draw.
* ``set-down`` — optional, StructLTL-only (:class:`SetDownSpec`): reach ``h ∧ a``, then
  make ``h`` false at ``a``, staying in ``a`` unless the spec is non-strict. Present only
  where the spec declares it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.boolean_graph_samplers import (
    GraphBooleanReachAvoidSampler,
    GraphBooleanReachStaySampler,
    reach_avoid_buffer_sizes,
    reach_stay_buffer_sizes,
)
from platoltl.alg.common.samplers.boolean_reach_avoid_base import (
    OrderedVisitCoupling,
    VocabGroup,
)
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculum,
    PredInstMultiRandomStage,
    PredInstPrecomputedStage,
    PredInstRandomCurriculumStage,
)
from platoltl.alg.common.samplers.utils import curriculum_manifest
from platoltl.alg.common.samplers.utils.formula_cache import FormulaCache
from platoltl.alg.common.samplers.utils.graph_sizing import combine_side_sizes
from platoltl.alg.common.samplers.utils.predicate_types import (
    predicate_type,
    proposition_types,
    spread_over_instances,
    type_weight_fn,
    validate_type_weights,
)
from platoltl.alg.struct_ltl.samplers.boolean_samplers import (
    BooleanReachAvoidSampler,
    BooleanReachStaySampler,
    BooleanSetDownSampler,
)
from platoltl.environments.predicates import Alphabet
from platoltl.ltl.logic.boolean_parser import VarNode

__all__ = ["CurriculumSpec", "SetDownSpec", "stage_configs", "build_curriculum"]

# Per-slot group weights. conj2/disj_* differ between the slots on purpose: a
# conjunction is a strong reach but a weak avoid, and a disjunction the reverse.
REACH_GROUP_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "props": 1.0,
        "conj2": 1.0,
        "conj3": 0.5,
        "mixed2": 1.0,
        "mixed3": 0.3,
        "nots": 0.5,
        "disj_pure": 0.7,
        "disj_mixed": 0.3,
    }
)
AVOID_GROUP_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "props": 1.0,
        "conj2": 0.3,
        "disj_pure": 1.0,
        "disj_mixed": 0.15,
    }
)

# Which groups populate each vocabulary slot, and which of those are graph-only.
_V_RA = ("props", "conj2", "conj3", "mixed2", "mixed3")
_V_RA_GRAPH = ("disj_pure", "disj_mixed")
_V_RS = ("props", "conj2", "conj3", "mixed2", "nots")
_V_RS_GRAPH = ("disj_pure",)
_V_AN = ("props", "conj2")
_V_AW = ("props", "conj2", "disj_pure", "disj_mixed")

_NUM_STAGES = 7
_DEFAULT_TEST_NUM_SAMPLES = 32


@dataclass(frozen=True)
class SetDownSpec:
    """A stages 5-7 branch that ends a hold in place: reach ``h ∧ a``, then ``a ∧ ¬h`` under ``¬a``.

    ``released`` and ``anchor`` are predicate types; the branch draws the ``conj2`` formulas
    pairing one proposition of each under the reach type weights, and takes ``share`` of the
    stage's reach-avoid shape mix, scaling the other branches down proportionally.
    ``strict=False`` drops the step-2 ``¬a`` avoid, so leaving ``a`` before the release is not
    a violation.
    """

    released: str
    anchor: str
    share: float
    strict: bool = True

    def __post_init__(self):
        if not 0.0 < self.share < 1.0:
            raise ValueError(f"set-down share must be in (0, 1); got {self.share}")
        if self.released == self.anchor:
            raise ValueError("set-down released and anchor types must differ")


@dataclass(frozen=True)
class CurriculumSpec:
    """The per-environment knobs of the standard curriculum. Everything else is fixed.

    ``reach_type_weights`` / ``avoid_type_weights`` bias sampling by *predicate type*
    (see :mod:`platoltl.alg.common.samplers.utils.predicate_types`). An entry is the share
    that type receives, spread over its instances, so the numbers mean the same thing
    whatever counts the alphabet declares. Left as ``None`` they materialise to all-1.0
    over the environment's types, so the weighted sampling path is the only path — there
    is no unweighted branch to diverge from.

    ``thresholds`` has one entry per non-terminal stage; stage 7 is always terminal.
    """

    conj_length: int = 3
    disj_pure_length: int = 4
    disj_mixed_length: int = 2
    disj_operand_cap: int | None = None
    # Sized against the avoids a stage draws from the group, not against how many exist: the
    # avoid filter rescans the whole vocabulary per avoided step, and the group grows
    # superlinearly in proposition count.
    disj_mixed_cap: int | None = 2_000

    max_length: int = 3
    max_depth: int = 2

    reach_type_weights: Mapping[str, float] | None = None
    avoid_type_weights: Mapping[str, float] | None = None
    reach_group_weights: Mapping[str, float] = REACH_GROUP_WEIGHTS
    avoid_group_weights: Mapping[str, float] = AVOID_GROUP_WEIGHTS

    thresholds: tuple[float, ...] = (0.95,) * 6
    base_samples: int = int(1e3)
    final_samples_factor: int = 10

    avoid_prob_narrow: float = 0.5
    avoid_prob_wide: float = 0.7

    # Reach-stay: hold length and stage share at stages 6 and 7, and the initial-avoid
    # probability of the reach-stay branch there.
    num_stay: tuple[int, int] = (30, 60)
    stay_share: tuple[float, float] = (0.6, 0.2)
    stay_avoid_prob: tuple[float, float] = (0.2, 0.5)

    # Sequence-level shape mix at stages 5-7. ``coupled_share`` is split evenly between
    # the F and U families; ``homogeneous_share`` is the homogeneous branch's share of
    # whatever mass the coupled branches leave.
    coupled_share: float = 0.30
    homogeneous_share: float = 0.50

    # StructLTL only.
    set_down: SetDownSpec | None = None

    def __post_init__(self):
        if len(self.thresholds) != _NUM_STAGES - 1:
            raise ValueError(
                f"thresholds must have {_NUM_STAGES - 1} entries (one per non-terminal "
                f"stage); got {len(self.thresholds)}"
            )
        if not 0.0 <= self.coupled_share < 1.0:
            raise ValueError(
                f"coupled_share must be in [0, 1); got {self.coupled_share}"
            )


def _resolve_type_weights(
    weights: Mapping[str, float] | None, propositions: Sequence[str], label: str
) -> Mapping[str, float]:
    if weights is None:
        weights = dict.fromkeys(proposition_types(propositions), 1.0)
    else:
        validate_type_weights(weights, propositions, label)
    return spread_over_instances(weights, propositions)


def stage_configs(  # noqa: PLR0913, PLR0915
    *,
    pred_inst_sampler,
    reset_sampler,
    alg: str | None,
    alphabet: Alphabet,
    spec: CurriculumSpec = CurriculumSpec(),
    reach_avoid_only: bool = False,
) -> list[tuple[Any, int]]:
    """The standard curriculum, as ``(stage, num_samples)`` pairs.

    Seven stages, or five when ``reach_avoid_only`` drops the two reach-stay ones. See the
    module docstring for the ladder and the vocabulary design.
    """
    graph_based = alg != "struct_ltl"
    if graph_based and spec.set_down is not None:
        raise ValueError(
            f"the set-down branch is StructLTL-only; drop CurriculumSpec.set_down for "
            f"alg={alg!r}"
        )
    propositions = alphabet.propositions
    reach_types = _resolve_type_weights(spec.reach_type_weights, propositions, "reach")
    avoid_types = _resolve_type_weights(spec.avoid_type_weights, propositions, "avoid")
    # Formula weight inside a reach: positive literals must be made true (reach table),
    # negated ones must be kept false (avoid table). Inside an avoid the roles swap.
    reach_weight = type_weight_fn(reach_types, avoid_types)
    avoid_weight = type_weight_fn(avoid_types, reach_types)

    cache = FormulaCache(
        propositions,
        alphabet.assignments,
        conj_length=spec.conj_length,
        disj_pure_length=spec.disj_pure_length,
        disj_mixed_length=spec.disj_mixed_length,
        disj_operand_cap=spec.disj_operand_cap,
        disj_mixed_cap=spec.disj_mixed_cap,
        disj_mixed_weight_fn=reach_weight,
    )
    groups: Mapping[str, Sequence] = {
        "props": cache.props,
        "conj2": cache.ands[0] if len(cache.ands) > 0 else [],
        "conj3": cache.ands[1] if len(cache.ands) > 1 else [],
        "mixed2": cache.and_nots[0] if len(cache.and_nots) > 0 else [],
        "mixed3": cache.and_nots[1] if len(cache.and_nots) > 1 else [],
        "nots": cache.nots,
        "disj_pure": cache.disj_pure,
        "disj_mixed": cache.disj_mixed,
    }

    def _vocab(names: Sequence[str], *, slot: str) -> list[VocabGroup]:
        group_weights = (
            spec.reach_group_weights if slot == "reach" else spec.avoid_group_weights
        )
        weight_of = reach_weight if slot == "reach" else avoid_weight
        out = []
        for name in names:
            formulas = tuple(groups[name])
            if not formulas:
                continue  # an unsatisfiable group in this env; nothing to sample
            out.append(
                VocabGroup(
                    formulas=formulas,
                    weight=group_weights[name],
                    formula_weights=tuple(weight_of(f) for f in formulas),
                )
            )
        return out

    v_ra = _vocab(_V_RA + (_V_RA_GRAPH if graph_based else ()), slot="reach")
    v_rs = _vocab(_V_RS + (_V_RS_GRAPH if graph_based else ()), slot="reach")
    v_an = _vocab(_V_AN, slot="avoid")
    v_aw = _vocab(_V_AW, slot="avoid")
    v_props = _vocab(("props",), slot="reach")

    # Ordered-visit coupling is available exactly when the environment's assignments make
    # a cross-proposition conjunction satisfiable — derived, never declared, so an env
    # cannot claim a coupling its assignment universe makes inert.
    coupled = bool(groups["conj2"])
    coupled_f = OrderedVisitCoupling(prob=1.0, reach_lookahead=1, avoid_barrier=False)
    coupled_u = OrderedVisitCoupling(prob=1.0, reach_lookahead=1, avoid_barrier=True)

    # Graph node/edge buffers, sized from the vocabularies rather than hand-set on the
    # env. One uniform width for the whole curriculum (stages stack with jnp.stack), over
    # both sequence shapes: reach-avoid at max_depth, and reach-stay whose avoid side
    # carries synthesized min-DNF complements that are in no vocabulary. Inert for
    # StructLTL, which sizes by max_clauses/max_literals.
    max_nodes, max_edges = combine_side_sizes(
        reach_avoid_buffer_sizes(
            v_ra,
            v_aw,
            max_length=spec.max_length,
            max_depth=spec.max_depth,
            alphabet=alphabet,
            coupling=coupled_u if coupled else None,
        ),
        reach_stay_buffer_sizes(
            v_rs,
            v_aw,
            max_length=spec.max_length,
            alphabet=alphabet,
        ),
    )
    # StructLTL clause budget: the widest DNF any sampled formula expands to. Clauses come
    # from the widest disjunction, literals from the widest conjunction.
    max_clauses = max(spec.disj_pure_length, spec.disj_mixed_length, spec.conj_length)

    def _reach_avoid_stage(  # noqa: PLR0913
        *, depth, reach, avoid, avoid_prob, coupling=None, homogeneous=False, threshold
    ) -> PredInstRandomCurriculumStage:
        common = {
            "depth": depth,
            "reach_formulas": reach,
            "avoid_formulas": avoid,
            "avoid_prob": avoid_prob,
            "coupling": coupling,
            "homogeneous_group": homogeneous,
            "alphabet": alphabet,
            "max_length": spec.max_length,
        }
        sampler = (
            GraphBooleanReachAvoidSampler(
                **common, max_nodes=max_nodes, max_edges=max_edges
            )
            if graph_based
            else BooleanReachAvoidSampler(
                **common, max_clauses=max_clauses, max_literals=spec.conj_length
            )
        )
        return PredInstRandomCurriculumStage(
            goal_sampler=sampler,
            pred_inst_sampler=pred_inst_sampler,
            reset_sampler=reset_sampler,
            threshold=threshold,
        )

    def _reach_stay_stage(
        *, num_stay, avoid, avoid_prob
    ) -> PredInstRandomCurriculumStage:
        common = {
            "num_stay": num_stay,
            "reach_formulas": v_rs,
            "avoid_formulas": avoid,
            "avoid_prob": avoid_prob,
            "alphabet": alphabet,
            "max_length": spec.max_length,
        }
        sampler = (
            GraphBooleanReachStaySampler(
                **common, max_nodes=max_nodes, max_edges=max_edges
            )
            if graph_based
            else BooleanReachStaySampler(
                **common, max_clauses=max_clauses, max_literals=spec.conj_length
            )
        )
        return PredInstRandomCurriculumStage(
            goal_sampler=sampler,
            pred_inst_sampler=pred_inst_sampler,
            reset_sampler=reset_sampler,
            threshold=None,
        )

    def _shape_branches(*, scale: float) -> tuple[list, list[float]]:
        """The reach-avoid shape mix of stages 5-7, scaled to ``scale`` of the stage.

        Coupled branches take ``coupled_share``, split evenly between the F and U
        families; the rest is split between the homogeneous and heterogeneous draws by
        ``homogeneous_share``. Where coupling is inert the two coupled branches are simply
        absent and their mass goes to the other two, rather than being spent on a
        duplicate of the homogeneous single-prop branch.
        """
        ra = {"depth": (1, 2), "avoid": v_aw, "avoid_prob": spec.avoid_prob_wide}
        branches, probs = [], []
        remaining = 1.0
        if coupled:
            remaining -= spec.coupled_share
            for coupling in (coupled_f, coupled_u):
                branches.append(
                    _reach_avoid_stage(
                        depth=(1, 2),
                        reach=v_props,
                        avoid=[],
                        avoid_prob=0.0,
                        coupling=coupling,
                        threshold=None,
                    )
                )
                probs.append(spec.coupled_share / 2.0)
        branches.append(
            _reach_avoid_stage(**ra, reach=v_ra, homogeneous=True, threshold=None)
        )
        probs.append(remaining * spec.homogeneous_share)
        branches.append(
            _reach_avoid_stage(**ra, reach=v_ra, homogeneous=False, threshold=None)
        )
        probs.append(remaining * (1.0 - spec.homogeneous_share))
        if spec.set_down is not None:
            probs = [p * (1.0 - spec.set_down.share) for p in probs]
            branches.append(_set_down_stage())
            probs.append(spec.set_down.share)
        return branches, [p * scale for p in probs]

    def _set_down_stage() -> PredInstRandomCurriculumStage:
        assert spec.set_down is not None
        released, anchor = spec.set_down.released, spec.set_down.anchor
        formulas = tuple(
            f
            for f in groups["conj2"]
            if all(isinstance(o, VarNode) for o in f.operands)
            and sorted(predicate_type(o.name) for o in f.operands)
            == sorted((released, anchor))
        )
        if not formulas:
            raise ValueError(
                f"no satisfiable conjunction pairs a {released!r} with an {anchor!r} "
                "proposition, so the set-down branch has nothing to draw"
            )
        sampler = BooleanSetDownSampler(
            reach_formulas=[
                VocabGroup(
                    formulas=formulas,
                    formula_weights=tuple(reach_weight(f) for f in formulas),
                )
            ],
            released=frozenset(
                p for p in propositions if predicate_type(p) == released
            ),
            alphabet=alphabet,
            max_length=spec.max_length,
            max_clauses=max_clauses,
            max_literals=spec.conj_length,
            strict=spec.set_down.strict,
        )
        return PredInstRandomCurriculumStage(
            goal_sampler=sampler,
            pred_inst_sampler=pred_inst_sampler,
            reset_sampler=reset_sampler,
            threshold=None,
        )

    def _mixed_stage(*, stay_idx: int | None, threshold) -> PredInstMultiRandomStage:
        """Stage 5 (no reach-stay branch) and stages 6-7 (with one)."""
        stay_share = 0.0 if stay_idx is None else spec.stay_share[stay_idx]
        branches, probs = _shape_branches(scale=1.0 - stay_share)
        if stay_idx is not None:
            branches.append(
                _reach_stay_stage(
                    num_stay=spec.num_stay[stay_idx],
                    avoid=v_an if stay_idx == 0 else v_aw,
                    avoid_prob=spec.stay_avoid_prob[stay_idx],
                )
            )
            probs.append(stay_share)
        return PredInstMultiRandomStage(
            stages=branches, probs=probs, threshold=threshold
        )

    n = spec.base_samples
    thresholds = spec.thresholds
    final_n = n * spec.final_samples_factor
    stages: list[tuple[Any, int]] = [
        # 1. Reach, narrow: bare propositions, one step, nothing to avoid.
        (
            _reach_avoid_stage(
                depth=1,
                reach=v_props,
                avoid=[],
                avoid_prob=0.0,
                threshold=thresholds[0],
            ),
            n,
        ),
        # 2. Reach, wide: the full reach vocabulary (conjunctions, mixed polarity, and
        #    for graph backbones disjunctions) — still one step, still no avoid.
        (
            _reach_avoid_stage(
                depth=1, reach=v_ra, avoid=[], avoid_prob=0.0, threshold=thresholds[1]
            ),
            n,
        ),
        # 3. Avoid, narrow: propositions and 2-way conjunctions as avoids, on half the
        #    steps. The other half keeps bare reaching in distribution.
        (
            _reach_avoid_stage(
                depth=1,
                reach=v_ra,
                avoid=v_an,
                avoid_prob=spec.avoid_prob_narrow,
                threshold=thresholds[2],
            ),
            n,
        ),
        # 4. Avoid, wide: disjunctive avoids (the strong constraints) enter here.
        (
            _reach_avoid_stage(
                depth=1,
                reach=v_ra,
                avoid=v_aw,
                avoid_prob=spec.avoid_prob_wide,
                threshold=thresholds[3],
            ),
            n,
        ),
    ]
    if reach_avoid_only:
        # 5. Depth, terminal: the ladder ends on reach-avoid, at the final stage's sample
        #    count since this is now the distribution the policy spends most of training on.
        stages.append((_mixed_stage(stay_idx=None, threshold=None), final_n))
        return stages
    stages += [
        # 5. Depth: (1, 2) chains, with the sequence-level shape mix.
        (_mixed_stage(stay_idx=None, threshold=thresholds[4]), n),
        # 6. Reach-stay: the majority of the stage, on a short hold and narrow avoids.
        (_mixed_stage(stay_idx=0, threshold=thresholds[5]), n),
        # 7. Final (terminal): reach-avoid dominant again, reach-stay held longer against
        #    wide avoids. Ten times the samples, since this is the distribution the policy
        #    spends most of training on.
        (_mixed_stage(stay_idx=1, threshold=None), final_n),
    ]
    return stages


def build_curriculum(  # noqa: PLR0913
    stage_configs: Sequence[tuple[Any, int]],
    *,
    alphabet: Alphabet,
    path: str | Path | None = None,
    force_resample: bool = False,
    save_samples: bool = False,
    stages_to_include: list[int] | None = None,
    test_mode: bool = False,
    test_num_samples: int | None = None,
    default_test_num_samples: int = _DEFAULT_TEST_NUM_SAMPLES,
    thresholds: float | Sequence[float] | None = None,
) -> PredInstCurriculum:
    """Wrap ``(stage, num_samples)`` pairs into a precomputed :class:`PredInstCurriculum`.

    Identical for every environment, so it lives here rather than being copied into each
    ``curriculum.py``. Stage numbering in ``stages_to_include`` and in the on-disk
    ``stage_<i>.eqx`` paths is 1-based and follows the position in ``stage_configs``, so
    filtering never renumbers what is kept. The last kept stage has no threshold, so the frontier
    never advances past it.

    ``alphabet`` is the alphabet the stages sample over. It is not used to build them -- the stages
    already carry their samplers -- only to write or check the directory's manifest, which is done
    here because this is the one function every environment's ``make`` routes through.

    ``thresholds`` overrides the promotion threshold of every stage but the last of
    ``stage_configs``: ``None`` keeps each stage's own, a float applies to all of them, and a
    sequence gives one per stage in ``stage_configs`` order. A sequence needs at least
    ``len(stage_configs) - 1`` entries; entries for the last stage onward are ignored.
    """
    overrides = _resolve_thresholds(thresholds, len(stage_configs))
    stage_configs = _resolve_stage_sample_counts(
        stage_configs,
        test_mode=test_mode,
        test_num_samples=test_num_samples,
        default_test_num_samples=default_test_num_samples,
    )
    # `with_suffix("")` matches how the per-stage paths below are derived, so the manifest lands
    # in the same directory as the samples it describes.
    base_path = Path(path).with_suffix("") if path is not None else None
    if (
        base_path is not None
        and not force_resample
        and any(base_path.glob("stage_*.eqx"))
    ):
        # Any samples already here are about to be loaded rather than resampled, so check them
        # first: the per-stage `eqx` load validates shapes only, and an encoding change keeps
        # those. Gated on samples existing, not on the directory existing, so a directory left
        # behind empty by a crashed precompute is not something only `force_resample` can get past.
        curriculum_manifest.validate_manifest(
            base_path, alphabet_counts=alphabet.counts_by_name
        )
    stages = []
    for i, (source_stage, num_samples) in enumerate(stage_configs):
        if stages_to_include is not None and (i + 1) not in stages_to_include:
            continue
        stage_path = None
        if base_path:
            stage_path = base_path / f"stage_{i + 1}.eqx"
        stage = PredInstPrecomputedStage(
            source_stage=source_stage,
            key=jax.random.key(i),
            num_samples=num_samples,
            path=stage_path,
            force_resample=force_resample,
            save_samples=save_samples,
        )
        if overrides is not None and i < len(overrides):
            stage = eqx.tree_at(lambda s: s.threshold, stage, overrides[i])
        stages.append(stage)
    if stages:
        stages[-1] = eqx.tree_at(lambda s: s.threshold, stages[-1], jnp.inf)
    if base_path is not None and save_samples:
        # After the stages, so a directory only claims an encoding once its samples are in it.
        # (Completeness is still `_done`'s job -- `stages_to_include` can write a partial set.)
        curriculum_manifest.write_manifest(
            base_path, alphabet_counts=alphabet.counts_by_name
        )
    return PredInstCurriculum(stages=stages)


def _resolve_thresholds(
    thresholds: float | Sequence[float] | None, num_stages: int
) -> list[float] | None:
    """One threshold per stage before the last, or ``None`` to keep the stages' own."""
    if thresholds is None:
        return None
    if isinstance(thresholds, int | float):
        return [float(thresholds)] * (num_stages - 1)
    values = [float(t) for t in thresholds]
    if len(values) < num_stages - 1:
        raise ValueError(
            f"thresholds has {len(values)} entries for a {num_stages}-stage curriculum; give at "
            f"least {num_stages - 1} (one per stage before the last), or a single float for all"
        )
    return values[: num_stages - 1]


def _resolve_stage_sample_counts(
    stage_configs: Sequence[tuple[Any, int]],
    *,
    test_mode: bool,
    test_num_samples: int | None,
    default_test_num_samples: int = _DEFAULT_TEST_NUM_SAMPLES,
) -> list[tuple[Any, int]]:
    """Override every stage's sample count in test mode; pass through otherwise."""
    if test_num_samples is not None and test_num_samples <= 0:
        raise ValueError("test_num_samples must be positive")
    if not test_mode:
        return list(stage_configs)
    resolved = (
        test_num_samples if test_num_samples is not None else default_test_num_samples
    )
    return [(stage, resolved) for stage, _ in stage_configs]
