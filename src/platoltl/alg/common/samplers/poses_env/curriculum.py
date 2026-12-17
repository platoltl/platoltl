import itertools
from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculum,
    PredInstRandomCurriculumStage,
)
from platoltl.alg.common.samplers.pred_inst_sampler import ArtificialPredInstSampler
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.alg.ltl2action.samplers.formula_samplers import (
    BooleanReachAvoidFormulaSampler,
)
from platoltl.alg.ltl2action.samplers.goal_sampler import FormulaClosureGoalSampler
from platoltl.environments.environment import Environment
from platoltl.environments.poses_env.poses_env import (
    EnvParams,
    EnvState,
    ResetOptions,
)
from platoltl.environments.predicates import Alphabet
from platoltl.ltl.logic.boolean_parser import parse as bool_parse
from platoltl.ltl.logic.utils import compute_sat

_SPEC = standard_curriculum.CurriculumSpec(
    reach_type_weights={"pos": 1.0, "rot": 1.0},
    avoid_type_weights={"pos": 1.0, "rot": 1.0},
)

_max_ltl2action_closure_states = 5
_max_ltl2action_graph_nodes = 32
_max_ltl2action_graph_edges = 31
# One reach candidate per closure state in this grammar (no disjunctive reach); heads and
# hazards are at most 2-literal conjunctions.
_max_ltl2action_candidates = 2
_max_ltl2action_reach_literals = 2
_max_ltl2action_avoid_clauses = 2
_max_ltl2action_avoid_literals = 2


def make(  # noqa: PLR0913
    env: Environment,
    env_params: EnvParams,
    datasets: DictConfig,
    path: str | Path | None = None,
    force_resample: bool = False,
    save_samples: bool = False,
    stages_to_include: list[int] | None = None,
    alg: str | None = None,
    test_mode: bool = False,
    test_num_samples: int | None = None,
    thresholds: float | Sequence[float] | None = None,
    reach_avoid_only: bool = False,
    spec: standard_curriculum.CurriculumSpec = _SPEC,
) -> PredInstCurriculum[EnvState]:
    """Build the standard curriculum for PosesEnv over the environment it will train in.

    The environment is passed in rather than rebuilt here, and that is the whole reason this
    signature is short. The curriculum draws over `env.alphabet` and resets through `env.reset`, so
    a copy built from the same config is a *second* environment, free to differ from the one being
    trained in; and every env parameter the alphabet happens to depend on then needs its own key on
    the sampler config to reach it (`alphabet_counts` everywhere, plus `num_bodies` here, which
    sets both caps), which is the same declaration written twice with nothing keeping the two in
    step.

    `spec` is a parameter because the type weights must name exactly the predicates the alphabet
    counts above zero: a subclass that counts one of them 0 has to pass a spec that omits it.
    """
    pred_inst_sampler = ArtificialPredInstSampler[EnvState](
        alphabet=env.alphabet.with_datasets(datasets),
        state_type=EnvState,
    )

    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=100, env=env, env_params=env_params
    )

    if alg == "ltl2action":
        if reach_avoid_only:
            raise ValueError(
                "reach_avoid_only has no meaning for alg='ltl2action', whose curriculum is "
                "its own 4 stages rather than the standard ladder; drop the flag or the alg"
            )
        stage_configs = _ltl2action_stage_configs(
            pred_inst_sampler, reset_sampler, env.alphabet
        )
    else:
        stage_configs = standard_curriculum.stage_configs(
            pred_inst_sampler=pred_inst_sampler,
            reset_sampler=reset_sampler,
            alg=alg,
            alphabet=env.alphabet,
            reach_avoid_only=reach_avoid_only,
            spec=spec,
        )
    return standard_curriculum.build_curriculum(
        stage_configs,
        alphabet=env.alphabet,
        path=path,
        force_resample=force_resample,
        save_samples=save_samples,
        stages_to_include=stages_to_include,
        test_mode=test_mode,
        test_num_samples=test_num_samples,
        thresholds=thresholds,
    )


def _ltl2action_stage_configs(
    pred_inst_sampler: ArtificialPredInstSampler,
    reset_sampler: DefaultResetSampler,
    alphabet: Alphabet,
):
    """Stage configs for LTL2Action over a PosesEnv alphabet (formula closure-based, 4 stages).

    Reach and avoid vocabularies are the single propositions plus every 2-proposition
    conjunction that is jointly satisfiable under the alphabet's assignments, so per-predicate
    caps (and 0-count predicates) prune the pair set rather than needing per-env wiring.
    """
    propositions, assignments = alphabet.propositions, alphabet.assignments

    single = [bool_parse(p) for p in propositions]
    conj2 = []
    for a, b in itertools.combinations(propositions, 2):
        node = bool_parse(f"{a} & {b}")
        if compute_sat(node, assignments):
            conj2.append(node)

    def stage(depth, reach, avoid, threshold, num_samples):
        return (
            PredInstRandomCurriculumStage[EnvState, EnvParams, ResetOptions](
                goal_sampler=FormulaClosureGoalSampler(
                    formula_sampler=BooleanReachAvoidFormulaSampler(
                        depth=depth,
                        reach_formulas=reach,
                        avoid_formulas=avoid,
                        assignments=assignments,
                        avoid_prob=0.5,
                    ),
                    propositions=propositions,
                    assignments=assignments,
                    max_closure_states=_max_ltl2action_closure_states,
                    max_graph_nodes=_max_ltl2action_graph_nodes,
                    max_graph_edges=_max_ltl2action_graph_edges,
                    max_candidates=_max_ltl2action_candidates,
                    max_reach_literals=_max_ltl2action_reach_literals,
                    max_avoid_clauses=_max_ltl2action_avoid_clauses,
                    max_avoid_literals=_max_ltl2action_avoid_literals,
                ),
                pred_inst_sampler=pred_inst_sampler,
                reset_sampler=reset_sampler,
                threshold=threshold,
            ),
            num_samples,
        )

    return [
        # 1. Single-proposition reach with optional single-proposition avoid.
        stage(
            depth=1,
            reach=single,
            avoid=single,
            threshold=0.9,
            num_samples=int(1e3),
        ),
        # 2. Conjunctive reach enters on its own rung before any chaining.
        stage(
            depth=1,
            reach=single + conj2,
            avoid=single,
            threshold=0.9,
            num_samples=int(1e3),
        ),
        # 3. Chains of depth 1-2. Gated at 0.8 so the terminal rung is reached within budget.
        stage(
            depth=(1, 2),
            reach=single + conj2,
            avoid=single,
            threshold=0.8,
            num_samples=int(1e3),
        ),
        # 4. Full complexity: conjunctive avoids join.
        stage(
            depth=(1, 2),
            reach=single + conj2,
            avoid=single + conj2,
            threshold=None,
            num_samples=int(10e3),
        ),
    ]
