from collections.abc import Sequence
from pathlib import Path

from omegaconf import DictConfig

from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculum,
    PredInstRandomCurriculumStage,
)
from platoltl.alg.common.samplers.reset_sampler import DefaultResetSampler
from platoltl.alg.common.samplers.rgb_zone_env.pred_inst_sampler import RGBZoneEnvSampler
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.alg.ltl2action.samplers.formula_samplers import (
    SimpleReachAvoidFormulaSampler,
)
from platoltl.alg.ltl2action.samplers.goal_sampler import FormulaClosureGoalSampler
from platoltl.environments.predicates import Alphabet
from platoltl.environments.rgb_zone_env.rgb_zone_env import (
    EnvParams,
    EnvState,
    ResetOptions,
    RGBZoneEnv,
)

_SPEC = standard_curriculum.CurriculumSpec(
    reach_type_weights={"at": 1.0},
    avoid_type_weights={"at": 1.0},
)

_max_closure_states = 5
_max_ltl2action_graph_nodes = 18
_max_ltl2action_graph_edges = 17
# Shaping candidate caps: reach ≤ 2 per chain step and Spot's F-distribution can merge two
# chain branches into one state, so up to 4 reach candidates; avoid ≤ 1 per step. This
# grammar has single-literal reach and avoid clauses only.
_max_ltl2action_candidates = 6
_max_ltl2action_reach_literals = 1
_max_ltl2action_avoid_clauses = 2
_max_ltl2action_avoid_literals = 1


def make_pred_inst_sampler(
    env: RGBZoneEnv,
    env_params: EnvParams,
    datasets: DictConfig,
    rgb_offset: float = 0.0,
    state_type: type = EnvState,
) -> RGBZoneEnvSampler:
    """How this environment draws its instance parameters. Shared with the eval sampler.

    Training and evaluation must draw from the *same* distribution, so it is built once here
    rather than once per caller -- two derivations of one rule is what this overhaul removes.

    `state_type` is the reset descriptor to bank, which a body with a different reset draw
    overrides; the palette this samples is the same either way.
    """
    return RGBZoneEnvSampler(
        alphabet=env.alphabet.with_datasets(datasets),
        num_idxs=env_params.num_idxs,
        zones_per_idx=env_params.zones_per_idx,
        rgb_offset=rgb_offset,
        state_type=state_type,
    )


def make(  # noqa: PLR0913
    env: RGBZoneEnv,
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
    zone_rgb_offset: float = 0.0,
    state_type: type = EnvState,
) -> PredInstCurriculum[EnvState]:
    """Build the standard curriculum for RGBZoneEnv over the environment it will train in.

    The environment is passed in rather than rebuilt here, and that is the whole reason this
    signature is short. The curriculum draws over `env.alphabet` and resets through `env.reset`, so
    a copy built from the same config is a *second* environment, free to differ from the one being
    trained in; and every env parameter the alphabet happens to depend on then needs its own key on
    the sampler config to reach it (`alphabet_counts` everywhere, plus `grid_size` in fallout),
    which is the same declaration written twice with nothing keeping the two in step.
    """
    pred_inst_sampler = make_pred_inst_sampler(
        env, env_params, datasets, zone_rgb_offset, state_type
    )

    reset_sampler = DefaultResetSampler[EnvState, EnvParams, ResetOptions](
        num_samples=100, env=env, env_params=env_params
    )

    if alg == "ltl2action":
        if reach_avoid_only:
            raise ValueError(
                "reach_avoid_only has no meaning for alg='ltl2action', whose curriculum is "
                "its own 3 stages rather than the standard ladder; drop the flag or the alg"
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
            spec=_SPEC,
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
    pred_inst_sampler: RGBZoneEnvSampler,
    reset_sampler: DefaultResetSampler,
    alphabet: Alphabet,
):
    """Stage configs for LTL2Action (formula closure-based, 3 stages).

    RGBZoneEnv is the only environment carrying an LTL2Action curriculum; the standard curriculum
    does not build formula-closure goals, so this stays bespoke.
    """

    propositions, assignments = alphabet.propositions, alphabet.assignments

    def stage(depth, reach, threshold, num_samples):
        return (
            PredInstRandomCurriculumStage[EnvState, EnvParams, ResetOptions](
                goal_sampler=FormulaClosureGoalSampler(
                    formula_sampler=SimpleReachAvoidFormulaSampler(
                        depth=depth,
                        reach=reach,
                        avoid=(0, 1),
                        propositions=propositions,
                    ),
                    propositions=propositions,
                    assignments=assignments,
                    max_closure_states=_max_closure_states,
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
        # 1. Simple reach tasks (depth 1, reach 1, with optional avoid)
        stage(depth=1, reach=1, threshold=0.9, num_samples=int(1e3)),
        # 2. Reach tasks of depth 1-2. Judged on overall success, so the gate must leave
        # headroom for timeout-heavy transients or a seed can sit under it indefinitely.
        stage(depth=(1, 2), reach=1, threshold=0.9, num_samples=int(1e3)),
        # 3. Full complexity (depth 1-2, reach 1-2, optional avoid)
        stage(depth=(1, 2), reach=(1, 2), threshold=None, num_samples=int(10e3)),
    ]
