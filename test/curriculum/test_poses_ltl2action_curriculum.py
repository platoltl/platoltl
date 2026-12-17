"""The poses ltl2action ladder: pair-vocabulary pruning by joint satisfiability, goal
sampling within the declared caps, and the reach_avoid_only rejection."""

import jax
import pytest
from omegaconf import OmegaConf

import platoltl
from platoltl.alg.common.samplers.poses_env import curriculum as poses_curriculum
from platoltl.alg.ltl2action.closure.goal import FormulaClosureGoal
from platoltl.ltl.logic.boolean_parser import VarNode


def _alphabet(num_pos: int, num_bodies: int):
    env, _ = platoltl.make("PosesEnv", {"pos": num_pos, "rot": 0}, num_bodies=num_bodies)
    return env.alphabet


def test_goals_sample_within_the_declared_caps() -> None:
    """Every rung's sampler produces goals of the module's cap shapes on an X2-like
    alphabet (pos props with cap 2)."""
    alphabet = _alphabet(num_pos=4, num_bodies=2)
    stages = poses_curriculum._ltl2action_stage_configs(None, None, alphabet)
    assert len(stages) == 4

    m = poses_curriculum
    for stage, _ in stages:
        for i in range(8):
            goal = stage.goal_sampler.sample(jax.random.key(i))
            assert isinstance(goal, FormulaClosureGoal)
            assert goal.cand_reach.shape == (
                m._max_ltl2action_closure_states,
                m._max_ltl2action_candidates,
                m._max_ltl2action_reach_literals,
            )
            assert goal.cand_avoid.shape == (
                m._max_ltl2action_closure_states,
                m._max_ltl2action_candidates,
                m._max_ltl2action_avoid_clauses,
                m._max_ltl2action_avoid_literals,
            )


def test_pair_vocabulary_is_pruned_by_joint_satisfiability() -> None:
    """With one body (cap 1), no proposition pair is jointly satisfiable, so every rung's
    vocabulary degenerates to single propositions."""
    alphabet = _alphabet(num_pos=3, num_bodies=1)
    stages = poses_curriculum._ltl2action_stage_configs(None, None, alphabet)
    for stage, _ in stages:
        sampler = stage.goal_sampler.formula_sampler
        assert all(isinstance(f, VarNode) for f in sampler.reach_formulas)
        assert all(isinstance(f, VarNode) for f in sampler.avoid_formulas)


def test_conjunctions_enter_at_their_rungs() -> None:
    """Rung 1 is single-proposition only; conjunctive reaches enter at rung 2 and
    conjunctive avoids only at the terminal rung."""
    alphabet = _alphabet(num_pos=4, num_bodies=2)
    stages = poses_curriculum._ltl2action_stage_configs(None, None, alphabet)
    samplers = [stage.goal_sampler.formula_sampler for stage, _ in stages]

    def has_conj(formulas):
        return any(not isinstance(f, VarNode) for f in formulas)

    assert not has_conj(samplers[0].reach_formulas)
    assert [has_conj(s.reach_formulas) for s in samplers] == [False, True, True, True]
    assert [has_conj(s.avoid_formulas) for s in samplers] == [
        False,
        False,
        False,
        True,
    ]


def test_reach_avoid_only_is_rejected_for_ltl2action() -> None:
    env, env_params = platoltl.make("PosesEnv", {"pos": 3, "rot": 0}, num_bodies=2)
    datasets = OmegaConf.create({"pos": None, "rot": None})
    with pytest.raises(ValueError, match="reach_avoid_only"):
        poses_curriculum.make(
            env, env_params, datasets, alg="ltl2action", reach_avoid_only=True
        )
