"""Tests for LTL2Action formula string samplers and FormulaClosureGoalSampler integration."""

import jax
import jax.numpy as jnp

from platoltl.alg.ltl2action.closure.goal import FormulaClosureGoal
from platoltl.alg.ltl2action.samplers.formula_samplers import (
    SimpleReachAvoidFormulaSampler,
)
from platoltl.alg.ltl2action.samplers.goal_sampler import FormulaClosureGoalSampler
from test.conftest import make_shipped_env

rgb_env, _ = make_shipped_env("RGBZoneEnv")
rgb_propositions = rgb_env.propositions
rgb_assignments = rgb_env.assignments

_max_closure_states = 20
_max_graph_nodes = 50
_max_graph_edges = 50


def test_simple_formula_sampler_produces_valid_formulas():
    sampler = SimpleReachAvoidFormulaSampler(
        depth=(1, 2),
        reach=(1, 2),
        avoid=(0, 1),
        propositions=list(rgb_propositions),
    )

    for _ in range(50):
        formula = sampler.sample()
        assert isinstance(formula, str)
        assert len(formula) > 0
        # Formula should contain at least one proposition
        assert any(prop in formula for prop in rgb_propositions)


def test_simple_formula_sampler_depth_1():
    """With depth=1, formulas should be either F(...) or (! ... U ...)."""
    sampler = SimpleReachAvoidFormulaSampler(
        depth=1,
        reach=1,
        avoid=0,
        propositions=list(rgb_propositions),
    )
    for _ in range(20):
        formula = sampler.sample()
        # Pure reach with no avoid at depth 1 should start with F(
        assert formula.startswith("F(")


def test_simple_formula_sampler_with_avoid():
    """With avoid > 0, formulas should contain U (until)."""
    sampler = SimpleReachAvoidFormulaSampler(
        depth=1,
        reach=1,
        avoid=(1, 2),
        propositions=list(rgb_propositions),
    )
    for _ in range(20):
        formula = sampler.sample()
        assert "U" in formula


def test_formula_closure_goal_sampler_rgb():
    """Test FormulaClosureGoalSampler integration with SimpleReachAvoidFormulaSampler."""
    formula_sampler = SimpleReachAvoidFormulaSampler(
        depth=(1, 2),
        reach=(1, 2),
        avoid=(0, 1),
        propositions=list(rgb_propositions),
    )
    goal_sampler = FormulaClosureGoalSampler(
        formula_sampler=formula_sampler,
        propositions=rgb_propositions,
        assignments=rgb_assignments,
        max_closure_states=_max_closure_states,
        max_graph_nodes=_max_graph_nodes,
        max_graph_edges=_max_graph_edges,
        max_candidates=8,
        max_reach_literals=2,
        max_avoid_clauses=4,
        max_avoid_literals=2,
    )

    for _ in range(10):
        goal = goal_sampler.sample(jax.random.key(0))
        assert isinstance(goal, FormulaClosureGoal)
        assert goal.closure is not None
        assert goal.graph is not None


def test_formula_closure_goal_stacking_rgb():
    """Test that FormulaClosureGoals can be stacked for precomputation."""
    formula_sampler = SimpleReachAvoidFormulaSampler(
        depth=(1, 2),
        reach=(1, 2),
        avoid=(0, 1),
        propositions=list(rgb_propositions),
    )
    goal_sampler = FormulaClosureGoalSampler(
        formula_sampler=formula_sampler,
        propositions=rgb_propositions,
        assignments=rgb_assignments,
        max_closure_states=_max_closure_states,
        max_graph_nodes=_max_graph_nodes,
        max_graph_edges=_max_graph_edges,
        max_candidates=8,
        max_reach_literals=2,
        max_avoid_clauses=4,
        max_avoid_literals=2,
    )

    num_samples = 5
    goals = [goal_sampler.sample(jax.random.key(i)) for i in range(num_samples)]
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *goals)

    assert stacked.closure_state.shape == (num_samples,)
