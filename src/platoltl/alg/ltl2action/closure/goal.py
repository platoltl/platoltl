"""Formula closure goal for LTL2Action."""

import jax

from platoltl.alg.common.samplers.goal import Goal
from platoltl.alg.ltl2action.closure.jax_formula_closure import (
    JaxFormulaClosureGraph,
    JaxFormulaGraph,
)


class FormulaObservationGoal(Goal):
    """Lightweight goal used in model observations.

    This keeps only fields required by the policy forward pass.
    """

    graph: JaxFormulaGraph  # current formula graph, input to the RGCN


class FormulaClosureGoal(Goal):
    """A goal backed by a formula closure graph (LTL2Action).

    The closure field holds the full closure automaton (transition table + formula
    graphs for all states). closure_state tracks the current state in the automaton.
    graph is the formula DAG for the current closure state (input to the RGCN).
    """

    closure: JaxFormulaClosureGraph
    closure_state: jax.Array  # int32, current state in the closure automaton
    graph: JaxFormulaGraph  # current formula graph, updated each step

    # Per-state first-step subgoal candidates for reward shaping, -1 padded proposition
    # indices: cand_reach (max_closure_states, max_candidates, max_reach_literals) holds one
    # conjunction clause per candidate; cand_avoid (max_closure_states, max_candidates,
    # max_avoid_clauses, max_avoid_literals) a DNF of hazard clauses. None when the goal was
    # built without shaping support (e.g. by the eval wrapper); the policy never reads them.
    cand_reach: jax.Array | None = None
    cand_avoid: jax.Array | None = None

    def to_observation_goal(self) -> FormulaObservationGoal:
        """Project this full closure goal to a lightweight observation goal."""
        return FormulaObservationGoal(
            pred_inst_params=self.pred_inst_params,
            graph=self.graph,
        )
