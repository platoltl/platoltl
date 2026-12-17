"""Goal sampler that produces FormulaClosureGoals for use with PredInstCurriculum."""

from collections.abc import Iterable

import jax
import jax.numpy as jnp

from platoltl.alg.common.samplers.goal import GoalSampler
from platoltl.alg.ltl2action.closure.formula_closure import FormulaClosureGraph
from platoltl.alg.ltl2action.closure.goal import FormulaClosureGoal
from platoltl.alg.ltl2action.closure.jax_formula_closure import JaxFormulaClosureGraph
from platoltl.alg.ltl2action.closure.subgoals import candidate_arrays
from platoltl.alg.ltl2action.samplers.utils.sampling import Sampler
from platoltl.ltl.logic.assignment import Assignment


class FormulaClosureGoalSampler(GoalSampler):
    """Wraps a formula string sampler to produce FormulaClosureGoals.

    Converts sampled LTL formula strings into closure automata (JaxFormulaClosureGraph)
    with fixed padding sizes so that results can be stacked across samples.
    """

    formula_sampler: Sampler[str]
    assignments: tuple[Assignment, ...]
    propositions: tuple[str, ...]
    max_closure_states: int
    max_graph_nodes: int
    max_graph_edges: int
    max_candidates: int
    max_reach_literals: int
    max_avoid_clauses: int
    max_avoid_literals: int

    def __init__(  # noqa: PLR0913
        self,
        formula_sampler: Sampler[str],
        propositions: Iterable[str],
        assignments: Iterable[Assignment],
        max_closure_states: int,
        max_graph_nodes: int,
        max_graph_edges: int,
        max_candidates: int,
        max_reach_literals: int,
        max_avoid_clauses: int,
        max_avoid_literals: int,
    ):
        self.formula_sampler = formula_sampler
        self.propositions = tuple(propositions)
        self.assignments = tuple(assignments)
        self.max_closure_states = max_closure_states
        self.max_graph_nodes = max_graph_nodes
        self.max_graph_edges = max_graph_edges
        self.max_candidates = max_candidates
        self.max_reach_literals = max_reach_literals
        self.max_avoid_clauses = max_avoid_clauses
        self.max_avoid_literals = max_avoid_literals

    def sample(self, _key: jax.Array) -> FormulaClosureGoal:
        formula = self.formula_sampler.sample()
        closure = FormulaClosureGraph(formula)
        closure.build(self.assignments)

        jax_closure = JaxFormulaClosureGraph.from_single_closure(
            closure,
            self.propositions,
            self.assignments,
            self.max_closure_states,
            self.max_graph_nodes,
            self.max_graph_edges,
        )
        cand_reach, cand_avoid = candidate_arrays(
            closure,
            self.propositions,
            self.max_closure_states,
            self.max_candidates,
            self.max_reach_literals,
            self.max_avoid_clauses,
            self.max_avoid_literals,
        )

        initial_graph = jax_closure.get_graph(jax_closure.initial_state)
        return FormulaClosureGoal(
            pred_inst_params=None,
            closure=jax_closure,
            closure_state=jax_closure.initial_state,
            graph=initial_graph,
            cand_reach=jnp.asarray(cand_reach),
            cand_avoid=jnp.asarray(cand_avoid),
        )
