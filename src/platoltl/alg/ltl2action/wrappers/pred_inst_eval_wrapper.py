"""Eval-time wrapper that tracks formula closure state progression for LTL2Action.

This wrapper sits on top of PredInstEvalWrapper and handles:
- Formula closure state advancement based on environment propositions
- Ternary reward computation (+1 true, -1 false, 0 otherwise)
- Producing FormulaClosureObservation with FormulaObservationGoal (including pred_inst_params)
"""

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.ltl2action.closure.goal import FormulaClosureGoal
from platoltl.alg.ltl2action.closure.jax_formula_closure import JaxFormulaClosureGraph
from platoltl.alg.ltl2action.wrappers.pred_inst_curriculum_wrapper import (
    FormulaClosureObservation,
    check_bare_action,
)
from platoltl.environments.environment import Environment, EnvTransition
from platoltl.environments.spaces import Space
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState


class ResetOptions(NamedTuple):
    task: JaxFormulaClosureGraph


class FormulaClosureEvalState(WrapperState):
    goal: FormulaClosureGoal


class PredInstFormulaClosureEvalWrapper[
    TEnvParams,
    TObsFeatures: NamedTuple,
    TObsSpace: Space,
](EnvWrapper[TEnvParams, TObsFeatures, ResetOptions, TObsSpace]):
    """Eval-time wrapper for LTL2Action that tracks formula closure state."""

    def __init__(
        self,
        env: (
            EnvWrapper[TEnvParams, TObsFeatures, ResetOptions, TObsSpace]
            | Environment[Any, Any, TEnvParams, TObsFeatures, ResetOptions, TObsSpace]
        ),
    ):
        super().__init__(env)

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: FormulaClosureEvalState | None,
        params: TEnvParams,
        options: ResetOptions | None = None,
    ) -> tuple[FormulaClosureEvalState, FormulaClosureObservation[TObsFeatures]]:
        assert options is not None, "ResetOptions must be provided."
        re_state, obs = super().reset(key, state, params, options)
        closure = options.task
        closure_state = closure.initial_state
        graph = closure.get_graph(closure_state)
        # Extract pred_inst_params from PredInstEvalState (inner wrapper state)
        pred_inst_params = re_state.pred_inst_params
        goal = FormulaClosureGoal(
            pred_inst_params=pred_inst_params,
            closure=closure,
            closure_state=closure_state,
            graph=graph,
        )
        new_state = FormulaClosureEvalState(state=re_state, goal=goal)
        observation_goal = goal.to_observation_goal()
        return new_state, FormulaClosureObservation.from_obs(obs, observation_goal)

    @eqx.filter_jit
    def cheap_reset(self, key, state, params, options=None):
        raise NotImplementedError()

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: FormulaClosureEvalState,
        action: jax.Array,
        params: TEnvParams,
    ) -> EnvTransition[FormulaClosureEvalState, TObsFeatures]:
        check_bare_action(action, self._env.action_space(params))
        transition = super().step(key, state, action, params)
        assignment = self._env.map_assignment_to_index(transition.propositions)

        # Advance the formula closure automaton
        next_closure_state = state.goal.closure.get_next_state(
            state.goal.closure_state, assignment
        )

        # Check for task satisfaction / violation
        is_true = next_closure_state == state.goal.closure.true_state
        is_false = next_closure_state == state.goal.closure.false_state
        reward = jax.lax.cond(
            is_true,
            lambda: 1.0,
            lambda: jax.lax.cond(is_false, lambda: -1.0, lambda: 0.0),
        )
        terminated = jnp.logical_or(is_true, is_false)

        # Update goal with new closure state and graph
        next_graph = state.goal.closure.get_graph(next_closure_state)
        goal = eqx.tree_at(
            lambda g: (g.closure_state, g.graph),
            state.goal,
            (next_closure_state, next_graph),
        )
        observation_goal = goal.to_observation_goal()

        new_state = FormulaClosureEvalState(
            state=transition.state,
            goal=goal,
        )

        return EnvTransition(
            state=new_state,
            observation=FormulaClosureObservation.from_obs(
                transition.observation, observation_goal
            ),
            reward=reward,
            terminated=jnp.logical_or(transition.terminated, terminated),
            truncated=transition.truncated,
            terminal_observation=FormulaClosureObservation.from_obs(
                transition.terminal_observation, observation_goal
            ),
            propositions=transition.propositions,
            # The environment's own termination, surfaced before the closure's own is OR'd
            # into `terminated` above. Eval reads it to separate a crash from a timeout.
            info={**transition.info, "env_terminated": transition.terminated},
        )
