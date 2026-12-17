"""Wrapper that combines formula closure progression with PredInstCurriculum."""

from typing import NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.reach_avoid.clause_robustness import (
    bounded_robustness,
    clause_robustness,
    smooth_or,
)
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculum,
)
from platoltl.alg.ltl2action.closure.goal import (
    FormulaClosureGoal,
    FormulaObservationGoal,
)
from platoltl.environments.environment import (
    Environment,
    EnvObservation,
    EnvParams,
    EnvTransition,
)
from platoltl.environments.spaces import Composite, Space
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitState
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState
from platoltl.eval.outcomes import step_outcome


def check_bare_action(action, space: Space) -> None:
    """Raise if `action` is an `(action, epsilon)` pair from an epsilon-enabled actor.

    The closure wrappers forward the action to the wrapped env untouched, so they take the
    bare env action; build the actor with `use_epsilon=false`. A `Composite` space
    legitimately takes an `(continuous, discrete)` tuple — the epsilon pair is then the
    tuple whose first element is itself a tuple.
    """
    if isinstance(space, Composite):
        bad = isinstance(action, tuple) and isinstance(action[0], tuple)
    else:
        bad = isinstance(action, tuple)
    if bad:
        raise TypeError(
            "Formula-closure wrappers take the bare environment action but received an "
            "(action, epsilon) tuple. Build the actor with use_epsilon=false; the formula "
            "closure has no epsilon transition."
        )


class FormulaClosureCurriculumState[TObsFeatures: NamedTuple](WrapperState):
    """State for PredInstFormulaClosureCurriculumWrapper."""

    goal: FormulaClosureGoal

    # Curriculum-related state, laid out as in `alg.common`'s wrapper: the stage this environment
    # draws from is per-environment, the frontier and its evidence are global and replicated,
    # written between rollouts by `platoltl.rl.curriculum_progress`.
    curriculum_stage: jax.Array
    adopted_stage: jax.Array
    curriculum_frontier: jax.Array
    final_stage_passes: jax.Array  # int, success-gate passes at the final stage
    last_returns: (
        jax.Array
    )  # shape (N,), 1 per successful episode of the last N drawn at the frontier
    last_raw_returns: jax.Array  # shape (N,), signed outcome of the same episodes
    returns_index: jax.Array
    current_stage_episodes: jax.Array
    contributed_at_frontier: jax.Array  # bool, per environment

    # Running per-episode return accumulators, surfaced via info at the done step; the sparse
    # one differs from the shaped one only when shaping is on.
    episode_reward_so_far: jax.Array  # scalar float
    episode_sparse_reward_so_far: jax.Array  # scalar float

    # Two-level per-predicate robustness scale for reward shaping, shape (num_predicates,).
    # Written by the RL algorithm between rollouts and frozen within one; carried here because
    # that is what survives autoreset. Layout as in `alg.common`'s wrapper.
    kappa: jax.Array
    g_tilde: jax.Array
    g_tilde_set: jax.Array

    # Index into the current closure state's candidate rows (`goal.cand_reach[q]`): the subgoal
    # the shaping potential is committed to. Re-selected only on reset and on a closure-state
    # change, so the potential telescopes within a closure state.
    selected_candidate: jax.Array  # scalar int32


class FormulaClosureObservation[TObsFeatures: NamedTuple](EnvObservation[TObsFeatures]):
    """Observation returned by PredInstFormulaClosureCurriculumWrapper."""

    goal: FormulaObservationGoal

    @classmethod
    def from_obs(
        cls,
        obs: EnvObservation[TObsFeatures],
        goal: FormulaObservationGoal,
    ):
        return cls(features=obs.features, discrete_mask=obs.discrete_mask, goal=goal)


class PredInstFormulaClosureCurriculumWrapper[
    TResetDescriptor: eqx.Module,
    TEnvParams: EnvParams,
    TObsFeatures: NamedTuple,
    TResetOptions: NamedTuple,
    TObsSpace: Space,
](EnvWrapper[TEnvParams, TObsFeatures, TResetOptions, TObsSpace]):
    """A wrapper that samples formula closure goals from a PredInstCurriculum and
    manages closure state progression. Analogous to PredInstCurriculumWrapper but
    for the LTL2Action formula closure representation.

    Shaping evaluates the goal's precomputed per-closure-state subgoal candidates
    (`FormulaClosureGoal.cand_reach`/`cand_avoid`) with the same operators as the
    sequence-based wrappers, committing to one candidate per closure state.
    """

    curriculum: PredInstCurriculum[TResetDescriptor]
    # Read between rollouts by `platoltl.rl.curriculum_progress`, which makes the advancement
    # decision.
    pooled_window: int
    start_stage: int
    adopt: float
    min_coverage: float

    # Potential-based reward shaping; key meanings as in `alg.common`'s wrapper. `reach_same_seq`
    # and `shaping_mode="automaton"` are sequence-wrapper notions with no closure counterpart
    # and are rejected in __init__.
    shaping_enabled: bool
    shaping_mode: str
    scale_reach: float
    scale_avoid: float
    gamma: float
    conj_smoothing: float
    disj_smoothing: float
    cap_potentials: bool
    persistence_mask: jax.Array | None
    persistence_split: float

    def __init__(  # noqa: PLR0913
        self,
        env: Environment,
        curriculum: PredInstCurriculum[TResetDescriptor],
        pooled_window: int,
        start_stage: int = 1,
        adopt: float = 0.1,
        min_coverage: float = 0.9,
        *,
        shaping_enabled: bool = False,
        shaping_mode: str = "robustness",
        scale_reach: float = 0.1,
        scale_avoid: float = 0.1,
        gamma: float = 0.998,
        reach_same_seq: bool = False,
        conj_smoothing: float = 0.0,
        disj_smoothing: float = 0.0,
        cap_potentials: bool = False,
        persistence_gating: bool = False,
        persistence_split: float = 0.5,
    ):
        super().__init__(env)
        self.curriculum = curriculum
        self.pooled_window = pooled_window
        self.start_stage = start_stage - 1  # convert to 0-based
        self.adopt = adopt
        self.min_coverage = min_coverage
        if shaping_mode == "automaton":
            raise NotImplementedError(
                "shaping_mode='automaton' takes the potential from the remaining sequence "
                "depth, which a formula closure state does not carry. Use 'robustness'."
            )
        if shaping_mode != "robustness":
            raise ValueError(
                f"Unknown shaping_mode {shaping_mode!r}; expected 'robustness'."
            )
        if reach_same_seq:
            raise NotImplementedError(
                "reach_same_seq chooses between two sequences at a subgoal transition; the "
                "closure wrapper has no old sequence to re-read the new potential on. "
                "Leave it false."
            )
        self.shaping_enabled = shaping_enabled
        self.shaping_mode = shaping_mode
        self.scale_reach = scale_reach
        self.scale_avoid = scale_avoid
        self.gamma = gamma
        self.conj_smoothing = conj_smoothing
        self.disj_smoothing = disj_smoothing
        self.cap_potentials = cap_potentials
        self.persistence_split = persistence_split
        if persistence_gating and not any(env.alphabet.persistent_of_proposition):
            raise ValueError(
                "persistence_gating is on but no predicate in this environment's alphabet "
                "declares `persistent=True`, so every clause would fall back to the plain "
                "conjunction and the setting would be a silent no-op. Declare persistence on "
                "the relevant PredicateSpec, or turn the setting off."
            )
        self.persistence_mask = (
            jnp.asarray(env.alphabet.persistent_of_proposition)
            if persistence_gating
            else None
        )

    @property
    def num_pred_types(self) -> int:
        """Granularity of the robustness scale: one entry per declared predicate."""
        return len(self._env.alphabet.predicates)

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: FormulaClosureCurriculumState | None,
        params: TEnvParams,
        options: TResetOptions | None = None,  # noqa: ARG002
    ) -> tuple[FormulaClosureCurriculumState, FormulaClosureObservation[TObsFeatures]]:
        key_seq, key_reset = jax.random.split(key, 2)

        # Determine the stage this episode is drawn at, and carry the pooled evidence
        (
            stage_idx,
            frontier,
            final_passes,
            last_returns,
            last_raw_returns,
            returns_idx,
            stage_eps,
            contributed,
        ) = self._curriculum_at_reset(state)

        # κ / g̃ persist across episodes and autoreset; a fresh reset (state is None) starts at
        # the identity scale, which is what makes shaping inert until the algorithm writes one.
        kappa, g_tilde, g_tilde_set = self._initial_scale(state)

        # Sample a goal and its corresponding collection of valid reset descriptors
        sampled_goal, descriptor_collection = self.curriculum.sample(stage_idx, key_seq)
        goal = cast(FormulaClosureGoal, sampled_goal)
        if self.shaping_enabled and goal.cand_reach is None:
            raise ValueError(
                "Reward shaping is enabled but the sampled FormulaClosureGoal carries no "
                "subgoal candidate arrays. Re-precompute the curriculum bank so the goal "
                "sampler stores them."
            )

        # Sample one reset descriptor from the collection and build the state it describes
        num_resets = jax.tree.leaves(descriptor_collection)[0].shape[0]
        reset_idx = jax.random.randint(key_reset, (), 0, num_resets)
        descriptor = jax.tree.map(lambda x: x[reset_idx], descriptor_collection)
        env_state = self._env.materialise(descriptor, params)

        # Wrap the raw env state in TimeLimitState (always present directly below this wrapper)
        env_state = TimeLimitState(
            state=env_state, timestep=jnp.array(0, dtype=jnp.int32)
        )

        # Compute observation for the chosen state
        obs = self._env.compute_obs(env_state, params)

        # Commit to a subgoal candidate for the initial closure state
        selected = jnp.zeros((), dtype=jnp.int32)
        if self.shaping_enabled:
            rho = self._rho(env_state, params, kappa, g_tilde)
            q0 = goal.closure_state
            selected = self._select_candidate(
                goal.cand_reach[q0], goal.cand_avoid[q0], rho
            )

        new_state = FormulaClosureCurriculumState(
            state=env_state,
            goal=goal,
            curriculum_stage=stage_idx,
            adopted_stage=stage_idx,
            curriculum_frontier=frontier,
            final_stage_passes=final_passes,
            last_returns=last_returns,
            last_raw_returns=last_raw_returns,
            returns_index=returns_idx,
            current_stage_episodes=stage_eps,
            contributed_at_frontier=contributed,
            episode_reward_so_far=jnp.zeros((), dtype=jnp.float32),
            episode_sparse_reward_so_far=jnp.zeros((), dtype=jnp.float32),
            kappa=kappa,
            g_tilde=g_tilde,
            g_tilde_set=g_tilde_set,
            selected_candidate=selected,
        )

        observation_goal = goal.to_observation_goal()
        return new_state, FormulaClosureObservation.from_obs(obs, observation_goal)

    def _initial_scale(
        self, state: FormulaClosureCurriculumState | None
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """``(kappa, g_tilde, g_tilde_set)`` for a reset: carried, or the identity scale."""
        if state is not None:
            return state.kappa, state.g_tilde, state.g_tilde_set
        ones = jnp.ones((self.num_pred_types,), dtype=jnp.float32)
        return ones, ones, jnp.zeros((self.num_pred_types,), dtype=jnp.bool)

    def _curriculum_at_reset(self, state: FormulaClosureCurriculumState | None):
        """`(stage, frontier, final_stage_passes, last_returns, last_raw_returns, returns_index,
        stage_episodes, contributed_at_frontier)`.

        The episode about to start is drawn at the rung this environment has adopted, which
        `platoltl.rl.curriculum_progress` moved up between rollouts. A reset makes no advancement
        decision of its own and leaves the pooled evidence untouched.
        """
        if state is None:
            stage = jnp.array(self.start_stage, dtype=jnp.int32)
            empty = jnp.zeros((self.pooled_window,), dtype=jnp.float32)
            return (
                stage,
                stage,
                jnp.zeros((), dtype=jnp.int32),
                empty,
                empty,
                jnp.zeros((), dtype=jnp.int32),
                jnp.zeros((), dtype=jnp.int32),
                jnp.zeros((), dtype=jnp.bool),
            )

        return (
            state.adopted_stage,
            state.curriculum_frontier,
            state.final_stage_passes,
            state.last_returns,
            state.last_raw_returns,
            state.returns_index,
            state.current_stage_episodes,
            state.contributed_at_frontier,
        )

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: FormulaClosureCurriculumState,
        action: jax.Array,
        params: TEnvParams,
    ) -> EnvTransition[FormulaClosureCurriculumState, TObsFeatures]:
        check_bare_action(action, self._env.action_space(params))
        transition = super().step(key, state, action, params)  # type: ignore
        assignment = self._env.map_assignment_to_index(transition.propositions)

        # Advance the formula closure automaton
        next_closure_state = state.goal.closure.get_next_state(
            state.goal.closure_state, assignment
        )

        # Check for task satisfaction / violation
        is_true = next_closure_state == state.goal.closure.true_state
        is_false = next_closure_state == state.goal.closure.false_state
        # An environment-decided ending — a fall, a collision — closes the episode alongside
        # the task-decided ones, so it belongs in the advancement window, the accumulators and
        # the shaping's terminal mask. It also voids a success on the same step.
        env_terminated = transition.terminated
        sparse_reward = step_outcome(is_true, is_false, env_terminated)
        terminated = jnp.logical_or(jnp.logical_or(is_true, is_false), env_terminated)

        reward = sparse_reward
        g_new, pred_idx = None, None
        selected = state.selected_candidate
        if self.shaping_enabled:
            reward, g_new, pred_idx, selected = self._shape(
                sparse_reward,
                state,
                transition.state,
                next_closure_state,
                params,
                is_true,
                is_false,
                env_terminated,
            )

        # Update goal with new closure state and graph
        next_graph = state.goal.closure.get_graph(next_closure_state)
        goal = eqx.tree_at(
            lambda g: (g.closure_state, g.graph),
            state.goal,
            (next_closure_state, next_graph),
        )
        observation_goal = goal.to_observation_goal()

        # Curriculum bookkeeping — count any episode ending, including timeout. The sparse
        # closure reward is already the signed outcome the advancement decision is defined on.
        episode_done = jnp.logical_or(terminated, transition.truncated)

        # Per-episode cumulative returns: surfaced at the done step, reset in the carried state.
        episode_return_with_this_step = state.episode_reward_so_far + reward
        episode_return_at_done = jnp.where(
            episode_done, episode_return_with_this_step, 0.0
        )
        new_episode_reward_so_far = jnp.where(
            episode_done, 0.0, episode_return_with_this_step
        )
        sparse_return_with_this_step = (
            state.episode_sparse_reward_so_far + sparse_reward
        )
        sparse_return_at_done = jnp.where(
            episode_done, sparse_return_with_this_step, 0.0
        )
        new_episode_sparse_reward_so_far = jnp.where(
            episode_done, 0.0, sparse_return_with_this_step
        )

        curriculum_info = {
            "curriculum_episode_done": episode_done,
            "curriculum_episode_stage": state.curriculum_stage,
            "curriculum_frontier_threshold": self.curriculum.threshold(
                state.curriculum_frontier
            ),
            # +1 success / -1 violation / 0 otherwise — used downstream for per-task SR.
            "signed_outcome": sparse_reward,
            # An environment-decided ending shares signed_outcome 0 with a timeout, so metrics
            # that want to tell a crash from running out of steps need this alongside it.
            "env_terminated": env_terminated,
            "episode_return": episode_return_at_done,
        }
        if self.shaping_enabled:
            # sparse_reward is the un-shaped reward, which the outcome metrics and the sparse
            # critic are defined against.
            curriculum_info = curriculum_info | {
                "sparse_reward": sparse_reward,
                "sparse_episode_return": sparse_return_at_done,
            }
        if g_new is not None:
            # The per-step margin samples the RL algorithm pools to update κ and g̃ between
            # rollouts; every calibration consumer gates on the key's presence.
            curriculum_info = curriculum_info | {
                "shaping_g": g_new,
                "shaping_pred_idx": pred_idx,
            }

        new_state = FormulaClosureCurriculumState(
            state=transition.state,
            goal=goal,
            curriculum_stage=state.curriculum_stage,
            adopted_stage=state.adopted_stage,
            curriculum_frontier=state.curriculum_frontier,
            final_stage_passes=state.final_stage_passes,
            last_returns=state.last_returns,
            last_raw_returns=state.last_raw_returns,
            returns_index=state.returns_index,
            current_stage_episodes=state.current_stage_episodes,
            contributed_at_frontier=state.contributed_at_frontier,
            episode_reward_so_far=new_episode_reward_so_far,
            episode_sparse_reward_so_far=new_episode_sparse_reward_so_far,
            kappa=state.kappa,
            g_tilde=state.g_tilde,
            g_tilde_set=state.g_tilde_set,
            selected_candidate=selected,
        )

        return EnvTransition(
            state=new_state,
            observation=FormulaClosureObservation.from_obs(
                transition.observation, observation_goal
            ),
            reward=reward,
            terminated=terminated,
            truncated=transition.truncated,
            terminal_observation=FormulaClosureObservation.from_obs(
                transition.terminal_observation, observation_goal
            ),
            propositions=transition.propositions,
            info=transition.info | curriculum_info,
        )

    def _rho(
        self,
        env_state: WrapperState,
        params: TEnvParams,
        kappa: jax.Array,
        g_tilde: jax.Array,
    ) -> jax.Array:
        """Per-proposition bounded robustness of one environment state."""
        pred_idx = jnp.asarray(self._env.alphabet.predicate_of_proposition)
        g = self._env.compute_robustness(env_state, params)
        return bounded_robustness(g, kappa[pred_idx], g_tilde[pred_idx])

    def _candidate_potentials(
        self, reach_rows: jax.Array, avoid_mats: jax.Array, rho: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """``(phi_r, phi_v)`` of one state's candidates, each shape ``(max_candidates,)``.

        A candidate's reach is one conjunction clause ``(max_reach_literals,)`` and its avoid
        a DNF of hazard clauses ``(max_avoid_clauses, max_avoid_literals)``, evaluated with
        the same operators as the sequence wrappers. Within a clause, -1 pads are the
        conjunction's +1 identity; an all-padding avoid clause reads -1 (maximally safe)
        before the disjunction. A padded candidate's reach reads +1, which the caller must
        mask before selecting.
        """
        cs, ds = self.conj_smoothing, self.disj_smoothing
        pm, ps = self.persistence_mask, self.persistence_split

        def clause(row: jax.Array) -> jax.Array:
            return clause_robustness(
                row, jnp.zeros_like(row, dtype=bool), rho, cs, pm, ps
            )

        def one_candidate(r_row: jax.Array, a_mat: jax.Array):
            phi_r = clause(r_row)
            clause_vals = jax.vmap(clause)(a_mat)
            nonempty = (a_mat >= 0).any(axis=-1)
            phi_v = smooth_or(jnp.where(nonempty, clause_vals, -1.0), ds)
            return phi_r, phi_v

        return jax.vmap(one_candidate)(reach_rows, avoid_mats)

    def _select_candidate(
        self, reach_rows: jax.Array, avoid_mats: jax.Array, rho: jax.Array
    ) -> jax.Array:
        """Index of the candidate with the best combined potential; 0 if the state has none
        (terminal states -- their potentials are zeroed by the terminal mask)."""
        phi_r, phi_v = self._candidate_potentials(reach_rows, avoid_mats, rho)
        score = self.scale_reach * phi_r - self.scale_avoid * phi_v
        valid = (reach_rows >= 0).any(axis=-1)
        return jnp.argmax(jnp.where(valid, score, -jnp.inf)).astype(jnp.int32)

    def _shape(  # noqa: PLR0913
        self,
        reward: jax.Array,
        state: FormulaClosureCurriculumState,
        next_env_state: WrapperState,
        next_closure_state: jax.Array,
        params: TEnvParams,
        is_true: jax.Array,
        is_false: jax.Array,
        env_terminated: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Potential-based shaping added to the sparse reward.

        Returns `(reward, g_new, pred_idx, selected_candidate)`. The old potential is taken on
        the old closure state's committed candidate; the new one on the new state's, re-selected
        by best combined potential only when the closure state changed, so the potential
        telescopes within a state and commits once per transition.
        """
        goal = state.goal
        q_old, q_new = goal.closure_state, next_closure_state
        c_old = state.selected_candidate
        pred_idx = jnp.asarray(self._env.alphabet.predicate_of_proposition)
        kappa_vec = state.kappa[pred_idx]
        g_tilde_vec = state.g_tilde[pred_idx]

        g_old = self._env.compute_robustness(state.state, params)
        g_new = self._env.compute_robustness(next_env_state, params)
        rho_old = bounded_robustness(g_old, kappa_vec, g_tilde_vec)
        rho_new = bounded_robustness(g_new, kappa_vec, g_tilde_vec)

        phi_r_old_all, phi_v_old_all = self._candidate_potentials(
            goal.cand_reach[q_old], goal.cand_avoid[q_old], rho_old
        )
        phi_r_old, phi_v_old = phi_r_old_all[c_old], phi_v_old_all[c_old]

        c_new = jnp.where(
            q_new == q_old,
            c_old,
            self._select_candidate(
                goal.cand_reach[q_new], goal.cand_avoid[q_new], rho_new
            ),
        )
        phi_r_new_all, phi_v_new_all = self._candidate_potentials(
            goal.cand_reach[q_new], goal.cand_avoid[q_new], rho_new
        )
        phi_r_new, phi_v_new = phi_r_new_all[c_new], phi_v_new_all[c_new]

        if self.cap_potentials:
            phi_r_old = jnp.minimum(phi_r_old, 0.0)
            phi_r_new = jnp.minimum(phi_r_new, 0.0)
            phi_v_old = jnp.minimum(phi_v_old, 0.0)
            phi_v_new = jnp.minimum(phi_v_new, 0.0)

        # A terminal transition is not bootstrapped, so its new potential must read zero or the
        # telescoping leaves a residual at exactly the states the sparse reward is decided on.
        # Truncation is bootstrapped and keeps both.
        terminal = jnp.logical_or(jnp.logical_or(is_true, is_false), env_terminated)
        phi_r_new = jnp.where(terminal, 0.0, phi_r_new)
        phi_v_new = jnp.where(terminal, 0.0, phi_v_new)

        reach_term = self.scale_reach * (self.gamma * phi_r_new - phi_r_old)
        avoid_term = self.scale_avoid * (self.gamma * phi_v_new - phi_v_old)
        return reward + reach_term - avoid_term, g_new, pred_idx, c_new
