from typing import NamedTuple, cast

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.reach_avoid.clause_robustness import bounded_robustness
from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.samplers.goal import Goal
from platoltl.alg.common.samplers.pred_inst_curriculum import (
    PredInstCurriculum,
)
from platoltl.environments.environment import (
    Environment,
    EnvObservation,
    EnvParams,
    EnvTransition,
)
from platoltl.environments.spaces import Space
from platoltl.environments.wrappers.time_limit_wrapper import (
    TimeLimitState,
    truncate_on_stall,
)
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState
from platoltl.eval.outcomes import step_outcome


class PredInstCurriculumState[TObsFeatures: NamedTuple](WrapperState):
    """State for PredInstCurriculumWrapper."""

    goal: Goal  # current goal (contains reach-avoid sequence + pred_inst_params)

    # Curriculum-related state. The stage this environment draws from is per-environment; the
    # frontier and the evidence it advances on are global, written between rollouts by
    # `platoltl.rl.curriculum_progress` and carried here replicated because that is what survives
    # autoreset.
    curriculum_stage: jax.Array  # int, the stage the running episode was drawn at
    adopted_stage: jax.Array  # int, the stage the next reset will draw from
    curriculum_frontier: (
        jax.Array
    )  # int, the stage the population is gathering evidence at
    final_stage_passes: jax.Array  # int, success-gate passes at the final stage
    last_returns: (
        jax.Array
    )  # shape (N,), 1 per successful episode of the last N drawn at the frontier
    last_raw_returns: jax.Array  # shape (N,), signed outcome (±1 success/violation, 0 timeout) of the same episodes
    returns_index: jax.Array  # int, index to write next return into last_returns
    current_stage_episodes: (
        jax.Array
    )  # int, number of episodes drawn at the frontier since it last moved
    contributed_at_frontier: jax.Array  # bool, per environment: has it completed an episode at the frontier since it last moved
    # Running sum of per-step rewards within the current episode. Resets to 0
    # on episode_done. Surfaced via info["episode_return"] at the done step so
    # downstream metrics can report actual cumulative return (including partial
    # reach-stay shaping credit) rather than just terminal reward.
    episode_reward_so_far: jax.Array  # scalar float
    # The same running sum over the un-shaped reward, surfaced via
    # info["sparse_episode_return"]. Equal to episode_reward_so_far unless shaping is on, and
    # it is this one the reported return is comparable across shaped and unshaped runs on.
    episode_sparse_reward_so_far: jax.Array  # scalar float
    # Consecutive steps without the sequence advancing; `EnvParams.progress_timeout` truncates on it.
    steps_since_progress: jax.Array  # scalar int

    # Two-level per-predicate robustness scale for reward shaping, shape (num_predicates,).
    # Written by the RL algorithm between rollouts and frozen within one, so every sample in a
    # rollout shares one scale; carried here because that is what survives autoreset.
    #   g_tilde: static a-priori scale, estimated once per predicate and then frozen.
    #   g_tilde_set: per-predicate flag, False until g_tilde has been estimated.
    #   kappa: dynamic dimensionless factor, centred at 1.
    kappa: jax.Array
    g_tilde: jax.Array
    g_tilde_set: jax.Array

    # Epsilon-related state
    obs: EnvObservation[TObsFeatures]  # last observation
    propositions: jax.Array  # last propositions
    info: dict  # last info


class SequenceObservation[TObsFeatures: NamedTuple](EnvObservation[TObsFeatures]):
    """Observation returned by PredInstCurriculumWrapper."""

    goal: Goal
    epsilon_mask: jax.Array  # bool, indicates if epsilon transition can be taken

    @classmethod
    def from_obs(
        cls,
        obs: EnvObservation[TObsFeatures],
        goal: Goal,
        epsilon_enabled: jax.Array,
    ):
        return cls(
            features=obs.features,
            discrete_mask=obs.discrete_mask,
            goal=goal,
            epsilon_mask=epsilon_enabled,
        )


class PredInstCurriculumWrapper[
    TResetDescriptor: eqx.Module,
    TEnvParams: EnvParams,
    TObsFeatures: NamedTuple,
    TResetOptions: NamedTuple,
    TObsSpace: Space,
](EnvWrapper[TEnvParams, TObsFeatures, TResetOptions, TObsSpace]):
    """A wrapper that adds reach-avoid sequences sampled from a curriculum to the
    environment."""

    curriculum: PredInstCurriculum[TResetDescriptor]
    # Curriculum advancement. The decision itself is made between rollouts by
    # `platoltl.rl.curriculum_progress`, which reads these; this wrapper sizes the window and
    # reports outcomes.
    # Frontier episodes, pooled across environments, that the decision averages over.
    pooled_window: int
    start_stage: int
    # Per-update probability that an environment behind the frontier takes a rung.
    adopt: float
    # Fraction of environments that must have reported at the frontier before it may move.
    min_coverage: float

    # Potential-based reward shaping. Static config: with `shaping_enabled=False` the step
    # reward is the sparse reward unchanged.
    shaping_enabled: bool
    # "robustness" is the dense margin-based shaping below; "automaton" takes the potential
    # from the remaining sequence depth alone (Icarte et al. 2022, §4.4) and reads no margins,
    # so every key below `scale_reach` is inert under it.
    shaping_mode: str
    scale_reach: float  # α_r, the reach progression scale
    scale_avoid: float  # α_a, the hazard repulsion scale
    # Must match the RL algorithm's discount; shaping is sound while α·γ < 1.
    gamma: float
    reach_same_seq: bool  # take the new reach potential on β± rather than β′
    conj_smoothing: float  # clause-level ∧ blend; 0 is the hard min
    disj_smoothing: float  # DNF-level ∨ blend; 0 is the hard max
    # Take only the unsatisfied half of each potential (min with 0). Off by default: the raw
    # robustness is the potential, and terminal transitions read zero via the mask alone.
    cap_potentials: bool
    # Stage a clause's persistent literals ahead of the rest (`PredicateSpec.persistent`), the two
    # phases meeting at `-persistence_split`. `None` when off, which is what the sequence's
    # robustness reads as "plain conjunction" without tracing the gate at all.
    persistence_mask: jax.Array | None
    persistence_split: float

    def __init__(  # noqa: PLR0913
        self,
        env: Environment,
        curriculum: PredInstCurriculum[TResetDescriptor],
        pooled_window: int,
        start_stage: int = 1,  # 1-based index for user convenience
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
        if shaping_mode not in ("robustness", "automaton"):
            raise ValueError(
                f"Unknown shaping_mode {shaping_mode!r}; expected 'robustness' or 'automaton'."
            )
        self.shaping_enabled = shaping_enabled
        self.shaping_mode = shaping_mode
        self.scale_reach = scale_reach
        self.scale_avoid = scale_avoid
        self.gamma = gamma
        self.reach_same_seq = reach_same_seq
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
        # Built once here, from the alphabet, rather than carried in the wrapper *state*: it is a
        # declaration about the environment, constant for the run, and the state pytree is what
        # crosses autoreset.
        self.persistence_mask = (
            jnp.asarray(env.alphabet.persistent_of_proposition)
            if persistence_gating
            else None
        )

    @property
    def num_pred_types(self) -> int:
        """Granularity of the robustness scale: one entry per declared predicate.

        The alphabet already keys margins this way, so κ and g̃ index by the same layout
        `Alphabet.predicate_of_proposition` produces.
        """
        return len(self._env.alphabet.predicates)

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: PredInstCurriculumState | None,
        params: TEnvParams,
        options: TResetOptions | None = None,  # noqa: ARG002
    ) -> tuple[PredInstCurriculumState, SequenceObservation[TObsFeatures]]:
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

        # Sample a sequence and its corresponding collection of valid reset descriptors
        goal, descriptor_collection = self.curriculum.sample(stage_idx, key_seq)

        # Sample one reset descriptor from the collection and build the state it describes
        num_resets = jax.tree.leaves(descriptor_collection)[0].shape[0]
        reset_idx = jax.random.randint(key_reset, (), 0, num_resets)
        descriptor = jax.tree.map(lambda x: x[reset_idx], descriptor_collection)
        env_state = self._env.materialise(descriptor, params)

        # Wrap the raw env state in TimeLimitState (always present directly below this wrapper)
        env_state = TimeLimitState(
            state=env_state, timestep=jnp.array(0, dtype=jnp.int32)
        )

        # Compute observation and propositions for the chosen state
        obs = self._env.compute_obs(env_state, params)
        propositions = self._env.compute_propositions(env_state, params)
        assignment = self._env.map_assignment_to_index(propositions)

        new_state = PredInstCurriculumState(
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
            steps_since_progress=jnp.zeros((), dtype=jnp.int32),
            kappa=kappa,
            g_tilde=g_tilde,
            g_tilde_set=g_tilde_set,
            obs=obs,
            propositions=propositions,
            info={},
        )

        seq_obs = SequenceObservation.from_obs(
            obs, goal, self._is_epsilon_enabled(goal.seq, assignment)
        )
        return new_state, seq_obs

    def _initial_scale(
        self, state: PredInstCurriculumState | None
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """``(kappa, g_tilde, g_tilde_set)`` for a reset: carried, or the identity scale."""
        if state is not None:
            return state.kappa, state.g_tilde, state.g_tilde_set
        ones = jnp.ones((self.num_pred_types,), dtype=jnp.float32)
        return ones, ones, jnp.zeros((self.num_pred_types,), dtype=jnp.bool)

    def _curriculum_at_reset(self, state: PredInstCurriculumState | None):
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
        state: PredInstCurriculumState,
        action: tuple[jax.Array, jax.Array],  # (env_action, epsilon (int32))
        params: TEnvParams,
    ) -> EnvTransition[PredInstCurriculumState, TObsFeatures]:
        env_action, epsilon_action = action

        # Perform either a real environment step or a "do-nothing" epsilon step. The transition
        # carries the env state, so the select goes through the env-owned hook.
        env_transition = super().step(key, state, env_action, params)  # type: ignore
        transition = self.select_state(
            epsilon_action.astype(jnp.bool),
            self._epsilon_step(state, env_transition),
            env_transition,
        )

        # Advance the LTL sequence based on the action taken
        seq = jax.lax.cond(
            epsilon_action.astype(jnp.bool),
            lambda: state.goal.seq.advance(),
            lambda: state.goal.seq,
        )
        seq = cast(JaxReachAvoidSequence, seq)

        # Check for LTL task satisfaction and advance sequence
        reach = seq.reach[0]
        avoid = seq.avoid[0]
        assignment = self._env.map_assignment_to_index(transition.propositions)
        avoided = jnp.logical_not(jnp.any(avoid == assignment))
        reached = jnp.logical_and(jnp.any(reach == assignment), avoided)
        # Identify reach-stay accepting steps before the final advance: depth=1 with
        # repeat_last>1 captures the stay sub-LDBA (e.g. stage-5 rgb_zone reach-stay
        # has repeat_last=30). Each such step gets 1/repeat_last reward so the total
        # over a successful stay sums to exactly +1 — preserving the C51 v range.
        is_stay_accepting_step = jnp.logical_and(
            reached,
            jnp.logical_and(seq.depth == 1, seq.repeat_last > 1),
        )
        repeat_last_f = seq.repeat_last.astype(jnp.float32)
        seq = jax.lax.cond(reached, lambda: seq.advance(), lambda: seq)
        steps_since_progress = jnp.where(
            jnp.logical_or(reached, epsilon_action.astype(jnp.bool)),
            0,
            state.steps_since_progress + 1,
        )
        truncated = truncate_on_stall(
            transition.truncated, steps_since_progress, params
        )

        # Update goal with the advanced sequence (preserving pred_inst_params)
        goal = eqx.tree_at(lambda g: g.seq, state.goal, seq)

        # Calculate reward and termination status.
        # Reach-stay shaping: distribute the +1 success reward over the stay phase
        # to give the policy positive gradient for entering and staying in the zone,
        # rather than only a sparse +1 at the end of a 30-step hold. The terminal
        # +1 is suppressed for reach-stay completions (the per-step rewards already
        # sum to +1 across the stay); reach-avoid completions still get the full +1.
        reached_end = jnp.all(seq.reach[0] == -1)
        # An environment-decided ending — leaving the world, a fall, a collision — closes the
        # episode alongside the task-decided ones, so it belongs in every use of `terminated`
        # below: the advancement window, the return accumulator and the shaping's terminal mask.
        # It also voids a success on the same step.
        env_terminated = transition.terminated
        signed_outcome = step_outcome(reached_end, ~avoided, env_terminated)
        is_reach_stay_task = state.goal.seq.repeat_last > 1
        terminal_reward = jnp.where(
            jnp.logical_and(is_reach_stay_task, signed_outcome > 0),
            0.0,
            signed_outcome,
        )
        shaping_reward = jnp.where(
            jnp.logical_and(is_stay_accepting_step, ~env_terminated),
            1.0 / jnp.maximum(repeat_last_f, 1.0),
            0.0,
        )
        reward = terminal_reward + shaping_reward
        terminated = jnp.logical_or(
            jnp.logical_or(reached_end, ~avoided), env_terminated
        )

        sparse_reward = reward
        g_new, pred_idx = None, None
        if self.shaping_enabled:
            if self.shaping_mode == "automaton":
                reward = self._shape_automaton(
                    reward, state, seq, avoided, reached_end, env_terminated
                )
            else:
                reward, g_new, pred_idx = self._shape(
                    reward,
                    state,
                    transition.state,
                    seq,
                    params,
                    avoided,
                    reached_end,
                    env_terminated,
                )

        # Curriculum bookkeeping uses success/violation indicators rather than the
        # raw reward so the advancement threshold and adaptive schedulers stay on
        # the same {0, 1} / {-1, 0, 1} scale they were calibrated against.
        episode_done = jnp.logical_or(terminated, truncated)

        # Per-episode cumulative return: add this step's reward to the running
        # accumulator. Surface the total at the done step (for downstream metrics),
        # reset to 0 in the carried state so the next episode starts fresh.
        episode_return_with_this_step = state.episode_reward_so_far + reward
        episode_return_at_done = jnp.where(
            episode_done, episode_return_with_this_step, 0.0
        )
        new_episode_reward_so_far = jnp.where(
            episode_done,
            jnp.zeros_like(state.episode_reward_so_far),
            episode_return_with_this_step,
        )
        sparse_return_with_this_step = (
            state.episode_sparse_reward_so_far + sparse_reward
        )
        sparse_return_at_done = jnp.where(
            episode_done, sparse_return_with_this_step, 0.0
        )
        new_episode_sparse_reward_so_far = jnp.where(
            episode_done,
            jnp.zeros_like(state.episode_sparse_reward_so_far),
            sparse_return_with_this_step,
        )

        # Construct the new state for the wrapper
        new_state = PredInstCurriculumState(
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
            steps_since_progress=steps_since_progress,
            kappa=state.kappa,
            g_tilde=state.g_tilde,
            g_tilde_set=state.g_tilde_set,
            obs=transition.observation,
            propositions=transition.propositions,
            info=transition.info,
        )

        # Surface curriculum-state stats via info so downstream consumers (training
        # callbacks, the advancement decision between rollouts) can read them without
        # navigating the wrapper-state pytree.
        # is_reach_stay tags the current episode by sampled goal: repeat_last > 1
        # marks reach-stay (e.g. num_stay=30 for rgb_zone stage 5). The flag is
        # invariant across an episode and is consumed by training callbacks to
        # split SR / return stats by task type.
        is_reach_stay = new_state.goal.seq.repeat_last > 1
        curriculum_info = {
            "is_reach_stay": is_reach_stay,
            # The three samples `platoltl.rl.curriculum_progress` pools between rollouts. The stage
            # is the one the ending episode was *drawn* at, which an adoption mid-episode does not
            # change; a threshold of inf marks the final stage, where nothing advances.
            "curriculum_episode_done": episode_done,
            "curriculum_episode_stage": state.curriculum_stage,
            "curriculum_frontier_threshold": self.curriculum.threshold(
                state.curriculum_frontier
            ),
            # signed_outcome is +1 success / -1 violation / 0 otherwise — used
            # downstream for per-task SR (success-rate) computation.
            "signed_outcome": signed_outcome,
            # An environment-decided ending shares signed_outcome 0 with a timeout, so metrics
            # that want to tell a crash from running out of steps need this alongside it.
            "env_terminated": env_terminated,
            # episode_return is the cumulative per-step reward of the just-finished
            # episode (only meaningful at episode_done; 0 mid-episode). Lets
            # downstream metrics report actual return — including partial shaping
            # credit on incomplete reach-stay attempts.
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
            # rollouts. Absent in automaton mode, which is also what keeps the calibration
            # machinery off there: every consumer gates on the key's presence.
            curriculum_info = curriculum_info | {
                "shaping_g": g_new,
                "shaping_pred_idx": pred_idx,
            }

        return EnvTransition(
            state=new_state,
            observation=SequenceObservation.from_obs(
                transition.observation,
                new_state.goal,
                self._is_epsilon_enabled(new_state.goal.seq, assignment),
            ),
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            terminal_observation=SequenceObservation.from_obs(
                transition.terminal_observation,
                new_state.goal,
                self._is_epsilon_enabled(new_state.goal.seq, assignment),
            ),
            propositions=transition.propositions,
            info=transition.info | curriculum_info,
        )

    def _shape(
        self,
        reward: jax.Array,
        state: PredInstCurriculumState,
        next_env_state: WrapperState,
        seq: JaxReachAvoidSequence,
        params: TEnvParams,
        avoided: jax.Array,
        reached_end: jax.Array,
        env_terminated: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Potential-based shaping added to the sparse reward. Returns `(reward, g_new, pred_idx)`.

        Two sequences are in play. β± is the pre-transition sequence (`state.goal.seq`), β′ the
        one this step advanced to (`seq`). The old potential is always taken on β± and the new
        one on β′, so the terms telescope across a subgoal transition instead of restarting at
        each one. `reach_same_seq` puts the new reach potential back on β±, which drops the dip
        on entering a subgoal in exchange for a progression bonus the return is not invariant to.

        The avoid term is subtracted: `avoid_robustness` is the robustness of the hazard, so a
        step towards it raises Φ_v and must lower the reward.
        """
        beta_pm = cast(JaxReachAvoidSequence, state.goal.seq)
        pred_idx = jnp.asarray(self._env.alphabet.predicate_of_proposition)
        kappa_vec = state.kappa[pred_idx]
        g_tilde_vec = state.g_tilde[pred_idx]

        g_old = self._env.compute_robustness(state.state, params)
        g_new = self._env.compute_robustness(next_env_state, params)
        rho_old = self._bounded_robustness(g_old, kappa_vec, g_tilde_vec)
        rho_new = self._bounded_robustness(g_new, kappa_vec, g_tilde_vec)

        cs, ds = self.conj_smoothing, self.disj_smoothing
        pm, ps = self.persistence_mask, self.persistence_split
        reach_seq_new = beta_pm if self.reach_same_seq else seq
        phi_r_old = beta_pm.reach_robustness(rho_old, cs, ds, pm, ps)
        phi_r_new = reach_seq_new.reach_robustness(rho_new, cs, ds, pm, ps)
        phi_v_old = beta_pm.avoid_robustness(rho_old, cs, ds, pm, ps)
        phi_v_new = seq.avoid_robustness(rho_new, cs, ds, pm, ps)
        if self.cap_potentials:
            phi_r_old = jnp.minimum(phi_r_old, 0.0)
            phi_r_new = jnp.minimum(phi_r_new, 0.0)
            phi_v_old = jnp.minimum(phi_v_old, 0.0)
            phi_v_new = jnp.minimum(phi_v_new, 0.0)

        # A terminal transition is not bootstrapped, so its new potential must read zero or the
        # telescoping leaves a residual at exactly the states the sparse reward is decided on.
        # Truncation is bootstrapped and keeps both.
        terminal = jnp.logical_or(jnp.logical_or(reached_end, ~avoided), env_terminated)
        phi_r_new = jnp.where(terminal, 0.0, phi_r_new)
        phi_v_new = jnp.where(terminal, 0.0, phi_v_new)

        reach_term = self.scale_reach * (self.gamma * phi_r_new - phi_r_old)
        avoid_term = self.scale_avoid * (self.gamma * phi_v_new - phi_v_old)
        return reward + reach_term - avoid_term, g_new, pred_idx

    def _shape_automaton(
        self,
        reward: jax.Array,
        state: PredInstCurriculumState,
        seq: JaxReachAvoidSequence,
        avoided: jax.Array,
        reached_end: jax.Array,
        env_terminated: jax.Array,
    ) -> jax.Array:
        """Automaton-level shaping (Icarte et al. 2022, §4.4) collapsed to the committed sequence.

        The reward machine is the linear chain of remaining sequence transitions, so Algorithm 4's
        value iteration closes to ``v*(d) = γ^(d-1)`` and ``Φ = -v*``, applied unscaled as their
        equation (7). Terminal potentials read zero, the violation sink included: equal terminal
        potentials are a requirement of the method, so the positive release on violation stays.
        """
        d_old = self._remaining_transitions(state.goal.seq).astype(jnp.float32)
        d_new = self._remaining_transitions(seq).astype(jnp.float32)
        # d_old >= 1 at any live step; d_new = 0 only where the terminal mask reads zero anyway.
        phi_old = -(self.gamma ** (d_old - 1.0))
        phi_new = -(self.gamma ** jnp.maximum(d_new - 1.0, 0.0))
        terminal = jnp.logical_or(jnp.logical_or(reached_end, ~avoided), env_terminated)
        phi_new = jnp.where(terminal, 0.0, phi_new)
        return reward + self.gamma * phi_new - phi_old

    @staticmethod
    def _remaining_transitions(seq: JaxReachAvoidSequence) -> jax.Array:
        """Sequence transitions left before accepting: the pending steps plus the last step's
        remaining repeats. Zero once the sequence is exhausted. The samplers encode a
        non-repeating last step as repeat_last=0, which counts as one transition, matching
        `advance()`."""
        repeats = jnp.maximum(seq.repeat_last, 1)
        return jnp.maximum(seq.depth - 1 + repeats - seq.last_index, 0)

    def _bounded_robustness(
        self, g: jax.Array, kappa: jax.Array, g_tilde: jax.Array
    ) -> jax.Array:
        """Bounded robustness ``ρ = g / (κ·g̃ + |g|)``; see `clause_robustness.bounded_robustness`."""
        return bounded_robustness(g, kappa, g_tilde)

    def _epsilon_step(
        self,
        state: PredInstCurriculumState,
        env_transition: EnvTransition[WrapperState, TObsFeatures],
    ) -> EnvTransition[WrapperState, TObsFeatures]:
        """Transition corresponding to an epsilon action. The agent stays in place."""
        epsilon_state = eqx.tree_at(
            lambda s: s.state,
            env_transition.state,
            state.unwrapped(),
        )

        return EnvTransition(
            state=epsilon_state,
            observation=state.obs,
            reward=jnp.zeros(()),
            terminated=jnp.zeros((), dtype=jnp.bool),
            truncated=jnp.zeros((), dtype=jnp.bool),
            terminal_observation=state.obs,
            propositions=state.propositions,
            info=state.info,
        )

    def _is_epsilon_enabled(
        self, seq: JaxReachAvoidSequence, assignment_index: jax.Array
    ) -> jax.Array:
        """Returns a boolean indicating if an epsilon action can be taken. This is only
        true if the current step in the reach-avoid sequence is an epsilon transition,
        and the current environment assignment does not violate the next avoid set.
        """
        # Epsilon transitions are marked by a special index in the reach set
        is_epsilon = seq.reach[0, 0] == len(self._env.assignments)
        # It's only valid if the current state doesn't violate the *next* avoid set
        is_valid = jnp.logical_or(
            seq.depth <= 1, jnp.all(seq.avoid[1] != assignment_index)
        )
        return jnp.logical_and(is_epsilon, is_valid)
