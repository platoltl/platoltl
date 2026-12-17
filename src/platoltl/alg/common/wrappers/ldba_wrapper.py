from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.environments.environment import Environment, EnvObservation, EnvTransition
from platoltl.environments.spaces import Space
from platoltl.environments.wrappers import EnvWrapper
from platoltl.environments.wrappers.time_limit_wrapper import truncate_on_stall
from platoltl.environments.wrappers.wrapper import WrapperState
from platoltl.ltl.automata.jax_ldba import JaxLDBA


class ResetOptions(NamedTuple):
    # the task as returned by preprocess_formulas: LDBA and batched reach avoid sequences
    # for each LDBA state
    task: tuple[JaxLDBA, JaxReachAvoidSequence]


class LDBAWrapperState[TObsFeatures: NamedTuple](WrapperState):
    ldba: JaxLDBA
    state_to_seqs: JaxReachAvoidSequence
    ldba_state: jax.Array
    # Clean-shadow LDBA state, progressed by the clean (ground-truth) propositions.
    # Only meaningful when the wrapper was built with track_clean_labels=True; it
    # otherwise mirrors ldba_state and is never surfaced. See track_clean_labels.
    ldba_state_clean: jax.Array
    # Consecutive steps the LDBA neither changed state nor accepted; `EnvParams.progress_timeout`
    # truncates on it.
    steps_since_progress: jax.Array

    # Epsilon-related state
    obs: EnvObservation[TObsFeatures]  # last observation
    propositions: jax.Array  # last propositions
    info: dict  # last info


class LDBAWrapper[
    TEnvParams,
    TObsFeatures: NamedTuple,
    TObsSpace: Space,
](EnvWrapper[TEnvParams, TObsFeatures, ResetOptions, TObsSpace]):
    """A wrapper that tracks task progression through an LDBA."""

    overwrite_finite: bool
    # When True, run a second "clean-shadow" LDBA progressed by the environment's
    # clean (ground-truth) propositions in parallel with the primary (perceived)
    # LDBA. The perceived channel still drives behaviour, reward and termination; the
    # shadow is scoring-only and its per-step reward (+1 clean-accept / -1 clean-sink /
    # 0) is surfaced via info["clean_reward"] for the Fig-1 noisy-label ablation, beside the
    # counters of `_label_divergence`. Left
    # False (default) it costs nothing and info is unchanged.
    track_clean_labels: bool

    def __init__(
        self,
        env: (
            EnvWrapper[TEnvParams, TObsFeatures, ResetOptions, TObsSpace]
            | Environment[Any, Any, TEnvParams, TObsFeatures, ResetOptions, TObsSpace]
        ),
        overwrite_finite: bool = False,
        track_clean_labels: bool = False,
    ):
        super().__init__(env)
        self.overwrite_finite = overwrite_finite
        self.track_clean_labels = track_clean_labels

    @eqx.filter_jit
    def reset(
        self,
        key: jax.Array,
        state: LDBAWrapperState | None,
        params: TEnvParams,
        options: ResetOptions | None,
    ) -> tuple[LDBAWrapperState, EnvObservation[TObsFeatures]]:
        assert options is not None, "Reset options must be provided to LDBA wrapper."
        re_state, obs = super().reset(key, state, params, options)
        propositions = self._env.compute_propositions(re_state, params)
        ldba, seqs = options.task
        if self.overwrite_finite:
            ldba = ldba._replace(finite=jnp.ones_like(ldba.finite, dtype=jnp.bool))
        state = LDBAWrapperState(
            state=re_state,
            ldba=ldba,
            state_to_seqs=seqs,
            ldba_state=ldba.initial_state,
            ldba_state_clean=ldba.initial_state,
            steps_since_progress=jnp.zeros((), dtype=jnp.int32),
            obs=obs,
            propositions=propositions,
            info={},
        )
        return state, obs

    @eqx.filter_jit
    def cheap_reset(
        self,
        key: jax.Array,
        state: LDBAWrapperState,
        params: TEnvParams,
        options: ResetOptions | None = None,
    ) -> tuple[LDBAWrapperState, EnvObservation[TObsFeatures]]:
        raise NotImplementedError()

    @eqx.filter_jit
    def step(
        self,
        key: jax.Array,
        state: LDBAWrapperState,
        action: tuple[jax.Array, jax.Array],  # (env_action, epsilon (int32))
        params: TEnvParams,
    ) -> EnvTransition[LDBAWrapperState, TObsFeatures]:
        env_action, epsilon_action = action
        env_transition = super().step(key, state, env_action, params)
        eps_transition = self._epsilon_step(state, env_transition)
        # The transition carries the env state, so the select goes through the env-owned hook.
        transition: EnvTransition = self.select_state(
            epsilon_action.astype(jnp.bool), eps_transition, env_transition
        )
        assignment = self._env.map_assignment_to_index(transition.propositions)
        next_ldba_state, is_accepting = state.ldba.get_next_state(
            state.ldba_state, assignment
        )
        next_eps_state = state.ldba.get_next_epsilon_state(state.ldba_state)
        next_ldba_state = jnp.where(
            epsilon_action.astype(jnp.bool), next_eps_state, next_ldba_state
        )
        is_accepting = jnp.where(  # epsilon transitions cannot be accepting
            epsilon_action.astype(jnp.bool), False, is_accepting
        )
        reward = is_accepting.astype(jnp.int32)
        is_sink = state.ldba.is_sink_state(state.ldba_state)
        reward = jnp.where(is_sink, jnp.array(-1, dtype=jnp.int32), reward)
        terminated = jnp.logical_or(
            is_sink, jnp.logical_and(state.ldba.finite, is_accepting)
        )
        steps_since_progress = jnp.where(
            jnp.logical_or(next_ldba_state != state.ldba_state, is_accepting),
            0,
            state.steps_since_progress + 1,
        )
        truncated = truncate_on_stall(
            transition.truncated, steps_since_progress, params
        )

        # Clean-shadow LDBA: progress a parallel automaton on the ground-truth
        # propositions. Scoring-only — it never affects behaviour, reward or
        # termination (all driven by the perceived channel above). Its per-step reward
        # is surfaced via info["clean_reward"] so eval can score true task success.
        next_ldba_state_clean = state.ldba_state_clean
        # The environment's own termination, surfaced before the automaton's accept/sink is
        # OR'd into `terminated` below, after which the two cannot be told apart. Eval reads
        # it to separate a crash from a timeout. Kept out of `new_state.info`, which the
        # epsilon branch replays and which must keep the inner env's key set.
        out_info = {**transition.info, "env_terminated": transition.terminated}
        if self.track_clean_labels:
            clean_propositions = self._env.compute_propositions_clean(
                transition.state, params
            )
            clean_assignment = self._env.map_assignment_to_index(clean_propositions)
            next_ldba_state_clean, is_accepting_clean = state.ldba.get_next_state(
                state.ldba_state_clean, clean_assignment
            )
            next_eps_state_clean = state.ldba.get_next_epsilon_state(
                state.ldba_state_clean
            )
            next_ldba_state_clean = jnp.where(
                epsilon_action.astype(jnp.bool),
                next_eps_state_clean,
                next_ldba_state_clean,
            )
            is_accepting_clean = jnp.where(  # epsilon transitions cannot be accepting
                epsilon_action.astype(jnp.bool), False, is_accepting_clean
            )
            is_sink_clean = state.ldba.is_sink_state(state.ldba_state_clean)
            clean_reward = is_accepting_clean.astype(jnp.int32)
            clean_reward = jnp.where(
                is_sink_clean, jnp.array(-1, dtype=jnp.int32), clean_reward
            )
            out_info = {
                **out_info,
                "clean_reward": clean_reward,
                **self._label_divergence(
                    state,
                    transition.propositions,
                    clean_propositions,
                    (next_ldba_state, is_accepting),
                    (next_ldba_state_clean, is_accepting_clean),
                    epsilon_action.astype(jnp.bool),
                ),
            }

        new_state = LDBAWrapperState(
            state=transition.state,
            ldba=state.ldba,
            state_to_seqs=state.state_to_seqs,
            ldba_state=next_ldba_state,
            ldba_state_clean=next_ldba_state_clean,
            steps_since_progress=steps_since_progress,
            obs=transition.observation,
            info=transition.info,
            propositions=transition.propositions,
        )
        return EnvTransition(
            state=new_state,
            observation=transition.observation,
            reward=reward,
            terminated=jnp.logical_or(transition.terminated, terminated),
            truncated=truncated,
            terminal_observation=transition.terminal_observation,
            propositions=transition.propositions,
            info=out_info,
        )

    def _label_divergence(  # noqa: PLR0913
        self,
        state: LDBAWrapperState,
        propositions: jax.Array,
        clean_propositions: jax.Array,
        noisy_next: tuple[jax.Array, jax.Array],
        clean_next: tuple[jax.Array, jax.Array],
        epsilon: jax.Array,
    ) -> dict[str, jax.Array]:
        """Per-step label errors and automaton divergence of the perceived channel against the clean one.

        Label counts are over propositions: `label_fp` perceived-true and clean-false, `label_fn`
        the converse, `label_pos`/`label_neg` the clean-true/clean-false totals. They are zero on
        an epsilon step, which replays the previous labels.

        Automaton events are counted only on steps that start with both automata in the same
        state (`ldba_synced`). A side moves when it changes state or accepts. `ldba_fp_advance`:
        only the perceived side moves; `ldba_fn_advance`: only the clean side moves;
        `ldba_mismatch`: both move, to different states or with different acceptance.
        """
        index = jnp.arange(self._env.alphabet.num_propositions, dtype=jnp.int32)
        noisy = jnp.any(propositions[:, None] == index[None, :], axis=0)
        clean = jnp.any(clean_propositions[:, None] == index[None, :], axis=0)
        live = ~epsilon
        count = lambda mask: jnp.where(live, jnp.sum(mask), 0).astype(jnp.int32)

        (next_noisy, acc_noisy), (next_clean, acc_clean) = noisy_next, clean_next
        synced = state.ldba_state == state.ldba_state_clean
        moved_noisy = (next_noisy != state.ldba_state) | acc_noisy
        moved_clean = (next_clean != state.ldba_state_clean) | acc_clean
        differ = (next_noisy != next_clean) | (acc_noisy != acc_clean)
        return {
            "label_fp": count(noisy & ~clean),
            "label_fn": count(~noisy & clean),
            "label_pos": count(clean),
            "label_neg": count(~clean),
            "ldba_synced": synced,
            "ldba_fp_advance": synced & moved_noisy & ~moved_clean,
            "ldba_fn_advance": synced & moved_clean & ~moved_noisy,
            "ldba_mismatch": synced & moved_noisy & moved_clean & differ,
        }

    def _epsilon_step(
        self,
        state: LDBAWrapperState,
        env_transition: EnvTransition[WrapperState, TObsFeatures],
    ) -> EnvTransition[WrapperState, TObsFeatures]:
        """Transition corresponding to an epsilon action."""
        if isinstance(env_transition.state, WrapperState):
            epsilon_state = eqx.tree_at(
                lambda s: s.state,
                env_transition.state,
                state.unwrapped(),
            )
        else:
            epsilon_state = state.unwrapped()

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
