from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp

from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.reach_avoid.world_types import admits_mask
from platoltl.alg.common.samplers.goal import ReachAvoidGoal
from platoltl.alg.common.wrappers.ldba_wrapper import LDBAWrapperState
from platoltl.alg.common.wrappers.pred_inst_curriculum_wrapper import SequenceObservation
from platoltl.environments.environment import EnvObservation, PredInstParams
from platoltl.environments.wrappers.wrapper import EnvWrapper
from platoltl.eval.agent import Agent
from platoltl.rl.actor_critic import ActorCritic
from platoltl.utils import eqx_utils


class AutomatonAgent(Agent[LDBAWrapperState]):
    """Agent for automaton-based algorithms (DeepLTL, LTL-GNN, etc.) that selects a new
    reach-avoid sequence when the LDBA state changes."""

    ldba_state: jax.Array
    seqs: JaxReachAvoidSequence
    eps_enabled: jax.Array
    vmap_choose_sequences: bool
    pred_inst_params: PredInstParams | None

    @override
    @classmethod
    def instantiate(
        cls,
        model: ActorCritic,
        vmap_choose_sequences: bool,
        noise_repeat_steps: int = 1,
        use_sde: bool = False,
    ) -> "Agent":
        noise_dim, sde_latent_dim, sde_action_dim = cls._exploration_dims(
            model, noise_repeat_steps, use_sde
        )
        return cls(  # type: ignore
            model=model,
            ldba_state=None,
            seqs=None,
            eps_enabled=None,
            vmap_choose_sequences=vmap_choose_sequences,
            pred_inst_params=None,
            noise_repeat_steps=noise_repeat_steps,
            noise_dim=noise_dim,
            use_sde=use_sde,
            sde_latent_dim=sde_latent_dim,
            sde_action_dim=sde_action_dim,
        )

    @override
    def _policy_obs(self, obsv: EnvObservation) -> SequenceObservation:
        goal = ReachAvoidGoal(pred_inst_params=self.pred_inst_params, seq=self.seqs)
        return SequenceObservation.from_obs(obsv, goal, self.eps_enabled)

    @override
    def _epsilon_mask(self, obsv: EnvObservation, features: jax.Array) -> jax.Array:
        return self.eps_enabled

    @override
    def update(
        self,
        obsv: EnvObservation,
        state: LDBAWrapperState,
        props: jax.Array,
        env: EnvWrapper,
    ) -> "AutomatonAgent":
        # Extract pred_inst_params from the inner PredInstEvalState
        pred_inst_params = state.state.pred_inst_params

        needs_update = state.ldba_state != self.ldba_state
        # `(num_envs, num_world_bits)`. `env.world_type` gives a single vector when the
        # environment has no bits to remember -- it is `(0,)` there, so the broadcast supplies the
        # batch axis without the six needing to carry one.
        world_type = jnp.broadcast_to(
            env.world_type(state),
            state.ldba_state.shape + (env.alphabet.num_world_bits,),
        )
        care, val = (jnp.asarray(x) for x in env.alphabet.assignment_constraints)
        new_seqs = self._choose_sequences(
            state.ldba_state,
            state.state_to_seqs,
            obsv,
            pred_inst_params,
            world_type,
            care,
            val,
        )
        if self.seqs is None:
            seq = new_seqs
        else:
            seq = eqx_utils.pytree_where(needs_update, new_seqs, self.seqs)

        assignment_index = jax.vmap(env.map_assignment_to_index)(props)
        eps_enabled = jax.vmap(self._is_epsilon_enabled, in_axes=(None, 0, 0))(
            env, seq, assignment_index
        )
        return AutomatonAgent(
            model=self.model,
            ldba_state=state.ldba_state,
            seqs=seq,
            eps_enabled=eps_enabled,
            vmap_choose_sequences=self.vmap_choose_sequences,
            pred_inst_params=pred_inst_params,
            noise_repeat_steps=self.noise_repeat_steps,
            noise_dim=self.noise_dim,
            use_sde=self.use_sde,
            sde_latent_dim=self.sde_latent_dim,
            sde_action_dim=self.sde_action_dim,
        )

    def _is_epsilon_enabled(
        self, env: EnvWrapper, seq: JaxReachAvoidSequence, assignment_index: jax.Array
    ) -> jax.Array:
        """Returns a boolean indicating if an epsilon action can be taken. This is only
        true if the current step in the reach-avoid sequence is an epsilon transition,
        and the current environment assignment does not violate the next avoid set.
        """
        is_epsilon = seq.reach[0, 0] == len(env._env.assignments)
        is_valid = jnp.logical_or(
            seq.depth <= 1, jnp.all(seq.avoid[1] != assignment_index)
        )
        return jnp.logical_and(is_epsilon, is_valid)

    @eqx.filter_jit
    def _choose_sequences(
        self,
        ldba_state: jax.Array,
        batched_seqs: JaxReachAvoidSequence,
        obsv: EnvObservation,
        pred_inst_params: PredInstParams,
        world_type: jax.Array,
        care: jax.Array,
        val: jax.Array,
    ) -> JaxReachAvoidSequence:
        """Selects the best reach-avoid sequence for each environment based on the
        current observation, LDBA state and the type of world it is in.

        The LDBA offers every sequence that satisfies the formula logically; which of them this
        world can realise is settled at reset and varies per episode. Unrealisable sequences must be
        masked out rather than deprioritised: the critic cannot tell them apart, so a confident
        value on an impossible plan wins the argmax and the episode is lost on its first step.

        Inert for the six environments with no world bits: `care` is `(A, 0)`, nothing fits-checks
        False, and `admits_mask` is all-True.
        """

        def choose_sequence_for_env(
            inputs: tuple[
                jax.Array,
                JaxReachAvoidSequence,
                EnvObservation,
                PredInstParams,
                jax.Array,
            ],
        ) -> JaxReachAvoidSequence:
            ldba_state, batched_seqs, obs, pip, wt = inputs
            # ldba_state: int
            # obs: EnvObservation
            state_seqs = jax.tree.map(lambda x: x[ldba_state], batched_seqs)
            num_seqs = state_seqs.reach.shape[0]
            batched_obs = jax.tree.map(
                lambda x: jnp.broadcast_to(x[None, ...], (num_seqs,) + x.shape), obs
            )
            batched_pip = jax.tree.map(
                lambda x: jnp.broadcast_to(x[None, ...], (num_seqs,) + x.shape), pip
            )
            batched_goal = ReachAvoidGoal(pred_inst_params=batched_pip, seq=state_seqs)
            batched_seq_obs = SequenceObservation.from_obs(
                batched_obs,
                batched_goal,
                epsilon_enabled=jnp.ones((num_seqs,), dtype=bool),
            )  # epsilon_enabled is irrelevant for the critic
            # Ranked by the sparse value, which falls back to the ordinary one without a sparse
            # head: under reward shaping the ordinary value would rank a sequence by how much
            # progression credit it pays rather than by how likely the task is to be satisfied.
            scores = self.model.get_sparse_value(batched_seq_obs)  # (num_seqs,)
            padded = state_seqs.reach[:, 0, 0] == -1
            realisable = admits_mask(
                care, val, state_seqs.reach, state_seqs.avoid, wt
            )  # (num_seqs,)
            # If this world realises none of them the episode is already lost, and the mask has
            # no advice left to give -- so it stands down and the critic's ranking decides,
            # rather than the argmax falling silently onto candidate 0.
            any_realisable = (realisable & ~padded).any()
            scores = jnp.where(
                padded | (~realisable & any_realisable), -jnp.inf, scores
            )
            best_index = jnp.argmax(scores)
            best_seq = jax.tree.map(lambda x: x[best_index], state_seqs)
            return best_seq

        batch_size = ldba_state.shape[0] if self.vmap_choose_sequences else 1
        return jax.lax.map(
            choose_sequence_for_env,
            (ldba_state, batched_seqs, obsv, pred_inst_params, world_type),
            batch_size=batch_size,
        )
