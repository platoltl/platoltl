from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree

from platoltl.alg.common.wrappers.pred_inst_eval_wrapper import PredInstEvalState
from platoltl.environments.environment import EnvParams
from platoltl.environments.spaces import Box, Composite
from platoltl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from platoltl.eval.agent import Agent
from platoltl.utils import eqx_utils

DIVERGENCE_KEYS = (
    "label_fp",
    "label_fn",
    "label_pos",
    "label_neg",
    "ldba_synced",
    "ldba_fp_advance",
    "ldba_fn_advance",
    "ldba_mismatch",
)


class EvalState(NamedTuple):
    """State to keep track of during evaluation."""

    returns: jax.Array  # (num_episodes,)
    outcomes: jax.Array  # (num_episodes,) >0 success, <0 violation, 0 timeout
    lengths: jax.Array  # (num_episodes,) lengths of episodes
    completed: jax.Array  # (num_episodes,) whether episode is completed
    crashed: jax.Array  # (num_episodes,) episode ended on an env-decided termination
    # Clean-shadow success accumulators (Fig-1 noisy-label ablation). Only advanced
    # when score_clean is set; otherwise they stay at their zero init and are ignored.
    clean_returns: jax.Array  # (num_episodes,) clean-label success indicator
    clean_completed: (
        jax.Array
    )  # (num_episodes,) clean episode resolved (accept/sink/done)
    clean_outcome: (
        jax.Array
    )  # (num_episodes,) +1 clean accept, -1 clean sink, 0 unresolved
    # Per-episode sums of the LDBA wrapper's `_label_divergence` counters, keyed as in `info`.
    divergence: dict[str, jax.Array]
    # Continuity-cost accumulators: running sum of the per-step mean-over-dims squared
    # normalised action delta, plus the previous step's continuous action, for the executed
    # and the modal action. Divided by (length - 1) and scaled by 100 at the end.
    cont_cost_sum: jax.Array  # (num_episodes,)
    prev_action: jax.Array  # (num_episodes, cont_action_dim)
    cont_cost_mean_action_sum: jax.Array  # (num_episodes,)
    prev_mean_action: jax.Array  # (num_episodes, cont_action_dim)
    entropy_sum: jax.Array  # (num_episodes,) running sum of per-step policy entropy


class EvalResetOptions(NamedTuple):
    """Options for resetting the EvalWrapper environment."""

    task: PyTree  # task to evaluate


class Evaluator(eqx.Module):
    """Implements model evaluation. Runs num_episodes episodes in parallel and records
    returns, signed outcomes, and lengths.

    Note: Assumes that the underlying environment is already vectorized.
    This is for efficiency reasons, since the ActorCritic model already expects batched inputs.
    """

    num_episodes: int  # Number of evaluation episodes. We run each episode in parallel.
    return_trajs: bool  # Whether to record each env's `traj_state` payload per step.

    def __init__(
        self,
        num_episodes: int,
        return_trajs: bool = False,
    ):
        self.num_episodes = num_episodes
        self.return_trajs = return_trajs

    @eqx.filter_jit
    def eval(
        self,
        agent: Agent,
        greedy: bool,
        env: VectorizeWrapper,
        env_params: EnvParams,
        task: PyTree,
        key: jax.Array,
        precomputed_sample_indices: jax.Array | None = None,
        score_clean: bool = False,
    ) -> tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        PyTree | None,
        jax.Array,
        jax.Array,
        jax.Array,
        dict[str, jax.Array] | None,
    ]:
        """Evaluate the model in parallel on the environment.

        Args:
            score_clean: if True, report success against the clean-shadow LDBA (the
                Fig-1 noisy-label ablation): the perceived channel still drives
                behaviour and termination, but the returned `returns` reflect whether
                the ground-truth task was satisfied before the episode ended. Requires
                the env's LDBA wrapper to have track_clean_labels=True so that
                info["clean_reward"] is populated.

        Returns:
            returns: jax.Array of shape (num_episodes,) with returns (clean-label
                success indicator when score_clean, else perceived-channel returns)
            outcomes: jax.Array of shape (num_episodes,) with the signed episode outcome
                (>0 success, <0 violation, 0 timeout)
            lengths: jax.Array of shape (num_episodes,) with lengths of episodes
            trajs: PyTree of shape (num_episodes, max_length + 1, ...) with the env's
                `traj_state` payload per step, or None if return_trajs is False
            continuity_cost: jax.Array of shape (num_episodes,) with
                C = 100*E[((a_{t+1}-a_t)/delta_a_max)^2] over the episode's continuous
                actions, or NaN if the action space has no continuous component
            continuity_cost_mean_action: jax.Array of shape (num_episodes,), as
                `continuity_cost` but over the policy's modal action at each visited state
            entropy: jax.Array of shape (num_episodes,) with the mean per-step policy
                entropy over the episode
            crashed: jax.Array of shape (num_episodes,) bool, whether the episode ended
                on an environment-decided termination (a fall, collision or out-of-world)
                rather than on the automaton or the time limit
            divergence: under `score_clean`, a dict of (num_episodes,) int32 arrays: the per-
                episode sums of `DIVERGENCE_KEYS` over the perceived episode, and
                `clean_outcome` (+1 clean accept, -1 clean sink, 0 unresolved); else None

        `continuity_cost` and `entropy` describe the sampled policy; under `greedy`,
        `continuity_cost` equals `continuity_cost_mean_action`. In a stochastic rollout the
        modal action is evaluated along the trajectory the sampled actions produced.
        """
        # delta_a_max is the width of the continuous action box; a discrete-only space has
        # no continuous component and reports NaN.
        action_space = env.action_space(env_params)
        if isinstance(action_space, Composite):
            cont_box = action_space.continuous
        elif isinstance(action_space, Box):
            cont_box = action_space
        else:
            cont_box = None
        track_continuity = cont_box is not None
        if track_continuity:
            cont_action_dim = int(cont_box.shape[0])
            delta_a_max = jnp.asarray(cont_box.high) - jnp.asarray(cont_box.low)
        else:
            cont_action_dim = 1
            delta_a_max = 1.0

        def rollout_cond(carry) -> jax.Array:
            eval_state = carry[3]
            return jnp.sum(eval_state.completed).astype(jnp.int32) < self.num_episodes

        def rollout_step(carry):
            (
                agent,
                env_state,
                obsv,
                eval_state,
                trajs,
                index,
                key,
                noise,
                noise_countdown,
            ) = carry

            # select action
            dist = agent.get_action(obsv)
            if greedy:
                action = dist.mode()
            else:
                action, key, noise, noise_countdown = agent.sample_action(
                    obsv, key, noise, noise_countdown
                )

            key, step_key = jax.random.split(key)
            step_key = jax.random.split(step_key, self.num_episodes)
            transition = env.step(step_key, env_state, action, env_params)  # type: ignore

            # update agent
            agent = agent.update(
                transition.observation, transition.state, transition.propositions, env
            )

            # record trajectory
            if self.return_trajs:
                trajs = jax.tree.map(
                    lambda x, y: x.at[:, index + 1].set(y),
                    trajs,
                    env.traj_state(transition.state.state),
                )

            # update metrics
            # Reward shaping belongs to the training stack: the wrapper built here never enables
            # it, so `transition.reward` is the sparse ±1 and this stays a success indicator. Any
            # shaping term reaching eval would silently turn these metrics into shaped returns.
            rewards = jax.nn.relu(transition.reward)  # binary success indicator
            rewards = jnp.where(eval_state.completed, 0, rewards)
            returns = eval_state.returns + rewards
            # Masked on `completed`, as `returns` is: the rollout keeps stepping finished
            # episodes (stragglers, or the warp path's fixed trip count), and the LDBA sink
            # is absorbing, so an unmasked accumulator would keep drawing -1 from a
            # violated episode.
            outcomes = eval_state.outcomes + jnp.where(
                eval_state.completed, 0, transition.reward
            )
            lengths = eval_state.lengths + jnp.where(eval_state.completed, 0, 1)

            # A tanh-squashed Gaussian has a non-constant bijector Jacobian, so distrax
            # raises for the closed form; the single-sample estimate H = E[-log pi] is the
            # same empirical entropy SAC regularizes during training.
            try:
                step_entropy = dist.entropy()
            except NotImplementedError:
                key, ent_key = jax.random.split(key)
                _, ent_log_prob = dist.sample_and_log_prob(seed=ent_key)
                step_entropy = -ent_log_prob
            entropy_sum = eval_state.entropy_sum + jnp.where(
                eval_state.completed, 0.0, step_entropy
            )

            if track_continuity:
                accumulate = jnp.logical_and(index > 0, ~eval_state.completed)

                def continuity_step(act, prev_action, cost_sum):
                    # The continuous sub-action is the leftmost leaf: `(continuous,
                    # took_epsilon)` for the epsilon ContinuousActor, `((continuous,
                    # discrete), took_epsilon)` for the composite one.
                    while isinstance(act, tuple):
                        act = act[0]
                    assert act.shape[-1] == cont_action_dim, (
                        f"continuity: extracted action leaf has last-dim {act.shape[-1]}, "
                        f"expected continuous action dim {cont_action_dim}"
                    )
                    delta = (act - prev_action) / delta_a_max
                    step_cost = jnp.mean(jnp.square(delta), axis=-1)  # (num_episodes,)
                    return act, cost_sum + jnp.where(accumulate, step_cost, 0.0)

                prev_action, cont_cost_sum = continuity_step(
                    action, eval_state.prev_action, eval_state.cont_cost_sum
                )
                prev_mean_action, cont_cost_mean_action_sum = continuity_step(
                    dist.mode(),
                    eval_state.prev_mean_action,
                    eval_state.cont_cost_mean_action_sum,
                )
            else:
                cont_cost_sum = eval_state.cont_cost_sum
                prev_action = eval_state.prev_action
                cont_cost_mean_action_sum = eval_state.cont_cost_mean_action_sum
                prev_mean_action = eval_state.prev_mean_action

            # update completed
            completed = jnp.logical_or(eval_state.completed, transition.done)
            # Latched on the step the episode first ends, so a later auto-reset or a
            # straggler's absorbing sink cannot overwrite the cause of this ending.
            newly_done = jnp.logical_and(~eval_state.completed, transition.done)
            crashed = jnp.where(
                newly_done, transition.info["env_terminated"], eval_state.crashed
            )

            # Clean-shadow success accumulation (Fig-1 noisy-label ablation). The
            # clean episode resolves the first step the ground-truth automaton accepts
            # (+1) or sinks (-1), or when the perceived episode ends without resolving
            # (transition.done). We latch on that so a clean success counts at most
            # once and post-resolution steps (including auto-reset) never contribute.
            clean_returns = eval_state.clean_returns
            clean_completed = eval_state.clean_completed
            clean_outcome = eval_state.clean_outcome
            divergence = eval_state.divergence
            if score_clean:
                clean_reward = transition.info["clean_reward"]
                clean_success = jax.nn.relu(clean_reward).astype(jnp.float32)
                clean_success = jnp.where(clean_completed, 0.0, clean_success)
                clean_returns = clean_returns + clean_success
                clean_outcome = jnp.where(clean_completed, clean_outcome, clean_reward)
                clean_resolved = jnp.logical_or(clean_reward != 0, transition.done)
                clean_completed = jnp.logical_or(clean_completed, clean_resolved)
                # Over the perceived episode, as `lengths` is.
                divergence = {
                    k: v
                    + jnp.where(eval_state.completed, 0, transition.info[k]).astype(
                        jnp.int32
                    )
                    for k, v in divergence.items()
                }

            new_eval_state = EvalState(
                returns=returns,
                outcomes=outcomes,
                lengths=lengths,
                completed=completed,
                crashed=crashed,
                clean_returns=clean_returns,
                clean_completed=clean_completed,
                clean_outcome=clean_outcome,
                divergence=divergence,
                cont_cost_sum=cont_cost_sum,
                prev_action=prev_action,
                cont_cost_mean_action_sum=cont_cost_mean_action_sum,
                prev_mean_action=prev_mean_action,
                entropy_sum=entropy_sum,
            )
            return (
                agent,
                transition.state,
                transition.observation,
                new_eval_state,
                trajs,
                index + 1,
                key,
                noise,
                noise_countdown,
            )

        key, reset_key = jax.random.split(key)
        reset_keys = jax.random.split(reset_key, self.num_episodes)
        options = EvalResetOptions(task=task)

        # If explicit precomputed indices are provided, pass them through the reset
        # state so each parallel env selects its assigned precomputed configuration.
        reset_state = None
        if precomputed_sample_indices is not None:
            reset_state = PredInstEvalState(
                state=None,  # type: ignore
                pred_inst_idx=precomputed_sample_indices,
                pred_inst_params=None,  # type: ignore
            )

        env_state, obsv = env.reset(reset_keys, reset_state, env_params, options)
        # Whole-tree axis 0, params closed over: a per-leaf in_axes tree (filter_vmap)
        # is not a valid prefix of a warp mjx.Data, whose flatten is shape-dependent.
        props: jax.Array = jax.vmap(lambda s: env.compute_propositions(s, env_params))(
            env_state
        )
        agent = agent.update(obsv, env_state, props, env)
        max_length = env_params.max_steps_in_episode
        if self.return_trajs:
            # Through the env's `traj_state` hook: a trajectory records the reduced payload,
            # which is also what makes recording possible under warp (a full `Data`'s shared
            # contact pool has no episode axis to stack on).
            traj0 = env.traj_state(env_state.state)
            trajs = jax.tree.map(
                lambda x: jnp.zeros(
                    (self.num_episodes, max_length + 1) + x.shape[1:], dtype=x.dtype
                ),
                traj0,
            )
            trajs = jax.tree.map(lambda x, y: x.at[:, 0].set(y), trajs, traj0)
        else:
            trajs = None
        index = jnp.zeros((), dtype=jnp.int32)
        state = EvalState(
            returns=jnp.zeros((self.num_episodes,), dtype=jnp.float32),
            outcomes=jnp.zeros((self.num_episodes,), dtype=jnp.float32),
            lengths=jnp.zeros((self.num_episodes,), dtype=jnp.int32),
            completed=jnp.zeros((self.num_episodes,), dtype=bool),
            crashed=jnp.zeros((self.num_episodes,), dtype=bool),
            clean_returns=jnp.zeros((self.num_episodes,), dtype=jnp.float32),
            clean_completed=jnp.zeros((self.num_episodes,), dtype=bool),
            clean_outcome=jnp.zeros((self.num_episodes,), dtype=jnp.int32),
            divergence={
                k: jnp.zeros((self.num_episodes,), dtype=jnp.int32)
                for k in DIVERGENCE_KEYS
            },
            cont_cost_sum=jnp.zeros((self.num_episodes,), dtype=jnp.float32),
            prev_action=jnp.zeros(
                (self.num_episodes, cont_action_dim), dtype=jnp.float32
            ),
            cont_cost_mean_action_sum=jnp.zeros(
                (self.num_episodes,), dtype=jnp.float32
            ),
            prev_mean_action=jnp.zeros(
                (self.num_episodes, cont_action_dim), dtype=jnp.float32
            ),
            entropy_sum=jnp.zeros((self.num_episodes,), dtype=jnp.float32),
        )
        noise_dim = getattr(agent, "noise_dim", 0)
        noise = jnp.zeros((self.num_episodes, noise_dim), dtype=jnp.float32)
        noise_countdown = jnp.zeros((self.num_episodes,), dtype=jnp.int32)
        init = (
            agent,
            env_state,
            obsv,
            state,
            trajs,
            index,
            key,
            noise,
            noise_countdown,
        )
        # Warp's shared contact pool must stay unbatched, but a chunked eval vmaps this
        # rollout and a batched while_loop cond broadcasts every carry leaf. A fixed trip
        # count keeps the carry unbatched; every accumulator in `rollout_step` is masked
        # on `completed`, so the post-completion iterations change nothing.
        if getattr(env_params, "mjx_impl", "jax") == "warp":
            final, _ = eqx_utils.filter_scan(
                lambda carry, _: (rollout_step(carry), None), init, length=max_length
            )
        else:
            final = eqx_utils.filter_while_loop(rollout_cond, rollout_step, init)
        _, _, _, state, trajs, _, _, _, _ = final
        # When scoring against the clean shadow, report clean-label success as the
        # headline returns; `outcomes` stays on the perceived channel.
        returns_out = state.clean_returns if score_clean else state.returns
        if track_continuity:
            num_diffs = jnp.maximum(state.lengths - 1, 1).astype(jnp.float32)
            continuity_cost = 100.0 * state.cont_cost_sum / num_diffs
            continuity_cost_mean_action = (
                100.0 * state.cont_cost_mean_action_sum / num_diffs
            )
        else:
            continuity_cost = jnp.full((self.num_episodes,), jnp.nan, dtype=jnp.float32)
            continuity_cost_mean_action = continuity_cost
        entropy = state.entropy_sum / jnp.maximum(state.lengths, 1).astype(jnp.float32)
        return (
            returns_out,
            state.outcomes,
            state.lengths,
            trajs,
            continuity_cost,
            continuity_cost_mean_action,
            entropy,
            state.crashed,
            {**state.divergence, "clean_outcome": state.clean_outcome}
            if score_clean
            else None,
        )
