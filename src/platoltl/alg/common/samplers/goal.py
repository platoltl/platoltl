"""Goal representations for the curriculum.

A Goal wraps a method-specific goal representation (e.g. a reach-avoid sequence)
together with optional predicate instance parameters. This allows PredInstCurriculum
to work with different goal representations (graph-based, clause-based, formula-closure)
without being coupled to a specific one.
"""

from abc import abstractmethod
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from platoltl.alg.common.reach_avoid.jax_reach_avoid_sequence import JaxReachAvoidSequence
from platoltl.alg.common.reach_avoid.world_types import (
    InfeasibleFormulaError,
    encoded_sequence_subcubes,
    solve_steps,
)
from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet


class Goal(eqx.Module):
    """Base class for goal representations used with PredInstCurriculum."""

    pred_inst_params: PredInstParams | None

    def world_subcube(
        self,
        alphabet: Alphabet,
        rng: np.random.Generator | None = None,  # noqa: ARG002
    ) -> tuple[jax.Array, jax.Array]:
        """The region of world-type space a world realising this goal must lie in.

        `(care, val)`, both of shape `(alphabet.num_world_bits,)` -- exactly the pair
        `Environment.draw_world_type` draws from, so the caller never has to know whether this
        environment pins anything. Polymorphic rather than an `isinstance` at the call site: the
        curriculum stage is generic over goal representations and must stay that way.

        A goal that carries no reach-avoid sequence cannot say which worlds realise it, so the base
        answer is the unconstrained cube. That is *exact* for the six environments with no world
        bits. For LTL2Action -- the one representation without sequences -- it would be a silent
        hole, which is why `fallout_world/curriculum.py` refuses `alg=ltl2action` outright instead
        of letting it through on a free draw.
        """
        empty = jnp.zeros((alphabet.num_world_bits,), dtype=bool)
        return empty, empty


class ReachAvoidGoal(Goal):
    """A goal backed by a reach-avoid sequence.

    The seq field can hold any subclass of JaxReachAvoidSequence (e.g.
    JaxGraphReachAvoidSequence, JaxClauseReachAvoidSequence).
    """

    seq: JaxReachAvoidSequence

    @override
    def world_subcube(
        self, alphabet: Alphabet, rng: np.random.Generator | None = None
    ) -> tuple[jax.Array, jax.Array]:
        """Solve the sequence: any type in the returned cube realises every one of its steps.

        `rng` randomises which witness assignment is proposed per step, so repeated goals with the
        same shape spread over the admissible corners instead of all pinning the same one. The
        cube is *not* the set of all admitting types -- that is a union of cubes and not a cube
        (see the module docstring of `world_types`); it is a region guaranteed to be safe to draw
        from, which is all a draw needs.
        """
        steps = encoded_sequence_subcubes(alphabet, self.seq.reach, self.seq.avoid)
        cube = solve_steps(steps, alphabet.num_world_bits, rng)
        if cube is None:
            raise InfeasibleFormulaError(
                "sampled a reach-avoid sequence that no world of this environment realises. The "
                "goal sampler filters these out (`_realisable` in `boolean_reach_avoid_base.py`) "
                "and sequence extraction drops them (`drop_infeasible`), so reaching here means "
                "one of those two filters no longer covers the path this goal came down."
            )
        care, val = cube
        return jnp.asarray(care), jnp.asarray(val)


class GoalSampler(eqx.Module):
    """Base class for goal samplers used with PredInstCurriculum."""

    @abstractmethod
    def sample(self, key: jax.Array) -> Goal:
        """Sample a goal."""
        pass
