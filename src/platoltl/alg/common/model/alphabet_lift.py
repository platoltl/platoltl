import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from platoltl.environments.predicates import Alphabet


@dataclass(frozen=True)
class AlphabetLift:
    """Runs a narrower alphabet through parameters sized for a wider one.

    A `placeholder` backbone's proposition table and its dense goal-parameter block are both sized
    to the alphabet it trained over, so it cannot be rebuilt over the smaller alphabet an eval
    formula set derives. It is rebuilt at training width and fed the smaller one instead: an eval
    proposition takes the row its name holds in the training alphabet, and a training row the eval
    alphabet does not reach reads all-zero -- which is what any proposition outside the current
    goal read during training.

    Only narrowing is expressible. A proposition the training alphabet does not name has no row to
    take, so :meth:`build` rejects it.

    Both alphabets must declare the same predicates in the same order. Held static, so nothing
    here enters the parameter tree.
    """

    alphabet: Alphabet
    param_alphabet: Alphabet
    prop_rows: tuple[int, ...]

    @classmethod
    def identity(cls, alphabet: Alphabet) -> "AlphabetLift":
        return cls(alphabet, alphabet, tuple(range(alphabet.num_propositions)))

    @classmethod
    def build(
        cls, alphabet: Alphabet, param_alphabet: Alphabet | None
    ) -> "AlphabetLift":
        """The lift from `alphabet` into `param_alphabet`, or the identity if they agree."""
        if param_alphabet is None or param_alphabet == alphabet:
            return cls.identity(alphabet)

        if alphabet.predicates != param_alphabet.predicates:
            raise ValueError(
                f"A model's parameters can only be fed an alphabet over the same predicates. "
                f"Parameters declare {[p.name for p in param_alphabet.predicates]}, this "
                f"evaluation declares {[p.name for p in alphabet.predicates]}."
            )

        wanted = alphabet.counts_by_name
        held = param_alphabet.counts_by_name
        over = {name: n for name, n in wanted.items() if n > held[name]}
        if over:
            detail = ", ".join(
                f"{name} needs {n} but the model holds {held[name]}"
                for name, n in sorted(over.items())
            )
            raise ValueError(
                f"This model was trained over alphabet counts {held} and cannot admit a formula "
                f"set that derives {wanted}: {detail}. A `placeholder`/`naive` model has one "
                f"learned row per proposition, and there is none for a proposition it never saw. "
                f"Evaluate a formula set within the training alphabet, or pin it with "
                f"`eval.alphabet=declared`."
            )

        rows = {name: i for i, name in enumerate(param_alphabet.propositions)}
        return cls(
            alphabet,
            param_alphabet,
            tuple(rows[name] for name in alphabet.propositions),
        )

    @property
    def is_identity(self) -> bool:
        return self.alphabet == self.param_alphabet

    @property
    def num_param_propositions(self) -> int:
        return self.param_alphabet.num_propositions

    @property
    def num_param_assignments(self) -> int:
        return len(self.param_alphabet.assignments)

    def param_prop_rows(self, prop_idx: jax.Array) -> jax.Array:
        """Proposition indices in this alphabet -> their rows in the parameters' alphabet."""
        if self.is_identity:
            return prop_idx
        return jnp.asarray(self.prop_rows, dtype=jnp.int32)[prop_idx]

    def param_assignment_rows(self, assignment_idx: jax.Array) -> jax.Array:
        """Assignment indices in this alphabet -> their rows in the parameters' alphabet.

        The epsilon marker rides along: it sits one past the last assignment in either alphabet,
        and those are different positions, so a caller that indexes an assignment table must map
        it here rather than pass it through.
        """
        if self.is_identity:
            return assignment_idx
        return jnp.asarray(self._assignment_rows, dtype=jnp.int32)[assignment_idx]

    def lift_dense(self, dense: jax.Array) -> jax.Array:
        """``(num_propositions, D)`` -> ``(num_param_propositions, D)``, zero where unreached."""
        if self.is_identity:
            return dense
        out = jnp.zeros((self.num_param_propositions, dense.shape[-1]), dense.dtype)
        return out.at[jnp.asarray(self.prop_rows, dtype=jnp.int32)].set(dense)

    @functools.cached_property
    def _assignment_rows(self) -> tuple[int, ...]:
        # An assignment is a set of proposition NAMES, and a name means the same instance in both
        # alphabets, so every assignment of the narrower one is an assignment of the wider one.
        rows = [
            self.param_alphabet.assignment_index(a) for a in self.alphabet.assignments
        ]
        rows.append(self.num_param_assignments)  # epsilon
        return tuple(rows)
