import dataclasses
from abc import abstractmethod
from collections.abc import Mapping
from typing import override

import equinox as eqx
import jax

from platoltl.environments.param_sampling import draw_with_pins
from platoltl.environments.predicates import Alphabet, FixedParams


class PredInstSampler[TResetDescriptor: eqx.Module](eqx.Module):
    """Draws a task's predicate-instance parameters, and composes a world that honours them.

    The parameters come first and the world is built around them, not the other way round. A
    task may name a concrete instance -- ``F(at(1.0, 0.0, 0.0))`` -- and unless the sampled world
    actually contains a red object that task is trivially impossible. So the authority gradient is
    ``task spec > instance parameters > world composition``: the parameters are chosen (or taken
    as given), then the world is composed to realise them, and only the parts of the world nothing
    pins are free.

    This inverts the old pipeline, where a `ConfigSampler` drew a world configuration first and the
    parameters were read back out of it. That ordering could not express the constraint above, and
    the machinery it needed -- per-instance `*_limits` intervals threaded through `ResetOptions` --
    was degenerate everywhere in the tree anyway (`stack([x, x])`, `rgb_range == 0.0`), so the
    draws reading it were no-ops. Both are gone; a sampler now returns the parameters directly.

    Subclasses draw with the primitives in `platoltl.environments.param_sampling`, which take the
    already-fixed values as a first-class argument so that pinned and free parameters are solved
    jointly in one pass. Successive rounds would be a greedy draw: an early round claims
    separation space with no regard for what a later one needs, and so can leave an infeasible
    remainder where a joint draw succeeds.
    """

    alphabet: Alphabet
    # The reset-descriptor type to hand back partially filled. Static: it is a class, not data.
    # A sampler is tied to a world's composition, not to a body, so two environments sharing a
    # composition (a zone world walked by a point mass or by a quadruped) share the sampler and
    # differ only here.
    state_type: type = eqx.field(static=True)

    def __init__(self, alphabet: Alphabet, state_type: type):
        self.alphabet = alphabet
        self.state_type = state_type

    def _partial_state(self, params: tuple, **owned) -> TResetDescriptor:
        """A descriptor carrying `params` and the fields named in `owned`; the reset fills the rest."""
        fields = dict.fromkeys(f.name for f in dataclasses.fields(self.state_type))
        return self.state_type(**fields | owned | {"pred_inst_params": params})

    @abstractmethod
    def sample(
        self,
        key: jax.Array,
        fixed: Mapping[str, FixedParams] | None = None,
    ) -> tuple[TResetDescriptor, tuple]:
        """Draw the instance parameters and the world realising them.

        ``fixed`` maps a predicate name to the instances of it the task has committed to
        (`Alphabet.build_fixed`): those instances take their stated value and everything else is
        drawn around them. A `FixedParams` says which instance each pin belongs to, so a
        sampler never infers that from the order the pins were written -- see `draw_with_pins`,
        which is where both groups are placed, once, for every sampler.

        ``fixed=None`` is the low end of the one rule rather than a separate code path, and is
        still the whole training path: a curriculum samples its formulas, so it has nothing to pin.

        Returns the partially-filled reset descriptor (only the fields this sampler owns; the reset
        fills the rest) and the alphabet's predicate-keyed parameter container.
        """
        pass


class ArtificialPredInstSampler[TResetDescriptor: eqx.Module](
    PredInstSampler[TResetDescriptor]
):
    """The sampler for an environment whose predicates are all artificial.

    When nothing in the world exists independently of the task -- every sphere, circle and target
    orientation is there only to give a proposition something to be about -- the parameters *are*
    the world's targets and there is nothing to compose around them. So the whole sampler is: draw
    each predicate's instances, separated, from its own domain. That is the same procedure for
    every such environment, and writing it once means the four that share it cannot drift apart.

    Environments with a real predicate (a warehouse that stocks colours whether or not a task
    names one) need their own sampler, because there the world's objects have to be fitted around
    the parameters and only the environment knows how.

    Each predicate is drawn independently of the others: separation is a claim about telling two
    instances of *the same* predicate apart, and distinct predicates generally do not even share a
    domain (metres and radians).

    The alphabet is the whole configuration. Where the values come from -- a grid, a palette, the
    whole domain -- is a property of each argument's `Domain`, attached by `Alphabet.with_datasets`
    before the sampler is built. There is no parallel mapping of pools for the sampler to reconcile
    against it.
    """

    @eqx.filter_jit
    @override
    def sample(
        self,
        key: jax.Array,
        fixed: Mapping[str, FixedParams] | None = None,
    ) -> tuple[TResetDescriptor, tuple]:
        fixed = fixed or {}
        keys = jax.random.split(key, len(self.alphabet.predicates))

        by_predicate = {}
        for subkey, spec in zip(keys, self.alphabet.predicates, strict=True):
            name = spec.name
            values = draw_with_pins(
                subkey,
                spec.args[0],
                self.alphabet.count(name),
                fixed.get(name),
                what=f"{name} instances",
            )
            by_predicate[name] = {spec.slot_names[0]: values}

        params = self.alphabet.build_params(**by_predicate)
        return self._partial_state(params), params
