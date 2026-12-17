from typing import NamedTuple

import equinox as eqx
import jax
import optax
from jaxtyping import PyTree

from platoltl.networks.layers.batched_linear import BatchedLinear


class TrainState[TModel: eqx.Module](NamedTuple):
    """Container for model and optimizer state."""

    model: TModel
    opt_state: optax.OptState

    @classmethod
    def create[T: eqx.Module](
        cls: type, model: T, optim: optax.GradientTransformation, filter_spec: PyTree
    ) -> "TrainState[T]":
        diff_model, _ = eqx.partition(model, filter_spec)
        return cls(
            model=model,
            opt_state=optim.init(diff_model),
        )

    def apply_gradients(
        self, optim: optax.GradientTransformation, grads: PyTree, filter_spec: PyTree
    ) -> "TrainState":
        diff_model, static_model = eqx.partition(self.model, filter_spec)
        updates, new_opt_state = optim.update(grads, self.opt_state, diff_model)
        new_diff_model = eqx.apply_updates(diff_model, updates)
        new_model = eqx.combine(new_diff_model, static_model)
        return self._replace(model=new_model, opt_state=new_opt_state)


def ensemble_to_list(models: eqx.Module, num_models: int) -> list[eqx.Module]:
    """Convert an Equinox Module ensemble to a list of Modules."""

    ensemble_params, static = eqx.partition(models, eqx.is_array)
    model_params = [
        jax.tree.map(lambda x: x[i], ensemble_params) for i in range(num_models)
    ]
    return [eqx.combine(model_param, static) for model_param in model_params]


# TODO: generalize
def create_filter_spec(model: eqx.Module) -> PyTree:
    """Creates a filter spec for the model."""
    # Start with a spec where all arrays are considered trainable.
    filter_spec = jax.tree.map(eqx.is_array, model)

    # Mask out weight masks in BatchedLinear layers.
    def find_batched_linear(module):
        if isinstance(module, BatchedLinear):
            module = eqx.tree_at(
                where=lambda m: m.weight_mask,
                pytree=module,
                replace=False,
            )
        return module

    filter_spec = jax.tree.map(
        find_batched_linear, filter_spec, is_leaf=lambda x: isinstance(x, BatchedLinear)
    )

    return filter_spec
