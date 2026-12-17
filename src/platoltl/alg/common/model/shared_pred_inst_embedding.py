from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from omegaconf import DictConfig

from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet
from platoltl.networks.mlp import MLP


class SharedPredInstEmbedding(eqx.Module):
    """Goal-side baseline: one MLP shared by every predicate type.

    An instance's input is ``[pred_embedding[p]; args]``: a learned per-predicate vector
    concatenated with the predicate's own arguments, zero-padded on the right to the widest
    predicate's argument width. Every predicate writes its arguments into the same leading
    columns, so the first layer's weights are shared across predicates and the predicate identity
    reaches the net only through its embedding.

    With one predicate type the embedding is a constant and the function class equals
    `PredInstEmbedding`'s. The parameter tree is independent of the alphabet's counts.
    """

    pred_embedding: jax.Array
    net: MLP

    alphabet: Alphabet = eqx.field(static=True)
    prop_embedding_dim: int = eqx.field(static=True)
    arg_width: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        alphabet: Alphabet,
        prop_embedding_dim: int,
        pred_embedding_dim: int,
        hidden_sizes: Sequence[int],
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        key: jax.Array,
    ):
        if all(n == 0 for n in alphabet.counts):
            raise ValueError(
                "Every predicate in this alphabet has count 0, so there are no propositions to "
                "embed. A formula set that names no predicate instance cannot be evaluated."
            )

        self.alphabet = alphabet
        self.prop_embedding_dim = prop_embedding_dim
        self.arg_width = max(
            sum(domain.dim for domain in pred.args) for pred in alphabet.predicates
        )

        emb_key, net_key = jax.random.split(key)
        self.pred_embedding = jax.random.normal(
            emb_key, (len(alphabet.predicates), pred_embedding_dim)
        )
        self.net = MLP(
            in_size=pred_embedding_dim + self.arg_width,
            out_size=prop_embedding_dim,
            hidden_sizes=list(hidden_sizes),
            activation=activation,
            final_layer_activation=False,
            key=net_key,
        )

    def __call__(self, pred_inst_params: PredInstParams) -> jax.Array:
        """Predicate-keyed parameters -> ``(num_propositions, prop_embedding_dim)`` embeddings.

        Row order is ``alphabet.propositions``: predicate blocks in declaration order, instances in
        index order.
        """
        rows = []
        for p, block in enumerate(pred_inst_params):
            args = jnp.concatenate([jnp.asarray(v) for v in block], axis=-1)
            n, width = args.shape
            # Static row index: a slice, so the backward pass is deterministic.
            emb = jnp.broadcast_to(
                self.pred_embedding[p], (n, self.pred_embedding.shape[1])
            )
            pad = jnp.zeros((n, self.arg_width - width), dtype=args.dtype)
            rows.append(jnp.concatenate([emb, args, pad], axis=-1))
        return jax.vmap(self.net)(jnp.concatenate(rows, axis=0))


def build_shared_pred_inst_embedding(
    *,
    config: DictConfig,
    alphabet: Alphabet,
    prop_embedding_dim: int,
    key: jax.Array,
    algorithm_name: str,
) -> SharedPredInstEmbedding:
    """Build a :class:`SharedPredInstEmbedding` from a backbone config's ``shared`` block."""
    shared_cfg = config.get("shared", None)
    if shared_cfg is None:
        raise ValueError(
            "`model.backbone.shared` is required when using `shared` proposition embeddings "
            f"in {algorithm_name}."
        )
    for field in ("pred_embedding_dim", "hidden_sizes"):
        if shared_cfg.get(field, None) is None:
            raise ValueError(
                f"`model.backbone.shared.{field}` is required when using `shared` proposition "
                f"embeddings in {algorithm_name}."
            )

    return SharedPredInstEmbedding(
        alphabet=alphabet,
        prop_embedding_dim=prop_embedding_dim,
        pred_embedding_dim=int(shared_cfg.pred_embedding_dim),
        hidden_sizes=[int(h) for h in shared_cfg.hidden_sizes],
        activation=shared_cfg.get("activation", jax.nn.relu),
        key=key,
    )
