from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from omegaconf import DictConfig

from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet
from platoltl.networks.mlp import MLP


class PredInstEmbedding(eqx.Module):
    """Plato-style predicate-instance embeddings: one MLP per predicate type.

    Each predicate type owns a plain ``MLP`` mapping that predicate's own arguments to a
    predicate-instance embedding. There is no separate predicate-type embedding: the predicate
    identity is absorbed into the final layer's bias (with one net per predicate, the old
    ``W_2 @ pred_emb_p + b`` term is exactly a per-predicate constant), which is the same function
    class as the old pred-embedding + param-net + fusion stack.

    Routing is not computed at all. Parameters arrive predicate-keyed (``params.has``,
    ``params.on``) and propositions are laid out predicate-block-contiguously, so each net is
    applied to its own block and the blocks are concatenated back in declaration order. The three
    things this replaces -- a ``pred_idx`` array, a name-parsing ``prop_idx -> pred_idx`` map, and
    a static scatter to undo the grouping -- were all reconstructions of a routing the alphabet
    already fixes.

    Each net's input width is ``sum(arg.dim for arg in spec.args)``: the predicate's arguments,
    concatenated, and nothing else. It is not the padded ``total_param_dim`` row,
    which would feed every net a block of structural zeros whose width depends on what the *other*
    predicates happen to declare, and which only exists for the flat-concat baselines.
    """

    nets: tuple[MLP, ...]

    alphabet: Alphabet = eqx.field(static=True)
    prop_embedding_dim: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        alphabet: Alphabet,
        prop_embedding_dim: int,
        hidden_sizes: Sequence[int],
        activation: Callable[[jax.Array], jax.Array] = jax.nn.relu,
        key: jax.Array,
    ):
        self.alphabet = alphabet
        self.prop_embedding_dim = prop_embedding_dim

        # A predicate with COUNT 0 keeps its net. The net is then untrained and never called, which
        # looks wasteful and is in fact the point: one net per predicate TYPE with
        # `in_size = sum(arg.dim)` is what makes this module's parameter tree independent of the
        # counts, so a model trained at one alphabet loads at another (eval sizes its alphabet from
        # its formula set, and a set that never mentions a predicate derives 0 for it). Dropping
        # the net for an absent predicate would put the counts back into the tree and break the
        # loading this enables.
        if all(n == 0 for n in alphabet.counts):
            raise ValueError(
                "Every predicate in this alphabet has count 0, so there are no propositions to "
                "embed. A formula set that names no predicate instance cannot be evaluated."
            )

        keys = jax.random.split(key, len(alphabet.predicates))
        self.nets = tuple(
            MLP(
                in_size=sum(domain.dim for domain in pred.args),
                out_size=prop_embedding_dim,
                hidden_sizes=list(hidden_sizes),
                activation=activation,
                final_layer_activation=False,
                key=k,
            )
            for pred, k in zip(alphabet.predicates, keys, strict=True)
        )

    def __call__(self, pred_inst_params: PredInstParams) -> jax.Array:
        """Predicate-keyed parameters -> ``(num_propositions, prop_embedding_dim)`` embeddings.

        Row order is ``alphabet.propositions``: predicate blocks in declaration order, instances in
        index order. That is the same order every proposition index in a sequence refers to, and it
        is the alphabet's order rather than one reconstructed here.
        """
        blocks = [
            jax.vmap(net)(jnp.concatenate([jnp.asarray(v) for v in block], axis=-1))
            for net, block in zip(self.nets, pred_inst_params, strict=True)
        ]
        return jnp.concatenate(blocks, axis=0)


def build_pred_inst_embedding(
    *,
    config: DictConfig,
    alphabet: Alphabet,
    prop_embedding_dim: int,
    key: jax.Array,
    algorithm_name: str,
) -> PredInstEmbedding:
    """Build a :class:`PredInstEmbedding` from a backbone config's ``pred_inst`` block.

    Shared by every backbone that supports ``prop_emb_mode: pred_inst``.
    """
    pred_inst_cfg = config.get("pred_inst", None)
    if pred_inst_cfg is None:
        raise ValueError(
            "`model.backbone.pred_inst` is required when using "
            f"`pred_inst` proposition embeddings in {algorithm_name}."
        )

    net_cfg = pred_inst_cfg.get("net", None)
    if net_cfg is None:
        raise ValueError(
            "`model.backbone.pred_inst.net` is required when using "
            f"`pred_inst` proposition embeddings in {algorithm_name}."
        )
    if net_cfg.get("hidden_sizes", None) is None:
        raise ValueError(
            "`model.backbone.pred_inst.net.hidden_sizes` is required when using "
            f"`pred_inst` proposition embeddings in {algorithm_name}."
        )

    return PredInstEmbedding(
        alphabet=alphabet,
        prop_embedding_dim=prop_embedding_dim,
        hidden_sizes=[int(h) for h in net_cfg.hidden_sizes],
        activation=net_cfg.get("activation", jax.nn.relu),
        key=key,
    )
