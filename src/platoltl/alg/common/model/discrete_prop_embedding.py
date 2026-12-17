from collections.abc import Sequence

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
from equinox import nn
from omegaconf import DictConfig

from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet, Domain
from platoltl.networks.utils.embedding import deterministic_lookup

#: Upper bound on one predicate's table height. A predicate's rows multiply across its arguments,
#: so a bin count that reads as modest per axis becomes a table nothing can train. The bound also
#: caps the deterministic backward, which is a loop over every row (see `deterministic_lookup`).
MAX_BINS_PER_PREDICATE = 2048


class DiscretePropEmbedding(eqx.Module):
    """Tabular predicate-instance embeddings: each instance's parameters bin to one learned row.

    One `nn.Embedding` per predicate type, with ``prod(len(bins) for each argument)`` rows -- the
    product space of the per-argument discretisations. An argument value takes the row of the bin
    centre nearest it under that argument's own `Domain.distance`, ties going to the lowest index,
    and the per-argument bins combine mixed-radix in argument order.

    Bin centres are the ``bins`` alphabet's datasets, one per domain: every domain must carry one,
    because a domain with no bins has no row for its values to land in.

    The parameter tree is independent of the alphabet's counts, so a model trained over one
    alphabet loads over another.
    """

    tables: tuple[nn.Embedding, ...]

    bins: Alphabet = eqx.field(static=True)
    prop_embedding_dim: int = eqx.field(static=True)
    deterministic: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        bins: Alphabet,
        prop_embedding_dim: int,
        key: jax.Array,
        deterministic: bool = False,
    ):
        unbinned = sorted(
            name for name, domain in bins.domains.items() if domain.dataset is None
        )
        if unbinned:
            raise ValueError(
                f"`discrete` proposition embeddings need bin centres for every domain, but "
                f"{unbinned} declare none. Give each of them a generator pipeline under "
                "`model.backbone.discrete.bins`."
            )

        self.bins = bins
        self.prop_embedding_dim = prop_embedding_dim
        self.deterministic = deterministic

        keys = jax.random.split(key, len(bins.predicates))
        tables = []
        for pred, k in zip(bins.predicates, keys, strict=True):
            rows = _num_rows(pred.args)
            if rows > MAX_BINS_PER_PREDICATE:
                per_arg = " * ".join(
                    f"{arg.name}:{len(arg.dataset)}"  # type: ignore[arg-type]
                    for arg in pred.args
                )
                raise ValueError(
                    f"Predicate {pred.name!r} discretises to {per_arg} = {rows} bins, over the "
                    f"limit of {MAX_BINS_PER_PREDICATE}. Bins multiply across a predicate's "
                    "arguments; coarsen one of them."
                )
            tables.append(
                nn.Embedding(
                    num_embeddings=rows, embedding_size=prop_embedding_dim, key=k
                )
            )
        self.tables = tuple(tables)

    def __call__(self, pred_inst_params: PredInstParams) -> jax.Array:
        """Predicate-keyed parameters -> ``(num_propositions, prop_embedding_dim)`` embeddings.

        Row order is ``bins.propositions``: predicate blocks in declaration order, instances in
        index order, which is what a proposition index in a sequence refers to.
        """
        blocks = [
            self._lookup(table, _bin_rows(pred.args, block))
            for table, pred, block in zip(
                self.tables, self.bins.predicates, pred_inst_params, strict=True
            )
        ]
        return jnp.concatenate(blocks, axis=0)

    def _lookup(self, table: nn.Embedding, rows: jax.Array) -> jax.Array:
        if self.deterministic:
            return deterministic_lookup(table.weight, rows)
        return table.weight[rows]


def _num_rows(args: Sequence[Domain]) -> int:
    rows = 1
    for arg in args:
        assert arg.dataset is not None
        rows *= len(arg.dataset)
    return rows


def _bin_rows(args: Sequence[Domain], values: Sequence[jax.Array]) -> jax.Array:
    """Per-instance table rows: nearest bin per argument, combined mixed-radix."""
    rows = jnp.zeros((), dtype=jnp.int32)
    for arg, value in zip(args, values, strict=True):
        centres = arg.dataset_array
        assert centres is not None
        # `(n, 1, dim)` against `(1, K, dim)` -- the domain's own metric, so a rotation bins by
        # geodesic angle rather than by the Euclidean answer, which is wrong at the seam.
        distances = arg.distance(jnp.asarray(value)[:, None, :], centres[None, :, :])
        rows = rows * centres.shape[0] + jnp.argmin(distances, axis=-1)
    return rows.astype(jnp.int32)


def build_discrete_prop_embedding(
    *,
    config: DictConfig,
    alphabet: Alphabet,
    prop_embedding_dim: int,
    key: jax.Array,
    algorithm_name: str,
    deterministic: bool = False,
) -> DiscretePropEmbedding:
    """Build a :class:`DiscretePropEmbedding` from a backbone config's ``discrete`` block.

    ``discrete.bins`` maps every domain name to a dataset generator pipeline, which
    `Alphabet.with_datasets` runs and validates; the values it produces are the bin centres.
    """
    discrete_cfg = config.get("discrete", None)
    if discrete_cfg is None:
        raise ValueError(
            "`model.backbone.discrete` is required when using `discrete` proposition "
            f"embeddings in {algorithm_name}."
        )
    bins_cfg = discrete_cfg.get("bins", None)
    if bins_cfg is None:
        raise ValueError(
            "`model.backbone.discrete.bins` is required when using `discrete` proposition "
            f"embeddings in {algorithm_name}: it says where each domain's bin centres sit."
        )

    # Backbone configs are `_recursive_: false`, so the generators under `bins` are still config
    # nodes and are instantiated here.
    generators = hydra.utils.instantiate(bins_cfg, _convert_="all")
    return DiscretePropEmbedding(
        bins=alphabet.with_datasets(generators),
        prop_embedding_dim=prop_embedding_dim,
        key=key,
        deterministic=deterministic,
    )
