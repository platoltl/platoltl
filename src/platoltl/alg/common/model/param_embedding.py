import jax
from omegaconf import DictConfig

from platoltl.alg.common.model.discrete_prop_embedding import (
    DiscretePropEmbedding,
    build_discrete_prop_embedding,
)
from platoltl.alg.common.model.pred_inst_embedding import (
    PredInstEmbedding,
    build_pred_inst_embedding,
)
from platoltl.alg.common.model.shared_pred_inst_embedding import (
    SharedPredInstEmbedding,
    build_shared_pred_inst_embedding,
)
from platoltl.alg.common.model.utils.proposition_embedding_mode import (
    PropositionEmbeddingMode,
)
from platoltl.environments.environment import PredInstParams
from platoltl.environments.predicates import Alphabet

#: A module mapping predicate-instance parameters to ``(num_propositions, E)`` embeddings. Every
#: one is count-independent, which is what lets a model trained over one alphabet load over another.
ParamEmbedding = PredInstEmbedding | SharedPredInstEmbedding | DiscretePropEmbedding


def build_param_embedding(
    *,
    mode: PropositionEmbeddingMode,
    config: DictConfig,
    alphabet: Alphabet,
    prop_embedding_dim: int,
    key: jax.Array,
    algorithm_name: str,
    deterministic: bool = False,
) -> ParamEmbedding | None:
    """The parameter-driven proposition embedding `mode` calls for, or ``None`` for ``placeholder``.

    Shared by every backbone, so a new mode reaches all of them at once.
    """
    match mode:
        case "placeholder":
            return None
        case "pred_inst":
            return build_pred_inst_embedding(
                config=config,
                alphabet=alphabet,
                prop_embedding_dim=prop_embedding_dim,
                key=key,
                algorithm_name=algorithm_name,
            )
        case "shared":
            return build_shared_pred_inst_embedding(
                config=config,
                alphabet=alphabet,
                prop_embedding_dim=prop_embedding_dim,
                key=key,
                algorithm_name=algorithm_name,
            )
        case "discrete":
            return build_discrete_prop_embedding(
                config=config,
                alphabet=alphabet,
                prop_embedding_dim=prop_embedding_dim,
                key=key,
                algorithm_name=algorithm_name,
                deterministic=deterministic,
            )
    raise ValueError(f"Unsupported proposition embedding mode: {mode}.")


def model_goal_params(
    alphabet: Alphabet, params: PredInstParams | None, normalize: bool
) -> PredInstParams | None:
    """Goal parameters as a backbone reads them.

    With `normalize`, each argument is mapped to ``[-1, 1]`` by its domain's declared range;
    otherwise the raw values pass through. ``None`` (a goal without parameters) passes through.
    """
    if params is None or not normalize:
        return params
    return alphabet.normalize(params)
