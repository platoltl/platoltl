from typing import Literal, cast

PropositionEmbeddingMode = Literal["placeholder", "pred_inst", "shared", "discrete"]

_ALL_MODES: tuple[PropositionEmbeddingMode, ...] = (
    "placeholder",
    "pred_inst",
    "shared",
    "discrete",
)


def resolve_proposition_embedding_mode(
    mode: str | None,
    *,
    supported_modes: tuple[PropositionEmbeddingMode, ...],
    default_mode: PropositionEmbeddingMode,
    algorithm_name: str,
) -> PropositionEmbeddingMode:
    if default_mode not in supported_modes:
        raise ValueError(
            f"Invalid default proposition embedding mode '{default_mode}' for "
            f"{algorithm_name}. Supported modes are {supported_modes}."
        )

    if mode is None:
        return default_mode

    if not isinstance(mode, str):
        raise TypeError(
            f"Expected string `model.backbone.prop_emb_mode` for "
            f"{algorithm_name}, got {type(mode).__name__}."
        )

    if mode not in _ALL_MODES:
        modes = ", ".join(f"'{m}'" for m in _ALL_MODES)
        raise ValueError(
            f"Invalid `model.backbone.prop_emb_mode='{mode}'` for "
            f"{algorithm_name}. Expected one of [{modes}]."
        )

    if mode not in supported_modes:
        supported = ", ".join(f"'{m}'" for m in supported_modes)
        raise ValueError(
            f"Unsupported `model.backbone.prop_emb_mode='{mode}'` for "
            f"{algorithm_name}. Supported modes are [{supported}]."
        )

    return cast(PropositionEmbeddingMode, mode)
