import pytest

from platoltl.alg.common.model.utils.proposition_embedding_mode import (
    resolve_proposition_embedding_mode,
)


def test_resolves_explicit_mode() -> None:
    mode = resolve_proposition_embedding_mode(
        "placeholder",
        supported_modes=("placeholder", "pred_inst"),
        default_mode="placeholder",
        algorithm_name="LTLGNNModel",
    )

    assert mode == "placeholder"


def test_resolves_default_mode() -> None:
    mode = resolve_proposition_embedding_mode(
        None,
        supported_modes=("placeholder", "pred_inst"),
        default_mode="placeholder",
        algorithm_name="LTLGNNModel",
    )

    assert mode == "placeholder"


def test_unsupported_mode_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported `model.backbone.prop_emb_mode"):
        resolve_proposition_embedding_mode(
            "pred_inst",
            supported_modes=("placeholder",),
            default_mode="placeholder",
            algorithm_name="DeepLTLModel",
        )


def test_invalid_mode_raises() -> None:
    with pytest.raises(ValueError, match="Invalid `model.backbone.prop_emb_mode"):
        resolve_proposition_embedding_mode(
            "invalid_mode",
            supported_modes=("placeholder", "pred_inst"),
            default_mode="placeholder",
            algorithm_name="DeepLTLModel",
        )


def test_invalid_default_mode_raises() -> None:
    with pytest.raises(ValueError, match="Invalid default proposition embedding mode"):
        resolve_proposition_embedding_mode(
            None,
            supported_modes=("placeholder",),
            default_mode="pred_inst",
            algorithm_name="DeepLTLModel",
        )
