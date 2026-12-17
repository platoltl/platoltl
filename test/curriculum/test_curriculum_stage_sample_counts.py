import pytest

from platoltl.alg.common.samplers.utils.standard_curriculum import (
    _DEFAULT_TEST_NUM_SAMPLES,
    _resolve_stage_sample_counts,
)


def test_resolver_keeps_default_counts_when_test_mode_disabled():
    stage_configs = [(object(), 1000), (object(), 500)]

    resolved = _resolve_stage_sample_counts(
        stage_configs,
        test_mode=False,
        test_num_samples=None,
    )

    assert [count for _, count in resolved] == [1000, 500]
    assert _DEFAULT_TEST_NUM_SAMPLES > 0


def test_resolver_applies_explicit_test_count_to_all_stages():
    stage_configs = [(object(), 1000), (object(), 500), (object(), 750)]

    resolved = _resolve_stage_sample_counts(
        stage_configs,
        test_mode=True,
        test_num_samples=12,
    )

    assert [count for _, count in resolved] == [12, 12, 12]


def test_resolver_uses_default_test_count_when_not_overridden():
    stage_configs = [(object(), 1000), (object(), 1000)]

    resolved = _resolve_stage_sample_counts(
        stage_configs,
        test_mode=True,
        test_num_samples=None,
    )

    assert [count for _, count in resolved] == [
        _DEFAULT_TEST_NUM_SAMPLES,
        _DEFAULT_TEST_NUM_SAMPLES,
    ]


def test_resolver_rejects_non_positive_test_count():
    with pytest.raises(ValueError, match="test_num_samples must be positive"):
        _resolve_stage_sample_counts([], test_mode=True, test_num_samples=0)
