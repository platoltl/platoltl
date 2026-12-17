from platoltl.networks.deep_sets.aggregator import AggregatorDeepSets
from platoltl.networks.deep_sets.attention import AttentionDeepSets

DeepSets = AggregatorDeepSets  # backward-compatible alias

__all__ = ["AggregatorDeepSets", "AttentionDeepSets", "DeepSets"]
