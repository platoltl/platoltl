"""Evaluation banks for `Go1RGBZoneEnv`, drawn from the same distribution as its curriculum."""

from platoltl.alg.common.samplers.eval_sampler import PrecomputedEvalSampler
from platoltl.alg.common.samplers.rgb_zone_env import eval_sampler as zone_eval_sampler
from platoltl.environments.go1_rgb_zone_env.go1_rgb_zone_env import ResetDescriptor


def make(*args, **kwargs) -> PrecomputedEvalSampler[ResetDescriptor]:
    """Build the eval sampler, banking `Go1RGBZoneEnv`'s descriptor."""
    return zone_eval_sampler.make(*args, state_type=ResetDescriptor, **kwargs)
