"""RGBZoneEnv's curriculum over the MJX body.

The worlds are drawn by the same sampler: zone layout, palette and formulas are properties of
the task, not of what walks around in it. Only the banked descriptor differs, because a
quadruped's reset draws a pose where a point mass draws a position.
"""

from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstCurriculum
from platoltl.alg.common.samplers.rgb_zone_env import curriculum as zone_curriculum
from platoltl.environments.go1_rgb_zone_env.go1_rgb_zone_env import ResetDescriptor


def make(*args, **kwargs) -> PredInstCurriculum[ResetDescriptor]:
    """Build the standard curriculum, banking `Go1RGBZoneEnv`'s descriptor."""
    return zone_curriculum.make(*args, state_type=ResetDescriptor, **kwargs)
