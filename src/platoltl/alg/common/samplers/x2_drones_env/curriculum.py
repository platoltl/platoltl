"""`PosesEnv`'s curriculum over the drones.

The worlds are drawn by the same sampler and banked in the same descriptor: target layout and
formulas are properties of the task, not of what flies around in it. Only the predicate-type
weights differ, because the drones count `rot` 0.
"""

from platoltl.alg.common.samplers.poses_env import curriculum as poses_curriculum
from platoltl.alg.common.samplers.pred_inst_curriculum import PredInstCurriculum
from platoltl.alg.common.samplers.utils import standard_curriculum
from platoltl.environments.x2_drones_env.x2_drones_env import ResetDescriptor

# `rot` is absent rather than zero-weighted: a weight for a predicate the alphabet does not count
# is rejected, which is what makes counting `rot` above zero on this environment a loud error
# rather than a curriculum that quietly never draws a rotation target.
_SPEC = standard_curriculum.CurriculumSpec(
    reach_type_weights={"pos": 1.0},
    avoid_type_weights={"pos": 1.0},
)


def make(*args, **kwargs) -> PredInstCurriculum[ResetDescriptor]:
    """Build the standard curriculum over the drones' position targets."""
    return poses_curriculum.make(*args, spec=_SPEC, **kwargs)
