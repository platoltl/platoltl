"""Vendored MJCF models and meshes, and the paths to reach them.

Each model directory carries its own README recording upstream provenance and licence.
"""

from importlib import resources
from pathlib import Path

GO1_SCENE = "unitree_go1/scene_mjx_feetonly_flat_terrain.xml"
# One drone. The N-drone world is assembled at environment construction, because N is a parameter.
X2_DRONE = "skydio_x2/x2.xml"
# Arm and ground plane. The cubes are added at environment construction, because their number is a
# parameter.
PANDA_SCENE = "franka_emika_panda/mjx_scene.xml"
# Brax's ant on a ground plane. The maze has no geoms: its walls act kinematically on the torso.
ANT = "ant/ant.xml"


def asset_path(relative_path: str) -> Path:
    """Absolute path to a vendored asset, given its path relative to this package.

    MuJoCo resolves `meshdir` and `<include>` against the XML's own directory only when
    handed an absolute path; a relative one resolves against the working directory, and
    training chdirs into its run directory.
    """
    path = Path(str(resources.files(__package__))) / relative_path
    if not path.exists():
        raise FileNotFoundError(
            f"vendored asset {relative_path!r} is missing from {path.parent}. "
            "Reinstall platoltl; a non-editable install carries its own copy."
        )
    return path
