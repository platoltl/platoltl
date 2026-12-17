"""Environment construction by name — the one place an `Alphabet` is assembled.

The split of authority this enforces:

* the env class declares predicate *types* and physical `world_dependencies`;
* the curriculum config declares `counts` — how many instances of each type a task may name;
* this module puts them together and hands the finished `Alphabet` to the environment.

No environment builds its own. Keeping the assembly here is what stops the alphabet from being
derived twice, once by the env from its own parameters and once by the task spec.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from platoltl.environments.environment import Environment, EnvParams
from platoltl.environments.fallout_world.fallout_world import FalloutWorld
from platoltl.environments.franka_cubes_env.franka_cubes_env import FrankaCubesEnv
from platoltl.environments.go1_rgb_zone_env.go1_rgb_zone_env import Go1RGBZoneEnv
from platoltl.environments.poses_env.poses_env import PosesEnv
from platoltl.environments.predicates import Alphabet, counts_from_formulas
from platoltl.environments.rgb_xy_warehouse_env.rgb_xy_warehouse_env import (
    RGBXYWarehouseEnv,
)
from platoltl.environments.rgb_zone_env.rgb_zone_env import RGBZoneEnv
from platoltl.environments.x2_drones_env.x2_drones_env import X2DronesEnv
from platoltl.environments.xy_ant_maze_env.xy_ant_maze_env import XYAntMazeEnv

_name_to_env: dict[str, type[Environment]] = {
    "RGBZoneEnv": RGBZoneEnv,
    "Go1RGBZoneEnv": Go1RGBZoneEnv,
    "FalloutWorld": FalloutWorld,
    "PosesEnv": PosesEnv,
    "X2DronesEnv": X2DronesEnv,
    "RGBXYWarehouseEnv": RGBXYWarehouseEnv,
    "FrankaCubesEnv": FrankaCubesEnv,
    "XYAntMazeEnv": XYAntMazeEnv,
}


def env_class(name: str) -> type[Environment]:
    """The environment class registered under `name`."""
    cls = _name_to_env.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown environment name: {name}. Known: {sorted(_name_to_env)}."
        )
    return cls


def make_alphabet(
    name: str, counts: Mapping[str, int], **param_overrides: Any
) -> Alphabet:
    """Assemble the alphabet for `name` without constructing the environment.

    Split out because the curriculum and eval paths need the vocabulary before (and sometimes
    without) an env instance.
    """
    cls = env_class(name)
    params = cls.make_params(**param_overrides)
    return Alphabet(cls.predicate_specs(params), counts, cls.world_dependencies)


def counts_for_formulas(
    name: str,
    formulas: Iterable[str],
    fixed_params: Mapping[str, Mapping[Any, Sequence[float]]] | None = None,
    **param_overrides: Any,
) -> dict[str, int]:
    """The smallest counts over which `name` can express every proposition `formulas` names.

    The eval path's counterpart to a curriculum config's declared counts: a formula set states which
    instances it refers to, so it is already a task spec and needs no second one beside it.

    `fixed_params` is part of that statement: a set may pin an instance no formula mentions (a
    distractor placed somewhere stated), and the alphabet must be wide enough to hold it. Positional
    rather than keyword-only because `**param_overrides` swallows every other name.
    """
    cls = env_class(name)
    params = cls.make_params(**param_overrides)
    return counts_from_formulas(cls.predicate_specs(params), formulas, fixed_params)


def make(
    name: str, counts: Mapping[str, int], **param_overrides: Any
) -> tuple[Environment, EnvParams]:
    """Create an environment by name over an alphabet of the given `counts`.

    `param_overrides` are applied *before* the alphabet is built, because the domains derive their
    extents from the parameters. Overriding them afterwards leaves the env's vocabulary describing a
    world it is no longer in.

    Returns:
        A tuple of the environment instance and the parameters it was built with.
    """
    cls = env_class(name)
    params = cls.make_params(**param_overrides)
    alphabet = Alphabet(cls.predicate_specs(params), counts, cls.world_dependencies)
    return cls(params, alphabet), params
