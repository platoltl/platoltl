"""The derived warp `naconmax` budgets for the worlds a run actually vmaps.

The per-world contact ceiling lives in the env, the realised world count in the entry point:
`make_env(cfg, concurrent_worlds=...)` carries the count into `EnvParams.warp_worlds`, and
`eval_concurrent_worlds` states eval's count (episodes × the batch chunks one evaluator call
steps concurrently). An explicit `env.warp_worlds` or `env.naconmax` still wins.
"""

import pytest
from omegaconf import OmegaConf

from platoltl.eval.utils import eval_concurrent_worlds
from platoltl.utils.hydra_utils import make_env
from test.conftest import shipped_alphabet_counts


def _env_cfg(name: str, **env_keys):
    return OmegaConf.create(
        {
            "env": {
                "name": name,
                "alphabet_counts": shipped_alphabet_counts()[name],
                **env_keys,
            }
        }
    )


# The smallest world the shipped Franka alphabet fits in; the default params supply fewer cubes.
_FRANKA_WORLD = {"num_colors": 3, "cubes_per_color": 1}


def test_make_env_carries_concurrent_worlds_into_warp_budget():
    _, params = make_env(
        _env_cfg("FrankaCubesEnv", **_FRANKA_WORLD), concurrent_worlds=4096
    )
    assert params.warp_worlds == 4096


def test_explicit_config_pin_beats_the_entry_points_count():
    _, params = make_env(
        _env_cfg("FrankaCubesEnv", warp_worlds=7, **_FRANKA_WORLD),
        concurrent_worlds=4096,
    )
    assert params.warp_worlds == 7


def test_non_mjx_env_ignores_concurrent_worlds():
    _, params = make_env(_env_cfg("FalloutWorld"), concurrent_worlds=4096)
    assert not hasattr(params, "warp_worlds")


@pytest.mark.parametrize(
    ("models_per_batch", "formulas_per_batch", "return_trajs", "expected"),
    [
        # Explicit chunks multiply the episode axis.
        (5, 1, False, 5 * 512),
        (5, 3, False, 15 * 512),
        # `all` resolves to the sequential scan under warp: one model/formula at a time.
        ("all", "all", False, 512),
        (5, "all", False, 5 * 512),
        # Returning trajectories forces the sequential scan regardless of the chunks.
        (5, 3, True, 512),
    ],
)
def test_eval_concurrent_worlds(
    models_per_batch, formulas_per_batch, return_trajs, expected
):
    cfg = OmegaConf.create(
        {
            "eval": {
                "num_episodes": 512,
                "models_per_batch": models_per_batch,
                "formulas_per_batch": formulas_per_batch,
            }
        }
    )
    assert eval_concurrent_worlds(cfg, return_trajs=return_trajs) == expected
