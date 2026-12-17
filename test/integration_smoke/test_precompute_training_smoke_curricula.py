"""Precompute all curriculum stage files needed by test_training_smoke.py.

Derives the required (env, curriculum, backbone) combinations directly from
the CASES list in the smoke test, deduplicates, skips any that already have
data on disk, and runs precompute_pred_inst_curriculum.py for the rest.

Set RUN_PRECOMPUTE_SMOKE=1 to enable via pytest, or run directly:
    RUN_PRECOMPUTE_SMOKE=1 pixi run python -m pytest test/integration_smoke/test_precompute_training_smoke_curricula.py
    pixi run python test/integration_smoke/test_precompute_training_smoke_curricula.py
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"

_DONE_SENTINEL = "_done"

_smoke_spec = importlib.util.spec_from_file_location(
    "test_training_smoke",
    REPO_ROOT / "test/integration_smoke/test_training_smoke.py",
)
_smoke_mod = importlib.util.module_from_spec(_smoke_spec)
_smoke_spec.loader.exec_module(_smoke_mod)
CASES = _smoke_mod.CASES

_ENV_CLASS: dict[str, str] = {
    "poses_env": "PosesEnv",
    "rgb_zone_env": "RGBZoneEnv",
    "rgb_xy_warehouse_env": "RGBXYWarehouseEnv",
    "fallout_world": "FalloutWorld",
}

RUN_PRECOMPUTE_SMOKE = os.environ.get("RUN_PRECOMPUTE_SMOKE") == "1"


def _exists(env: str, curriculum: str, backbone: str) -> bool:
    return (
        Path(DATA_DIR) / _ENV_CLASS[env] / curriculum / backbone / _DONE_SENTINEL
    ).exists()


def main() -> None:
    unique = sorted({(c.env, c.curriculum, c.backbone) for c in CASES})
    pending = [(env, cur, bb) for env, cur, bb in unique if not _exists(env, cur, bb)]

    if not pending:
        print("All stage files already exist — nothing to do.")
        return

    print(
        f"Precomputing {len(pending)} of {len(unique)} unique combinations (skipping existing):"
    )
    for env, cur, bb in pending:
        print(f"  {env} / {cur} / {bb}")

    for env, cur, bb in pending:
        print(f"\n>>> {env} / {cur} / {bb}")
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/precompute_pred_inst_curriculum.py"),
                f"experiment={env}",
                f"envs/{env}/backbone={bb}",
                f"envs/{env}/curriculum={cur}",
                "force_resample=false",
            ],
            cwd=REPO_ROOT,
            check=True,
        )

    print(f"\nDone. Precomputed {len(pending)} combinations.")


@pytest.mark.skipif(
    not RUN_PRECOMPUTE_SMOKE, reason="set RUN_PRECOMPUTE_SMOKE=1 to enable"
)
def test_precompute_training_smoke_curricula():
    main()


if __name__ == "__main__":
    main()
