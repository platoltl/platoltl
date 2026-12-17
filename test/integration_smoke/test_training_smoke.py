"""Smoke tests: training does not crash across envs, backbones, RL algorithms,
and proposition-embedding modes.

Prerequisites: precomputed curriculum stage files must be checked in under
data/ for all cases before running. Set RUN_TRAIN_SMOKE=1 to enable.

Run:
    RUN_TRAIN_SMOKE=1 pixi run python -m pytest test/integration_smoke/test_training_smoke.py
"""

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_TRAIN_SMOKE = os.environ.get("RUN_TRAIN_SMOKE") == "1"

_PPO_OVERRIDES = [
    "rl_alg.total_timesteps=8",
    "rl_alg.num_envs=2",
    "rl_alg.num_steps=4",
    "rl_alg.num_minibatches=1",
    "rl_alg.update_epochs=1",
    "save_freq=4",
]

_SAC_OVERRIDES = [
    "rl_alg.total_timesteps=64",
    "rl_alg.num_envs=2",
    "rl_alg.buffer_size_per_env=32",
    "rl_alg.batch_size=8",
    "rl_alg.learning_starts=16",
    "rl_alg.nr_policy_updates_per_step=1",
    "rl_alg.nr_critic_updates_per_policy_update=1",
    "rl_alg.n_steps=1",
    "rl_alg.n_steps_stride=1",
    "save_freq=64",
]

_RL_OVERRIDES: dict[str, list[str]] = {
    "ppo": _PPO_OVERRIDES,
    "sac": _SAC_OVERRIDES,
}


@dataclass(frozen=True)
class TrainCase:
    env: str
    backbone: str
    rl_alg: str
    prop_emb: str
    curriculum: str
    shaping: bool = False
    sparse_critic: bool = False


CASES: list[TrainCase] = [
    # poses_env — MLP env_net, continuous actor
    # ltl_gnn: all 3 prop_emb modes + SAC; deep_ltl: 2 modes (placeholder-only backbone)
    TrainCase("poses_env", "ltl_gnn", "ppo", "plato", "continuous"),
    TrainCase("poses_env", "ltl_gnn", "ppo", "siams", "continuous"),
    TrainCase("poses_env", "ltl_gnn", "ppo", "naive", "continuous"),
    TrainCase("poses_env", "ltl_gnn", "sac", "plato", "continuous"),
    TrainCase("poses_env", "deep_ltl", "ppo", "siams", "continuous"),
    TrainCase("poses_env", "deep_ltl", "ppo", "naive", "continuous"),
    # rgb_zone_env — RGB+lidar env_net, continuous actor
    # All 4 backbones × every prop_emb mode each supports
    TrainCase("rgb_zone_env", "ltl_gnn", "ppo", "plato", "continuous"),
    TrainCase("rgb_zone_env", "ltl_gnn", "ppo", "siams", "continuous"),
    TrainCase("rgb_zone_env", "ltl_gnn", "ppo", "naive", "continuous"),
    TrainCase("rgb_zone_env", "deep_ltl", "ppo", "siams", "continuous"),
    TrainCase("rgb_zone_env", "deep_ltl", "ppo", "naive", "continuous"),
    TrainCase("rgb_zone_env", "ltl2action", "ppo", "plato", "continuous"),
    TrainCase("rgb_zone_env", "ltl2action", "ppo", "siams", "continuous"),
    TrainCase("rgb_zone_env", "ltl2action", "ppo", "naive", "continuous"),
    TrainCase("rgb_zone_env", "ltl2action", "ppo", "discrete", "continuous"),
    TrainCase("rgb_zone_env", "struct_ltl", "ppo", "plato", "continuous"),
    TrainCase("rgb_zone_env", "struct_ltl", "ppo", "siams", "continuous"),
    TrainCase("rgb_zone_env", "struct_ltl", "ppo", "naive", "continuous"),
    # fallout_world — ConvNet env_net, discrete actor. These `checkerboard` cases predate the
    # alphabet overhaul, which made `continuous` the default for every other env; only the `continuous`
    # curricula are re-precomputed, so these need their stage files rebuilt before they can run.
    TrainCase("fallout_world", "ltl_gnn", "ppo", "plato", "checkerboard"),
    TrainCase("fallout_world", "ltl_gnn", "ppo", "siams", "checkerboard"),
    TrainCase("fallout_world", "ltl_gnn", "ppo", "naive", "checkerboard"),
    TrainCase("fallout_world", "deep_ltl", "ppo", "siams", "checkerboard"),
    TrainCase("fallout_world", "deep_ltl", "ppo", "naive", "checkerboard"),
    # rgb_xy_warehouse_env — RGB+XY env_net, composite actor
    TrainCase("rgb_xy_warehouse_env", "ltl_gnn", "ppo", "plato", "continuous"),
    TrainCase("rgb_xy_warehouse_env", "ltl_gnn", "ppo", "siams", "continuous"),
    TrainCase("rgb_xy_warehouse_env", "ltl_gnn", "ppo", "naive", "continuous"),
    TrainCase("rgb_xy_warehouse_env", "deep_ltl", "ppo", "siams", "continuous"),
    TrainCase("rgb_xy_warehouse_env", "deep_ltl", "ppo", "naive", "continuous"),
    TrainCase("rgb_xy_warehouse_env", "struct_ltl", "ppo", "plato", "continuous"),
    TrainCase("rgb_xy_warehouse_env", "struct_ltl", "ppo", "siams", "continuous"),
    TrainCase("rgb_xy_warehouse_env", "struct_ltl", "ppo", "naive", "continuous"),
    # StructLTL on the remaining envs, so the DEFAULT backbone is smoked on every env rather than
    # on the ones that happened to be listed above. Grouped by backbone instead of by env on
    # purpose: what these assert is a property of `struct_ltl`, not of any one env. `plato` only --
    # the
    # per-predicate embedding is the path the alphabet overhaul rewrote, and `siams`/`naive` (the
    # flat `to_dense` consumers) are already covered on rgb_zone and the warehouse.
    TrainCase("poses_env", "struct_ltl", "ppo", "plato", "continuous"),
    TrainCase("fallout_world", "struct_ltl", "ppo", "plato", "continuous"),
    # The shared-MLP goal-side baseline; FalloutWorld has mixed argument widths, so rows are padded.
    TrainCase("fallout_world", "struct_ltl", "ppo", "shared", "continuous"),
    # Reward shaping, which no case above reaches: it is the only path that puts per-step margin
    # arrays into `info`, and their shapes have to survive the rollout scan. Once without the
    # sparse critic (the shipped configuration) and once with it on each RL algorithm, since the
    # head changes the transition, the buffers and the loss.
    TrainCase("poses_env", "struct_ltl", "ppo", "plato", "continuous", shaping=True),
    TrainCase(
        "poses_env",
        "struct_ltl",
        "ppo",
        "plato",
        "continuous",
        shaping=True,
        sparse_critic=True,
    ),
    TrainCase(
        "poses_env",
        "struct_ltl",
        "sac",
        "plato",
        "continuous",
        shaping=True,
        sparse_critic=True,
    ),
    # The graph backbones reach the potential through the formula DAG rather than clauses, which
    # is a second robustness evaluator on the same wrapper path.
    TrainCase("poses_env", "ltl_gnn", "ppo", "plato", "continuous", shaping=True),
    TrainCase("poses_env", "deep_ltl", "ppo", "siams", "continuous", shaping=True),
    # LTL2Action reaches the potential through runtime candidate selection on the formula
    # closure rather than a sequence; rgb_zone is the only env with an ltl2action curriculum.
    TrainCase("rgb_zone_env", "ltl2action", "ppo", "plato", "continuous", shaping=True),
]


def _case_id(c: TrainCase) -> str:
    suffix = ("-shaped" if c.shaping else "") + ("-sparse" if c.sparse_critic else "")
    return f"{c.env}-{c.backbone}-{c.rl_alg}-{c.prop_emb}-{c.curriculum}{suffix}"


def _run_command(tmp_path: Path, cmd: list[str]) -> None:
    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, (
        f"Command failed: {' '.join(cmd)}\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )


@pytest.mark.skipif(
    not RUN_TRAIN_SMOKE, reason="Set RUN_TRAIN_SMOKE=1 to run training smoke tests"
)
@pytest.mark.parametrize("case", CASES, ids=_case_id)
def test_training_does_not_crash(tmp_path: Path, case: TrainCase) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/train/train.py"),
        f"experiment={case.env}",
        f"envs/{case.env}/backbone={case.backbone}",
        f"envs/{case.env}/rl_alg={case.rl_alg}",
        f"envs/{case.env}/prop_emb={case.prop_emb}",
        f"envs/{case.env}/curriculum={case.curriculum}",
        f"envs/{case.env}/reward_shaping={'enabled' if case.shaping else 'disabled'}",
        "wandb.use_wandb=false",
        "num_seeds=1",
        f"hydra.run.dir={tmp_path}",
        *_RL_OVERRIDES[case.rl_alg],
    ]
    if case.sparse_critic:
        # The key only exists under the env's `reward_shaping=enabled`, which is the only setting
        # the head is meaningful under.
        cmd.append("model.use_sparse_critic=true")
    _run_command(tmp_path, cmd)
