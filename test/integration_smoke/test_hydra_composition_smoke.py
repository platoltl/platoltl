import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

ACTIVE_EXPERIMENTS = [
    "poses_env",
    "rgb_zone_env",
]

SCRIPT_CONFIGS = [
    ("scripts/train/train.py", "train"),
    ("scripts/eval/eval.py", "eval"),
    ("scripts/eval/compute_eval_curves.py", "eval_curves"),
]


@pytest.mark.parametrize("script_path,config_name", SCRIPT_CONFIGS)
@pytest.mark.parametrize("experiment", ACTIVE_EXPERIMENTS)
def test_script_hydra_cfg_job_composes(
    script_path: str, config_name: str, experiment: str
):
    cmd = [
        sys.executable,
        script_path,
        f"experiment={experiment}",
        "--config-name",
        config_name,
        "--cfg",
        "job",
    ]

    completed = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, (
        f"Hydra composition failed for {script_path} with {experiment}.\n"
        f"STDOUT:\n{completed.stdout}\n"
        f"STDERR:\n{completed.stderr}"
    )
    assert "alg:" in completed.stdout
    assert "env:" in completed.stdout
