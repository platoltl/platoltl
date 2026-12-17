"""Tests for Hydra config composition correctness under the new per-env module layout."""

import dataclasses
import inspect

import pytest
from hydra import compose, initialize
from hydra.utils import get_method
from omegaconf import OmegaConf

from platoltl.alg.common.samplers.go1_rgb_zone_env import curriculum as go1_curriculum
from platoltl.alg.common.samplers.poses_env import curriculum as poses_curriculum
from platoltl.alg.common.samplers.rgb_zone_env import curriculum as rgb_zone_curriculum
from platoltl.alg.common.samplers.x2_drones_env import curriculum as x2_curriculum
from platoltl.environments.environment import EnvParams
from test.conftest import REPO_ROOT

# Composition is where a config-only mistake becomes silent -- an override that loses to the
# defaults list leaves no trace at all -- and the whole file runs in ~1.5s, so it belongs in the
# tier that runs on every change.


@pytest.fixture(autouse=True)
def hydra_init():
    with initialize(config_path="../../conf", version_base="1.3"):
        yield


def _formulas_of(group: str, env_dir: str = "go1_rgb_zone_env") -> list[str]:
    """A formula set read from its own YAML, so the assertions below restate no formula."""
    path = REPO_ROOT / "conf" / "envs" / env_dir / "formulas" / f"{group}.yaml"
    return list(OmegaConf.load(path).formulas)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Default composition (train.yaml → go1_rgb_zone_env.yaml)
# ---------------------------------------------------------------------------


def test_default_env():
    cfg = compose(config_name="train")
    assert cfg.env.name == "Go1RGBZoneEnv"


def test_default_rl_alg():
    cfg = compose(config_name="train")
    assert cfg.rl_alg.name == "ppo"
    assert cfg.rl_alg._target_ == "platoltl.rl.ppo.PPO"


def test_default_backbone():
    cfg = compose(config_name="train")
    assert (
        cfg.model.backbone._target_
        == "platoltl.alg.struct_ltl.backbone.StructLTLBackbone"
    )


def test_default_prop_emb():
    cfg = compose(config_name="train")
    assert cfg.model.backbone.prop_emb_label == "plato"
    assert cfg.model.backbone.prop_emb_mode == "pred_inst"


def test_default_formulas_are_finite():
    cfg = compose(config_name="train")
    assert list(cfg.formulas) == _formulas_of("finite")


# ---------------------------------------------------------------------------
# CLI-style overrides (passed as overrides= list)
# ---------------------------------------------------------------------------


def test_cli_override_formulas():
    cfg = compose(
        config_name="train", overrides=["envs/go1_rgb_zone_env/formulas=infinite"]
    )
    assert list(cfg.formulas) == _formulas_of("infinite")


def test_cli_override_prop_emb():
    cfg = compose(
        config_name="train", overrides=["envs/go1_rgb_zone_env/prop_emb=naive"]
    )
    assert cfg.model.backbone.prop_emb_label == "naive"
    assert cfg.model.backbone.prop_emb_mode == "placeholder"


def test_cli_override_rl_alg():
    cfg = compose(config_name="train", overrides=["envs/go1_rgb_zone_env/rl_alg=sac"])
    assert cfg.rl_alg.name == "sac"


def test_cli_override_backbone():
    cfg = compose(
        config_name="train", overrides=["envs/go1_rgb_zone_env/backbone=deep_ltl"]
    )
    assert cfg.model.backbone._target_ == "platoltl.alg.deep_ltl.backbone.DeepLTLBackbone"


# ---------------------------------------------------------------------------
# eval.yaml and eval_curves.yaml — inherit experiment defaults, no formula override
# ---------------------------------------------------------------------------


def test_eval_inherits_finite_formulas():
    cfg = compose(config_name="eval")
    assert list(cfg.formulas) == _formulas_of("finite")


def test_eval_cli_override_formulas():
    cfg = compose(
        config_name="eval", overrides=["envs/go1_rgb_zone_env/formulas=infinite"]
    )
    assert list(cfg.formulas) == _formulas_of("infinite")


def test_eval_curves_inherits_finite_formulas():
    cfg = compose(config_name="eval_curves")
    assert list(cfg.formulas) == _formulas_of("finite")


# ---------------------------------------------------------------------------
# Per-env composition checks (all non-default environments)
# ---------------------------------------------------------------------------

_OTHER_ENVS: list[tuple[str, str]] = [
    ("poses_env", "PosesEnv"),
    ("rgb_zone_env", "RGBZoneEnv"),
    ("x2_drones_env", "X2DronesEnv"),
    ("rgb_xy_warehouse_env", "RGBXYWarehouseEnv"),
    ("franka_cubes_env", "FrankaCubesEnv"),
    ("fallout_world", "FalloutWorld"),
    ("xy_ant_maze_env", "XYAntMazeEnv"),
]


@pytest.mark.parametrize("experiment,expected_env_name", _OTHER_ENVS)
def test_other_env_default_name(experiment: str, expected_env_name: str):
    cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
    assert cfg.env.name == expected_env_name


@pytest.mark.parametrize("experiment,_", _OTHER_ENVS)
def test_other_env_backbone_override_deep_ltl(experiment: str, _: str):
    cfg = compose(
        config_name="train",
        overrides=[f"experiment={experiment}", f"envs/{experiment}/backbone=deep_ltl"],
    )
    assert cfg.model.backbone._target_ == "platoltl.alg.deep_ltl.backbone.DeepLTLBackbone"


@pytest.mark.parametrize("experiment,_", _OTHER_ENVS)
def test_other_env_default_formulas_are_finite(experiment: str, _: str):
    cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
    assert list(cfg.formulas) == _formulas_of("finite", env_dir=experiment)


# ---------------------------------------------------------------------------
# The declared alphabet is a default, not a fact about the environment
# ---------------------------------------------------------------------------

_EXPERIMENTS = sorted(
    p.stem for p in (REPO_ROOT / "conf" / "experiment").glob("*.yaml")
)


@pytest.mark.parametrize("experiment", _EXPERIMENTS)
def test_env_is_the_first_group_every_experiment_composes(experiment: str):
    """`env` declares the alphabet, so every other group has to be able to overrule it.

    Hydra applies a defaults list in order and a losing override composes to nothing *silently* --
    which is what an alphabetical list did here: a curriculum setting `env.alphabet_counts` got the
    env config's counts, no warning, no error. The order is load-bearing, so it is asserted rather
    than left to whoever next tidies the list.
    """
    defaults = OmegaConf.load(
        REPO_ROOT / "conf" / "experiment" / f"{experiment}.yaml"
    ).defaults  # type: ignore[union-attr]
    groups = [next(iter(e)) for e in defaults if not isinstance(e, str)]
    assert groups[0].endswith("/env"), (
        f"{experiment}.yaml composes {groups[0]} before its env config"
    )


def test_a_curriculum_can_lower_the_alphabet_its_env_declares(tmp_path):
    """The per-curriculum half: a task distribution that needs a smaller vocabulary says so.

    Written as a config on `hydra.searchpath` rather than as a shipped one, because no shipped
    curriculum needs a different alphabet today -- the mechanism has to be exercised anyway, since
    the thing that breaks it (defaults order) leaves no trace when it does.
    """
    probe = tmp_path / "envs" / "poses_env" / "curriculum" / "_probe.yaml"
    probe.parent.mkdir(parents=True)
    probe.write_text(
        "# @package __global__\n"
        "curriculum:\n"
        "  _target_: platoltl.alg.common.samplers.poses_env.curriculum.make\n"
        "  path: probe\n"
        "  stages_to_include: null\n"
        "  datasets:\n"
        "    pos: null\n"
        "env:\n"
        "  alphabet_counts:\n"
        "    pos: 3\n"
    )
    cfg = compose(
        config_name="train",
        overrides=[
            f"hydra.searchpath=[file://{tmp_path}]",
            "experiment=poses_env",
            "envs/poses_env/curriculum=_probe",
        ],
    )
    assert cfg.env.alphabet_counts == {"pos": 3, "rot": 5}
    # And it brings its own directory with it: the precomputed samples are bound to the alphabet
    # they were drawn over (by the curriculum manifest), so the two cannot travel separately.
    assert cfg.curriculum.path == "probe"


def test_fallout_world_declares_a_recording_rate():
    """`record.steps_per_second` must reach the visualize config from the experiment file.

    `visualize_traj.yaml` is `_self_`-last, so any `record` key it defines clobbers the
    experiment's value -- the rate survives only as a key the primary config does not define."""
    cfg = compose(config_name="visualize_traj", overrides=["experiment=fallout_world"])
    assert cfg.record.steps_per_second == 6
    assert cfg.record.fps is None


def test_a_run_can_override_the_alphabet_its_env_declares():
    """A run's Hydra overrides beat the whole defaults list, including a curriculum that states
    its own counts."""
    cfg = compose(
        config_name="train",
        overrides=["experiment=poses_env", "env.alphabet_counts.pos=3"],
    )
    assert cfg.env.alphabet_counts == {"pos": 3, "rot": 5}


@pytest.mark.parametrize("config_name", ["eval", "eval_curves"])
@pytest.mark.parametrize("experiment", ["franka_cubes_env", "go1_rgb_zone_env"])
def test_eval_runs_without_a_progress_timeout(config_name: str, experiment: str):
    cfg = compose(config_name=config_name, overrides=[f"experiment={experiment}"])
    assert cfg.env.progress_timeout is None


def test_franka_names_its_opt_in_training_keys_off():
    cfg = compose(config_name="train", overrides=["experiment=franka_cubes_env"])
    assert cfg.env.max_steps_in_episode == 1000
    assert cfg.env.progress_timeout is None
    assert cfg.curriculum.thresholds is None
    assert cfg.curriculum.set_down_share == 0.0


# ---------------------------------------------------------------------------
# Every knob a run may override is named, so overriding it needs no `+`
# ---------------------------------------------------------------------------

_CURRICULA = [
    (experiment, p.stem)
    for experiment in _EXPERIMENTS
    for p in sorted(
        (REPO_ROOT / "conf" / "envs" / experiment / "curriculum").glob("*.yaml")
    )
]
# `make` arguments that code supplies rather than config.
_CURRICULUM_PLUMBING = {
    "env",
    "env_params",
    "alg",
    "force_resample",
    "save_samples",
    "test_mode",
    "test_num_samples",
    "spec",
    "state_type",
}
# Curriculum builders that forward `**kwargs` to another env's builder.
_FORWARDS = {
    go1_curriculum.make: rgb_zone_curriculum.make,
    x2_curriculum.make: poses_curriculum.make,
}


@pytest.mark.parametrize("experiment", _EXPERIMENTS)
def test_every_env_names_the_base_env_params(experiment: str):
    cfg = compose(config_name="train", overrides=[f"experiment={experiment}"])
    unnamed = [f.name for f in dataclasses.fields(EnvParams) if f.name not in cfg.env]
    assert not unnamed, f"name {unnamed} in conf/envs/{experiment}/env/"


@pytest.mark.parametrize("experiment,curriculum", _CURRICULA)
def test_every_curriculum_names_its_builder_arguments(experiment: str, curriculum: str):
    cfg = compose(
        config_name="train",
        overrides=[
            f"experiment={experiment}",
            f"envs/{experiment}/curriculum={curriculum}",
        ],
    )
    make = get_method(cfg.curriculum._target_)
    make = _FORWARDS.get(make, make)
    unnamed = [
        p
        for p in inspect.signature(make).parameters
        if p not in _CURRICULUM_PLUMBING and p not in cfg.curriculum
    ]
    assert not unnamed, (
        f"name {unnamed} in conf/envs/{experiment}/curriculum/{curriculum}.yaml"
    )
