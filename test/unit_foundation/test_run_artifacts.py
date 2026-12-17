"""Tests for the multi-sub-run guards in `platoltl.utils.run_artifacts`.

An N-seed result may be trained as several batches into one `runs/<suffix>/`.
Everything here defends that directory against the ways a second batch could
silently corrupt the first: overwriting its models, mixing in a different config,
or leaving a crashed attempt's rows/checkpoints behind to be counted twice.

No models are written — the guard's metadata reader is injectable, so files can be
empty and the tests stay in the unit tier.
"""

from __future__ import annotations

import pandas as pd
import pytest
import yaml
from omegaconf import OmegaConf

from platoltl.utils import run_artifacts


def _touch_models(run_dir, seeds):
    run_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        (run_dir / run_artifacts.model_filename(seed)).write_text("")


# ---------- naming / discovery ----------
def test_discover_seed_models_keys_by_true_seed(tmp_path):
    _touch_models(tmp_path, [0, 2, 10])
    found = run_artifacts.discover_seed_models(tmp_path)
    assert set(found) == {0, 2, 10}
    assert found[10].name == "models_seed10.eqx"


def test_discover_seed_models_ignores_legacy_and_other_files(tmp_path):
    _touch_models(tmp_path, [0])
    (tmp_path / run_artifacts.LEGACY_MODEL_FILENAME).write_text("")
    (tmp_path / "models_seedX.eqx").write_text("")
    (tmp_path / "logs.csv").write_text("")
    assert set(run_artifacts.discover_seed_models(tmp_path)) == {0}


def test_discover_seed_models_missing_dir_is_empty(tmp_path):
    assert run_artifacts.discover_seed_models(tmp_path / "nope") == {}


def test_seed_10_does_not_sort_before_seed_2(tmp_path):
    # The reason models are named per-seed rather than per-range: a lexical sort
    # puts "10" before "2", so any scheme relying on filename order would mislabel
    # seeds once a run passes 9.
    _touch_models(tmp_path, [2, 10])
    assert sorted(run_artifacts.discover_seed_models(tmp_path)) == [2, 10]


# ---------- config identity ----------
def _cfg(**extra):
    base = {
        "run": "r",
        "num_seeds": 5,
        "seed_start": 0,
        "rl_alg": {"lr": 0.0003, "total_timesteps": 100},
    }
    base.update(extra)
    return OmegaConf.create(base)


def test_config_hash_ignores_which_seeds_the_batch_trains():
    # Batch 2 of a run differs from batch 1 in exactly these keys, so they must
    # not be hashed — otherwise the drift guard would reject every real second
    # batch, and an uneven 4/4/2 split would never hash equal.
    assert run_artifacts.config_hash(_cfg()) == run_artifacts.config_hash(
        _cfg(seed_start=5, num_seeds=3)
    )


def test_config_hash_detects_a_real_hyperparameter_change():
    changed = _cfg()
    changed.rl_alg.lr = 0.001
    assert run_artifacts.config_hash(_cfg()) != run_artifacts.config_hash(changed)


def test_config_hash_is_stable_across_calls_with_unresolvable_values():
    # Resolving interpolations is what made this unstable: platoltl's `act:` resolver
    # returns live JAX objects whose repr embeds a memory address, so a resolved
    # hash differed on every process launch. Unresolved, an interpolation is just
    # a string.
    cfg = _cfg(activation="${act:relu}", width="${model.hidden}")
    assert run_artifacts.config_hash(cfg) == run_artifacts.config_hash(cfg)
    other = _cfg(activation="${act:gelu}", width="${model.hidden}")
    assert run_artifacts.config_hash(cfg) != run_artifacts.config_hash(other)


# ---------- overlap guard ----------
def test_guard_passes_on_a_fresh_directory(tmp_path):
    run_artifacts.check_seeds_not_already_trained(tmp_path, [0, 1])


def test_guard_passes_for_a_disjoint_second_batch(tmp_path):
    _touch_models(tmp_path, [0, 1])
    run_artifacts.check_seeds_not_already_trained(
        tmp_path, [2, 3], read_metadata=lambda _p: {}
    )


def test_guard_refuses_to_overwrite_a_completed_seed(tmp_path):
    _touch_models(tmp_path, [0, 1])
    with pytest.raises(FileExistsError) as exc:
        run_artifacts.check_seeds_not_already_trained(tmp_path, [0, 1])
    # Names the files, so the `rm` escape hatch is copy-pasteable.
    assert "models_seed0.eqx" in str(exc.value)


def test_guard_fires_on_partial_overlap(tmp_path):
    # The nastiest case: seeds 3-4 would be silently retrained while 5-7 are new,
    # leaving a run whose seeds came from two different trainings.
    _touch_models(tmp_path, [0, 1, 2, 3, 4])
    with pytest.raises(FileExistsError, match=r"\[3, 4\]"):
        run_artifacts.check_seeds_not_already_trained(tmp_path, [3, 4, 5, 6, 7])


def test_guard_permits_rerunning_a_crashed_batch(tmp_path):
    # A crash leaves checkpoints but no final model. Keying the guard on final
    # models (not checkpoints/) is what makes a plain re-run Just Work here.
    (tmp_path / "checkpoints").mkdir(parents=True)
    for seed in (0, 1):
        (tmp_path / "checkpoints" / f"model_seed{seed}_step10.eqx").write_text("")
    run_artifacts.check_seeds_not_already_trained(tmp_path, [0, 1])


# ---------- config-drift guard ----------
def test_drift_guard_rejects_a_batch_with_a_different_config(tmp_path):
    _touch_models(tmp_path, [0, 1])
    with pytest.raises(ValueError, match="Config mismatch"):
        run_artifacts.check_seeds_not_already_trained(
            tmp_path,
            [2, 3],
            expected_hash="bbbb",
            read_metadata=lambda _p: {"config_hash": "aaaa"},
        )


def test_drift_guard_accepts_a_matching_config(tmp_path):
    _touch_models(tmp_path, [0, 1])
    run_artifacts.check_seeds_not_already_trained(
        tmp_path,
        [2, 3],
        expected_hash="aaaa",
        read_metadata=lambda _p: {"config_hash": "aaaa"},
    )


def test_drift_guard_tolerates_models_without_a_hash(tmp_path):
    # A model with no config_hash predates the drift guard; that must not block extending its run.
    _touch_models(tmp_path, [0])
    run_artifacts.check_seeds_not_already_trained(
        tmp_path, [1], expected_hash="aaaa", read_metadata=lambda _p: {}
    )


def test_drift_guard_survives_unreadable_metadata(tmp_path):
    def boom(_path):
        raise OSError("corrupt")

    _touch_models(tmp_path, [0])
    run_artifacts.check_seeds_not_already_trained(
        tmp_path, [1], expected_hash="aaaa", read_metadata=boom
    )


# ---------- purge ----------
def _write_logs(run_dir, seed_rows: dict[int, int]):
    rows = [
        {"timestep": i, "return": 0.0, "seed": seed}
        for seed, n in seed_rows.items()
        for i in range(n)
    ]
    pd.DataFrame(rows).to_csv(run_dir / "logs.csv", index=False)


def _write_wandb_run(run_dir, name: str, seed: int | None):
    d = run_dir / "wandb" / name / "files"
    d.mkdir(parents=True)
    config = {"other": {"value": 1}}
    if seed is not None:
        config["seed"] = {"value": seed}
    (d / "config.yaml").write_text(yaml.safe_dump(config))
    return run_dir / "wandb" / name


def test_purge_is_a_no_op_on_fresh_seeds(tmp_path):
    _write_logs(tmp_path, {0: 3})
    assert run_artifacts.purge_seed_artifacts(tmp_path, [5, 6]) == []
    assert len(pd.read_csv(tmp_path / "logs.csv")) == 3


def test_purge_clears_all_three_artifact_classes(tmp_path):
    _write_logs(tmp_path, {0: 3})
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "model_seed0_step10.eqx").write_text("")
    wandb_dir = _write_wandb_run(tmp_path, "run-20260725_120000-abc", seed=0)

    removed = run_artifacts.purge_seed_artifacts(tmp_path, [0])

    assert len(removed) == 3
    assert not (tmp_path / "logs.csv").exists()  # no rows left at all
    assert not (tmp_path / "checkpoints" / "model_seed0_step10.eqx").exists()
    assert not wandb_dir.exists()


def test_purge_leaves_the_other_batch_untouched(tmp_path):
    # A purge is scoped to the seeds being re-run: seeds 2-3 keep their rows in the shared
    # logs.csv.
    _write_logs(tmp_path, {0: 3, 1: 4, 2: 5, 3: 6})
    (tmp_path / "checkpoints").mkdir()
    for seed in range(4):
        (tmp_path / "checkpoints" / f"model_seed{seed}_step10.eqx").write_text("")
    keep = _write_wandb_run(tmp_path, "run-a", seed=2)
    drop = _write_wandb_run(tmp_path, "run-b", seed=0)

    run_artifacts.purge_seed_artifacts(tmp_path, [0, 1])

    df = pd.read_csv(tmp_path / "logs.csv")
    assert sorted(df["seed"].unique()) == [2, 3]
    assert len(df) == 11
    assert not (tmp_path / "checkpoints" / "model_seed0_step10.eqx").exists()
    assert (tmp_path / "checkpoints" / "model_seed2_step10.eqx").exists()
    assert keep.exists() and not drop.exists()


def test_purge_ignores_wandb_runs_of_unknown_seed(tmp_path):
    # A wandb dir name carries no seed, so one we can't identify is left alone
    # rather than guessed at.
    unknown = _write_wandb_run(tmp_path, "run-c", seed=None)
    assert run_artifacts.purge_seed_artifacts(tmp_path, [0]) == []
    assert unknown.exists()


def test_purge_repairs_a_dangling_latest_run_symlink(tmp_path):
    target = _write_wandb_run(tmp_path, "run-d", seed=0)
    latest = tmp_path / "wandb" / "latest-run"
    latest.symlink_to(target)
    run_artifacts.purge_seed_artifacts(tmp_path, [0])
    assert not latest.exists() and not latest.is_symlink()


def test_purge_of_no_seeds_does_nothing(tmp_path):
    _write_logs(tmp_path, {0: 3})
    assert run_artifacts.purge_seed_artifacts(tmp_path, []) == []
    assert len(pd.read_csv(tmp_path / "logs.csv")) == 3


# ---------- wandb group ----------
def _group_cfg(run: str):
    return OmegaConf.create(
        {
            "env": {"name": "Env"},
            "curriculum": {"path": "bank"},
            "alg": {"name": "struct_ltl"},
            "model": {"backbone": {"prop_emb_label": "plato"}},
            "rl_alg": {"name": "ppo"},
            "run": run,
        }
    )


def test_wandb_group_is_the_run_directory_suffix():
    assert (
        run_artifacts.wandb_group(_group_cfg("cell"))
        == "Env/bank/struct_ltl/plato/ppo/cell"
    )


def test_wandb_group_accepts_the_limit_and_refuses_one_past_it():
    prefix = len("Env/bank/struct_ltl/plato/ppo/")
    at_limit = "x" * (run_artifacts.WANDB_GROUP_MAX_LEN - prefix)
    assert len(run_artifacts.wandb_group(_group_cfg(at_limit))) == 128
    with pytest.raises(ValueError, match="129 characters"):
        run_artifacts.wandb_group(_group_cfg(at_limit + "x"))
