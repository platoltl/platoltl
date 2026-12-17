from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import pytest
from omegaconf import OmegaConf

from platoltl.eval import utils as eval_utils
from platoltl.utils import eqx_utils, run_artifacts
from test.conftest import make_shipped_env

NUM_SEEDS = 2


class TinyModel(eqx.Module):
    weights: jax.Array
    bias: jax.Array
    output_dim: int = eqx.field(static=True)

    def __init__(
        self,
        obs_shape,
        act_space,
        alphabet,
        key,
        output_dim: int = 4,
        **kwargs,
    ):
        del obs_shape, act_space, alphabet, kwargs
        self.weights = jax.random.normal(key, (3, output_dim))
        self.bias = jnp.zeros((output_dim,), dtype=jnp.float32)
        self.output_dim = output_dim


class _FakeEvaluator:
    def __init__(self, num_episodes: int, return_trajs: bool):
        del return_trajs
        self.num_episodes = num_episodes

    def eval(self, agent, deterministic, env, env_params, task, key, score_clean=False):
        del deterministic, env, env_params, key, score_clean
        if hasattr(agent, "weights"):
            base = jnp.mean(agent.weights)
        else:
            base = jnp.asarray(agent, dtype=jnp.float32)
        task_value = jnp.asarray(task, dtype=jnp.float32)
        returns = jnp.ones((self.num_episodes,), dtype=jnp.float32) * (
            base + task_value
        )
        outcomes = returns - 0.5
        lengths = jnp.ones((self.num_episodes,), dtype=jnp.int32) * 3
        continuity_cost = jnp.zeros((self.num_episodes,), dtype=jnp.float32)
        entropy = jnp.zeros((self.num_episodes,), dtype=jnp.float32)
        crashed = jnp.zeros((self.num_episodes,), dtype=bool)
        return (
            returns,
            outcomes,
            lengths,
            None,
            continuity_cost,
            continuity_cost,
            entropy,
            crashed,
            None,
        )


def _make_cfg(run: str):
    return OmegaConf.create(
        {
            "env": {"name": "rgb_zone_env"},
            "curriculum": {"path": "continuous"},
            "alg": {"name": "artifact_test_alg"},
            "rl_alg": {"name": "ppo"},
            "run": run,
            "model": {
                "_target_": f"{__name__}.TinyModel",
                "output_dim": 4,
                "backbone": {"prop_emb_label": "plato"},
            },
            "eval": {
                "num_episodes": 3,
                "deterministic": False,
                "greedy": False,
                "models_per_batch": 2,
                "formulas_per_batch": 2,
            },
        }
    )


def _make_model(cfg, env, env_params, key):
    model_fn = hydra.utils.instantiate(
        cfg.model,
        obs_shape=env.observation_space(env_params).shape,
        key=key,
        _partial_=True,
    )
    # `alphabet` is a frozen dataclass, so it rides the partial's call: OmegaConf rejects one
    # handed to `hydra.utils.instantiate` as a keyword argument.
    return model_fn(act_space=env.action_space(env_params), alphabet=env.alphabet)


def _make_env():
    env, _ = make_shipped_env("RGBZoneEnv", exteroception="rgb_lidar")
    return env, env.default_params


def _checkpoint_dir(cfg) -> Path:
    return (
        Path("runs")
        / cfg.env.name
        / cfg.curriculum.path
        / cfg.alg.name
        / cfg.model.backbone.prop_emb_label
        / cfg.rl_alg.name
        / cfg.run
        / "checkpoints"
    )


def _run_dir(cfg) -> Path:
    return (
        Path("runs")
        / cfg.env.name
        / cfg.curriculum.path
        / cfg.alg.name
        / cfg.model.backbone.prop_emb_label
        / cfg.rl_alg.name
        / cfg.run
    )


def _legacy_models_path(cfg) -> Path:
    return _run_dir(cfg) / run_artifacts.LEGACY_MODEL_FILENAME


def _write_checkpoints(cfg, model, checkpoint_steps, seed_offsets=(0, 1)):
    checkpoint_dir = _checkpoint_dir(cfg)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    params, _ = eqx.partition(model, eqx.is_array)

    for step in checkpoint_steps:
        for seed in seed_offsets:
            seed_params = jax.tree.map(
                lambda x, step=step, seed=seed: x + step * 0.01 + seed,
                params,
            )
            eqx_utils.save(
                checkpoint_dir / f"model_seed{seed}_step{step}.eqx",
                seed_params,
            )


def _first_param_shape(model):
    params, _ = eqx.partition(model, eqx.is_array)
    return jax.tree.leaves(params)[0].shape


def _write_seed_models(cfg, model, seeds, config_hash="abc123", alphabet_counts=None):
    """Write one final model per seed, the way train.py does (params partition).

    `alphabet_counts` is omitted by default so the pre-W5 artifacts on disk -- which have no such
    key -- stay the case most of these tests exercise.
    """
    run_dir = _run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    params, _ = eqx.partition(model, eqx.is_array)
    for seed in seeds:
        seed_params = jax.tree.map(lambda x, seed=seed: x * 0 + seed, params)
        metadata = {"seed": seed, "config_hash": config_hash}
        if alphabet_counts is not None:
            metadata["alphabet_counts"] = alphabet_counts
        eqx_utils.save(
            run_dir / run_artifacts.model_filename(seed),
            seed_params,
            metadata=metadata,
        )


def _first_leaf(model):
    params, _ = eqx.partition(model, eqx.is_array)
    return jax.tree.leaves(params)[0]


def test_load_batched_models_loads_every_seed_in_the_directory(tmp_path, monkeypatch):
    # The payoff of the whole protocol: two trainings wrote into this directory and
    # ONE eval sees all four seeds, with no merge step in between.
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="load-per-seed")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    _write_seed_models(cfg, model, [0, 1])  # batch 1
    _write_seed_models(cfg, model, [2, 3])  # batch 2

    loaded, seeds = eval_utils.load_batched_models(
        cfg, env, env_params, key=jax.random.key(1)
    )

    assert seeds == [0, 1, 2, 3]
    assert _first_param_shape(loaded)[0] == 4


def test_load_batched_models_stacks_in_seed_order_past_nine(tmp_path, monkeypatch):
    # Each model is filled with its own seed value, so a mis-ordered stack shows up
    # as a mismatch. Seed 10 is the case a lexical filename sort would get wrong.
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="load-order")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    _write_seed_models(cfg, model, [10, 2, 0])

    loaded, seeds = eval_utils.load_batched_models(
        cfg, env, env_params, key=jax.random.key(1)
    )

    assert seeds == [0, 2, 10]
    leaf = _first_leaf(loaded)
    assert [float(leaf[i].flatten()[0]) for i in range(3)] == [0.0, 2.0, 10.0]


def test_load_batched_models_handles_a_discontiguous_seed_set(tmp_path, monkeypatch):
    # Evaluating only the second batch of a run: labels are 5-9, so position in the
    # batch and seed label are NOT interchangeable.
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="load-second-batch")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    _write_seed_models(cfg, model, [5, 6, 7, 8, 9])

    _loaded, seeds = eval_utils.load_batched_models(
        cfg, env, env_params, key=jax.random.key(1)
    )

    assert seeds == [5, 6, 7, 8, 9]


def test_load_batched_models_rejects_seeds_from_two_different_configs(
    tmp_path, monkeypatch
):
    # One directory is not otherwise prevented from accumulating ten "seeds" of two
    # different experiments — this is the backstop for models that arrived by rsync,
    # where the train-time guard never ran.
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="mixed-configs")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    _write_seed_models(cfg, model, [0, 1], config_hash="aaaa")
    _write_seed_models(cfg, model, [2, 3], config_hash="bbbb")

    with pytest.raises(ValueError, match="different configs"):
        eval_utils.load_batched_models(cfg, env, env_params, key=jax.random.key(1))


def test_a_count_dependent_shape_mismatch_names_the_alphabet(tmp_path, monkeypatch):
    """Eval sizes its alphabet to the formula set, so loading a model over a *different* alphabet is
    ordinary. `placeholder`/`naive` parameter shapes scale with the count, and equinox's message for
    that is a pair of shapes with no hint that a formula set chose one of them."""
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="alphabet-mismatch")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    _write_seed_models(cfg, model, [0, 1], alphabet_counts={"at": 2})

    # `output_dim` stands in for a count-sized parameter, so the template stops matching the file.
    cfg.model.output_dim = 6
    with pytest.raises(ValueError, match="alphabet counts \\{'at': 2\\}"):
        eval_utils.load_batched_models(cfg, env, env_params, key=jax.random.key(1))


def test_a_shape_mismatch_under_the_same_alphabet_is_not_blamed_on_it(
    tmp_path, monkeypatch
):
    """The alphabet must only be named when it actually differs -- otherwise the message would
    misdirect every ordinary architecture change (a hidden size, a layer count) at the vocabulary."""
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="same-alphabet")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    _write_seed_models(
        cfg, model, [0, 1], alphabet_counts=dict(env.alphabet.counts_by_name)
    )

    cfg.model.output_dim = 6
    with pytest.raises(RuntimeError, match="changed shape"):
        eval_utils.load_batched_models(cfg, env, env_params, key=jax.random.key(1))


def test_load_batched_models_falls_back_to_legacy_models_eqx(tmp_path, monkeypatch):
    # 116 existing run dirs have a single models.eqx and no checkpoints/ to
    # regenerate from, so this read path cannot be dropped. Positions are labelled
    # 0..n-1, which is what train wrote at the time.
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="load-models")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    batched = eqx_utils.add_batch_dim(model, batch_size=NUM_SEEDS)

    model_path = _legacy_models_path(cfg)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    eqx_utils.save(model_path, batched, metadata={"num_models": NUM_SEEDS})

    loaded, seeds = eval_utils.load_batched_models(
        cfg,
        env,
        env_params,
        key=jax.random.key(1),
    )

    assert seeds == list(range(NUM_SEEDS))
    assert _first_param_shape(loaded)[0] == NUM_SEEDS


def test_per_seed_models_take_precedence_over_a_stale_legacy_file(
    tmp_path, monkeypatch
):
    # A leftover 2-seed models.eqx must not shadow the 4 per-seed models of a run
    # that has since been extended.
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="legacy-and-per-seed")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(0))
    _write_seed_models(cfg, model, [0, 1, 2, 3])
    eqx_utils.save(
        _legacy_models_path(cfg),
        eqx_utils.add_batch_dim(model, batch_size=NUM_SEEDS),
        metadata={"num_models": NUM_SEEDS},
    )

    _loaded, seeds = eval_utils.load_batched_models(
        cfg, env, env_params, key=jax.random.key(1)
    )

    assert seeds == [0, 1, 2, 3]


def test_recover_from_checkpoints_does_not_write_a_models_file(tmp_path, monkeypatch):
    # The recovered stack is deliberately NOT cached as models.eqx: a 5-seed cache
    # would silently shadow the real per-seed models of a 10-seed run.
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="recover-direct")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(2))

    _write_checkpoints(
        cfg,
        model,
        checkpoint_steps=(10, 20),
        seed_offsets=tuple(range(NUM_SEEDS)),
    )

    recovered, seeds = eval_utils._recover_from_checkpoints(
        str(_legacy_models_path(cfg)),
        cfg,
        env,
        env_params,
        key=jax.random.key(3),
    )

    assert seeds == list(range(NUM_SEEDS))
    assert _first_param_shape(recovered)[0] == NUM_SEEDS
    assert not _legacy_models_path(cfg).exists()


def test_discover_and_load_checkpoint_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="load-checkpoints")

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(4))

    _write_checkpoints(
        cfg,
        model,
        checkpoint_steps=(100, 200),
        seed_offsets=tuple(range(NUM_SEEDS)),
    )

    step_to_files, make_model, seeds, sorted_steps = eval_utils.discover_checkpoints(
        cfg, env, env_params
    )
    models = eval_utils.load_checkpoint_batch(
        step_to_files, make_model, sorted_steps, len(seeds), key=jax.random.key(5)
    )

    assert seeds == list(range(NUM_SEEDS))
    assert sorted_steps == [0, 100, 200]
    assert _first_param_shape(models)[:2] == (3, NUM_SEEDS)


def test_make_eval_fn_respects_batching_and_shapes(monkeypatch):
    cfg = _make_cfg(run="eval-fn-shapes")
    cfg.eval.models_per_batch = 2
    cfg.eval.formulas_per_batch = 3

    monkeypatch.setattr(eval_utils, "Evaluator", _FakeEvaluator)

    num_models = 3
    num_formulas = 5
    eval_fn = eval_utils.make_eval_fn(
        cfg,
        num_models=num_models,
        num_formulas=num_formulas,
        return_trajs=False,
    )

    agents = jnp.arange(num_models, dtype=jnp.float32)
    formulas = jnp.arange(num_formulas, dtype=jnp.float32)

    returns, outcomes, lengths, trajs, *_ = eval_fn(
        agents,
        env=None,
        env_params=None,
        formulas=formulas,
        eval_key=jax.random.key(6),
        eval_samplers=None,
    )

    assert returns.shape == (num_models, num_formulas, cfg.eval.num_episodes)
    assert outcomes.shape == (num_models, num_formulas, cfg.eval.num_episodes)
    assert lengths.shape == (num_models, num_formulas, cfg.eval.num_episodes)
    assert trajs is None


def test_eval_fn_works_with_checkpoint_recovery_when_models_missing(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    cfg = _make_cfg(run="recover-and-eval")
    cfg.eval.models_per_batch = "all"
    cfg.eval.formulas_per_batch = "all"

    env, env_params = _make_env()
    model = _make_model(cfg, env, env_params, jax.random.key(7))
    _write_checkpoints(
        cfg,
        model,
        checkpoint_steps=(50,),
        seed_offsets=tuple(range(NUM_SEEDS)),
    )

    assert not _legacy_models_path(cfg).exists()

    models, seeds = eval_utils.load_batched_models(
        cfg,
        env,
        env_params,
        key=jax.random.key(8),
    )
    num_models = len(seeds)

    monkeypatch.setattr(eval_utils, "Evaluator", _FakeEvaluator)
    eval_fn = eval_utils.make_eval_fn(
        cfg,
        num_models=num_models,
        num_formulas=2,
        return_trajs=False,
    )

    formulas = jnp.array([0.0, 1.0], dtype=jnp.float32)
    returns, outcomes, lengths, trajs, *_ = eval_fn(
        models,
        env=None,
        env_params=None,
        formulas=formulas,
        eval_key=jax.random.key(9),
        eval_samplers=None,
    )

    assert returns.shape == (num_models, 2, cfg.eval.num_episodes)
    assert outcomes.shape == (num_models, 2, cfg.eval.num_episodes)
    assert lengths.shape == (num_models, 2, cfg.eval.num_episodes)
    assert trajs is None
