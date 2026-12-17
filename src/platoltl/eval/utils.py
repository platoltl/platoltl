"""Evaluation utilities."""

import logging
import re
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
from hydra.core.hydra_config import HydraConfig
from jaxtyping import PyTree
from omegaconf import DictConfig

from platoltl.alg.common.reach_avoid.utils.preprocessing import formula_world_subcubes
from platoltl.alg.common.samplers.eval_sampler import PrecomputedEvalSampler
from platoltl.environments.environment import Environment, EnvParams
from platoltl.environments.predicates import Alphabet, FixedParams, proposition_name
from platoltl.environments.wrappers.wrapper import EnvWrapper
from platoltl.eval.eval import Evaluator
from platoltl.rl.actor_critic import ActorCritic
from platoltl.utils import eqx_utils
from platoltl.utils.run_artifacts import LEGACY_MODEL_FILENAME, discover_seed_models

logger = logging.getLogger(__name__)


def _log_pinned_instances(fixed: Mapping[str, FixedParams]):
    """State which instances the formula set pins, and to what.

    The alphabet counts are logged where they are resolved (`hydra_utils.make_env`), and a pin
    shows up there only as a count larger than the formulas explain -- the pinned index and its
    value are otherwise invisible for the whole run. Since a pin changes what is being *measured*
    (an instance in a stated place, possibly outside the margin any training draw used), a reader
    comparing two eval numbers has to be able to see it.

    Logged unconditionally, including the empty case: silence would be indistinguishable from this
    line having regressed, and "no pins" is itself worth stating beside a derived alphabet.
    """
    pins = [
        # `values` holds a placeholder wherever the mask is False, so the mask is the only
        # authority on what is pinned; a free dimension of a partial pin is rendered as None.
        f"{proposition_name(name, index)}="
        f"{[v if m else None for v, m in zip(fp.values[index], fp.mask[index], strict=True)]}"
        for name, fp in sorted(fixed.items())
        for index in fp.indices
    ]
    if pins:
        logger.info(f"Formula set pins {len(pins)} instance(s): {', '.join(pins)}")
    else:
        logger.info("Formula set pins no instances; every instance is drawn freely.")


def get_formulas_tag() -> str:
    """Return the active formulas config group selection (e.g. "reach_avoid").

    Reads Hydra's runtime choices to find the group ending in "/formulas".
    Used to tag eval output filenames so different formula sets do not
    overwrite each other.
    """
    choices = HydraConfig.get().runtime.choices
    for key in choices:
        if key.endswith("/formulas") or key == "formulas":
            value = choices[key]
            if value is not None:
                return str(value)
    return "default"


def training_alphabet(file: Path, alphabet: Alphabet) -> Alphabet | None:
    """The alphabet `file` was trained over, when that is not the one being evaluated.

    A model's parameters are sized to its training alphabet, and eval sizes its alphabet to the
    formula set, so the two routinely differ. The backbone is then built at training width and fed
    the eval alphabet through an `AlphabetLift`; this is where the width comes from.

    `None` means "no lift": either the file records no counts (a checkpoint carries no metadata)
    or it records the ones already in hand.
    """
    try:
        trained_on = (eqx_utils.load_metadata(file) or {}).get("alphabet_counts")
    except Exception:  # noqa: BLE001 - unreadable metadata is not this function's failure
        return None
    if trained_on is None or dict(trained_on) == dict(alphabet.counts_by_name):
        return None
    return Alphabet(alphabet.predicates, dict(trained_on), alphabet.dependencies)


def load_params(file: Path, template: PyTree, alphabet: Alphabet) -> PyTree:
    """`eqx_utils.load`, with the alphabet named when that is why the shapes disagree.

    A `pred_inst` model has no count-sized leaf at all; a `placeholder`/`naive` one is built to its
    training width and lifted, so both load over an alphabet other than the one they trained on --
    provided the template was built with that width (see :func:`training_alphabet`). What is left
    here is the case where it was not, and equinox's failure for that is a pair of shapes with
    nothing to say which of the two numbers came from the formula set.

    Only ever *improves* an error, never invents one: a file whose metadata is missing or agrees
    re-raises unchanged.
    """
    try:
        return eqx_utils.load(file, template)
    except Exception as exc:
        try:
            trained_on = (eqx_utils.load_metadata(file) or {}).get("alphabet_counts")
        except Exception:  # noqa: BLE001 - unreadable metadata must not mask the real error
            raise exc from None
        current = dict(alphabet.counts_by_name)
        if trained_on is None or trained_on == current:
            raise
        raise ValueError(
            f"{file} was trained over alphabet counts {trained_on}, but this evaluation builds "
            f"{current}, and this model's parameter shapes do not transfer between the two. The "
            "model template was not sized to the training alphabet, which is what makes a "
            "`placeholder`/`naive` model loadable over a smaller one. Pin the alphabet with "
            "`eval.alphabet=declared` and `env.alphabet_counts` set to what it trained on."
        ) from exc


def get_single_model(model: ActorCritic, index: int) -> ActorCritic:
    """Gets a single model from a batched model by indexing into all arrays."""

    def slice_leaf(leaf):
        if eqx.is_array(leaf):
            return leaf[index]
        return leaf

    return jax.tree.map(slice_leaf, model)


def _recover_from_checkpoints(
    model_path: str,
    cfg: DictConfig,
    env: Environment | EnvWrapper,
    env_params: EnvParams,
    *,
    key: jax.Array,
) -> tuple[ActorCritic, list[int]]:
    """Recovers the batched model from the latest checkpoints."""
    print(f"No final model at {model_path}. Attempting to recover from checkpoints...")
    checkpoint_folder = Path(
        f"runs/{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}/{cfg.model.backbone.prop_emb_label}/{cfg.rl_alg.name}/{cfg.run}/checkpoints"
    )
    if not checkpoint_folder.exists():
        raise FileNotFoundError(
            f"No final model found at {model_path} and no checkpoints folder at {checkpoint_folder}"
        )

    seed_to_file = {}
    seed_to_step = {}

    for file in checkpoint_folder.iterdir():
        match = re.search(r"model_seed(\d+)_step(\d+).eqx", file.name)
        if match:
            seed = int(match.group(1))
            step = int(match.group(2))
            if seed not in seed_to_step or step > seed_to_step[seed]:
                seed_to_step[seed] = step
                seed_to_file[seed] = file

    if not seed_to_file:
        raise FileNotFoundError(f"No valid checkpoints found in {checkpoint_folder}")

    sorted_seeds = sorted(seed_to_file.keys())
    num_models = len(sorted_seeds)
    print(f"Found latest checkpoints for {num_models} seeds: {sorted_seeds}")

    model_fn = hydra.utils.instantiate(
        cfg.model,
        obs_shape=env.observation_space(env_params).shape,
        key=key,
        _partial_=True,
    )
    model = model_fn(act_space=env.action_space(env_params), alphabet=env.alphabet)
    params, static = eqx.partition(model, eqx.is_array)

    params_list = []
    for seed in sorted_seeds:
        file = seed_to_file[seed]
        loaded_params = load_params(file, params, env.alphabet)
        params_list.append(loaded_params)

    batched_params = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *params_list)
    models = eqx.combine(batched_params, static)

    # Deliberately NOT cached back to disk. Writing the recovered stack to a single
    # unscoped `models.eqx` would leave a file that the legacy read path honours, so a
    # 5-seed cache would silently shadow the real per-seed models of a 10-seed run.
    # Recovery is cheap relative to eval; correctness is not.
    return models, sorted_seeds


def _run_dir(cfg: DictConfig) -> Path:
    """The structured run directory train writes into (and eval reads back)."""
    return Path(
        f"runs/{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}/{cfg.model.backbone.prop_emb_label}/{cfg.rl_alg.name}/{cfg.run}"
    )


def _check_models_agree(seed_to_file: dict[int, Path]) -> None:
    """Raise if the per-seed models were not all trained from the same config.

    A single run directory may hold several training batches, so nothing on the
    filesystem otherwise stops it accumulating ten "seeds" of two different
    experiments. The train-time guard catches this for locally-trained batches; this
    is the backstop for models that arrived by rsync.

    Only the models' hashes are compared to each other — an eval-side
    :func:`config_hash` would describe the *eval* config and never match.
    """
    hashes: dict[str, list[int]] = defaultdict(list)
    for seed in sorted(seed_to_file):
        try:
            found = (eqx_utils.load_metadata(seed_to_file[seed]) or {}).get(
                "config_hash"
            )
        except Exception:  # noqa: BLE001 - unreadable metadata is not fatal here
            continue
        if found is not None:
            hashes[found].append(seed)
    if len(hashes) > 1:
        groups = "; ".join(f"{h}: seeds {seeds}" for h, seeds in sorted(hashes.items()))
        raise ValueError(
            f"Models in {seed_to_file[min(seed_to_file)].parent} were trained from "
            f"different configs ({groups}). Evaluating them together would report a "
            "mixture of two experiments as one result."
        )


def load_batched_models(
    cfg: DictConfig,
    env: Environment | EnvWrapper,
    env_params: EnvParams,
    *,
    key: jax.Array,
    run_dir: Path | None = None,
) -> tuple[ActorCritic, list[int]]:
    """Load a batched model (over seeds) from disk.

    Seeds live in one file each (``models_seed{n}.eqx``), so an N-seed result trained
    as several batches into the same directory is loaded here in one pass — that is
    what removes the need for any merge step. Files are stacked in seed order, and
    the returned seed list carries the true labels: with batching, seeds need not
    start at 0 or be contiguous, so position in the batch and seed label are no longer
    interchangeable.

    Falls back to a single pre-per-seed ``models.eqx`` (labelled ``0..n-1``) and then
    to recovery from checkpoints.

    If `cfg.eval.checkpoint_step` is set, load the intermediate checkpoint at (or
    closest to) that step instead of the final models — used to compare convergence
    at, e.g., 100M vs 300M steps.

    Returns:
        batched model, the seeds it holds (ascending, one per batch element)
    """
    checkpoint_step = cfg.get("eval", {}).get("checkpoint_step", None)
    if checkpoint_step is not None:
        return _load_from_checkpoint_step(
            int(checkpoint_step), cfg, env, env_params, key=key
        )

    run_dir = Path(run_dir) if run_dir is not None else _run_dir(cfg)

    model_fn = hydra.utils.instantiate(
        cfg.model,
        obs_shape=env.observation_space(env_params).shape,
        key=key,
        _partial_=True,
    )
    # The template is sized to the alphabet the models trained over, not the one being evaluated.
    # `_check_models_agree` has established the seeds share a config, so the first one speaks for
    # the batch.
    build_model = lambda file: model_fn(
        act_space=env.action_space(env_params),
        alphabet=env.alphabet,
        param_alphabet=training_alphabet(file, env.alphabet),
    )

    seed_to_file = discover_seed_models(run_dir)
    if seed_to_file:
        _check_models_agree(seed_to_file)
        sorted_seeds = sorted(seed_to_file)
        print(f"Loading {len(sorted_seeds)} model(s) for seeds: {sorted_seeds}")
        model: ActorCritic = build_model(seed_to_file[sorted_seeds[0]])
        params, static = eqx.partition(model, eqx.is_array)
        params_list = [
            load_params(seed_to_file[seed], params, env.alphabet)
            for seed in sorted_seeds
        ]
        batched_params = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *params_list)
        return eqx.combine(batched_params, static), sorted_seeds

    legacy_path = run_dir / LEGACY_MODEL_FILENAME
    if not legacy_path.exists():
        return _recover_from_checkpoints(
            str(legacy_path), cfg, env, env_params, key=key
        )

    # Pre-per-seed artifact: one file holding the whole stack, with no seed labels.
    # Positions are assumed to be seeds 0..n-1, which is what train wrote at the time.
    metadata = eqx_utils.load_metadata(legacy_path)
    num_models = metadata["num_models"]
    models = eqx_utils.add_batch_dim(build_model(legacy_path), num_models)
    models = load_params(legacy_path, models, env.alphabet)
    return models, list(range(num_models))


def _load_from_checkpoint_step(
    target_step: int,
    cfg: DictConfig,
    env: Environment | EnvWrapper,
    env_params: EnvParams,
    *,
    key: jax.Array,
) -> tuple[ActorCritic, list[int]]:
    """Load batched models from intermediate checkpoints at (or closest to) target_step.

    For each seed, picks the checkpoint whose step is closest to target_step.
    All seeds must have a checkpoint within reasonable range — otherwise raises.
    """
    checkpoint_folder = Path(
        f"runs/{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}/{cfg.model.backbone.prop_emb_label}/{cfg.rl_alg.name}/{cfg.run}/checkpoints"
    )
    if not checkpoint_folder.exists():
        raise FileNotFoundError(
            f"checkpoint_step={target_step} requested but no checkpoints folder at {checkpoint_folder}"
        )

    seed_to_files: dict[int, list[tuple[int, Path]]] = defaultdict(list)
    for file in checkpoint_folder.iterdir():
        match = re.search(r"model_seed(\d+)_step(\d+).eqx", file.name)
        if match:
            seed = int(match.group(1))
            step = int(match.group(2))
            seed_to_files[seed].append((step, file))

    if not seed_to_files:
        raise FileNotFoundError(f"No valid checkpoints found in {checkpoint_folder}")

    seed_to_file: dict[int, Path] = {}
    seed_to_step: dict[int, int] = {}
    for seed, candidates in seed_to_files.items():
        closest_step, closest_file = min(
            candidates, key=lambda sf: abs(sf[0] - target_step)
        )
        seed_to_file[seed] = closest_file
        seed_to_step[seed] = closest_step

    sorted_seeds = sorted(seed_to_file.keys())
    num_models = len(sorted_seeds)
    actual_steps = [seed_to_step[s] for s in sorted_seeds]
    print(
        f"Loading checkpoints near step {target_step} for {num_models} seeds: "
        f"{list(zip(sorted_seeds, actual_steps, strict=True))}"
    )

    model_fn = hydra.utils.instantiate(
        cfg.model,
        obs_shape=env.observation_space(env_params).shape,
        key=key,
        _partial_=True,
    )
    # Checkpoints record no alphabet metadata, so the training width a count-sized
    # template must be built at comes from a final model in the same run
    # (see `training_alphabet`).
    seed_models = discover_seed_models(_run_dir(cfg))
    model = model_fn(
        act_space=env.action_space(env_params),
        alphabet=env.alphabet,
        param_alphabet=(
            training_alphabet(seed_models[min(seed_models)], env.alphabet)
            if seed_models
            else None
        ),
    )
    params, static = eqx.partition(model, eqx.is_array)

    params_list = []
    for seed in sorted_seeds:
        file = seed_to_file[seed]
        loaded_params = load_params(file, params, env.alphabet)
        params_list.append(loaded_params)

    batched_params = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *params_list)
    models = eqx.combine(batched_params, static)
    return models, sorted_seeds


def discover_checkpoints(
    cfg: DictConfig,
    env: Environment | EnvWrapper,
    env_params: EnvParams,
) -> tuple[dict[int, dict[int, Path]], Callable, list[int], list[int]]:
    """Discover checkpoint files without loading them.

    Returns:
        step_to_files: dict mapping checkpoint step -> {seed -> file path}
        make_model: callable (key -> ActorCritic) for constructing a single model
        sorted_seeds: the true seed labels present, ascending (need not be 0-based
            or contiguous when a run was trained as several seed batches)
        sorted_steps: sorted list of all steps, including step 0 (random init)
    """
    run_dir = _run_dir(cfg)
    model_fn = hydra.utils.instantiate(
        cfg.model,
        obs_shape=env.observation_space(env_params).shape,
        _partial_=True,
    )
    # Checkpoints record no alphabet metadata, so the training width a count-sized
    # template must be built at comes from a final model in the same run
    # (see `training_alphabet`).
    seed_models = discover_seed_models(run_dir)
    param_alphabet = (
        training_alphabet(seed_models[min(seed_models)], env.alphabet)
        if seed_models
        else None
    )
    make_model = lambda key: model_fn(
        act_space=env.action_space(env_params),
        alphabet=env.alphabet,
        param_alphabet=param_alphabet,
        key=key,
    )

    step_to_files: dict[int, dict[int, Path]] = defaultdict(dict)
    checkpoint_folder = run_dir / "checkpoints"
    for file in checkpoint_folder.iterdir():
        seed = int(re.search(r"seed(\d+)", file.name).group(1))  # type: ignore
        step = int(re.search(r"step(\d+)", file.name).group(1))  # type: ignore
        step_to_files[step][seed] = file

    seeds_per_step = [set(seeds.keys()) for seeds in step_to_files.values()]
    if not all(seeds == seeds_per_step[0] for seeds in seeds_per_step):
        raise ValueError("Not all checkpoints have the same seeds.")

    sorted_seeds = sorted(seeds_per_step[0])
    sorted_steps = [0] + sorted(step_to_files.keys())
    return dict(step_to_files), make_model, sorted_seeds, sorted_steps


def load_checkpoint_batch(
    step_to_files: dict[int, dict[int, Path]],
    make_model: Callable,
    steps: list[int],
    num_seeds: int,
    *,
    key: jax.Array,
) -> ActorCritic:
    """Load a batch of checkpoint steps into a (len(steps), num_seeds, ...) model.

    Step 0 (if present) generates random initialisations rather than loading from disk.
    """
    key, template_key = jax.random.split(key)
    params_template, static = eqx.partition(make_model(template_key), eqx.is_array)

    steps_params = []
    for step in steps:
        if step == 0:
            seed_params = []
            for _ in range(num_seeds):
                key, subkey = jax.random.split(key)
                p, _ = eqx.partition(make_model(subkey), eqx.is_array)
                seed_params.append(p)
        else:
            seed_params = [
                eqx_utils.load(step_to_files[step][seed], params_template)
                for seed in sorted(step_to_files[step].keys())
            ]
        steps_params.append(
            jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *seed_params)
        )

    batched_params = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *steps_params)
    return eqx.combine(batched_params, static)


def _build_sampler(
    key: jax.Array,
    cfg: DictConfig,
    env: Environment,
    env_params: EnvParams,
    world_care: jax.Array,
    world_val: jax.Array,
    fixed: Mapping[str, FixedParams],
) -> PrecomputedEvalSampler:
    """The eval sampler for `env`, which is the environment being evaluated -- not a copy of it.

    It draws over `env.alphabet` and resets through `env`, so it is handed the object the run built
    rather than rebuilding one from `cfg.env`.

    `env` and `env_params` go to `hydra.utils.call` positionally: keyword arguments are run through
    OmegaConf, which reads an `eqx.Module` as a dataclass and rejects it.
    """
    return hydra.utils.call(
        cfg.eval_sampler,
        key,
        env,
        env_params,
        world_care,
        world_val,
        fixed,
        num_episodes=cfg.eval.num_episodes,
    )


def build_eval_samplers(
    key: jax.Array, cfg: DictConfig, env: Environment, env_params: EnvParams
) -> PrecomputedEvalSampler:
    """One eval sampler per formula in `cfg.formulas`, batched along a leading axis.

    Every script that evaluates needs exactly this, and each used to carry its own copy of it --
    identical to the byte, which is how the copies stayed in step until one of them had to change.

    The banks are formula-aware: each is drawn inside a region of world-type space the formula it
    will be evaluated on can be realised in (`formula_world_subcubes`). Six of the seven
    environments have no world bits, so there this is the every-bit-free draw it has always been.

    A set's `fixed_params` pins are not formula-aware, and are broadcast to every bank: an
    instance index means the same thing across the whole set (the rule its alphabet is built on),
    so pinning one per formula would let `_pos_0_` be two values in one evaluation. They are
    checked against `env.alphabet` here rather than at the draw, because here is where an alphabet
    is in scope -- and under `eval.alphabet=formulas` that alphabet was itself sized to admit them.
    """
    care, val = formula_world_subcubes(list(cfg.formulas), env)
    fixed = env.alphabet.build_fixed(cfg.get("fixed_params"))
    _log_pinned_instances(fixed)
    keys = jax.random.split(key, num=len(cfg.formulas))
    return jax.vmap(_build_sampler, in_axes=(0, None, None, None, 0, 0, None))(
        keys, cfg, env, env_params, jnp.asarray(care), jnp.asarray(val), fixed
    )


def set_eval_sampler(env: EnvWrapper, sampler) -> EnvWrapper:
    """Sets the eval sampler on the PredInstEvalWrapper nested inside the env stack.

    Expects the wrapper stack: VectorizeWrapper → TimeLimitWrapper → AlgWrapper → PredInstEvalWrapper.

    The unset sampler is `None`, which `tree_at` matches by identity: without treating `None` as a
    leaf every other `None` in the stack is an equally good match, and envs carrying a large model
    have several.
    """
    return eqx.tree_at(
        lambda e: e._env._env._env.sampler,
        env,
        sampler,
        is_leaf=lambda x: x is None,
    )


def eval_concurrent_worlds(cfg: DictConfig, return_trajs: bool = False) -> int:
    """The most env worlds one `make_eval_fn` evaluation steps in one vmapped computation.

    Entry points pass this to `make_env` so the derived warp `naconmax` covers the run:
    `eval.num_episodes` times the model and formula chunks stepped concurrently. It must mirror
    `resolve_batch_size` inside `make_eval_fn`: an explicit integer chunk multiplies the episode
    axis, while `all` counts as 1 because under warp it resolves to the sequential scan, as does
    everything when trajectories are returned. (Under the jax impl `all` batches the full axis,
    but there the budget is ignored.)
    """

    def chunk(requested: int | str) -> int:
        return requested if isinstance(requested, int) and not return_trajs else 1

    return (
        cfg.eval.num_episodes
        * chunk(cfg.eval.models_per_batch)
        * chunk(cfg.eval.formulas_per_batch)
    )


def make_eval_fn(
    cfg: DictConfig,
    num_models: int,
    num_formulas: int,
    return_trajs: bool,
) -> Callable:
    """Creates an eval function for different formulas and seeds. The function
    returns arrays of shape (num_models, num_formulas, num_episodes)."""

    evaluator = Evaluator(
        num_episodes=cfg.eval.num_episodes,
        return_trajs=return_trajs,
    )
    # Fig-1 noisy-label ablation: report success against the clean-shadow LDBA
    # (requires the eval env's LDBAWrapper to have track_clean_labels=True).
    score_clean = bool(cfg.eval.get("score_clean", False))

    def resolve_batch_size(requested: int | str, total: int) -> int | None:
        """The `lax.map` batch size for an axis of `total` entries; `None` is the plain scan.

        Returning trajectories forces the scan: a batched call stacks a
        (num_episodes, max_length + 1) trajectory block per batch entry, so batching here
        multiplies the one output that is already large.

        Under warp, `all` also resolves to the scan: batching multiplies the concurrent worlds
        drawing on the shared `naconmax` pool, so it is opt-in by an explicit batch size, with
        `env.naconmax` sized to the realised worlds (undersizing overflows loudly).
        """
        if return_trajs:
            return None
        if cfg.env.get("mjx_impl", "jax") == "warp" and requested == "all":
            return None
        return total if requested == "all" else requested

    model_batch_size = resolve_batch_size(cfg.eval.models_per_batch, num_models)

    def eval_fn(agents, env, env_params, formulas, eval_key, eval_samplers=None):
        formula_batch_size = resolve_batch_size(
            cfg.eval.formulas_per_batch, num_formulas
        )

        def eval_seed(x):
            key, agent = x
            formula_keys = jax.random.split(key, num_formulas)

            if eval_samplers is not None:

                def eval_formula(x):
                    key, formula, sampler = x
                    eval_env = set_eval_sampler(env, sampler)
                    key_indices, key_eval = jax.random.split(key)

                    # Draw a per-formula permutation of episode indices to ensure
                    # each parallel env uses a distinct precomputed configuration.
                    precomputed_sample_indices = jax.random.permutation(
                        key_indices,
                        jnp.arange(cfg.eval.num_episodes, dtype=jnp.int32),
                    )

                    return evaluator.eval(
                        agent,
                        cfg.eval.greedy,
                        eval_env,
                        env_params,
                        formula,
                        key=key_eval,
                        precomputed_sample_indices=precomputed_sample_indices,
                        score_clean=score_clean,
                    )

                res = jax.lax.map(
                    eval_formula,
                    (formula_keys, formulas, eval_samplers),
                    batch_size=formula_batch_size,
                )
            else:

                def eval_formula(x):
                    key, formula = x
                    return evaluator.eval(
                        agent,
                        cfg.eval.greedy,
                        env,
                        env_params,
                        formula,
                        key=key,
                        score_clean=score_clean,
                    )

                res = jax.lax.map(
                    eval_formula,
                    (formula_keys, formulas),
                    batch_size=formula_batch_size,
                )
            return res

        keys = jax.random.split(eval_key, num_models)
        res = eqx_utils.filter_map(
            eval_seed, (keys, agents), batch_size=model_batch_size
        )
        return res

    return eval_fn
