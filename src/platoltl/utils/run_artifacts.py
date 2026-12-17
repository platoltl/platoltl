"""Per-seed run artifacts: naming, config identity, and the train-time guards.

An N-seed result may be produced as several trainings into the same
``runs/<suffix>/``, each taking a slice of the seed range (``seed_start=0``, then
5, ...). The split is a GPU-memory workaround, not a scientific choice: 10 vmapped
seeds do not fit, so a run is launched several times with disjoint seed slices. Eval
then loads every seed in the directory at once, so there is no merge step anywhere.

That only works if a second batch cannot quietly destroy the first. Three mechanisms
here keep that true:

* Per-seed model files (``models_seed{n}.eqx``) — batch 2 writes disjoint
  filenames, so nothing collides. Parallel to
  ``checkpoints/model_seed{n}_step{s}.eqx``, which already keyed on true seeds.
* The guard (:func:`check_seeds_not_already_trained`) — answers "did you mean to
  destroy a completed result?". It refuses to train a seed whose final model already
  exists. There is no override flag: ``rm`` the file. An overwrite
  flag is the tool for rerolling seeds that came out unfavourable, which
  would silently bias every downstream confidence interval.
* The purge (:func:`purge_seed_artifacts`) — answers "is the slate actually
  clean?". Whenever we are about to train seeds that have leftover artifacts (the
  crashed-batch case, where the guard permits a re-run because no final model was
  written), it clears *only those seeds'* ``logs.csv`` rows, checkpoints, and wandb
  directories.

Both are inert in the happy path: fresh seeds have no artifacts, so the guard passes
trivially and the purge deletes nothing. Neither fires unless something already went
wrong.

The config-identity hash (:func:`config_hash`) guards the remaining hazard: one
directory means nothing otherwise stops batch 2 from having different
hyperparameters, i.e. ten "seeds" of two different experiments.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

import yaml
from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

#: Final per-seed model files written by ``scripts/train/train.py``.
MODEL_FILE_TEMPLATE = "models_seed{seed}.eqx"
MODEL_FILE_GLOB = "models_seed*.eqx"
MODEL_FILE_RE = re.compile(r"^models_seed(\d+)\.eqx$")

#: Pre-per-seed artifact: a single file holding the whole batched (over seeds) model.
#: Read-only — never written again — but a third of existing run dirs have no
#: ``checkpoints/`` to regenerate from, so the read path cannot be dropped.
LEGACY_MODEL_FILENAME = "models.eqx"

#: Config keys excluded from the identity hash: they legitimately differ between the
#: batches of one run (that is the entire point of batching), so including them would
#: make the drift guard reject its own run — and an uneven split such as 4/4/2 would
#: never hash equal.
_HASH_EXCLUDED_KEYS = ("seed_start", "num_seeds", "max_seeds_per_batch")

_CHECKPOINT_RE = re.compile(r"^model_seed(\d+)_step(\d+)\.eqx$")

#: wandb rejects a run group longer than this.
WANDB_GROUP_MAX_LEN = 128


def model_filename(seed: int) -> str:
    """Filename of the final model for one seed."""
    return MODEL_FILE_TEMPLATE.format(seed=seed)


def wandb_group(cfg: DictConfig) -> str:
    """The wandb group of a training run, which is its run-directory suffix.

    Raises ``ValueError`` when the group is longer than wandb accepts.
    """
    group = (
        f"{cfg.env.name}/{cfg.curriculum.path}/{cfg.alg.name}/"
        f"{cfg.model.backbone.prop_emb_label}/{cfg.rl_alg.name}/{cfg.run}"
    )
    if len(group) > WANDB_GROUP_MAX_LEN:
        raise ValueError(
            f"wandb group {group!r} is {len(group)} characters; wandb accepts at most "
            f"{WANDB_GROUP_MAX_LEN}. Shorten `run` or "
            "`model.backbone.prop_emb_label`."
        )
    return group


def discover_seed_models(run_dir: Path | str) -> dict[int, Path]:
    """Map seed -> final model file for every ``models_seed{n}.eqx`` in ``run_dir``.

    Returns an empty dict when the directory is missing or holds no per-seed models
    (including the legacy single-file case, which callers handle separately).
    """
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return {}
    found: dict[int, Path] = {}
    for path in run_dir.glob(MODEL_FILE_GLOB):
        match = MODEL_FILE_RE.match(path.name)
        if match:
            found[int(match.group(1))] = path
    return found


def config_hash(cfg: DictConfig) -> str:
    """Stable hash of the config, ignoring which seeds this batch trains.

    Two batches of one run must hash identically; two different experiments sharing a
    run directory must not.

    Interpolations are left unresolved. Resolving them is not an
    option here: platoltl registers custom resolvers (e.g. ``act:``) that return live
    JAX objects, whose ``repr`` embeds a memory address, so a resolved hash would
    differ on every process launch and the drift guard would reject every legitimate
    second batch. Stringifying such objects by type name instead would be worse than
    useless for a correctness guard — ``act:relu`` and ``act:gelu`` both render as
    ``custom_jvp``, silently collapsing a real difference.

    Unresolved, every value is a plain scalar or an interpolation string, which is
    deterministic and JSON-serialisable. Nothing is lost in practice: an interpolation
    resolves from another config key, and that key is itself part of the hash.
    """
    container = OmegaConf.to_container(cfg, resolve=False)
    if isinstance(container, dict):
        container = {k: v for k, v in container.items() if k not in _HASH_EXCLUDED_KEYS}
    payload = json.dumps(container, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def check_seeds_not_already_trained(
    run_dir: Path | str,
    seeds: Iterable[int],
    *,
    expected_hash: str | None = None,
    read_metadata=None,
) -> None:
    """Refuse to train seeds that already have a final model, and catch config drift.

    Two distinct failures, both raised before any training work happens:

    1. Overlap — a requested seed already has ``models_seed{n}.eqx``. Almost always
       a second batch misconfigured with the same ``seed_start`` as the first, which
       would leave 5 seeds masquerading as 10. The fix is an explicit ``rm``; there is
       no flag (see the module docstring).
    2. Config drift — a model already in the directory (from an *earlier* batch,
       i.e. a seed we are not training) was produced by a different config. Checked
       here because the guard is already reading exactly those files, so it fails in
       seconds rather than after a full training run.

    A crashed batch leaves checkpoints but no final model, so a plain re-run is
    permitted — that is why the guard keys on final models rather than ``checkpoints/``.

    Args:
        run_dir: the run directory (``runs/<suffix>/``).
        seeds: the seeds this invocation is about to train.
        expected_hash: this batch's :func:`config_hash`; ``None`` skips the drift check.
        read_metadata: injectable metadata reader (defaults to
            ``eqx_utils.load_metadata``), used by tests to avoid writing real models.
    """
    seeds = sorted(seeds)
    existing = discover_seed_models(run_dir)

    collisions = [(s, existing[s]) for s in seeds if s in existing]
    if collisions:
        listed = "\n".join(f"  {path}" for _seed, path in collisions)
        raise FileExistsError(
            f"Refusing to train seed(s) {[s for s, _ in collisions]}: a final model "
            f"already exists for each of them:\n{listed}\n"
            "Training would overwrite a completed result. If you want to "
            "retrain these seeds, delete those files first (`rm <file>`); the stale "
            "logs.csv rows, checkpoints and wandb dirs are cleaned up automatically on "
            "the next run. If instead this is a second seed batch, it was launched "
            "with the wrong seed_start."
        )

    if expected_hash is None:
        return

    if read_metadata is None:
        from platoltl.utils import eqx_utils

        read_metadata = eqx_utils.load_metadata

    for seed in sorted(existing):
        path = existing[seed]
        try:
            found_hash = (read_metadata(path) or {}).get("config_hash")
        except Exception as exc:  # unreadable metadata must not mask the real work
            logger.warning("Could not read metadata from %s: %s", path, exc)
            continue
        if found_hash is not None and found_hash != expected_hash:
            raise ValueError(
                f"Config mismatch in {run_dir}: seed {seed} ({path.name}) was trained "
                f"with config_hash {found_hash}, but this batch has {expected_hash}. "
                "Seeds sharing a run directory must come from the same config, "
                "otherwise the result mixes two different experiments. Use a different "
                "`run` name, or delete the existing models to start over."
            )


def _wandb_run_seed(run_path: Path) -> int | None:
    """Read the seed a wandb run directory belongs to, or None if undeterminable.

    The directory name (``run-<timestamp>-<id>``) carries no seed, so stale dirs are
    invisible by inspection; the seed lives in ``files/config.yaml`` as
    ``seed: {value: n}``.
    """
    config_path = run_path / "files" / "config.yaml"
    if not config_path.is_file():
        return None
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except Exception as exc:
        logger.warning("Could not parse %s: %s", config_path, exc)
        return None
    if not isinstance(config, dict):
        return None
    entry = config.get("seed")
    if isinstance(entry, dict) and "value" in entry:
        try:
            return int(entry["value"])
        except (TypeError, ValueError):
            return None
    return None


def purge_seed_artifacts(run_dir: Path | str, seeds: Iterable[int]) -> list[str]:
    """Delete leftover artifacts belonging to ``seeds`` only, and report what went.

    Called at train start once the guard has passed, and before ``wandb.init`` —
    otherwise it would race the run directory wandb has just created.

    Only artifacts that are not self-overwriting need this. Model files, ``train.log``,
    ``.hydra_s{start}/`` and eval CSVs are rewritten wholesale by a re-run; these three
    are not:

    * ``logs.csv`` — appended, so a dead attempt's rows survive.
    * ``wandb/run-<ts>-<id>/`` — a fresh timestamp and id every attempt, so nothing is
      ever overwritten. ``sync.py push`` would then upload both attempts of a seed and
      the duplicate only surfaces much later, when the wandb export raises.
    * ``checkpoints/model_seed{n}_step*.eqx`` — overwritten step-for-step by an
      identical-config re-run, so corruption needs a *shorter* re-run; that fails
      loudly at eval time, but hours later.

    Raises:
        RuntimeError: if it ever resolves an artifact outside ``seeds``. That is a bug
            signature in the scoping logic, not a cleanup — proceeding would destroy
            the other batch's data.
    """
    run_dir = Path(run_dir)
    seed_set = set(seeds)
    removed: list[str] = []
    if not seed_set or not run_dir.is_dir():
        return removed

    def _assert_in_range(seed: int, what: Path) -> None:
        if seed not in seed_set:
            raise RuntimeError(
                f"purge_seed_artifacts resolved {what} to seed {seed}, which is outside "
                f"the requested range {sorted(seed_set)}. Refusing to continue: this is "
                "a scoping bug, and deleting it would destroy another batch's data."
            )

    # --- logs.csv: drop only this batch's rows, keep the other batch's ---
    logs_path = run_dir / "logs.csv"
    if logs_path.is_file():
        import pandas as pd

        df = pd.read_csv(logs_path)
        if "seed" in df.columns:
            doomed = df["seed"].isin(seed_set)
            if doomed.any():
                kept = df[~doomed]
                if kept.empty:
                    logs_path.unlink()
                else:
                    kept.to_csv(logs_path, index=False)
                removed.append(f"{logs_path} ({int(doomed.sum())} rows)")

    # --- checkpoints: unlink per-seed files ---
    checkpoint_dir = run_dir / "checkpoints"
    if checkpoint_dir.is_dir():
        for path in sorted(checkpoint_dir.glob("model_seed*_step*.eqx")):
            match = _CHECKPOINT_RE.match(path.name)
            if not match:
                continue
            seed = int(match.group(1))
            if seed not in seed_set:
                continue
            _assert_in_range(seed, path)
            path.unlink()
            removed.append(str(path))

    # --- wandb run dirs: identified by files/config.yaml, not by dir name ---
    wandb_dir = run_dir / "wandb"
    if wandb_dir.is_dir():
        doomed_dirs: list[Path] = []
        for path in sorted(wandb_dir.glob("run-*")):
            if not path.is_dir() or path.is_symlink():
                continue
            seed = _wandb_run_seed(path)
            if seed is None or seed not in seed_set:
                continue
            _assert_in_range(seed, path)
            doomed_dirs.append(path)

        for path in doomed_dirs:
            shutil.rmtree(path)
            removed.append(str(path))

        # `latest-run` points at a dir we may have just deleted.
        latest = wandb_dir / "latest-run"
        if latest.is_symlink() and not latest.resolve().exists():
            latest.unlink()
            removed.append(str(latest))

    for path in removed:
        logger.info("Purged stale artifact for seeds %s: %s", sorted(seed_set), path)
    return removed
