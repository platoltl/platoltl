"""What a precomputed curriculum directory was built from, recorded beside its samples.

A precomputed curriculum is a directory of `stage_<i>.eqx` files holding batched sequences and
reset states. Loading one is `eqx.tree_deserialise_leaves` against a freshly-sampled template,
which validates every leaf's shape and nothing else. That leaves two ways for a directory to be
silently wrong for the code loading it:

1. The alphabet changed size. Caught by the shape check, but only as a bare
   `has changed shape from (1000, 6, 3) to (1000, 9, 3)`, which names the symptom and not the cause.
2. The encoding changed at constant shape. Not caught at all. This is not hypothetical: the
   clause arrays used to mark an epsilon jump with the *assignment*-space marker
   (`len(assignments)`) where the model reads the *proposition*-space one (`num_propositions`), so
   every epsilon step embedded as a real proposition instead. Fixing the builder changed what the
   integers mean while leaving every shape, every count, and every file size identical -- so
   neither the template check nor an alphabet-counts check can see the difference.

Hence this manifest: the alphabet counts (cause, not symptom, for case 1) and a hand-bumped
encoding version (the only thing that can see case 2). It records what cannot be read back off the
directory path -- the path already carries env / curriculum / algorithm -- so each fact has one home.

A directory with no manifest is rejected, not warned about. Every curriculum precomputed before
this file existed carries the epsilon defect above, so "unverified" and "known stale" are the same
set today; a warning on a known-bad artifact is not loud enough to stop a training campaign using
it. There is no override flag: re-precompute with `force_resample=true`.
"""

import json
from pathlib import Path
from typing import Any

MANIFEST_NAME = "manifest.json"

#: Bump by hand whenever the on-disk sequence encoding changes at constant shape -- a new marker
#: value, a reordered axis, a changed padding convention. Version 1 is the first encoding to be
#: recorded at all, and is the one in which `reach_clauses` marks epsilon at `num_propositions`.
SEQUENCE_ENCODING_VERSION = 1

_REPRECOMPUTE_HINT = (
    "Re-precompute it:\n"
    "  pixi run -e gpu python scripts/precompute_pred_inst_curriculum.py "
    "experiment=<experiment> force_resample=true"
)


def manifest_path(directory: Path | str) -> Path:
    return Path(directory) / MANIFEST_NAME


def write_manifest(directory: Path | str, *, alphabet_counts: dict[str, int]) -> None:
    """Record what this directory's samples were built from. Called when they are written."""
    path = manifest_path(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sequence_encoding_version": SEQUENCE_ENCODING_VERSION,
        "alphabet_counts": dict(alphabet_counts),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def validate_manifest(
    directory: Path | str, *, alphabet_counts: dict[str, int]
) -> None:
    """Raise unless ``directory``'s samples were built by this code, for this alphabet.

    Args:
        directory: the curriculum directory about to be loaded from.
        alphabet_counts: the counts of the alphabet the *caller* will sample its template from.
    """
    path = manifest_path(directory)
    if not path.exists():
        raise FileNotFoundError(
            f"Precomputed curriculum at {directory} has no {MANIFEST_NAME}, so it predates the "
            f"sequence-encoding fix that gave epsilon jumps their own marker in the clause arrays "
            f"(before it, every epsilon step was encoded as a real proposition). Its samples "
            f"cannot be verified and its stay stages are known to be wrong.\n{_REPRECOMPUTE_HINT}"
        )

    recorded: dict[str, Any] = json.loads(path.read_text())

    version = recorded.get("sequence_encoding_version")
    if version != SEQUENCE_ENCODING_VERSION:
        raise ValueError(
            f"Precomputed curriculum at {directory} was written with sequence encoding "
            f"version {version!r}, but this code writes and reads version "
            f"{SEQUENCE_ENCODING_VERSION}. The samples' shapes may match while the integers in "
            f"them mean something else.\n{_REPRECOMPUTE_HINT}"
        )

    recorded_counts = recorded.get("alphabet_counts")
    if recorded_counts != dict(alphabet_counts):
        raise ValueError(
            f"Precomputed curriculum at {directory} was built over alphabet counts "
            f"{recorded_counts}, but this run's alphabet is {dict(alphabet_counts)}. A curriculum "
            f"is sampled over a specific alphabet and cannot be reinterpreted over another "
            f"one.\n{_REPRECOMPUTE_HINT}"
        )
