"""The manifest is the only thing standing between a stale curriculum directory and a training run.

Two failure modes it exists for, and both are here: an alphabet whose counts changed (which the
`eqx` template check catches, but only as a shape error naming the symptom), and a sequence encoding
that changed at *constant shape* (which nothing else can catch -- the case that motivated the file,
where `reach_clauses` marked epsilon in the assignment index space instead of the proposition one).

The last test is the one that would have caught the original bug: a directory whose samples are
shape-compatible and whose counts match, but which was written by an older encoding.
"""

import json

import pytest

from platoltl.alg.common.samplers.utils import curriculum_manifest, standard_curriculum
from platoltl.environments.predicates import Alphabet, Domain, PredicateSpec

_XY = Domain("xy", dim=2, low=-1.0, high=1.0, tol=0.2, margin=0.0, keepout=0.5)
_ALPHABET = Alphabet(
    [PredicateSpec("pos", (_XY,), cap=1), PredicateSpec("goal", (_XY,), cap=1)],
    {"pos": 6, "goal": 2},
)


def test_counts_by_name_is_the_declared_form():
    assert _ALPHABET.counts_by_name == {"pos": 6, "goal": 2}


def test_write_then_validate_round_trips(tmp_path):
    curriculum_manifest.write_manifest(
        tmp_path, alphabet_counts=_ALPHABET.counts_by_name
    )
    curriculum_manifest.validate_manifest(
        tmp_path, alphabet_counts=_ALPHABET.counts_by_name
    )


def test_the_manifest_is_readable_by_a_human(tmp_path):
    """It is a record someone will read when a run refuses to start, so pin the field names."""
    curriculum_manifest.write_manifest(
        tmp_path, alphabet_counts=_ALPHABET.counts_by_name
    )
    payload = json.loads(curriculum_manifest.manifest_path(tmp_path).read_text())
    assert payload == {
        "alphabet_counts": {"pos": 6, "goal": 2},
        "sequence_encoding_version": curriculum_manifest.SEQUENCE_ENCODING_VERSION,
    }


def test_a_directory_with_no_manifest_is_rejected(tmp_path):
    """Rejected, not warned about: everything precomputed before the manifest carries the
    epsilon-marker defect, so "unverified" and "known stale" name the same set."""
    with pytest.raises(FileNotFoundError, match="predates the sequence-encoding fix"):
        curriculum_manifest.validate_manifest(
            tmp_path, alphabet_counts=_ALPHABET.counts_by_name
        )


def test_changed_counts_are_rejected(tmp_path):
    curriculum_manifest.write_manifest(tmp_path, alphabet_counts={"pos": 9, "goal": 2})
    with pytest.raises(ValueError, match="built over alphabet counts"):
        curriculum_manifest.validate_manifest(
            tmp_path, alphabet_counts=_ALPHABET.counts_by_name
        )


def test_an_older_encoding_at_matching_counts_is_rejected(tmp_path):
    """The case no shape check can see, and the reason the version exists at all."""
    curriculum_manifest.manifest_path(tmp_path).write_text(
        json.dumps(
            {
                "sequence_encoding_version": curriculum_manifest.SEQUENCE_ENCODING_VERSION
                - 1,
                "alphabet_counts": _ALPHABET.counts_by_name,
            }
        )
    )
    with pytest.raises(ValueError, match="sequence encoding version"):
        curriculum_manifest.validate_manifest(
            tmp_path, alphabet_counts=_ALPHABET.counts_by_name
        )


# ------------------------------------------------------- wired into the one shared build seam


def test_build_curriculum_checks_before_it_loads_anything(tmp_path):
    """`build_curriculum` is the function all seven environments route through, so the check
    lives there -- and it fires before any stage is constructed."""
    (tmp_path / "stage_1.eqx").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="has no manifest.json"):
        standard_curriculum.build_curriculum([], alphabet=_ALPHABET, path=tmp_path)


def test_an_empty_directory_is_not_something_to_check(tmp_path):
    """The check is on samples, not on the directory: a directory a crashed precompute left behind
    empty has nothing to load, so requiring `force_resample` to get past it would be noise."""
    standard_curriculum.build_curriculum([], alphabet=_ALPHABET, path=tmp_path)


def test_build_curriculum_writes_the_manifest_when_it_saves(tmp_path):
    standard_curriculum.build_curriculum(
        [], alphabet=_ALPHABET, path=tmp_path, save_samples=True
    )
    curriculum_manifest.validate_manifest(
        tmp_path, alphabet_counts=_ALPHABET.counts_by_name
    )


def test_a_forced_resample_does_not_check_what_it_is_about_to_overwrite(tmp_path):
    """`force_resample` means "ignore what is here", so a stale manifest must not block it --
    otherwise the one command that fixes a stale directory is the one it refuses to run."""
    curriculum_manifest.write_manifest(tmp_path, alphabet_counts={"pos": 9, "goal": 2})
    standard_curriculum.build_curriculum(
        [], alphabet=_ALPHABET, path=tmp_path, force_resample=True, save_samples=True
    )
    curriculum_manifest.validate_manifest(
        tmp_path, alphabet_counts=_ALPHABET.counts_by_name
    )
