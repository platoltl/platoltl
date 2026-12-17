import ast
import csv
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path
from typing import NamedTuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_E2E_SMOKE = os.environ.get("RUN_E2E_SMOKE") == "1"


class Case(NamedTuple):
    """One end-to-end run: precompute -> train (two seed batches) -> eval -> eval_curves.

    The defaults are the rgb_zone shape the first four cases share; the alphabet cases below
    override what they need.
    """

    backbone: str
    prop_emb: str
    # `prop_emb` is per case because deep_ltl has no `pred_inst` path -- it is the placeholder
    # baseline -- so the shipped `plato` default is not composable with it.
    extra_overrides: tuple[str, ...] = ()
    # The directory of samples the run dir is keyed on. It is NOT the config group: a case may
    # train over a different alphabet using the same group's settings, and `curriculum.path` is
    # what keeps those samples in a directory of their own.
    curriculum_path: str = "continuous_test"
    experiment: str = "rgb_zone_env"
    env_name: str = "RGBZoneEnv"
    curriculum: str = "continuous_test"
    # Every formula set to score the trained model over. More than one is how a single model is
    # asked for several alphabets, which is the point of the alphabet cases.
    formulas: tuple[str, ...] = ("smoke",)
    eval_sampler: str = "2x2x2"
    # The alphabet each eval is expected to BUILD, one entry per formula set above. Without this the
    # test would pass whether or not the crossing happened at all: every other assertion here (CSV
    # rows, seed labels) holds just as well if eval had quietly used the declared counts. Measured
    # with `temp/check_smoke_case_alphabets.py`, not read off the formula strings by eye.
    expected_counts: tuple[dict[str, int], ...] = ({"at": 1},)
    # The alphabet TRAINING is expected to build -- always the declared one, since the curriculum on
    # disk was drawn over exactly it. Asserted because it is the other half of the claim: a crossing
    # is only a crossing if the two sides differ, and neither side alone can show that.
    train_counts: dict[str, int] = {"at": 4}


# The last two cases are the alphabet ones -- the only place in the suite where a model is
# trained over one alphabet and scored over another, end to end, and a `pred_inst` model is the
# only kind that can be. Between them they cross in both directions and over two predicate types,
# because the reduction is applied on whichever side keeps the crossing real:
#
# * rgb_zone trains over HALF the instances it declares (`at: 2`, hence a curriculum of its own --
#   the manifest binds a directory of samples to the alphabet they were drawn over) and is then
#   scored over `smoke`, which names ONE instance (DOWN, 2 -> 1), and over `finite`, which
#   names FOUR (UP, 2 -> 4). Up is the direction that carries the generalisation claim.
# * warehouse trains over its declared `{has: 4, xy: 4}` and is scored over two sets: `finite`,
#   whose set-wide alphabet is `{has: 2, xy: 3}` -- TWO predicate types shrinking by DIFFERENT
#   amounts, which no single-predicate-type env can exercise -- and `alphabet_test`, which is
#   `{has: 0, xy: 6}`: past the declared count on the artificial type, and a predicate type the
#   task never names at all. Reducing warehouse's *training* alphabet to `{has: 2, xy: 3}`
#   instead -- as §4.4 of the plan originally specified -- would have crossed nothing at all: that
#   is exactly what `finite` derives, because a derived alphabet is set-wide (the union of
#   `max_index + 1`) and not per-formula.
CASES = [
    # A `naive` baseline pins the alphabet to the one it trained on, so it is the one case that
    # expects the DECLARED counts -- which is also what keeps the contrast honest: if `formulas`
    # mode ever became a no-op, this case would still pass and the five below would not.
    Case("deep_ltl", "naive", expected_counts=({"at": 4},)),
    Case("ltl_gnn", "plato"),
    Case("ltl2action", "plato"),
    Case("struct_ltl", "plato"),
    Case(
        "struct_ltl",
        "plato",
        extra_overrides=(
            "env.alphabet_counts.at=2",
            "curriculum.path=continuous_test_at2",
        ),
        curriculum_path="continuous_test_at2",
        formulas=("smoke", "finite"),
        expected_counts=({"at": 1}, {"at": 4}),
        train_counts={"at": 2},
    ),
    Case(
        "struct_ltl",
        "plato",
        experiment="rgb_xy_warehouse_env",
        env_name="RGBXYWarehouseEnv",
        formulas=("finite", "alphabet_test"),
        eval_sampler="continuous",
        expected_counts=({"has": 2, "xy": 3}, {"has": 0, "xy": 6}),
        train_counts={"has": 4, "xy": 4},
    ),
]

assert all(len(c.formulas) == len(c.expected_counts) for c in CASES), (
    "Every formula set needs the alphabet it is expected to build; the two tuples are read in step."
)

IDS = [
    f"{c.env_name}-{c.backbone}-{c.prop_emb}-{c.curriculum_path}-{'+'.join(c.formulas)}"
    for c in CASES
]

# `hydra_utils.make_env` logs this on every env construction, so the alphabet an eval actually
# built is observable from the outside rather than having to be inferred.
_ALPHABET_LOG = re.compile(r"over alphabet counts \(([^)]*)\): (\{[^}]*\})")


def _run_command(tmp_path: Path, command: list[str]) -> str:
    completed = subprocess.run(
        command,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=1200,
    )
    assert completed.returncode == 0, (
        f"Command failed: {' '.join(command)}\n"
        f"STDOUT:\n{completed.stdout}\n"
        f"STDERR:\n{completed.stderr}"
    )
    # Both streams, because which one a Hydra job's logging lands on is a config detail and not
    # something the assertions below should depend on.
    return f"{completed.stdout}\n{completed.stderr}"


def _assert_built_alphabet(
    output: str, expected: dict[str, int], expect_derived: bool, what: str
):
    """Assert the run built `expected`, and built it for the expected reason.

    Checks every env construction in the run, not just the first: a single command building two
    different alphabets would mean something derives the counts twice, which is the failure mode
    this whole layer exists to remove.
    """
    matches = _ALPHABET_LOG.findall(output)
    assert matches, f"{what}: no alphabet was logged; did the log line move?\n{output}"
    for source, counts in matches:
        assert ast.literal_eval(counts) == expected, (
            f"{what}: built alphabet {counts} (source: {source}), expected {expected}"
        )
        derived = source.startswith("derived from")
        assert derived == expect_derived, (
            f"{what}: alphabet source was {source!r}, expected "
            f"{'a formula-derived' if expect_derived else 'the declared'} one"
        )


def _assert_csv_has_rows(path: Path):
    assert path.exists(), f"Missing CSV artifact: {path}"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows, f"CSV artifact has no rows: {path}"
    _assert_failure_rates_partition(path, rows)


def _assert_failure_rates_partition(path: Path, rows: list[dict]):
    """Assert the three failure-rate columns are present, each in [0, 1], and sum to at most 1."""
    rates = ("crash_rate", "violation_rate", "timeout_rate")
    missing = [c for c in rates if c not in rows[0]]
    assert not missing, f"{path.name}: missing failure-rate column(s) {missing}"
    for i, row in enumerate(rows):
        values = [float(row[c]) for c in rates]
        assert all(0.0 <= v <= 1.0 for v in values), (
            f"{path.name} row {i}: failure rates outside [0, 1]: {dict(zip(rates, values, strict=False))}"
        )
        assert sum(values) <= 1.0 + 1e-6, (
            f"{path.name} row {i}: failure rates sum to {sum(values):.6f} > 1, so they do not "
            f"partition with success: {dict(zip(rates, values, strict=False))}"
        )


@pytest.mark.skipif(
    not RUN_E2E_SMOKE, reason="Set RUN_E2E_SMOKE=1 to run end-to-end smoke tests"
)
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_precompute_train_eval_end_to_end_smoke(tmp_path: Path, case: Case):
    experiment = case.experiment
    backbone = case.backbone
    prop_emb = case.prop_emb
    run_id = f"smoke_{backbone}_{uuid.uuid4().hex[:8]}"
    backbone_override = f"envs/{experiment}/backbone={backbone}"
    curriculum_override = f"envs/{experiment}/curriculum={case.curriculum}"
    extras = [f"envs/{experiment}/prop_emb={prop_emb}", *case.extra_overrides]
    # A placeholder model's proposition table and dense params block are both sized to the count,
    # so it can only be scored under the alphabet it trained on -- eval's default of sizing the
    # alphabet to the formula set has to be pinned back for it. A `pred_inst` model loads under
    # either, which is what the alphabet cases cover.
    eval_extras = [
        *extras,
        *(["eval.alphabet=declared"] if prop_emb == "naive" else []),
    ]

    precompute_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/precompute_pred_inst_curriculum.py"),
        f"experiment={experiment}",
        backbone_override,
        curriculum_override,
        f"run={run_id}",
        f"hydra.run.dir={tmp_path / 'precompute_outputs'}",
        *extras,
    ]
    _run_command(tmp_path, precompute_cmd)

    train_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/train/train.py"),
        f"experiment={experiment}",
        backbone_override,
        curriculum_override,
        "num_seeds=1",
        "rl_alg.total_timesteps=8",
        "rl_alg.num_envs=1",
        "rl_alg.num_steps=4",
        "rl_alg.num_minibatches=1",
        "rl_alg.update_epochs=1",
        "save_freq=4",
        "wandb.use_wandb=false",
        f"run={run_id}",
        *extras,
    ]
    train_output = _run_command(tmp_path, train_cmd)
    _assert_built_alphabet(
        train_output, case.train_counts, expect_derived=False, what="train"
    )

    # Second seed batch into the SAME run directory (the multi-sub-run protocol:
    # a seed range too large to vmap at once is trained in slices). Nothing merges
    # them — the single eval below is expected to pick up both seeds.
    _run_command(tmp_path, [*train_cmd, "seed_start=1"])

    for formulas, expected_counts in zip(
        case.formulas, case.expected_counts, strict=True
    ):
        for script in ("scripts/eval/eval.py", "scripts/eval/compute_eval_curves.py"):
            output = _run_command(
                tmp_path,
                [
                    sys.executable,
                    str(REPO_ROOT / script),
                    f"experiment={experiment}",
                    backbone_override,
                    # Must match train's curriculum: it is part of the run-dir path both
                    # sides resolve, so omitting it sends eval looking in `continuous/`.
                    curriculum_override,
                    f"envs/{experiment}/formulas={formulas}",
                    # A small grid rather than the whole domain where the env ships one: an eval
                    # sampler's dataset is a config group, so a smoke run picks a shipped one
                    # instead of reaching into its keys.
                    f"envs/{experiment}/eval_sampler={case.eval_sampler}",
                    "eval.num_episodes=2",
                    f"run={run_id}",
                    *eval_extras,
                ],
            )
            _assert_built_alphabet(
                output,
                expected_counts,
                expect_derived=prop_emb != "naive",
                what=f"{script} on {formulas}",
            )

    run_dir = (
        tmp_path
        / "runs"
        / case.env_name
        / case.curriculum_path
        / backbone
        / prop_emb
        / "ppo"
        / run_id
    )
    checkpoints_dir = run_dir / "checkpoints"
    # eval.py tags its CSV with the episode horizon (`__T<steps>`); eval curves carry no tag.
    table_csvs = [
        sorted(run_dir.glob(f"eval_results__{formulas}__T*.csv"))
        for formulas in case.formulas
    ]
    for formulas, matches in zip(case.formulas, table_csvs, strict=True):
        assert len(matches) == 1, (
            f"expected one eval_results__{formulas}__T*.csv, found {matches}"
        )
    result_csvs = [matches[0] for matches in table_csvs] + [
        run_dir / f"eval_results_checkpoints__{formulas}.csv"
        for formulas in case.formulas
    ]

    assert (run_dir / "models_seed0.eqx").exists()
    assert (run_dir / "models_seed1.eqx").exists()
    # Each batch keeps its own log + config snapshot instead of overwriting the
    # other's.
    assert (run_dir / "train_seed0.log").exists()
    assert (run_dir / "train_seed1.log").exists()
    assert (run_dir / ".hydra_s0").is_dir()
    assert (run_dir / ".hydra_s1").is_dir()

    checkpoint_files = list(checkpoints_dir.glob("model_seed*_step*.eqx"))
    assert checkpoint_files

    # One CSV per (formula set x script), each tagged with its set so several alphabets scored from
    # one training land beside each other instead of overwriting.
    for csv_path in result_csvs:
        _assert_csv_has_rows(csv_path)
        # The round trip that matters: one eval over two separately-trained batches,
        # reporting TRUE seed labels rather than batch positions.
        with csv_path.open(newline="") as f:
            seeds = {int(row["seed"]) for row in csv.DictReader(f)}
        assert seeds == {0, 1}, f"{csv_path} covered seeds {sorted(seeds)}"
