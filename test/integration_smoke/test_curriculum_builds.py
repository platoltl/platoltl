"""Every env curriculum builds, for every backbone it claims to support.

Building a stage is not a formality: ``PredInstPrecomputedStage`` stacks the drawn samples
with ``jnp.stack``, so a stage whose samples differ in shape fails there and nowhere
earlier. A StructLTL curriculum that leaves ``max_literals`` unpinned derives the clause
literal axis per sample, which goes ragged across a mixed-arity stage — buildability is the
only thing that catches it.

Graph buffer sizes are not pinned here. ``GraphBooleanReachAvoidSampler`` re-runs the sizer
on its own vocabulary at construction and raises if the buffers it was handed are too small,
so under-sizing is already loud in ``src`` on every run. A pinned number would restate the
sizer's output, and restated numbers get edited to match reality rather than catching
anything.

Each env runs in its own subprocess, for two reasons: ``Environment.reset`` carries an
``assert_max_traces(2)`` recompile canary that a third env class would trip, and the builds
are slow enough (tens of seconds each) that they do not belong in the PR tier. Enable with:

    RUN_CURRICULUM_BUILDS=1 pixi run python -m pytest test/integration_smoke/test_curriculum_builds.py
"""

import os
import subprocess
import sys

import pytest

from test.conftest import REPO_ROOT

RUN_CURRICULUM_BUILDS = os.environ.get("RUN_CURRICULUM_BUILDS") == "1"

_BACKBONES = ("ltl_gnn", "deep_ltl", "struct_ltl")

# curriculum module (under platoltl.alg.common.samplers) -> backbones it claims to support
#
# Which curriculum config each env builds is NOT listed here: the child reads it out of
# `conf/experiment/<env>.yaml`, so this smokes the curriculum a training run would actually
# compose. Every env but fallout defaults to `continuous`; fallout still defaults to
# `checkerboard` pending its sampler revamp, and this table needs no edit when that flips.
#
# The child builds over the shipped grid, never a toy one invented here: a 3x3 position grid cannot
# seat the warehouse's four separated circles, so a toy fixture fails the build on itself rather
# than on anything a training run would hit.
_CURRICULA: dict[str, tuple[str, ...]] = {
    "poses_env.curriculum": _BACKBONES,
    "rgb_zone_env.curriculum": _BACKBONES,
    "rgb_xy_warehouse_env.curriculum": _BACKBONES,
    "fallout_world.curriculum": _BACKBONES,
}

_CHILD = """
import sys
from hydra.utils import call
from omegaconf import OmegaConf

from platoltl.utils.hydra_utils import make_env
from test.conftest import REPO_ROOT, shipped_experiment_defaults

module, backbones = sys.argv[1], sys.argv[2:]

env_dir = module.split(".")[0]
chosen = shipped_experiment_defaults()[env_dir]

def _load(group):
    return OmegaConf.load(REPO_ROOT / "conf" / "envs" / env_dir / group / f"{chosen[group]}.yaml")

# The curriculum is built over the environment, so the child builds the shipped one and hands it
# over -- the same object a run would train in, through the same `make_env` a run goes through.
# Passing the environment is what lets the curriculum config stay free of interpolations into the
# env node, so there is nothing here to merge before the call.
env, env_params = make_env(_load("env"))
cfg = _load("curriculum")

# `hydra.utils.call` on the config node, not the imported `make` splatted with its keys. The
# `datasets:` block is a nest of `_target_` generators, so splatting would hand `make` raw config
# dicts and test a call no run makes; `call` instantiates them as training does. It is also the one
# path that notices a generator becoming a dataclass, which Hydra silently converts back into a
# plain mapping under the default `_convert_="none"`.
#
# `env`/`env_params` go positionally: keyword arguments are routed through OmegaConf, which rejects
# any dataclass -- and every `eqx.Module` is one.
for backbone in backbones:
    curriculum = call(
        cfg.curriculum,
        env,
        env_params,
        path=None,
        stages_to_include=None,
        alg=backbone,
        test_mode=True,
        test_num_samples=2,
    )
    assert curriculum.stages, f"{module}/{backbone}: empty curriculum"
print("OK")
"""


@pytest.mark.skipif(
    not RUN_CURRICULUM_BUILDS, reason="set RUN_CURRICULUM_BUILDS=1 to enable"
)
@pytest.mark.parametrize("module", sorted(_CURRICULA))
def test_curriculum_builds(module):
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, module, *_CURRICULA[module]],
        capture_output=True,
        text=True,
        check=False,
        # The child imports `test.conftest` for the shipped alphabets, so it must run where the
        # repo root is importable rather than wherever pytest happened to be invoked from.
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
