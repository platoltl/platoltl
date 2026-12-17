<p align="center">
    <img src="assets/plato_ltl_logo.png" width="300px" />
</p>

<div align="center" style="font-size: 1.5em; font-weight: bold">
    <p><h1> PlatoLTL: Scaling LTL-Guided Multi-Task RL</h1></p>
</div>

<div align="center">

[![Python: 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Pixi](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.prefix.dev/latest/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
</div>

This repository contains the official implementation for [PlatoLTL](https://arxiv.org/pdf/2601.22891) (**P**arameterized **l**ogic
**a**rchitecture for **t**emporal **o**bjectives in **LTL**), alongside a suite of
high-dimensional, predicate-based robotics environments.

PlatoLTL enables LTL-guided multi-task RL methods (which we call *backbones*) to scale
to parameterized tasks in high-dimensional environments such as robotic manipulation and
multi-drone navigation, modeling atomic propositions as instances of atomic predicates.
The *Plato embedding module* learns parameterized goal embeddings for each predicate,
while *Plato potential-based reward shaping* (P<sup>2</sup>BRS) calibrates and composes predicate robustness
metrics to guide the learning of complex subgoals without biasing the optimal policy.

PlatoLTL is readily compatible with a range of backbones including
[LTL2Action](https://arxiv.org/pdf/2102.06858), [LTL-GNN](https://arxiv.org/pdf/2512.02633), and
[StructLTL](https://arxiv.org/pdf/2602.14344).

## Installation

Clone the repository:
```bash
git clone https://github.com/platoltl/platoltl.git
cd platoltl
```

We recommend using [pixi](https://pixi.sh/latest/) to manage dependencies. The main environments are:

| Environment | JAX backend | Use for |
|-------------|-------------|---------|
| `default` | CPU | Tests, linting, plotting, precomputing curricula, secondary scripts |
| `gpu` | CUDA 12 | Training, evaluation (fast) |
| `gpu-deterministic` | CUDA 12 | Training and evaluation with bit-for-bit reproducibility |

The `gpu-deterministic` environment enables fully deterministic GPU execution (sets `XLA_FLAGS=--xla_gpu_deterministic_ops=true` and activates deterministic code paths). Expect ~30% lower throughput compared to `gpu`.

Install all at once:
```bash
pixi install --all
```

### Rabinizer 4

We use [Rabinizer 4](https://www7.in.tum.de/~kretinsk/rabinizer4.html) for the
conversion of LTL formulae into LDBAs. Download the program using [this
link](https://www7.in.tum.de/~kretinsk/rabinizer4.zip) and unzip it into the
`dependencies` subfolder. Rabinizer requires Java 11 to be installed on your system and
`$JAVA_HOME` to be set accordingly. To test the installation, run the following:
```bash
./dependencies/rabinizer4/bin/ltl2ldba -h
```
which should print a help message.

## Experiments

We use [Hydra](https://hydra.cc/docs/intro/) to configure experiments. The below
commands assume you want to use PPO to train PlatoLTL with the default StructLTL
backbone for the *Go1RGBZoneEnv* environment then evaluate on a set of finite-horizon
LTL specifications. You can set the experiment Hydra configuration via command line; see
the `conf` subfolder for the pre-made experiment configuration files.

### Precomputing Curricula

For efficiency, we precompute the training curricula (environment resets and reach-avoid
sequences).

**NOTE**: *Go1RGBZoneEnv* and *XYAntMazeEnv* rely on pretrained locomotion controllers,
which we provide at `data/Go1RGBZoneEnv/controllers/go1.eqx` and
`data/XYAntMazeEnv/controllers/ant.eqx` (to retrain one yourself, run
`scripts/train/pretrain_controller.py pretrain=<env>`, e.g. `pretrain=xy_ant_maze_env`).

To precompute a training curriculum (CPU work, so use the `default` environment):
```bash
pixi run python scripts/precompute_pred_inst_curriculum.py experiment=go1_rgb_zone_env
```

### Training

To train a policy:
```bash
pixi run -e gpu python scripts/train/train.py experiment=go1_rgb_zone_env run=tmp
```
For bit-for-bit reproducible training:
```bash
pixi run -e gpu-deterministic python scripts/train/train.py experiment=go1_rgb_zone_env run=tmp
```
**NOTE**: The default configuration trains 5 seeds at once, which is fast but
memory-heavy. To reduce memory usage, set the number of seeds to, e.g., `num_seeds=1`.

To plot training performance:
```bash
pixi run python scripts/plot/training_curves.py Go1RGBZoneEnv/continuous/struct_ltl/plato/ppo/tmp
```

**NOTE**: Run directories are keyed by the training curriculum: *Go1RGBZoneEnv* trains on
`continuous`, while the other four environments default to `reach_avoid` — e.g.,
`X2DronesEnv/reach_avoid/struct_ltl/plato/ppo/tmp`.

**NOTE**: P<sup>2</sup>BRS is disabled by default; you can enable it by adding `envs/go1_rgb_zone_env/reward_shaping=enabled`.

### Evaluation

To evaluate the trained policy on a set of LTL formulae:
```bash
pixi run -e gpu python scripts/eval/eval.py experiment=go1_rgb_zone_env run=tmp envs/go1_rgb_zone_env/formulas=finite
```

To visualize trajectories for the trained policy on an LTL formula:
```bash
pixi run -e gpu python scripts/eval/visualize_trajectories.py experiment=go1_rgb_zone_env run=tmp envs/go1_rgb_zone_env/formulas=example
```
This writes the episodes to an mp4 at `videos/video.mp4` (requires ffmpeg; the output path is set via `record.path`). Add `replay=true` to replay the episodes in a window instead, or `record.successful_only=true` to record only episodes that satisfy the formula.
On a machine without a display, prefix the command with `MUJOCO_GL=egl`.

To compute evaluation curves:
```bash
pixi run -e gpu python scripts/eval/compute_eval_curves.py experiment=go1_rgb_zone_env run=tmp
```

To plot evaluation curves:
```bash
pixi run python scripts/plot/eval_curves.py Go1RGBZoneEnv/continuous/struct_ltl/plato/ppo/tmp
```

### Pretrained Models

The final models behind the paper's main results (10 seeds per run) are attached to the
[v1.0.0 release](https://github.com/platoltl/platoltl/releases/tag/v1.0.0), one archive per
environment. From the repository root, download and unpack an archive into `runs/`:
```bash
curl -L https://github.com/platoltl/platoltl/releases/download/v1.0.0/paper_models_go1.tar.gz | tar -xz
```

| Environment | Archive | `experiment=` | Run prefix |
|-------------|---------|---------------|------------|
| *Go1RGBZoneEnv* | `paper_models_go1.tar.gz` | `go1_rgb_zone_env` | `go1` |
| *XYAntMazeEnv* | `paper_models_antmaze.tar.gz` | `xy_ant_maze_env` | `antmaze` |
| *X2DronesEnv* | `paper_models_x2.tar.gz` | `x2_drones_env` | `x2` |
| *FrankaCubesEnv* | `paper_models_franka.tar.gz` | `franka_cubes_env` | `franka` |
| *FalloutWorld* | `paper_models_fw.tar.gz` | `fallout_world` | `fw` |

Each archive holds one run per method, named `<prefix>_<method>_paper`:

| Method | `<method>` | `prop_emb=` |
|--------|------------|-------------|
| Discretize | `discrete` | `discrete` |
| Concatenate | `naive` | `naive` |
| SIAMS | `siams` | `siams` |
| Plato | `plato` | `plato` |
| Plato + P<sup>2</sup>BRS | `plato_shaped` | `plato` |

To evaluate a run, name it and its method's proposition embedding, e.g. SIAMS on *Go1RGBZoneEnv*:
```bash
pixi run -e gpu python scripts/eval/eval.py experiment=go1_rgb_zone_env run=go1_siams_paper envs/go1_rgb_zone_env/prop_emb=siams envs/go1_rgb_zone_env/formulas=finite env.max_steps_in_episode=2000
```
The paper's tables use the `finite` and `infinite` formula sets (plus `finite_place` on
*FrankaCubesEnv*), a 2000-step horizon (`env.max_steps_in_episode=2000`), and the default 512
stochastic episodes per formula. If evaluation runs out of GPU memory, add `eval.models_per_batch=1`.

## Environments

You can select the environment via CLI override, e.g., `experiment=franka_cubes_env`.

| Environment | Preview | Notes |
|-----------|:-------:|-------|
| *Go1RGBZoneEnv* | <img src='assets/go1_rgb_zone_env.png' width=300> | Unitree Go1 quadruped robot (MJX) navigating colored zones; predicate `at(r, g, b)` |
| *XYAntMazeEnv* | <img src='assets/xy_ant_maze_env.png' width=300> | MuJoCo Ant quadruped robot (MJX) navigating a walled maze through a pretrained locomotion controller; predicate `xy(x, y)` |
| *X2DronesEnv* | <img src='assets/x2_drones_env.png' width=300> | Team of Skydio X2 quadcopter drones (MJX) reaching target poses; predicate `pos(x, y, z)` |
| *FrankaCubesEnv* | <img src='assets/franka_cubes_env.png' width=300> | Franka Panda manipulator arm (MJX) manipulating colored cubes; predicates `pos(x, y, z)`, `rot(r, p, y)`, and `has(r, g, b)` |
| *FalloutWorld* | <img src='assets/fallout_world.png' width=300> | Gridworld with a continuous radiation field; predicates `loc(x, y)` and `rad(threshold)` |

## Backbones

You can select the backbone via CLI override, e.g.,
`envs/go1_rgb_zone_env/backbone=ltl2action`.

**NOTE**: Precomputed curricula are backbone-specific, so pass the same backbone
override to `scripts/precompute_pred_inst_curriculum.py` before training.

| Backbone | Support | Notes |
|-----------|:-------:|-------|
| [LTL2Action](https://arxiv.org/pdf/2102.06858) | ✅ Full PlatoLTL support | Legacy method, poor performance on modern benchmarks |
| [DeepLTL](https://arxiv.org/pdf/2410.04631) | ⚠️ Baselines only | Assignment-based method incompatible with Plato embedding module |
| [LTL-GNN](https://arxiv.org/pdf/2512.02633) | ✅ Full PlatoLTL support | GNN-based prototype for StructLTL |
| [StructLTL](https://arxiv.org/pdf/2602.14344) | ✅ Full PlatoLTL support | Current SOTA backbone |

## Citation

If you use this code, please cite:
```bibtex
@article{cloete_platoltl_2026,
  title   = {{PlatoLTL}: {Scaling} {LTL}-{Guided} {Multi}-{Task} {RL}},
  journal = {arXiv:2601.22891},
  author  = {Cloete, Jacques and Jackermeier, Mathias and Havoutis, Ioannis and Abate, Alessandro},
  year    = {2026},
}
```

## License

This project is licensed under the terms of the [MIT License](/LICENSE).