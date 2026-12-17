# Franka Emika Panda (vendored)

MJCF and meshes for the 7-DOF Panda with the two-finger hand. `mjx_scene.xml` is the entry
point; it includes `mjx_panda.xml` and adds the ground plane. `FrankaCubesEnv` adds the
cubes at construction with `MjSpec`, since their number is an environment parameter.

## Contents and provenance

| File | Upstream | Licence |
|---|---|---|
| `mjx_panda.xml`, `mjx_scene.xml`, `assets/*` | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `a03e87b`, `franka_emika_panda/` | Apache-2.0, `LICENSE` |

## Local modifications

None. The files are verbatim, and `meshdir="assets"` already resolves inside this
directory.

## Why Menagerie's MJX variant and not Playground's scene

Playground's `mjx_scene.xml` `<include>`s this same `mjx_panda.xml` and differs only in
lighting and skybox, so vendoring it would mean carrying two directories to compile one
model. Its kinematics module (`panda_kinematics.py`) is ported separately.

The MJX variant already ships the collision set trimmed: every arm-link collision mesh is
`contype="0" conaffinity="0"`, leaving `hand_capsule` and the two fingertip pads against
the floor and the cubes (`contype="2"`). The stock `panda.xml` enables full self-collision
over mesh geoms, which is the expensive path in MJX.
