# Unitree Go1 (vendored)

MJCF and meshes for the Go1 quadruped, vendored rather than installed: the upstream
package pulls in a second RL stack (`brax`, `flax`, `orbax-checkpoint`, `warp-lang`) that
nothing here imports.

## Contents and provenance

| File | Upstream | Licence |
|---|---|---|
| `go1_mjx_feetonly.xml`, `scene_mjx_feetonly_flat_terrain.xml`, `sensor_feet.xml` | [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) `4db186a`, `mujoco_playground/_src/locomotion/go1/xmls/` | Apache-2.0, `LICENSE.xmls` |
| `assets/*.stl` | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `71f066a`, `unitree_go1/assets/` | BSD-3-Clause, Unitree Robotics, `LICENSE.meshes` |

## Local modifications

`meshdir` and the five `<mesh file=...>` paths were rewritten to resolve inside this
directory. Upstream they point through a checkout layout that only exists in Playground's
own repo, and they resolve one level shallower than the literal `../` count suggests.

## Why this model and not Menagerie's `go1.xml`

The solver settings are tuned to this MJCF. Playground disables collision on everything but
the feet and adjusts armature, damping, frictionloss and solimp to match; its
`iterations="1" ls_iterations="5"` holds here and diverges on the stock Menagerie scene.
Collision geometry is four foot spheres, so contact count stays small. The meshes are
visual-only (`contype="0" conaffinity="0"`) and carry no collision role.

`scene_mjx_feetonly_flat_terrain.xml` is the entry point; it includes the other two.
