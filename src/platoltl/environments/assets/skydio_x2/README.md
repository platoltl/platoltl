# Skydio X2 (vendored)

MJCF and mesh for the Skydio X2 quadcopter. One drone; `X2DronesEnv` builds the N-drone
world at construction with `MjSpec.attach_body`, since N is an environment parameter.

## Contents and provenance

| File | Upstream | Licence |
|---|---|---|
| `x2.xml`, `assets/X2_lowpoly.obj`, `assets/X2_lowpoly_texture_SpinningProps_1024.png` | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `a03e87b`, `skydio_x2/` | Apache-2.0, assets supplied by Skydio, `LICENSE` |

## Local modifications

Collision is disabled on the `collision` default class, so no geom in the model collides.
The geoms stay because they carry the mass distribution.

Two reasons. The shipped geometry cannot collide in MJX at all — the rotor ellipsoids
against the body boxes raise `NotImplementedError: (mjGEOM_ELLIPSOID, mjGEOM_BOX)
collisions not implemented` — so leaving it enabled is a latent crash. And drone-drone
separation is enforced as a termination at sphere-hull radii rather than as physics: since
a breach ends the episode, contact forces are never exercised, so the termination is
equivalent to a physical hull rather than an approximation of one.

The hull radius that termination uses, 0.3595 m about the COM, was measured off these
geoms while they still collided; the rotor ellipsoids dominate it. It is a default on
`EnvParams`, not computed here. Do not re-measure it off the visual mesh, whose bounding
box gives a spurious 0.46-0.51 m.

## Why this model and not the Crazyflie 2

Menagerie ships two drones. The Crazyflie 2 is unflyable as published: 1e-5 N·m of moment
gear against 2.4e-5 kg·m² of inertia gives 0.4 rad/s² of angular authority where a real
Crazyflie does ~1000, thrust/weight is 1.32, and its collision geometry is 32 meshes. Its
own README states the `ctrlrange` limits are arbitrary placeholders. The X2's numbers are
self-consistent — the hover keyframe's 3.2496 N × 4 is exactly its 1.325 kg × 9.81 — so it
needs no re-tuning, and re-tuning would mean owning invented actuator numbers.
