"""Helpers shared by the MJX environments. Kept out of `environment.py` so the generic base
never imports mujoco."""

import functools
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from platoltl.utils.mjx_quiet import mjx

# Default for `EnvParams.warp_worlds`: the concurrent worlds a derived warp `naconmax` budgets
# for when no entry point states the realised count (the shipped training batch). train/eval
# entry points pass theirs through `make_env(cfg, concurrent_worlds=...)`.
WARP_BUDGET_WORLDS = 2048


def put_model_and_data_source(
    mj_model: mujoco.MjModel, impl: str, naconmax: int, njmax: int
) -> tuple[mjx.Model, mjx.Data | None, Callable[[], mjx.Data] | None]:
    """`mjx.put_model` plus where `materialise` gets its `Data`: (model, prototype, make_data).

    The jax impl writes resets into one zeroed prototype. The warp impl instead builds each
    world's `Data` inside the vmapped reset: warp's `make_data` takes the raw `MjModel` and the
    contact budgets -- `naconmax` the contact-slot pool shared by ALL concurrently vmapped
    worlds, `njmax` the per-world constraint budget. Undersizing either is loud (an overflow
    printf per world per step), oversizing costs only memory. The impl not in use leaves its
    slot None.
    """
    if impl not in ("jax", "warp"):
        raise ValueError(f"mjx_impl must be 'jax' or 'warp', got {impl!r}.")
    model = mjx.put_model(mj_model, impl=impl)
    if impl == "warp":
        make_data = functools.partial(
            mjx.make_data, mj_model, impl="warp", naconmax=naconmax, njmax=njmax
        )
        return model, None, make_data
    return model, mjx.make_data(model), None


def subtree_mask(mj_model: mujoco.MjModel, num_dofs: int) -> np.ndarray:
    """(num_dofs, nbody) mask of the bodies each of the first `num_dofs` dofs moves.

    Body `i` is in dof `j`'s subtree when the body carrying `j`'s joint is `i` or one of its
    ancestors. Static per model, so it is built once and handed to `rest_gravity_bias`.
    """
    mask = np.zeros((num_dofs, mj_model.nbody), dtype=np.float32)
    for j in range(num_dofs):
        root = mj_model.jnt_bodyid[mj_model.dof_jntid[j]]
        for i in range(mj_model.nbody):
            body = i
            while body > 0 and body != root:
                body = mj_model.body_parentid[body]
            mask[j, i] = float(body == root)
    return mask


def rest_gravity_bias(model: mjx.Model, data: mjx.Data, mask: jax.Array) -> jax.Array:
    """`qfrc_bias` on the first `mask.shape[0]` dofs of a body at rest, from kinematics alone.

    Those dofs must be hinges. At `qvel = 0` the bias is the gravity term, the negated projection
    of each subtree's weight onto the joint axis; `mjx.kinematics` supplies the axes, anchors and
    body centres of mass, and dispatches under both impls where the full forward pass costs
    several times more. Matches `mj_forward` to float precision.
    """
    num_dofs = mask.shape[0]
    data = mjx.kinematics(model, data)
    lever = data.xipos[None, :, :] - data.xanchor[:num_dofs, None, :]
    jac = jnp.cross(data.xaxis[:num_dofs, None, :], lever)
    return -jnp.einsum("jib,i,b,ji->j", jac, model.body_mass, model.opt.gravity, mask)


class TrajData(eqx.Module):
    """What a recorded trajectory keeps of an `mjx.Data`.

    Duck-types `Data` for the fields trajectory consumers read: rendering reconstructs the scene
    from `qpos` via `mj_forward`, proposition labelling reads `qpos`/`qvel` plus
    `qfrc_constraint` (the Franka's grasp check), and all three are per-world arrays that stack
    per episode under either impl. A consumer needing another `Data` field must extend this and
    `mjx_traj_state` together.
    """

    qpos: jax.Array
    qvel: jax.Array
    qfrc_constraint: jax.Array


def mjx_traj_state[T](state: T) -> T:
    """`Environment.traj_state` for a state tree holding `mjx.Data` leaves.

    A full `Data` cannot be stacked per episode under warp (its contact pool is shared across
    worlds, so those leaves have no episode axis) and is wastefully large under jax, so each
    `Data` is reduced to a `TrajData`.
    """
    return jax.tree.map(
        lambda x: (
            TrajData(qpos=x.qpos, qvel=x.qvel, qfrc_constraint=x.qfrc_constraint)
            if isinstance(x, mjx.Data)
            else x
        ),
        state,
        is_leaf=lambda x: isinstance(x, mjx.Data),
    )


def mjx_select_state[T](pred: jax.Array, on_true: T, on_false: T) -> T:
    """`Environment.select_state` for a state tree holding `mjx.Data` leaves.

    A `lax.cond` over a warp-impl `Data` breaks under vmap: its contact pool is shared across
    worlds, so those leaves have no batch axis and the batched select leaks zero-size tracers.
    `Data.where` selects per leaf, keeping pool leaves from the `on_false` side (shared scratch,
    rewritten by the next step); it also handles the jax impl, so MJX environments install this
    override regardless of `mjx_impl`.
    """
    return jax.tree.map(
        lambda f, t: (
            f.where(pred, t) if isinstance(f, mjx.Data) else jnp.where(pred, t, f)
        ),
        on_false,
        on_true,
        is_leaf=lambda x: isinstance(x, mjx.Data),
    )
