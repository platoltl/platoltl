"""`RGBZoneEnv.plot_trajectories` reads trajectory pytrees by field name, so a rename
in `EnvState`/`PredInstParams` breaks it silently -- nothing in training or eval calls
it, and it only runs when a user asks `visualize_trajectories.py` for the summary plot.
That is how it broke once: the alphabet overhaul replaced the flat `.params` array with
per-predicate namedtuples, every labeller was updated, and the plot path kept the old
attribute until the next visualization crashed. This smoke run holds the plot path to
the current state layout.
"""

import matplotlib

matplotlib.use("Agg", force=True)  # `plt.show` must not open a window under pytest

import jax
import jax.numpy as jnp

from platoltl.environments.environment import Environment
from test.conftest import declare_new_env_class_traced, make_shipped_env


def test_plot_trajectories_smoke():
    declare_new_env_class_traced(Environment.reset)
    env, params = make_shipped_env("RGBZoneEnv")
    states = jax.vmap(env.reset, in_axes=(0, None, None))(
        jax.random.split(jax.random.key(0), 2), None, params
    )[0]
    # (num_episodes=2, max_length=3, ...): each episode holds its reset state still.
    trajs = jax.tree.map(lambda x: jnp.repeat(x[:, None], 3, axis=1), states)
    env.plot_trajectories(trajs, jnp.array([2, 2]), params)
