"""The joystick pretraining env stands alone: it is not an :class:`Environment` subclass.

It duplicates `compute_obs` instead of inheriting it, so a change to the base observation
contract does not automatically reach it -- which is exactly how it broke once: a sweep adding
`discrete_mask` to every `compute_obs` called a base-class helper this class does not have,
and nothing exercised the env until the next controller pretraining run crashed on reset.
"""

import jax
import pytest

from platoltl.environments.go1_rgb_zone_env.go1_joystick import make_task

pytestmark = pytest.mark.slow


def test_reset_builds_an_observation():
    env = make_task()
    params = env.default_params
    state, obs = env.reset(jax.random.key(0), params)
    assert obs.features.actor.shape[-1] > 0
    # No discrete sub-action in the joystick task, so the mask must stay unset.
    assert obs.discrete_mask is None
