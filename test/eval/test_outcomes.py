"""The signed outcome of one training step."""

import jax.numpy as jnp
import pytest

from platoltl.eval.outcomes import step_outcome


@pytest.mark.parametrize(
    ("success", "violation", "env_terminated", "expected"),
    [
        (True, False, False, 1.0),
        (True, False, True, 0.0),
        (False, True, False, -1.0),
        (False, True, True, -1.0),
        (False, False, True, 0.0),
        (False, False, False, 0.0),
    ],
)
def test_an_environment_ending_voids_success_but_not_violation(
    success, violation, env_terminated, expected
) -> None:
    got = step_outcome(
        jnp.asarray(success), jnp.asarray(violation), jnp.asarray(env_terminated)
    )
    assert float(got) == expected
