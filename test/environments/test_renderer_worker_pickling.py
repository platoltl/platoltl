"""The mp4 recorder ships the base env to spawned render workers through
multiprocessing's pickler. Go1 is the one env that embeds a network (its locomotion
controller), and `MLP` holds its activation -- `jax.nn.relu`, a `custom_jvp` wrapper --
as a static leaf. Plain pickle rejects those wrappers (the inner function's qualname
resolves to the wrapper, not to itself), so recording Go1 crashed at `proc.start()`
while every network-free env recorded fine. The renderer module registers a by-name
reducer for jax's function wrappers; this holds it to round-tripping that payload.
"""

import io
import pickle
from multiprocessing.reduction import ForkingPickler

import jax

# Imported for its side effect: registering the jax-wrapper reducers on ForkingPickler.
import platoltl.environments.renderer.renderer  # noqa: F401
from platoltl.networks.mlp import MLP


def _roundtrip(obj):
    buf = io.BytesIO()
    ForkingPickler(buf, pickle.HIGHEST_PROTOCOL).dump(obj)
    return pickle.loads(buf.getvalue())


def test_jax_activations_roundtrip_to_the_same_object():
    # relu is a `custom_jvp` wrapper; tanh is a jitted `PjitFunction`. Both wrapper
    # kinds sit as static leaves in the Go1 controller (MLP activation, actor squash).
    assert _roundtrip(jax.nn.relu) is jax.nn.relu
    assert _roundtrip(jax.nn.tanh) is jax.nn.tanh


def test_network_with_jax_activation_roundtrips():
    mlp = MLP(in_size=4, out_size=2, hidden_sizes=[8], key=jax.random.key(0))
    restored = _roundtrip(mlp)
    assert restored.activation is jax.nn.relu
