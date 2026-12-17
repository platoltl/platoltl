"""Benchmark GPU ops with/without XLA deterministic ops flag.

Separates JIT compilation cost from steady-state execution cost.

Run each pair twice and compare:
    pixi run -e gpu python scripts/benchmark/benchmark_deterministic.py [--group GROUP]
    XLA_FLAGS="--xla_gpu_deterministic_ops=true" pixi run -e gpu python scripts/benchmark/benchmark_deterministic.py [--group GROUP]

Groups: scatter, sampling, reductions, actual, gnn, embedding (default: all)
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

import jax
import jax.numpy as jnp
import jraph

# ── Original benchmark parameters (small-scale smoke tests) ──────────────────
BATCH = 256
NR_ATOMS = 51
N_NODES = 32
N_EDGES = 128
HIDDEN = 64
BUF_SIZE = 100_000  # buffer_size_per_env * num_envs (rough estimate)
OBS_DIM = 128  # typical flat obs dimension

# ── Actual training parameters (SAC config) ──────────────────────────
BATCH_ACTUAL = 2048  # batch_size
NR_ATOMS_ACTUAL = 101  # nr_atoms
BUF_SIZE_ACTUAL = 8192 * 128  # buffer_size_per_env * num_envs = 1_048_576

# GNN sizes for LTL-GNN backbone (per sample, after jraph batching of sub-graphs).
# Typical LTL formula: depth ~4-8 steps, each sub-graph ~10-20 padded nodes/edges.
# Padded totals per sample: ~80 nodes, ~160 edges, HIDDEN=64 embedding dim.
N_NODES_GNN = 80
N_EDGES_GNN = 160
HIDDEN_GNN = 64

N_WARMUP = 20
N_TRIALS = 500

key = jax.random.PRNGKey(0)

# ── Scatter / segment ops (small-scale) ──────────────────────────────────────

_lo = jax.random.randint(key, (BATCH * NR_ATOMS,), 0, NR_ATOMS * BATCH)
_hi = jnp.minimum(_lo + 1, NR_ATOMS * BATCH - 1)
_contrib = jax.random.uniform(key, (BATCH * NR_ATOMS,))


@jax.jit
def c51_scatter(lo, hi, contrib):
    x = jnp.zeros(BATCH * NR_ATOMS)
    x = x.at[lo].add(contrib)
    x = x.at[hi].add(contrib)
    return x.reshape(BATCH, NR_ATOMS)


_senders = jax.random.randint(key, (N_EDGES,), 0, N_NODES)
_messages = jax.random.normal(key, (N_EDGES, HIDDEN))


@jax.jit
def seg_sum(senders, messages):
    return jraph.segment_sum(messages, senders, num_segments=N_NODES)


_flat_indices = jax.random.randint(key, (BATCH,), 0, BUF_SIZE)
_priorities = jax.random.uniform(key, (BUF_SIZE,))
_new_p = jax.random.uniform(key, (BATCH,))


@jax.jit
def priority_scatter(flat_p, flat_indices, new_p):
    return flat_p.at[flat_indices].set(new_p)


@jax.jit
def priority_scatter_unique(flat_p, flat_indices, new_p):
    return flat_p.at[flat_indices].set(new_p, unique_indices=True)


# Single-index scatter-set — mimics _add_to_buffer writing one timestep
_buf_obs = jax.random.normal(key, (BUF_SIZE, OBS_DIM))
_single_obs = jax.random.normal(key, (OBS_DIM,))
_scalar_pos = jnp.array(42, dtype=jnp.int32)


@jax.jit
def scalar_scatter_set(buf, pos, val):
    return buf.at[pos].set(val)


# ── Sampling (small-scale) ────────────────────────────────────────────────────

_probs = jax.random.uniform(key, (BUF_SIZE,))
_probs = _probs / _probs.sum()


@jax.jit
def choice_with_replacement(k, probs):
    return jax.random.choice(k, probs.shape[0], (BATCH,), replace=True, p=probs)


@jax.jit
def choice_without_replacement(k, probs):
    return jax.random.choice(k, probs.shape[0], (BATCH,), replace=False, p=probs)


# ── Reductions (small-scale) ──────────────────────────────────────────────────

_vec_batch = jax.random.normal(key, (BATCH,))
_mat_batch_atoms = jax.random.normal(key, (BATCH, NR_ATOMS))


@jax.jit
def reduce_mean_batch(x):
    return jnp.mean(x)


@jax.jit
def reduce_max_buf(x):
    return jnp.max(x)


@jax.jit
def softmax_batch(x):
    return jax.nn.softmax(x, axis=-1)


# ── Actual training shapes ────────────────────────────────────────────────────

# C51 projection: scan over nr_atoms (our deterministic replacement)
_lo_a = jax.random.randint(key, (BATCH_ACTUAL, NR_ATOMS_ACTUAL), 0, NR_ATOMS_ACTUAL)
_hi_a = jnp.minimum(_lo_a + 1, NR_ATOMS_ACTUAL - 1)
_lower_contrib = jax.random.uniform(key, (BATCH_ACTUAL, NR_ATOMS_ACTUAL))
_upper_contrib = jax.random.uniform(key, (BATCH_ACTUAL, NR_ATOMS_ACTUAL))


@jax.jit
def c51_scan_actual(lo, hi, lower_contrib, upper_contrib):
    def scan_fn(_, k):
        lower = jnp.sum(lower_contrib * (lo == k), axis=-1)
        upper = jnp.sum(upper_contrib * (hi == k), axis=-1)
        return _, lower + upper

    _, proj_t = jax.lax.scan(scan_fn, None, jnp.arange(NR_ATOMS_ACTUAL))
    return proj_t.T


# Priority scatter (actual size, replace=False → unique indices guaranteed)
_probs_a = jax.random.uniform(key, (BUF_SIZE_ACTUAL,))
_probs_a = _probs_a / _probs_a.sum()
_priorities_a = jax.random.uniform(key, (BUF_SIZE_ACTUAL,))
_new_p_a = jax.random.uniform(key, (BATCH_ACTUAL,))


@jax.jit
def choice_without_replacement_actual(k, probs):
    return jax.random.choice(k, probs.shape[0], (BATCH_ACTUAL,), replace=False, p=probs)


@jax.jit
def priority_scatter_actual(flat_p, flat_indices, new_p):
    return flat_p.at[flat_indices].set(new_p, unique_indices=True)


# ── GNN: segment_sum vs. one-hot matmul (various K sizes) ────────────────────
# Models the GCN message aggregation step for a single sample.
# In training, this runs inside jax.vmap over BATCH_ACTUAL samples.
#
# Actual sizes: max_nodes=10, max_edges=8, max_seqs≈2
#   → total_nodes ≈ 20, total_edges ≈ 16  (K=16)
# Padded variants test what K threshold the XLA flag requires.

# Synthetic large-K shapes (original test — crashes under flag at K=160)
_receivers_gnn = jax.random.randint(key, (N_EDGES_GNN,), 0, N_NODES_GNN)
_messages_gnn = jax.random.normal(key, (N_EDGES_GNN, HIDDEN_GNN))


@jax.jit
def gnn_seg_sum_single(receivers, messages):
    return jraph.segment_sum(messages, receivers, num_segments=N_NODES_GNN)


@jax.jit
def gnn_onehot_matmul_single(receivers, messages):
    adj_t = jax.nn.one_hot(receivers, N_NODES_GNN).T
    return adj_t @ messages


# Actual GNN shapes: N=20, E=16, K=16
N_XYZ = 20
E_XYZ = 16
_recv_xyz = jax.random.randint(key, (E_XYZ,), 0, N_XYZ)
_msg_xyz = jax.random.normal(key, (E_XYZ, HIDDEN_GNN))


def _make_onehot_fn(N, E, E_pad):
    @jax.jit
    def fn(recv, msg):
        adj_t = jax.nn.one_hot(recv, N).T  # (N, E)
        adj_t_p = jnp.pad(adj_t, ((0, 0), (0, E_pad - E)))  # (N, E_pad)
        msg_p = jnp.pad(msg, ((0, E_pad - E), (0, 0)))  # (E_pad, H)
        return adj_t_p @ msg_p

    return fn


@jax.jit
def gnn_seg_sum_xyz(recv, msg):
    return jraph.segment_sum(msg, recv, num_segments=N_XYZ)


gnn_onehot_xyz_k16 = _make_onehot_fn(N_XYZ, E_XYZ, 16)  # K=16  (no padding)
gnn_onehot_xyz_k32 = _make_onehot_fn(N_XYZ, E_XYZ, 32)  # K=32
gnn_onehot_xyz_k64 = _make_onehot_fn(N_XYZ, E_XYZ, 64)  # K=64
gnn_onehot_xyz_k128 = _make_onehot_fn(N_XYZ, E_XYZ, 128)  # K=128

# Vmapped over actual training batch (batch=2048) with actual sizes
_recv_xyz_b = jax.random.randint(key, (BATCH_ACTUAL, E_XYZ), 0, N_XYZ)
_msg_xyz_b = jax.random.normal(key, (BATCH_ACTUAL, E_XYZ, HIDDEN_GNN))


@jax.jit
def gnn_seg_sum_xyz_vmapped(recv_b, msg_b):
    return jax.vmap(lambda r, m: jraph.segment_sum(m, r, num_segments=N_XYZ))(
        recv_b, msg_b
    )


def _make_onehot_vmap_fn(N, E, E_pad):
    def single(r, m):
        adj_t = jax.nn.one_hot(r, N).T
        adj_t_p = jnp.pad(adj_t, ((0, 0), (0, E_pad - E)))
        msg_p = jnp.pad(m, ((0, E_pad - E), (0, 0)))
        return adj_t_p @ msg_p

    @jax.jit
    def fn(recv_b, msg_b):
        return jax.vmap(single)(recv_b, msg_b)

    return fn


gnn_onehot_xyz_vmapped_k16 = _make_onehot_vmap_fn(N_XYZ, E_XYZ, 16)
gnn_onehot_xyz_vmapped_k32 = _make_onehot_vmap_fn(N_XYZ, E_XYZ, 32)
gnn_onehot_xyz_vmapped_k64 = _make_onehot_vmap_fn(N_XYZ, E_XYZ, 64)
gnn_onehot_xyz_vmapped_k128 = _make_onehot_vmap_fn(N_XYZ, E_XYZ, 128)

# Vmapped over batch=2048 with LARGE synthetic sizes (N=80, E=160, K=160)
_receivers_batch = jax.random.randint(key, (BATCH_ACTUAL, N_EDGES_GNN), 0, N_NODES_GNN)
_messages_batch = jax.random.normal(key, (BATCH_ACTUAL, N_EDGES_GNN, HIDDEN_GNN))


@jax.jit
def gnn_seg_sum_vmapped(receivers_b, messages_b):
    return jax.vmap(lambda r, m: jraph.segment_sum(m, r, num_segments=N_NODES_GNN))(
        receivers_b, messages_b
    )


@jax.jit
def gnn_onehot_matmul_vmapped(receivers_b, messages_b):
    def single(r, m):
        adj_t = jax.nn.one_hot(r, N_NODES_GNN).T
        return adj_t @ m

    return jax.vmap(single)(receivers_b, messages_b)


# ── Benchmark harness ─────────────────────────────────────────────────────────


def bench(fn, args, name: str) -> float:
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    t_compile = time.perf_counter() - t0

    for _ in range(N_WARMUP):
        out = fn(*args)
    jax.block_until_ready(out)

    t0 = time.perf_counter()
    for _ in range(N_TRIALS):
        out = fn(*args)
    jax.block_until_ready(out)
    t_steady_us = (time.perf_counter() - t0) / N_TRIALS * 1e6

    print(
        f"  {name:<60}  compile: {t_compile * 1000:5.0f} ms   steady: {t_steady_us:9.2f} µs/call"
    )
    return t_steady_us


_TIMEOUT_S = 30.0
_bench_executor = ThreadPoolExecutor(max_workers=1)


def bench_safe(fn, args, name: str) -> None:
    try:
        future = _bench_executor.submit(bench, fn, args, name)
        future.result(timeout=_TIMEOUT_S)
    except FuturesTimeoutError:
        print(f"  {name:<60}  TIMEOUT (>{_TIMEOUT_S:.0f}s)")
    except Exception as e:
        print(f"  {name:<60}  CRASH: {e!r:.80}")


# ── Group runners ─────────────────────────────────────────────────────────────


def _run_scatter() -> None:
    print("Scatter / segment ops (small-scale, smoke tests):")
    bench(c51_scatter, (_lo, _hi, _contrib), "C51 scatter-add (256×51, duplicates)")
    bench(
        seg_sum,
        (_senders, _messages),
        f"segment_sum ({N_NODES} nodes, {N_EDGES} edges, d={HIDDEN})",
    )
    bench(
        priority_scatter,
        (_priorities, _flat_indices, _new_p),
        f"priority scatter-set (batch={BATCH}, buf={BUF_SIZE})",
    )
    bench(
        priority_scatter_unique,
        (_priorities, _flat_indices, _new_p),
        "priority scatter-set unique_indices=True",
    )
    bench(
        scalar_scatter_set,
        (_buf_obs, _scalar_pos, _single_obs),
        f"scalar scatter-set (buf[pos]=obs, buf={BUF_SIZE}×{OBS_DIM})",
    )
    print()


def _run_sampling() -> None:
    print("Sampling (small-scale):")
    bench(
        choice_with_replacement,
        (key, _probs),
        f"random.choice replace=True  (N={BUF_SIZE}, k={BATCH})",
    )
    bench(
        choice_without_replacement,
        (key, _probs),
        f"random.choice replace=False (N={BUF_SIZE}, k={BATCH})",
    )
    print()


def _run_reductions() -> None:
    print("Reductions (expected: unaffected):")
    bench(reduce_mean_batch, (_vec_batch,), f"jnp.mean ({BATCH},)")
    bench(reduce_max_buf, (_priorities,), f"jnp.max ({BUF_SIZE},)")
    bench(softmax_batch, (_mat_batch_atoms,), f"softmax ({BATCH}×{NR_ATOMS})")
    print()


def _run_actual() -> None:
    print(
        f"Actual training shapes (batch={BATCH_ACTUAL}, buf={BUF_SIZE_ACTUAL}, atoms={NR_ATOMS_ACTUAL}):"
    )
    bench(
        c51_scan_actual,
        (_lo_a, _hi_a, _lower_contrib, _upper_contrib),
        f"C51 scan (batch={BATCH_ACTUAL}, atoms={NR_ATOMS_ACTUAL})",
    )
    bench(
        choice_without_replacement_actual,
        (key, _probs_a),
        f"random.choice replace=False (N={BUF_SIZE_ACTUAL}, k={BATCH_ACTUAL})",
    )
    _flat_indices_a = choice_without_replacement_actual(key, _probs_a)
    jax.block_until_ready(_flat_indices_a)
    bench(
        priority_scatter_actual,
        (_priorities_a, _flat_indices_a, _new_p_a),
        f"priority scatter unique_indices=True (N={BUF_SIZE_ACTUAL}, k={BATCH_ACTUAL})",
    )
    print()


def _run_gnn() -> None:
    print(f"GNN large-K smoke test ({N_NODES_GNN} nodes, K={N_EDGES_GNN}):")
    bench_safe(
        gnn_seg_sum_single,
        (_receivers_gnn, _messages_gnn),
        f"  segment_sum  K={N_EDGES_GNN}",
    )
    bench_safe(
        gnn_onehot_matmul_single,
        (_receivers_gnn, _messages_gnn),
        f"  one_hot matmul  K={N_EDGES_GNN}",
    )
    print()
    print(
        f"GNN shapes ({N_XYZ} nodes, K={E_XYZ} edges, d={HIDDEN_GNN}) — single sample:"
    )
    bench_safe(
        gnn_seg_sum_xyz,
        (_recv_xyz, _msg_xyz),
        f"  segment_sum  K={E_XYZ}",
    )
    bench_safe(
        gnn_onehot_xyz_k16,
        (_recv_xyz, _msg_xyz),
        "  one_hot matmul  K=16  (no pad)",
    )
    bench_safe(
        gnn_onehot_xyz_k32,
        (_recv_xyz, _msg_xyz),
        "  one_hot matmul  K=32  (padded)",
    )
    bench_safe(
        gnn_onehot_xyz_k64,
        (_recv_xyz, _msg_xyz),
        "  one_hot matmul  K=64  (padded)",
    )
    bench_safe(
        gnn_onehot_xyz_k128,
        (_recv_xyz, _msg_xyz),
        "  one_hot matmul  K=128 (padded)",
    )
    print()
    print(f"GNN shapes vmapped over batch={BATCH_ACTUAL}:")
    bench_safe(
        gnn_seg_sum_xyz_vmapped,
        (_recv_xyz_b, _msg_xyz_b),
        f"  segment_sum  K={E_XYZ}",
    )
    bench_safe(
        gnn_onehot_xyz_vmapped_k16,
        (_recv_xyz_b, _msg_xyz_b),
        "  one_hot matmul vmapped K=16",
    )
    bench_safe(
        gnn_onehot_xyz_vmapped_k32,
        (_recv_xyz_b, _msg_xyz_b),
        "  one_hot matmul vmapped K=32",
    )
    bench_safe(
        gnn_onehot_xyz_vmapped_k64,
        (_recv_xyz_b, _msg_xyz_b),
        "  one_hot matmul vmapped K=64",
    )
    bench_safe(
        gnn_onehot_xyz_vmapped_k128,
        (_recv_xyz_b, _msg_xyz_b),
        "  one_hot matmul vmapped K=128",
    )
    print()


def _run_embedding() -> None:
    import equinox as eqx

    from platoltl.networks.utils.embedding import deterministic_lookup

    # Simulate DeepLTL embedding backward: assignment indices with duplicates
    # num_assignments ~8, max_set_size=8, max_seq_length=2, batch=32768
    NUM_EMB = 10  # num_assignments + 1
    EMB_DIM = 32  # embedding_dim
    SET_SIZE = 8  # max_set_size
    SEQ_LEN = 2  # max_seq_length
    BATCH_PPO = (
        32768  # PPO minibatch = num_envs * num_steps / num_minibatches = 128*1024/4
    )

    emb = eqx.nn.Embedding(NUM_EMB, EMB_DIM, key=jax.random.key(0))
    batch_indices = jax.random.randint(
        jax.random.key(1), (BATCH_PPO, SEQ_LEN, SET_SIZE), 0, NUM_EMB
    )

    @jax.jit
    def emb_fori_grad(emb, indices):
        # fori_loop backward: masked sum over num_embeddings — no scatter-add, no large-K matmul
        def fwd(emb):
            return deterministic_lookup(emb.weight, indices).sum()

        return eqx.filter_grad(fwd)(emb)

    @jax.jit
    def emb_onehot_grad(emb, indices):
        # one_hot @ weight: matmul forward+backward, but large-K cuBLAS penalty under flag
        def fwd(emb):
            return (jax.nn.one_hot(indices, emb.num_embeddings) @ emb.weight).sum()

        return eqx.filter_grad(fwd)(emb)

    @jax.jit
    def emb_scatter_grad(emb, indices):
        # Old: gather forward → scatter-add backward (hangs under flag)
        def fwd(emb):
            return jax.vmap(jax.vmap(lambda idx: jax.vmap(emb)(idx)))(indices).sum()

        return eqx.filter_grad(fwd)(emb)

    print(
        f"Embedding backward (num_emb={NUM_EMB}, dim={EMB_DIM}, set={SET_SIZE}, seq={SEQ_LEN}, batch={BATCH_PPO}):"
    )
    bench_safe(
        emb_fori_grad,
        (emb, batch_indices),
        "  fori_loop backward (custom VJP)",
    )
    bench_safe(
        emb_onehot_grad,
        (emb, batch_indices),
        "  one_hot @ weight (matmul backward)",
    )
    bench_safe(
        emb_scatter_grad,
        (emb, batch_indices),
        "  gather-backward (old: scatter-add)",
    )
    print()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        default="all",
        choices=[
            "all",
            "scatter",
            "sampling",
            "reductions",
            "actual",
            "gnn",
            "embedding",
        ],
    )
    args = parser.parse_args()

    flag = os.environ.get("XLA_FLAGS", "(none)")
    device = jax.devices()[0]
    print(f"Device:    {device}")
    print(f"XLA_FLAGS: {flag}")
    print()

    g = args.group
    if g in ("all", "scatter"):
        _run_scatter()
    if g in ("all", "sampling"):
        _run_sampling()
    if g in ("all", "reductions"):
        _run_reductions()
    if g in ("all", "actual"):
        _run_actual()
    if g in ("all", "embedding"):
        _run_embedding()
    if g in ("all", "gnn"):
        _run_gnn()


if __name__ == "__main__":
    main()
