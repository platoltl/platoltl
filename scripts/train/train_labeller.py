"""Train, calibrate and gate a `LidarLabeller` for an RGBZone-family env on synthetic poses.

    python scripts/train/train_labeller.py --name clean --sigma 0 --delta 0
    python scripts/train/train_labeller.py --name noisy --sigma 0.35 --delta 0.25

Writes `DATA_DIR/<env>/labellers/<name>.{eqx,json}` and `<name>_gate.json`. The cutoff is the
`1 - fp_target` quantile of the labeller's probability on clean-negative own-anchor queries in the
outer edge band, floored at 0.5, measured on held-out data at the training noise.
"""

import argparse
import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

import platoltl
from platoltl import DATA_DIR
from platoltl.environments.rgb_zone_env.learned_labeller import (
    WORLD_RULE,
    LidarLabeller,
    PoseMix,
    World,
    decide,
    draw_world,
    save_labeller,
    synthetic_sample,
)

# Signed distance from the zone edge, metres; negative is inside.
BANDS = {
    "outer_0_1cm": (0.0, 0.01),
    "outer_1_5cm": (0.01, 0.05),
    "inner_0_1cm": (-0.01, 0.0),
    "inner_1_5cm": (-0.05, -0.01),
}
FAR = 0.05  # beyond every band


def draw_pool(env, params, num, seed, chunk=4096) -> World:
    """`num` worlds; a chunk whose rejection sampler gives up is redrawn under a fresh key."""
    draw = jax.jit(jax.vmap(lambda k: draw_world(env, params, k)))
    chunks, key = [], jax.random.key(seed)
    while len(chunks) * chunk < num:
        key, sub = jax.random.split(key)
        try:
            chunks.append(jax.block_until_ready(draw(jax.random.split(sub, chunk))))
        except Exception as e:  # noqa: BLE001
            print(f"world chunk redrawn: {str(e).splitlines()[0][:120]}")
    return jax.tree.map(lambda *x: jnp.concatenate(x)[:num], *chunks)


def make_sampler(env, params, pool: World, sigma, delta, mix=PoseMix()):
    num_worlds = pool.palette.shape[0]

    def one(key):
        k_world, k_pose = jax.random.split(key)
        world = jax.tree.map(
            lambda x: x[jax.random.randint(k_world, (), 0, num_worlds)], pool
        )
        return synthetic_sample(env, params, k_pose, world, sigma, delta, mix)

    return jax.jit(jax.vmap(one))


def train(env, params, pool, args) -> LidarLabeller:
    sample = make_sampler(env, params, pool, args.sigma, args.delta)
    model = LidarLabeller(jax.random.key(args.seed), args.width, args.depth)
    schedule = optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.01)
    opt = optax.adam(schedule)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def update(model, opt_state, key):
        batch = sample(jax.random.split(key, args.batch))

        def loss_fn(m):
            logits = jax.vmap(m)(batch.rgb_lidar, batch.anchors)
            return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, batch.label))

        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, opt_state = opt.update(
            grads, opt_state, eqx.filter(model, eqx.is_array)
        )
        return eqx.apply_updates(model, updates), opt_state, loss

    key = jax.random.key(args.seed + 1)
    start = time.time()
    for step in range(args.steps):
        key, sub = jax.random.split(key)
        model, opt_state, loss = update(model, opt_state, sub)
        if step % 1000 == 0 or step == args.steps - 1:
            print(f"step {step} loss {float(loss):.5f} ({time.time() - start:.0f}s)")
    return model


def collect(
    env, params, pool, model, sigma, delta, num, seed, mix=PoseMix(), chunk=65536
):
    """Labeller probabilities and the sample fields the gate reads, over `num` fresh poses."""
    sample = make_sampler(env, params, pool, sigma, delta, mix)
    probs_fn = jax.jit(
        lambda b: jax.nn.sigmoid(jax.vmap(model)(b.rgb_lidar, b.anchors))
    )
    out = []
    key = jax.random.key(seed)
    for _ in range(max(1, num // chunk)):
        key, sub = jax.random.split(key)
        b = sample(jax.random.split(sub, chunk))
        out.append(
            {
                "probs": probs_fn(b),
                "label": b.label,
                "oracle": b.oracle,
                "edge": b.signed_edge,
                "other": b.inside_other,
                "component": b.component,
            }
        )
    return {k: jnp.concatenate([o[k] for o in out]) for k in out[0]}


def calibrate(data, fp_target) -> float:
    lo, hi = BANDS["outer_0_1cm"]
    band = (data["edge"] > lo) & (data["edge"] <= hi) & ~data["label"]
    q = jnp.quantile(data["probs"][band], 1.0 - fp_target)
    return max(0.5, float(q))


def gate(data, cutoff) -> dict:
    """Per-query error rates by band for the labeller (at `cutoff`) and the env's oracle."""
    pred = jax.vmap(decide, in_axes=(0, None))(data["probs"], cutoff)
    label, edge = data["label"], data["edge"]
    report = {}
    for who, p in (("labeller", pred), ("oracle", data["oracle"])):
        r = {}
        for band, (lo, hi) in BANDS.items():
            m = (edge > lo) & (edge <= hi)
            if band.startswith("outer"):
                r[f"fp_{band}"] = float(jnp.sum(p & m) / jnp.maximum(jnp.sum(m), 1))
            else:
                r[f"fn_{band}"] = float(jnp.sum(~p & m) / jnp.maximum(jnp.sum(m), 1))
        far = (data["component"] == WORLD_RULE)[:, None] & (edge > FAR)
        r["fp_far_per_query"] = float(jnp.sum(p & far) / jnp.sum(far))
        world = data["component"] == WORLD_RULE
        no_label = world & ~jnp.any(label, axis=1)
        r["fp_world_per_pose"] = float(
            jnp.sum(jnp.any(p, axis=1) & no_label) / jnp.sum(no_label)
        )
        other = data["other"] & ~label
        r["fp_colour_confusion"] = float(
            jnp.sum(p & other) / jnp.maximum(jnp.sum(other), 1)
        )
        r["fn_all_inside"] = float(jnp.sum(~p & label) / jnp.sum(label))
        report[who] = r
    report["counts"] = {
        band: int(jnp.sum((edge > lo) & (edge <= hi)))
        for band, (lo, hi) in BANDS.items()
    } | {
        "world_poses_no_label": int(
            jnp.sum((data["component"] == WORLD_RULE) & ~jnp.any(label, axis=1))
        )
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Go1RGBZoneEnv")
    parser.add_argument("--name", required=True)
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--delta", type=float, required=True)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=2**17)
    parser.add_argument("--fp-target", type=float, default=0.01)
    parser.add_argument("--calib-samples", type=int, default=2**21)
    parser.add_argument("--gate-samples", type=int, default=2**22)
    # Gate conditions besides the training noise, as sigma,delta pairs.
    parser.add_argument(
        "--gate-at", nargs="*", default=["0,0", "0.35,0", "0,0.25", "0.35,0.25"]
    )
    args = parser.parse_args()

    env, params = platoltl.make(args.env, {"at": 4})
    train_pool = draw_pool(env, params, args.worlds, seed=args.seed + 100)
    held_out = draw_pool(env, params, args.worlds // 4, seed=args.seed + 200)
    model = train(env, params, train_pool, args)

    calib = collect(
        env,
        params,
        held_out,
        model,
        args.sigma,
        args.delta,
        args.calib_samples,
        seed=10_000,
    )
    cutoff = calibrate(calib, args.fp_target)
    print(f"cutoff {cutoff:.4f}")

    meta = {
        "env": args.env,
        "train_sigma": args.sigma,
        "train_delta": args.delta,
        "fp_target": args.fp_target,
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "seed": args.seed,
    }
    path = DATA_DIR / args.env / "labellers" / args.name
    save_labeller(path, model, cutoff, meta)

    gates = {}
    for i, cond in enumerate(args.gate_at):
        sigma, delta = (float(x) for x in cond.split(","))
        data = collect(
            env,
            params,
            held_out,
            model,
            sigma,
            delta,
            args.gate_samples,
            seed=20_000 + i,
        )
        gates[cond] = gate(data, cutoff)
        print(cond, json.dumps(gates[cond], indent=1))
    path.with_name(f"{args.name}_gate.json").write_text(
        json.dumps({"cutoff": cutoff, **meta, "gate": gates}, indent=2)
    )
    print(f"wrote {path}.{{eqx,json}}")


if __name__ == "__main__":
    main()
