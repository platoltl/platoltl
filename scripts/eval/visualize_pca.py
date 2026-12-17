"""Visualise PCAs of learned predicate-instance embeddings.

Instance parameters are drawn from the environment's own predicate-instance sampler under the
configured datasets, so the point cloud is the distribution the model trained over. Two figures:

- Per predicate: a 3D PCA of that predicate's embeddings alone, box aspect proportional to the
  per-PC data spans so anisotropy is not stretched away, coloured by the instance's own normalised
  parameters; plus a log-scree panel (explained variance of the leading PCs, participation ratio
  per predicate). A predicate whose PC1 dominates renders as a slab, so its PC2-PC3 plane gets a
  magnified inset instead of in-axes labels.
- Combined: one PCA over every predicate's embeddings, each cloud rescaled to unit total variance
  about its own centroid (centroids kept, so between-predicate separation is real; without the
  rescale the widest cloud hides the narrowest). Predicate identity is carried by marker and edge
  colour, the face colour by the instance's parameters.

Only parameter-driven proposition embeddings vary with what this script sweeps, so the supported
backbones are `prop_emb_mode: pred_inst` (plato) and `discrete`. Placeholder embeddings
(naive/siams) are a per-proposition lookup table and are refused.
"""

import importlib
import logging
from typing import cast

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig
from sklearn.decomposition import PCA

from platoltl.alg.common.samplers.pred_inst_sampler import (
    ArtificialPredInstSampler,
    PredInstSampler,
)
from platoltl.environments.environment import Environment, EnvParams
from platoltl.environments.predicates import Alphabet
from platoltl.environments.wrappers.time_limit_wrapper import TimeLimitWrapper
from platoltl.environments.wrappers.vectorize_wrapper import VectorizeWrapper
from platoltl.eval.utils import load_batched_models
from platoltl.utils.hydra_utils import make_env

logger = logging.getLogger(__name__)

_MARKERS = ("o", "^", "s", "D", "v", "P")
# Depth slabs per combined-figure cloud; thin enough that slab-level occlusion errors are invisible.
_DEPTH_SLABS = 48
# Above this leading-PC share a cloud is a slab: its PC2-PC3 plane moves to a magnified inset.
_SLAB_EVR = 0.85
# Below this share a PC is numerical noise, not structure: no label, no inset.
_NOISE_EVR = 1e-3
_SCREE_PCS = 8


class _ParamsOnlyState(eqx.Module):
    """The only field the artificial sampler fills that this script wants: the parameters."""

    pred_inst_params: tuple


def _make_sampler(
    cfg: DictConfig, env: Environment, env_params: EnvParams
) -> PredInstSampler:
    """The environment's predicate-instance sampler under ``cfg.curriculum.datasets``.

    An environment with a real predicate ships a `make_pred_inst_sampler` beside its curriculum
    `make`; the rest share `ArtificialPredInstSampler` over the same datasets.
    """
    module = importlib.import_module(cfg.curriculum._target_.rsplit(".", 1)[0])
    factory = getattr(module, "make_pred_inst_sampler", None)
    if factory is not None:
        return factory(env, env_params, cfg.curriculum.datasets)
    return ArtificialPredInstSampler[_ParamsOnlyState](
        alphabet=env.alphabet.with_datasets(cfg.curriculum.datasets),
        state_type=_ParamsOnlyState,
    )


def _predicate_points(
    alphabet: Alphabet, embeddings: np.ndarray, params: tuple
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per predicate: ``num_draws`` embedding rows and their normalised arguments in [0, 1].

    ``embeddings`` is ``(num_draws, num_propositions, emb)``; each predicate's block is flattened
    to one row per (draw, instance) and truncated to ``num_draws`` rows, so every cloud is the
    same size whatever the predicate's instance count.
    """
    num_draws = embeddings.shape[0]
    normalised = alphabet.normalize(params)
    out = []
    for i, pred in enumerate(alphabet.predicates):
        block = alphabet.prop_slice(pred.name)
        pts = embeddings[:, block, :].reshape(-1, embeddings.shape[-1])
        args = jnp.concatenate([jnp.asarray(v) for v in normalised[i]], axis=-1)
        args = np.asarray(args).reshape(pts.shape[0], -1)
        out.append((pts[:num_draws], (args[:num_draws] + 1.0) / 2.0))
    return out


def _colors(args: np.ndarray) -> np.ndarray:
    """Normalised arguments -> RGB, by arity: 1D white-to-red, 2D black-to-cyan (green/blue are
    the two arguments), 3D+ direct RGB (extra dimensions truncate)."""
    vals = np.clip(args, 0.0, 1.0)
    match args.shape[1]:
        case 1:
            return np.stack(
                [np.ones(len(vals)), 1.0 - vals[:, 0], 1.0 - vals[:, 0]], axis=1
            )
        case 2:
            return np.stack([np.zeros(len(vals)), vals[:, 0], vals[:, 1]], axis=1)
        case _:
            return vals[:, :3]


def _participation_ratio(evr: np.ndarray) -> float:
    return float((evr.sum() ** 2) / (evr**2).sum())


def _new_axes3d(fig: plt.Figure, index: int, ncols: int) -> plt.Axes:
    ax = cast(plt.Axes, fig.add_subplot(1, ncols, index, projection="3d"))  # type: ignore
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])  # type: ignore
    return ax


def _label_axes(ax: plt.Axes) -> None:
    """No variance shares here: the per-cloud rescale makes the combined EVR uninterpretable."""
    ax.set_xlabel("PC1", labelpad=-10)
    ax.set_ylabel("PC2", labelpad=-10)
    ax.set_zlabel("PC3", labelpad=-12)  # type: ignore


def _plot_combined(
    cfg: DictConfig, alphabet: Alphabet, predicate_points: list
) -> plt.Figure:
    """One PCA over every predicate's embeddings, clouds rescaled to unit total variance."""
    rescaled = []
    for pts, args in predicate_points:
        centroid = pts.mean(axis=0)
        rescaled.append(
            (centroid + (pts - centroid) / np.sqrt(pts.var(axis=0).sum()), args)
        )

    pca = PCA(n_components=3)
    pca.fit(np.concatenate([pts for pts, _ in rescaled], axis=0))
    logger.info(
        "Combined PCA explained variance ratio: %s (sum %.2f)",
        pca.explained_variance_ratio_,
        sum(pca.explained_variance_ratio_),
    )

    fig = plt.figure(figsize=(5, 4))
    ax = _new_axes3d(fig, 1, 1)
    palette = plt.get_cmap("tab10")(np.arange(len(alphabet.predicates)))
    # mpl3d depth-sorts whole collections, not points, so one scatter per predicate paints
    # cloud over cloud wherever clouds interpenetrate. Instead, zorder is assigned by hand:
    # a whole-cloud oversized-edge pass at the bottom (the identity halo, surviving only at
    # each cloud's silhouette), then every cloud sliced into thin depth slabs along the
    # configured camera, zordered far to near so the clouds interleave with per-slab
    # occlusion.
    ax.computed_zorder = False  # type: ignore
    elev = np.deg2rad(cfg.plotting.view.elev)
    azim = np.deg2rad(cfg.plotting.view.azim)
    towards = np.array(
        [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)]
    )
    projections = [pca.transform(pts) for pts, _ in rescaled]
    depths = [proj @ towards for proj in projections]
    bins = np.linspace(
        min(d.min() for d in depths), max(d.max() for d in depths), _DEPTH_SLABS
    )
    artists = {}
    for i, proj in enumerate(projections):
        artists[i] = ax.scatter(
            proj[:, 0],
            proj[:, 1],
            proj[:, 2],
            facecolor="none",
            edgecolor=palette[i],
            marker=_MARKERS[i % len(_MARKERS)],
            label=rf"$\mathsf{{{alphabet.predicates[i].name}}}$",
            s=40,  # type: ignore
            alpha=0.85,
            linewidth=1.2,
            depthshade=False,
            zorder=10,
        )
    for i, (proj, (_, args)) in enumerate(zip(projections, rescaled, strict=True)):
        colors = _colors(args)
        slabs = np.digitize(depths[i], bins)
        for k in np.unique(slabs):
            mask = slabs == k
            # Per-marker rings sit at one level under every face: a ring survives only
            # where no face covers it, so uncrowded markers get an identity outline while
            # dense interiors keep a clean parameter gradient (a ring drawn on the marker
            # itself would dominate the visible sliver of every occluded marker).
            ax.scatter(
                proj[mask, 0],
                proj[mask, 1],
                proj[mask, 2],
                facecolor="none",
                edgecolor=palette[i],
                marker=_MARKERS[i % len(_MARKERS)],
                s=22,  # type: ignore
                linewidth=1.0,
                depthshade=False,
                zorder=15,
            )
            ax.scatter(
                proj[mask, 0],
                proj[mask, 1],
                proj[mask, 2],
                facecolor=colors[mask],
                edgecolor="none",
                marker=_MARKERS[i % len(_MARKERS)],
                s=22,  # type: ignore
                depthshade=False,
                zorder=20 + int(k),
            )
    # Zoom eats the dead margin mpl3d reserves around the cube.
    ax.set_box_aspect(None, zoom=1.1)  # type: ignore
    ax.view_init(elev=cfg.plotting.view.elev, azim=cfg.plotting.view.azim)  # type: ignore
    _label_axes(ax)
    if cfg.plotting.legend:
        # Legend rows in predicate order, whatever the paint order was.
        legend = ax.legend(handles=[artists[i] for i in sorted(artists)])
        for handle in legend.legend_handles:
            handle.set_facecolor("white")  # type: ignore
    return fig


def _plot_per_predicate(alphabet: Alphabet, predicate_points: list) -> plt.Figure:
    """One equal-aspect panel per predicate, PCA fit to that predicate alone, plus a scree panel."""
    ncols = len(predicate_points) + 1
    fig = plt.figure(figsize=(4 * ncols, 3.5))
    fig.subplots_adjust(wspace=0.35)
    spectra = []
    for i, (pts, args) in enumerate(predicate_points):
        name = alphabet.predicates[i].name
        pca = PCA().fit(pts)
        evr = pca.explained_variance_ratio_
        spectra.append((name, evr))
        logger.info(
            "%s PCA explained variance ratio: %s (top-3 sum %.2f)",
            name,
            evr[:3],
            evr[:3].sum(),
        )
        proj = pca.transform(pts)[:, :3]

        ax = _new_axes3d(fig, i + 1, ncols)
        colors = _colors(args)
        ax.scatter(
            proj[:, 0],
            proj[:, 1],
            proj[:, 2],
            c=colors,
            s=14,  # type: ignore
            alpha=0.8,
            linewidth=0.0,
        )
        spans = proj.max(axis=0) - proj.min(axis=0)
        # Floored so a near-1D cloud keeps a drawable box instead of collapsing onto its axes.
        aspect = np.maximum(spans / spans.max(), 0.05)
        ax.set_box_aspect(tuple(aspect), zoom=1.2)  # type: ignore
        # Where the floor engaged, pin the axis range to match it: autoscaling a noise-scale
        # span across the floored box would magnify micro-deviations into visible structure.
        for k, set_lim in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            if spans[k] < aspect[k] * spans.max():
                centre = (proj[:, k].max() + proj[:, k].min()) / 2
                half = aspect[k] * spans.max() / 2
                set_lim(centre - half, centre + half)
        title = rf"$\mathsf{{{name}}}$  (PR {_participation_ratio(evr):.1f})"
        if evr[0] > _SLAB_EVR and evr[1] < _NOISE_EVR:
            # Effectively a curve: only PC1 is worth labelling.
            ax.set_title(title, pad=6)
            ax.set_xlabel(f"PC1 ({evr[0]:.0%} Expl. Var.)", labelpad=28)
        elif evr[0] > _SLAB_EVR:
            # The slab is too thin for in-axes PC2/PC3 labels: lower the 3D axes and centre a
            # magnified, labelled PC2-PC3 inset in the freed space under the title.
            box = ax.get_position()
            drop = 0.26 * box.height
            ax.set_position((box.x0, box.y0 - drop, box.width, box.height))
            ax.set_title(title, pad=6, y=1 + drop / box.height)
            ax.set_xlabel(f"PC1 ({evr[0]:.0%} Expl. Var.)", labelpad=-2)
            width, height = 0.44 * box.width, 0.46 * box.height
            inset = fig.add_axes(
                (
                    box.x0 + (box.width - width) / 2,
                    box.y1 - height - 0.04 * box.height,
                    width,
                    height,
                )
            )
            inset.scatter(
                proj[:, 1], proj[:, 2], c=colors, s=10, alpha=0.8, linewidth=0.0
            )
            inset.set_aspect("equal")
            inset.set_xticks([])
            inset.set_yticks([])
            inset.set_xlabel(f"PC2 ({evr[1]:.0%} Expl. Var.)", fontsize=8, labelpad=2)
            inset.set_ylabel(f"PC3 ({evr[2]:.0%} Expl. Var.)", fontsize=8, labelpad=2)
            for spine in inset.spines.values():
                spine.set_linewidth(0.6)
        else:
            ax.set_title(title, pad=6)
            # PC3 stands further off its axis so the long labels clear each other at the
            # PC2-PC3 corner even on a z-flattened box.
            ax.set_xlabel(f"PC1 ({evr[0]:.0%} Expl. Var.)", labelpad=-10)
            ax.set_ylabel(f"PC2 ({evr[1]:.0%} Expl. Var.)", labelpad=-10)
            ax.set_zlabel(f"PC3 ({evr[2]:.0%} Expl. Var.)", labelpad=-4)  # type: ignore

    ax = cast(plt.Axes, fig.add_subplot(1, ncols, ncols))
    # A 3D panel's PC3 label extends past its box; shift the scree panel clear of it.
    box = ax.get_position()
    ax.set_position((box.x0 + 0.06, box.y0, box.width - 0.06, box.height))
    for name, evr in spectra:
        pcs = np.arange(1, min(_SCREE_PCS, len(evr)) + 1)
        ax.plot(
            pcs,
            evr[: len(pcs)],
            marker="o",
            markersize=4,
            label=rf"$\mathsf{{{name}}}$ (PR {_participation_ratio(evr):.1f})",
        )
    shown = np.concatenate([evr[:_SCREE_PCS] for _, evr in spectra])
    if shown.max() > 10.0 * shown.min():
        # Log only when the spectra span a decade; a flat spectrum gets unreadable log ticks.
        ax.set_yscale("log")
        # Headroom so the corner legend clears the leading PCs.
        ax.set_ylim(top=shown.max() * 3.0)
    ax.set_title("PCA Spectra", pad=6)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_xticks(range(1, _SCREE_PCS + 1))
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    # Compact rows in the upper-right corner, which decaying spectra leave clear.
    ax.legend(
        fontsize=7,
        frameon=False,
        loc="upper right",
        borderaxespad=0.3,
        handlelength=1.4,
        labelspacing=0.3,
    )
    return fig


@hydra.main(version_base="1.1", config_path="../../conf", config_name="visualize_pca")
def main(cfg: DictConfig):
    logger.info("JAX default backend: %s", jax.default_backend())
    key = jax.random.key(0)

    env, env_params = make_env(cfg)
    alphabet = env.alphabet
    num_draws = int(cfg.pca.num_draws)

    logger.info("Drawing %d parameter samples...", num_draws)
    sampler = _make_sampler(cfg, env, env_params)
    key, sample_key = jax.random.split(key)
    _, params = eqx.filter_vmap(sampler.sample)(jax.random.split(sample_key, num_draws))

    logger.info("Loading model...")
    wrapped = hydra.utils.call(
        cfg.alg.wrap_env, env, cfg, env, env_params, training=False
    )
    wrapped = VectorizeWrapper(TimeLimitWrapper(wrapped))
    key, model_key = jax.random.split(key)
    models, _ = load_batched_models(cfg, wrapped, env_params, key=model_key)

    model_params, static = eqx.partition(models, eqx.is_array)
    model_params = jax.tree.map(lambda x: x[cfg.eval.model_index], model_params)
    model = eqx.combine(model_params, static)

    embedding = getattr(model.backbone, "pred_inst_embedding", None)
    if embedding is None:
        raise ValueError(
            f"{type(model.backbone).__name__} has no predicate-instance embedding "
            f"(prop_emb_mode={getattr(model.backbone, 'prop_embedding_mode', None)!r}). "
            "This visualisation only means anything for parameter-driven proposition "
            "embeddings (`prop_emb_mode: pred_inst` or `discrete`)."
        )

    # (num_draws, num_propositions, emb)
    embeddings = np.asarray(eqx.filter_jit(eqx.filter_vmap(embedding))(params))
    predicate_points = _predicate_points(alphabet, embeddings, params)

    combined = _plot_combined(cfg, alphabet, predicate_points)
    per_predicate = _plot_per_predicate(alphabet, predicate_points)

    if cfg.plotting.save:
        stem = f"plots/pca_{cfg.env.name}_{cfg.run}_{cfg.model.backbone.prop_emb_label}"
        for fig, suffix in ((combined, "all"), (per_predicate, "per_predicate")):
            filename = f"{stem}_{suffix}.pdf"
            # Tight bboxes under-measure 3D axis labels, so hand them in explicitly.
            labels = [
                axis.label
                for a in fig.axes
                if hasattr(a, "zaxis")
                for axis in (a.xaxis, a.yaxis, a.zaxis)
            ]
            fig.savefig(
                filename,
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.1,
                bbox_extra_artists=labels or None,
            )
            logger.info("Plot saved to %s", filename)

    plt.show()


if __name__ == "__main__":
    main()
