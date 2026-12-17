import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from matplotlib.colors import is_color_like

from platoltl.utils.stats import (
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    N_RESAMPLES,
    bootstrap_ci,
)

#: seaborn's `errorbar` spec matching `bootstrap_ci`, for use as
#: ``sns.lineplot(..., **SEABORN_ERRORBAR)``. seaborn's own bootstrap is percentile
#: rather than BCa and unseeded by default; the two agree closely (both are quantiles of
#: the same bootstrap distribution) and pinning the seed makes bands reproducible.
SEABORN_ERRORBAR = {
    "errorbar": ("ci", int(CONFIDENCE_LEVEL * 100)),
    "n_boot": N_RESAMPLES,
    "seed": BOOTSTRAP_SEED,
}

# Camera-ready styling is keyed by METHOD (proposition-embedding mode, with the plato
# shaping variants split out by run-name markers -- see _plato_variant). Dict order is
# the column order of scripts/eval/tables.py.
METHOD_LABELS = {
    "discrete": "Discretize",
    "naive": "Concatenate",
    "siams": "SIAMS",
    "plato": "Plato",
    "shared_mlp": "Shared MLP",
    "plato_rm_pbrs": "Plato + Automaton-Based PBRS",
    "plato_shaped_nogate": "Plato + P$^2$BRS (No Persistence Gating)",
    "plato_shaped_nocal": "Plato + P$^2$BRS (No Adaptive Calibration)",
    "plato_shaped": "Plato + P$^2$BRS",
    "plato_shaped_learned": "Plato + P$^2$BRS (Learned Metrics)",
    "plato_shaped_smooth": "Plato + P$^2$BRS + Smooth Combinators",
}

METHOD_PALETTE = {
    "Discretize": "C3",
    "Concatenate": "C2",
    "SIAMS": "C4",
    "Plato": "C0",
    "Shared MLP": "C5",
    "Plato + Automaton-Based PBRS": "C7",
    "Plato + P$^2$BRS (No Persistence Gating)": "C8",
    "Plato + P$^2$BRS (No Adaptive Calibration)": "C6",
    "Plato + P$^2$BRS": "C1",
    "Plato + P$^2$BRS (Learned Metrics)": "#00897b",
    "Plato + P$^2$BRS + Smooth Combinators": "C9",
}

# Display name for `plato_shaped` on a plot that also shows `plato_shaped_learned`.
GEOMETRIC_METRICS_LABEL = "Plato + P$^2$BRS (Geometric Metrics)"

METHOD_DASHES = {
    "Discretize": (3, 1, 1, 1),
    "Concatenate": (2, 2),
    "SIAMS": (4, 1),
    "Plato": (),
    "Shared MLP": (7, 2),
    "Plato + Automaton-Based PBRS": (1, 1, 3, 1),
    "Plato + P$^2$BRS (No Persistence Gating)": (2, 1),
    "Plato + P$^2$BRS (No Adaptive Calibration)": (4, 1, 1, 1),
    "Plato + P$^2$BRS": (1, 1),
    "Plato + P$^2$BRS (Learned Metrics)": (3, 1),
    "Plato + P$^2$BRS + Smooth Combinators": (5, 2),
}

MIN_RUN_SPEC_PARTS = 4
# A bare run spec has 6 parts: ENV/CURRICULUM/ALG/EMBEDDING_MODE/RL_ALG/RUN_NAME.
# When 7 parts are provided, the trailing component is treated as a FORMULAS tag.
RUN_SPEC_WITH_FORMULAS_PARTS = 7

RUN_ARGS_HELP = (
    "A sequence of run specs in the form "
    "ENV/CURRICULUM/ALG/EMBEDDING_MODE/RL_ALG/RUN_NAME[/FORMULAS], "
    "each optionally followed by a color. The optional FORMULAS suffix selects "
    "which formula-set eval CSV/NPZ to load (e.g. .../tmp/reach_avoid_in_dist blue)."
)


class RunInfo(NamedTuple):
    run_spec: str  # Path to the run directory (no formulas suffix).
    display_name: str
    method_label: str | None  # Key into METHOD_PALETTE/METHOD_DASHES.
    formulas: str | None  # Formula-set tag, if specified in the input spec.


class ParsedRunArgs(NamedTuple):
    run_infos: list[RunInfo]
    palette: dict[str, str]


def _plato_variant(run_name: str) -> str:
    """METHOD_LABELS key for a plato-embedding run, read off ablation markers in the
    run name. Markers are checked most-specific-first; a bare name is unshaped plato."""
    if "rm_pbrs" in run_name:
        return "plato_rm_pbrs"
    if "nogate" in run_name:
        return "plato_shaped_nogate"
    if "nocal" in run_name:
        return "plato_shaped_nocal"
    if "smooth" in run_name:
        return "plato_shaped_smooth"
    if "learned" in run_name:
        return "plato_shaped_learned"
    if "shaped" in run_name:
        return "plato_shaped"
    return "plato"


def parse_run_info(run_spec: str, camera_ready: bool = False) -> RunInfo:
    parts = Path(run_spec).parts
    if parts and parts[0] == "runs":
        parts = parts[1:]

    if len(parts) < MIN_RUN_SPEC_PARTS:
        return RunInfo(run_spec, Path(run_spec).name, None, None)

    # Optional trailing FORMULAS tag: if there are more parts than a base run spec,
    # the last part names the formula set.
    formulas: str | None = None
    if len(parts) >= RUN_SPEC_WITH_FORMULAS_PARTS:
        formulas = parts[-1]
        parts = parts[:-1]
        # Trim the trailing /FORMULAS off the stored run_spec so build_run_file_path
        # still resolves to the run directory.
        run_spec_path = Path(run_spec)
        run_spec = str(run_spec_path.parent)

    if len(parts) < MIN_RUN_SPEC_PARTS:
        return RunInfo(run_spec, Path(run_spec).name, None, formulas)

    # The trailing five parts are <curriculum>/<algorithm>/<embedding_mode>/<rl_alg>/<run_name>,
    # indexed from the end so a leading <env> (or a longer prefix) does not shift them.
    embedding_mode = parts[-3].lower()
    run_name = parts[-1].lower()

    method = _plato_variant(run_name) if embedding_mode == "plato" else embedding_mode
    method_label = METHOD_LABELS.get(method)

    if not camera_ready:
        base_name = "/".join(parts)
        display_name = f"{base_name}/{formulas}" if formulas else base_name
        return RunInfo(run_spec, display_name, method_label, formulas)

    display_name = method_label if method_label is not None else parts[-3]

    return RunInfo(run_spec, display_name, method_label, formulas)


def get_env_name(run_spec: str) -> str | None:
    parts = Path(run_spec).parts
    if parts and parts[0] == "runs":
        parts = parts[1:]
    if len(parts) < MIN_RUN_SPEC_PARTS:
        return None
    return parts[0]


def build_run_file_path(run_spec: str, filename: str) -> Path:
    run_path = Path(run_spec)
    if run_path.parts and run_path.parts[0] == "runs":
        return run_path / filename
    return Path("runs") / run_path / filename


def build_camera_ready_styles(
    run_infos: list[RunInfo], palette: dict[str, str]
) -> tuple[dict[str, str], dict[str, tuple[int, ...]]]:
    styled_palette = dict(palette)
    dashes: dict[str, tuple[int, ...]] = {}

    for run_info in run_infos:
        if run_info.method_label is None:
            continue

        if run_info.display_name not in styled_palette:
            base_color = METHOD_PALETTE.get(run_info.method_label)
            if base_color is not None:
                styled_palette[run_info.display_name] = base_color

        dash_pattern = METHOD_DASHES.get(run_info.method_label)
        if dash_pattern is not None:
            dashes[run_info.display_name] = dash_pattern

    return styled_palette, dashes


def add_common_plot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--title",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add a title with the environment name to the plot.",
    )
    parser.add_argument(
        "--camera-ready",
        action="store_true",
        default=False,
        help="Apply algorithm-matched colors and dash patterns.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        default=False,
        help="Save the plot to a PDF under plots/.",
    )
    parser.add_argument(
        "--small",
        action="store_true",
        default=False,
        help="Use a smaller figure size (for paper layouts).",
    )
    parser.add_argument(
        "--no-legend",
        action="store_true",
        default=False,
        help="Hide the legend.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        default=False,
        help="Do not open an interactive plot window (pairs with --save/--csv "
        "for headless generation).",
    )
    parser.add_argument(
        "--max-timesteps",
        type=float,
        default=None,
        help="Clip data at this number of timesteps.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        default=False,
        help="Also write a long-format CSV of the plotted data (one file per "
        "plot script, all runs and subplots combined) under plots/.",
    )
    parser.add_argument(
        "--csv-points",
        type=int,
        default=50,
        help="Number of evenly-spaced timestep bins per curve in the CSV export.",
    )


def parse_plot_run_args(
    run_args: list[str], camera_ready: bool = False
) -> ParsedRunArgs:
    run_infos: list[RunInfo] = []
    palette: dict[str, str] = {}

    i = 0
    while i < len(run_args):
        arg = run_args[i]
        run_info = parse_run_info(arg, camera_ready=camera_ready)
        run_infos.append(run_info)
        i += 1

        if i < len(run_args) and is_color_like(run_args[i]):
            palette[run_info.display_name] = run_args[i]
            i += 1

    labels = {info.method_label for info in run_infos}
    if camera_ready and METHOD_LABELS["plato_shaped_learned"] in labels:
        geometric = METHOD_LABELS["plato_shaped"]
        run_infos = [
            info._replace(display_name=GEOMETRIC_METRICS_LABEL)
            if info.display_name == geometric
            else info
            for info in run_infos
        ]
        if geometric in palette:
            palette[GEOMETRIC_METRICS_LABEL] = palette.pop(geometric)

    return ParsedRunArgs(run_infos=run_infos, palette=palette)


def expand_fig_for_legend(fig, n_entries: int) -> float:
    """Expand figure height to fit n_entries vertical legend entries below the axes.

    Returns the bottom fraction to pass as rect[1] in tight_layout.
    """
    per_entry_height = 0.35
    extra = n_entries * per_entry_height
    w, h = fig.get_size_inches()
    fig.set_size_inches(w, h + extra)
    return extra / (h + extra)


def frame_legend_rows(fig, legends) -> None:
    """Draw one legend-style frame around the union of several frameless legends.

    For a ragged multi-column legend rendered as one centred `fig.legend` per row, the
    shared frame makes the rows read as a single legend box. Call after the legends are
    placed; requires a draw to realise their extents.
    """
    import matplotlib as mpl
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    bbox = Bbox.union([leg.get_window_extent() for leg in legends]).transformed(
        fig.transFigure.inverted()
    )
    facecolor = mpl.rcParams["legend.facecolor"]
    if facecolor == "inherit":
        facecolor = mpl.rcParams["axes.facecolor"]
    edgecolor = mpl.rcParams["legend.edgecolor"]
    if edgecolor == "inherit":
        edgecolor = mpl.rcParams["axes.edgecolor"]
    style = "round,pad=0.004" if mpl.rcParams["legend.fancybox"] else "square,pad=0.004"
    frame = FancyBboxPatch(
        (bbox.x0, bbox.y0),
        bbox.width,
        bbox.height,
        boxstyle=style,
        transform=fig.transFigure,
        facecolor=facecolor,
        edgecolor=edgecolor,
        alpha=mpl.rcParams["legend.framealpha"],
        zorder=4,  # below the legends (Legend.zorder is 5)
    )
    fig.add_artist(frame)


def smooth(row, radius):
    """
    Computes the moving average over the given row of data. Returns an array of the same shape as the original row.
    """
    # `same`-mode convolution returns max(len(row), kernel) elements, so a kernel wider
    # than the row would change the output length; clamp it to keep the shape contract.
    y = np.ones(min(radius, len(row)))
    z = np.ones(len(row))
    return np.convolve(row, y, "same") / np.convolve(z, y, "same")


def aggregate_for_csv(
    df: pd.DataFrame,
    value_col: str,
    metric_name: str,
    num_points: int = 50,
) -> pd.DataFrame:
    """Downsample a per-seed metric into long-format rows for CSV export.

    Input `df` must have columns: ``timestep``, ``seed``, ``name``, ``value_col``.
    Returns a DataFrame with columns: ``timestep, run, metric, mean, lo, hi, n_seeds``
    where ``lo/hi`` is a 95% BCa bootstrap CI over seeds within each timestep bin — the
    same interval the plotted band shows, so the exported CSV and the figure agree.
    """
    cols = ["timestep", "seed", "name", value_col]
    sub = df[[c for c in cols if c in df.columns]].dropna(subset=[value_col])
    if sub.empty:
        return pd.DataFrame(
            columns=["timestep", "run", "metric", "mean", "lo", "hi", "n_seeds"]
        )

    tmin = float(sub["timestep"].min())
    tmax = float(sub["timestep"].max())
    if tmax <= tmin:
        bin_edges = np.array([tmin - 0.5, tmin + 0.5])
        n_bins = 1
    else:
        n_bins = max(1, int(num_points))
        bin_edges = np.linspace(tmin, tmax, n_bins + 1)

    sub = sub.copy()
    raw_idx = np.digitize(sub["timestep"].to_numpy(), bin_edges) - 1
    sub["bin"] = np.clip(raw_idx, 0, n_bins - 1)

    per_seed = sub.groupby(["name", "seed", "bin"])[value_col].mean().reset_index()

    def _summarize(values: pd.Series) -> pd.Series:
        ci = bootstrap_ci(values.to_numpy())
        return pd.Series(
            {"mean": ci.mean, "lo": ci.lo, "hi": ci.hi, "count": ci.n},
        )

    agg = (
        per_seed.groupby(["name", "bin"])[value_col].apply(_summarize).unstack()
    ).reset_index()
    # A single seed yields no interval; collapse the band to the mean rather than
    # exporting NaNs that would break downstream plotting.
    agg["lo"] = agg["lo"].fillna(agg["mean"])
    agg["hi"] = agg["hi"].fillna(agg["mean"])

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    agg["timestep"] = bin_centers[agg["bin"].astype(int)]

    agg = agg.rename(columns={"name": "run", "count": "n_seeds"})
    agg["metric"] = metric_name
    return agg[["timestep", "run", "metric", "mean", "lo", "hi", "n_seeds"]]


def write_csv_export(parts: list[pd.DataFrame], output_path: str | Path) -> None:
    """Concatenate per-subplot DataFrames and write the combined CSV."""
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        print(f"Warning: no data to write to {output_path}")
        return
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.sort_values(["metric", "run", "timestep"]).reset_index(
        drop=True
    )
    combined.to_csv(output_path, index=False, float_format="%.6g")
    print(f"Saved CSV to {output_path}")
