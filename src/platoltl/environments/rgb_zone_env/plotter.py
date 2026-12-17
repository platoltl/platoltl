"""Plotting utilities for the RGB zone environment."""

import os

import matplotlib.axes as maxes
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba


class StaticColorAxisBBox(mpatches.FancyBboxPatch):
    def set_edgecolor(self, color):
        if hasattr(self, "_original_edgecolor"):
            return
        self._original_edgecolor = color
        self._set_edgecolor(color)  # type: ignore

    def set_linewidth(self, w):
        super().set_linewidth(1.5)


class FancyAxes(maxes.Axes):
    name = "fancy_box_axes"
    _edgecolor: str

    def __init__(self, *args, **kwargs):
        self._edgecolor = kwargs.pop("edgecolor", None)
        self._linewidth = kwargs.pop("linewidth", None)
        super().__init__(*args, **kwargs)

    def _gen_axes_patch(self):
        return StaticColorAxisBBox(
            (0, 0),
            1.0,
            1.0,
            boxstyle="round, rounding_size=0.06, pad=0",
            edgecolor=self._edgecolor,
            linewidth=5,
        )


def draw_circle(ax, center, color, radius=0.4):
    """Draws a circle on the given axes."""
    circ = plt.Circle(center, radius, fc=to_rgba(color, 0.8), ec=color)  # type: ignore
    ax.add_patch(circ)


def draw_zones(ax, zone_positions, zone_rgbs, radius):
    """Draws all zones on the given axes."""
    for center, rgb in zip(zone_positions, zone_rgbs, strict=False):
        draw_circle(ax, center, rgb, radius=radius)


def draw_path(
    ax, points, color, linewidth=2, markersize=5, style="solid", draw_markers=False
):
    """Draws a path on the given axes."""
    x = [point[0] for point in points]
    y = [point[1] for point in points]
    ax.plot(x, y, color=color, linestyle=style, marker=None, linewidth=linewidth)
    if draw_markers:
        for i in range(20, len(points), 20):
            ax.plot(x[i], y[i], marker="o", color=color, markersize=markersize)
        ax.plot(x[-1], y[-1], marker="o", color=color, markersize=markersize)


def draw_diamond(ax, center, color, size=0.18):
    """Draws a diamond marker on the given axes."""
    diamond_shape = plt.Polygon(  # type: ignore
        [
            (center[0], center[1] + size),
            (center[0] + size, center[1]),
            (center[0], center[1] - size),
            (center[0] - size, center[1]),
        ],
        color=color,
        zorder=10,
    )
    ax.add_patch(diamond_shape)


def draw_trajectories(
    zone_positions: list[list[tuple[float, float]]],
    zone_rgbs: list[list[tuple[float, float, float]]],
    paths: list[list[tuple[float, float]]],
    num_cols: int,
    num_rows: int,
    zone_radius: float,
    pred_inst_rgbs: list[list[tuple[float, float, float]]],
    save: bool = False,
):
    """Draws trajectories in a grid of subplots."""
    num_episodes = len(paths)
    if (
        len(zone_positions) != num_episodes
        or len(zone_positions) != num_episodes
        or (pred_inst_rgbs and len(pred_inst_rgbs) != num_episodes)
    ):
        raise ValueError(
            "Number of zone positions, rgbs, paths and pred_inst_rgbs must be the same"
        )
    if num_cols * num_rows < len(zone_positions):
        raise ValueError("Number of episodes exceeds the number of subplots")

    fig = plt.figure(figsize=(5 * num_cols, 6 * num_rows))
    for i, (zone_poss, path, rgbs) in enumerate(
        zip(zone_positions, paths, zone_rgbs, strict=True)
    ):
        ax = fig.add_subplot(
            num_rows,
            num_cols,
            i + 1,
            axes_class=FancyAxes,
            edgecolor="gray",
            linewidth=0.5,
        )
        setup_axis(ax)
        draw_zones(ax, zone_poss, rgbs, radius=zone_radius)
        if path:
            draw_diamond(ax, path[0], color="orange")
            draw_path(ax, path, color="green", linewidth=4)
        prop_rgbs = pred_inst_rgbs[i]
        legend_elements = [
            mpatches.Patch(facecolor=rgb, label=f"{j}")
            for j, rgb in enumerate(prop_rgbs)
        ]
        ax.legend(
            handles=legend_elements,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.11),
            ncol=len(prop_rgbs),
            frameon=False,
        )
    plt.tight_layout(pad=4)
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/trajectories_rgb_zone_env.png")
    plt.show()


def setup_axis(ax):
    """Sets up the appearance of the axes."""
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-3.3, 3.3)
    ax.set_aspect("equal")
    ax.grid(
        True, which="both", color="gray", linestyle="dashed", linewidth=1, alpha=0.5
    )
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    hide_ticks(ax.xaxis)
    hide_ticks(ax.yaxis)


def hide_ticks(axis):
    """Hides ticks and labels for an axis."""
    for tick in axis.get_major_ticks():
        tick.tick1line.set_visible(False)
        tick.tick2line.set_visible(False)
        tick.label1.set_visible(False)
        tick.label2.set_visible(False)
