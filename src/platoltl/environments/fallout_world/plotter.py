"""
Plotting utilities for FalloutWorld environment.
"""

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from platoltl.environments.rgb_zone_env.plotter import FancyAxes, draw_diamond


def draw_trajectories(  # noqa: PLR0913
    radiation_grids,
    paths,
    cells,
    thresholds,
    grid_size,
    num_cols,
    num_rows,
    path_color="green",
    save=False,
):
    """One panel per episode: the radiation field, the ``loc`` cells, and the path taken.

    ``cells`` and ``thresholds`` arrive already separated by predicate, one entry per episode --
    ``(n_loc, 2)`` integer cells and the whole ``(n_rad, 1)`` threshold slot. The environment reads
    them straight off ``pred_inst_params``, so the plot never re-derives which parameter column
    means what; that decoding was the one thing this module used to own and get to disagree about.
    """
    num_episodes = len(radiation_grids)
    if num_cols * num_rows < num_episodes:
        raise ValueError("Number of plots exceeds the number of subplots")

    fig = plt.figure(figsize=(5 * num_cols, 6 * num_rows))
    for i, (rad_grid, path, loc_coords, episode_thresholds) in enumerate(
        zip(radiation_grids, paths, cells, thresholds, strict=False)
    ):
        ax = fig.add_subplot(
            num_rows,
            num_cols,
            i + 1,
            axes_class=FancyAxes,
            edgecolor="gray",
            linewidth=0.5,
        )
        setup_axis(ax, grid_size)
        draw_radiation_and_hazards(ax, rad_grid, episode_thresholds, grid_size)
        draw_locations(ax, loc_coords)
        draw_path(ax, path, color=path_color)

    plt.tight_layout(pad=5.0, h_pad=5.0)
    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/trajectories_fallout_world.png")
    plt.show()


def setup_axis(ax, grid_size):
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(grid_size - 0.5, -0.5)
    ax.set_aspect("equal")

    ax.set_xticks(np.arange(-0.5, grid_size, 1))
    ax.set_yticks(np.arange(-0.5, grid_size, 1))
    ax.grid(True, color="gray", linestyle="-", linewidth=0.5, alpha=0.3)

    ax.tick_params(
        axis="both",
        which="both",
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False,
    )

    # Remove spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Add border like in ZoneEnv
    color = "gray"
    for spine in ax.spines.values():
        spine.set_color(color)
        spine.set_linewidth(0.5)

    # Set background color
    ax.set_facecolor((240 / 255, 240 / 255, 240 / 255))


def draw_radiation_and_hazards(ax, rad_grid, thresholds, grid_size):
    """Shade by radiation level, and hatch every cell some ``rad`` threshold calls hazardous.

    ``thresholds`` is the whole ``rad`` slot rather than one number, because how many radiation
    predicates exist is the alphabet's business. A cell is hatched when it clears the *lowest*
    threshold -- that is the hazard boundary of the most permissive one -- and each threshold's own
    level set is outlined, so several remain readable. At the shipped ``supply=1`` the hatch and the
    single contour coincide and this is the picture it has always drawn.
    """
    # The state carries the field as (G, G, 1); accept a bare (G, G) too.
    rad_grid = np.asarray(rad_grid).reshape(grid_size, grid_size)

    thresholds = np.atleast_1d(np.asarray(thresholds).reshape(-1))
    threshold = float(thresholds.min()) if thresholds.size else np.inf
    if thresholds.size:
        axis = np.arange(grid_size)
        ax.contour(
            *np.meshgrid(axis, axis),
            rad_grid,
            levels=np.unique(thresholds),
            colors="black",
            linewidths=1.2,
            zorder=6,
        )

    for r in range(grid_size):
        for c in range(grid_size):
            val = rad_grid[r, c]

            # Base color: Red with alpha = val
            color = (1.0, 0.0, 0.0, max(0.0, min(1.0, float(val))))

            # Cell background
            rect = mpatches.Rectangle(
                (c - 0.5, r - 0.5),
                1,
                1,
                facecolor=color,
                edgecolor=None,
                zorder=1,
            )
            ax.add_patch(rect)

            # Hazard hatching. `>=`, matching `compute_propositions`: the generator forces cells to
            # clear a threshold by a margin, so the boundary is never actually hit, but a plot that
            # disagreed with the labeller about which side is hazardous would be worse than useless.
            if val >= threshold:
                hatch_rect = mpatches.Rectangle(
                    (c - 0.5, r - 0.5),
                    1,
                    1,
                    facecolor="none",
                    edgecolor=(0.2, 0.2, 0.2, 0.6),  # Dark grey lines
                    hatch="///",
                    linewidth=0,
                    zorder=2,
                )
                ax.add_patch(hatch_rect)

            # Grid border for cell
            border = mpatches.Rectangle(
                (c - 0.5, r - 0.5),
                1,
                1,
                fill=False,
                edgecolor=(0.8, 0.8, 0.8),
                linewidth=0.5,
                zorder=5,
            )
            ax.add_patch(border)


def draw_locations(ax, loc_coords):
    """Label each ``loc`` cell by its instance index, matching the renderer's labels."""
    for i, (r, c) in enumerate(loc_coords):
        ax.text(
            c,
            r,
            str(i),
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="black",
            zorder=10,
        )


def draw_path(ax, path, linewidth=3, color=(0, 1, 0, 0.3)):
    if not path:
        return

    path = np.array(path)
    xs = path[:, 1]
    ys = path[:, 0]

    # Start
    draw_diamond(ax, (xs[0], ys[0]), "orange", size=0.2)

    # Drawing line segments
    for i in range(len(path) - 1):
        p1 = path[i]
        p2 = path[i + 1]
        y1, x1 = p1
        y2, x2 = p2

        # Simple line drawing since no wrapping
        if abs(x2 - x1) + abs(y2 - y1) > 1:
            continue  # Skip invalid moves (i.e. resets on failure)
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, zorder=8)
