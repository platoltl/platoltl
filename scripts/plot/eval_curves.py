import argparse
import math
import os
from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec

from platoltl.utils.plot_utils import (
    RUN_ARGS_HELP,
    SEABORN_ERRORBAR,
    add_common_plot_args,
    aggregate_for_csv,
    build_camera_ready_styles,
    build_run_file_path,
    expand_fig_for_legend,
    frame_legend_rows,
    get_env_name,
    parse_plot_run_args,
    smooth,
    write_csv_export,
)

sns.set_theme(style="darkgrid")


def parse_formulas_spec(spec: str) -> list[tuple[str, float]]:
    """Parse a ``tag[:weight],tag[:weight],...`` formula-set spec into (tag, weight)
    pairs. Weight defaults to 1; for pooled per-formula means, set each weight to the
    set's formula count."""
    out = []
    for item in spec.split(","):
        tag, _, weight = item.partition(":")
        out.append((tag, float(weight) if weight else 1.0))
    return out


def load_df(
    run_spec: str, formulas: list[tuple[str, float]], display_name: str
) -> pd.DataFrame:
    """Load a run's checkpoint-eval CSVs, combining multiple formula sets into a
    weighted mean per (seed, timestep). Any missing set empties the whole run."""
    frames = []
    for tag, weight in formulas:
        path = build_run_file_path(run_spec, f"eval_results_checkpoints__{tag}.csv")
        try:
            frame = pd.read_csv(path)
        except FileNotFoundError:
            print(f"Warning: Could not find log file at {path}")
            return pd.DataFrame()
        if frame.empty:
            return pd.DataFrame()
        frame["__weight"] = weight
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)

    if len(frames) > 1:
        value_cols = [
            c
            for c in df.columns
            if c not in ("seed", "timestep", "greedy", "__weight")
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        for col in value_cols:
            df[col] = df[col] * df["__weight"]
        df = df.groupby(["seed", "timestep"], as_index=False)[
            value_cols + ["__weight"]
        ].sum()
        for col in value_cols:
            df[col] = df[col] / df["__weight"]

    df = df.sort_values(by=["seed", "timestep"])
    df["smooth_sr"] = df.groupby("seed")["metric"].transform(
        lambda x: smooth(x, radius=5)
    )
    df["smooth_length"] = df.groupby("seed")["length"].transform(
        lambda x: smooth(x, radius=5)
    )
    for col, smooth_col in [
        ("crash_rate", "smooth_crash_rate"),
        ("violation_rate", "smooth_violation_rate"),
        ("timeout_rate", "smooth_timeout_rate"),
        ("success_length", "smooth_success_length"),
    ]:
        if col in df.columns:
            df[smooth_col] = df.groupby("seed")[col].transform(
                lambda x: smooth(x, radius=5)
            )
    df["name"] = display_name
    return df


def _scaled_x_ticks(ax, x_max: float) -> int:
    """Six fixed x ticks labelled in units of 10^exp, exp such that the axis top
    has a one-digit mantissa. Returns exp; the caller folds the unit into the x
    label (an offset text would collide with it)."""
    exp = math.floor(math.log10(x_max))
    unit = 10.0**exp
    x_top = math.floor(x_max / unit * 10) / 10 * unit
    ticks = [x_top * i / 5 for i in range(6)]
    fmt = "{:.1f}" if x_top / 5 < unit else "{:g}"
    ax.set_xticks(ticks, labels=[fmt.format(t / unit) for t in ticks])
    return exp


def _nice_ceil(x: float) -> float:
    """Round up to the nearest 1/1.5/2/2.5/3/4/5/7.5 x 10^k."""
    exp = math.floor(math.log10(x))
    mantissa = x / 10**exp
    for cand in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0):
        if cand >= mantissa - 1e-9:
            return cand * 10**exp
    raise AssertionError


def plot_grid(
    run_infos, dfs, panel_specs, palette, dashes, args, legend: bool, columns=None
):
    """One combined figure: a column per env, a row per panel, env titles on the top
    row, y labels on the leftmost column only, and a single horizontal legend centred
    in the gap between the first two rows. `columns`, if given, names each run's
    column (and title) in place of its env."""
    env_order: list[str] = []
    env_frames: dict[str, list[pd.DataFrame]] = {}
    if columns is None:
        columns = [get_env_name(info.run_spec) or info.run_spec for info in run_infos]
    for env, run_df in zip(columns, dfs, strict=True):
        if env not in env_frames:
            env_order.append(env)
            env_frames[env] = []
        if not run_df.empty:
            env_frames[env].append(run_df)
    env_dfs = {
        env: pd.concat(frames, ignore_index=True)
        for env, frames in env_frames.items()
        if frames
    }
    env_order = [env for env in env_order if env in env_dfs]

    n_rows = len(panel_specs)
    n_cols = len(env_order)
    row_w = 7.75 / 2 * args.panel_scale
    row_h = 2.4 * args.panel_scale * args.panel_height_scale
    # sharey="row" gives every env column one y axis per row (tick numbers only
    # on the leftmost column); tick layouts are fixed after all columns plot.
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(row_w * n_cols, row_h * n_rows),
        sharex="col",
        sharey="row",
        squeeze=False,
    )

    csv_parts: list = []
    col_exps: list[int] = []
    for col_idx, env in enumerate(env_order):
        env_df = env_dfs[env]
        if args.max_timesteps is not None:
            env_df = env_df[env_df["timestep"] <= args.max_timesteps]
        for row_idx, (value_col, ylabel, metric_name) in enumerate(panel_specs):
            ax = axes[row_idx][col_idx]
            if value_col not in env_df.columns:
                print(
                    f"Warning: {metric_name} not in data for {env} "
                    "(re-run compute_eval_curves to add it)."
                )
                continue
            sns.lineplot(
                data=env_df,
                x="timestep",
                y=value_col,
                hue="name",
                style="name",
                markers=False,
                dashes=dashes,
                ax=ax,
                legend=row_idx == 0 and col_idx == 0,
                palette=palette if palette else None,
                **SEABORN_ERRORBAR,
            )
            ax.set_ylabel(ylabel if col_idx == 0 else "")
            ax.set_xlabel("")
            # Tight x limits: span the data exactly, keeping the last point even
            # when it overshoots a round budget.
            x_max = env_df["timestep"].max()
            ax.set_xlim(env_df["timestep"].min(), x_max)
            if row_idx == n_rows - 1:
                col_exps.append(_scaled_x_ticks(ax, x_max))
            if row_idx == 0:
                ax.set_title(env)
            if args.csv:
                csv_parts.append(
                    aggregate_for_csv(
                        env_df, value_col, f"{env}/{metric_name}", args.csv_points
                    )
                )

    # Y ticks are set once per row after every column has plotted, so the shared
    # axis has already autoscaled to the row-wide data (e.g. the length row
    # closes on the env with the largest episode cap).
    for row_idx, (value_col, _, _) in enumerate(panel_specs):
        ax = axes[row_idx][0]
        if value_col == "smooth_sr":
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            # Slight undershoot so curves flat at 0 stay visible.
            ax.set_ylim(-0.02, 1.0)
        elif "length" in value_col:
            # Four ticks from 0 at a nice step, or five when that top hugs
            # the drawn data tighter (auto top / 1.05 backs out the axes
            # margin) — e.g. a 2000-step episode cap closes at 2000, not 2250.
            data_top = ax.get_ylim()[1] / 1.05
            n_int, step = min(
                ((n, _nice_ceil(data_top / n)) for n in (3, 4)),
                key=lambda c: (c[0] * c[1] - data_top, c[0]),
            )
            ax.set_yticks([i * step for i in range(n_int + 1)])
            ax.set_ylim(0.0, n_int * step)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if axes[0][0].get_legend() is not None:
        axes[0][0].get_legend().remove()

    plt.tight_layout()
    if legend and handles:
        if n_rows > 1:
            # Widen the row gap and centre a one-row legend in it.
            fig.subplots_adjust(hspace=0.4)
            top_row_bottom = min(ax.get_position().y0 for ax in axes[0])
            second_row_top = max(ax.get_position().y1 for ax in axes[1])
            anchor_y = (top_row_bottom + second_row_top) / 2
            fig.legend(
                handles,
                labels,
                loc="center",
                bbox_to_anchor=(0.5, anchor_y),
                ncol=len(labels),
            )
        else:
            bottom = expand_fig_for_legend(fig, 1)
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.0),
                ncol=len(labels),
            )
            plt.tight_layout(rect=[0, bottom, 1, 1])

    if col_exps and len(set(col_exps)) == 1:
        # All columns share a tick unit: one x label centred under the bottom
        # row, placed just below the lowest tick label.
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        tick_bottom = min(
            inv.transform(lbl.get_window_extent())[0][1]
            for ax in axes[-1]
            for lbl in ax.get_xticklabels()
        )
        x0 = min(ax.get_position().x0 for ax in axes[-1])
        x1 = max(ax.get_position().x1 for ax in axes[-1])
        fig.supxlabel(
            f"Num. Env. Interactions ($\\times 10^{{{col_exps[0]}}}$)",
            x=(x0 + x1) / 2,
            y=tick_bottom - 0.02,
            va="top",
            fontsize=plt.rcParams["axes.labelsize"],
        )
    else:
        for ax, exp in zip(axes[-1], col_exps, strict=True):
            ax.set_xlabel(f"Num. Env. Interactions ($\\times 10^{{{exp}}}$)")

    if args.save:
        os.makedirs(Path(args.out).parent, exist_ok=True)
        plt.savefig(args.out, bbox_inches="tight")
        print(f"Saved plot to {args.out}")

    if args.csv:
        os.makedirs("plots", exist_ok=True)
        write_csv_export(csv_parts, "plots/eval.csv")

    if not args.no_show:
        plt.show()


def main():  # noqa: PLR0912, PLR0915
    parser = argparse.ArgumentParser(
        description="Plot evaluation curves from log files."
    )
    parser.add_argument(
        "run_args",
        nargs="+",
        help=RUN_ARGS_HELP,
    )
    add_common_plot_args(parser)
    parser.add_argument(
        "--success-rate",
        action="store_true",
        default=False,
        help="Plot success rate (default: all plots).",
    )
    parser.add_argument(
        "--avg-episode-length",
        action="store_true",
        default=False,
        help="Plot average episode length (default: all plots).",
    )
    parser.add_argument(
        "--crash-rate",
        action="store_true",
        default=False,
        help="Plot crash rate.",
    )
    parser.add_argument(
        "--violation-rate",
        action="store_true",
        default=False,
        help="Plot violation rate.",
    )
    parser.add_argument(
        "--timeout-rate",
        action="store_true",
        default=False,
        help="Plot timeout rate.",
    )
    parser.add_argument(
        "--success-length",
        action="store_true",
        default=False,
        help="Plot average episode length on successful episodes only.",
    )
    parser.add_argument(
        "--one-third",
        action="store_true",
        default=False,
        help="Size each subplot to 1/3 of the full plot_training_curves width (4x3 inches), "
        "with the legend inside the plot. Overrides --small.",
    )
    parser.add_argument(
        "--stacked",
        action="store_true",
        default=False,
        help="Stack the selected panels vertically at the --small panel size, for "
        "several env sub-figures placed side-by-side on one page. Overrides --small "
        "and --one-third.",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        default=False,
        help="One combined figure: a column per env (runs grouped by the env part of "
        "their specs, columns in first-appearance order), a row per selected panel at "
        "the --small panel size, env titles on the top row, y labels on the leftmost "
        "column only, and a single horizontal legend between the first two rows. "
        "Overrides the other layout options.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="plots/eval.pdf",
        help="Output path for --save.",
    )
    parser.add_argument(
        "--panel-scale",
        type=float,
        default=1.0,
        help="Multiply panel dimensions by this factor with font sizes fixed: a figure "
        "rendered wider scales down further on the page, so its text lands smaller "
        "relative to the panels (e.g. 2.0 makes a two-panel row match the on-page text "
        "size of a four-column grid).",
    )
    parser.add_argument(
        "--panel-height-scale",
        type=float,
        default=1.0,
        help="Additional multiplier on panel height only (on top of --panel-scale), "
        "for squatter or taller panels at fixed width.",
    )
    parser.add_argument(
        "--sr-top",
        type=float,
        default=None,
        help="Cap the success-rate y-axis at this value instead of forcing a 0..1 "
        "axis (for figures whose SR stays low). Non-grid layouts only.",
    )
    parser.add_argument(
        "--legend-cols",
        type=int,
        default=None,
        help="Place the legend horizontally below the panels with this many columns "
        "instead of inside an axes (for many or long labels).",
    )
    parser.add_argument(
        "--formulas",
        type=str,
        default="finite",
        help="Default formula-set spec for run specs that do not include a FORMULAS "
        "suffix: tag[:weight],tag[:weight],... Each tag loads "
        "eval_results_checkpoints__<tag>.csv; multiple sets are combined into a "
        "weighted mean per seed and checkpoint (weight a set by its formula count "
        "for a pooled per-formula mean).",
    )
    args = parser.parse_args()

    parsed_args = parse_plot_run_args(args.run_args, camera_ready=args.camera_ready)
    run_infos = parsed_args.run_infos
    palette = parsed_args.palette
    max_timesteps = args.max_timesteps
    camera_ready = args.camera_ready
    save = args.save
    small = args.small
    one_third = args.one_third
    stacked = args.stacked
    legend = not args.no_legend

    show_sr = args.success_rate
    show_length = args.avg_episode_length
    show_crash = args.crash_rate
    show_violation = args.violation_rate
    show_timeout = args.timeout_rate
    show_success_length = args.success_length
    panels = [
        show_sr,
        show_length,
        show_crash,
        show_violation,
        show_timeout,
        show_success_length,
    ]
    if not any(panels):
        show_sr = show_length = True
        panels[0] = panels[1] = True
    n_plots = sum(panels)

    dfs = [
        load_df(
            run_info.run_spec,
            parse_formulas_spec(run_info.formulas or args.formulas),
            run_info.display_name,
        )
        for run_info in run_infos
    ]

    if not any(not df.empty for df in dfs):
        raise ValueError(
            f"No data to plot for runs: {[run_info.run_spec for run_info in run_infos]}"
        )

    df = pd.concat(dfs, ignore_index=True)

    dashes = None
    if camera_ready:
        palette, dashes = build_camera_ready_styles(run_infos, palette)

    if args.grid:
        panel_specs = []
        if show_sr:
            panel_specs.append(("smooth_sr", "Success Rate", "success_rate"))
        if show_crash:
            panel_specs.append(("smooth_crash_rate", "Crash Rate", "crash_rate"))
        if show_violation:
            panel_specs.append(
                ("smooth_violation_rate", "Violation Rate", "violation_rate")
            )
        if show_timeout:
            panel_specs.append(("smooth_timeout_rate", "Timeout Rate", "timeout_rate"))
        if show_length:
            panel_specs.append(
                ("smooth_length", "Avg. Episode Length", "avg_episode_length")
            )
        if show_success_length:
            panel_specs.append(
                (
                    "smooth_success_length",
                    "Avg. Episode Length (Success)",
                    "success_length",
                )
            )
        plot_grid(run_infos, dfs, panel_specs, palette, dashes, args, legend)
        return

    if max_timesteps is not None:
        df = df[df["timestep"] <= max_timesteps]

    # The bespoke 3-over-2 layout has five axes; any other panel set falls through to the generic
    # single row, which sizes itself from `n_plots`.
    all_five = (
        show_sr
        and show_violation
        and show_timeout
        and show_length
        and show_success_length
        and not show_crash
        and not stacked
    )
    row_w = 5.1 if one_third and not stacked else (7.75 / 2 if small or stacked else 6)
    row_h = 2.4 if (one_third or small or stacked) else 3
    row_w *= args.panel_scale
    row_h *= args.panel_scale * args.panel_height_scale
    if all_five:
        fig = plt.figure(figsize=(row_w * 3, row_h * 2))
        gs = GridSpec(2, 6, figure=fig)
        axes_arr = [
            fig.add_subplot(gs[0, 0:2]),
            fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 1:3]),
            fig.add_subplot(gs[1, 3:5]),
        ]
    elif stacked:
        fig, axes_grid = plt.subplots(
            n_plots, 1, figsize=(row_w, row_h * n_plots), squeeze=False, sharex=True
        )
        axes_arr = [row[0] for row in axes_grid]
    else:
        fig, axes_arr = plt.subplots(
            1, n_plots, figsize=(row_w * n_plots, row_h), squeeze=False
        )
        axes_arr = list(axes_arr[0])

    if args.title:
        env_name = get_env_name(run_infos[0].run_spec)
        if env_name is not None:
            fig.suptitle(env_name)

    ax_idx = 0
    legend_ax = axes_arr[-1]
    csv_parts: list = []

    if show_sr:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        sns.lineplot(
            data=df,
            x="timestep",
            y="smooth_sr",
            hue="name",
            style="name",
            markers=False,
            dashes=dashes,
            ax=ax,
            legend=legend and ax is legend_ax,
            palette=palette if palette else None,
            **SEABORN_ERRORBAR,
        )
        ax.set_xlabel("Num. Env. Interactions")
        ax.set_ylabel("Success Rate")
        if args.sr_top is not None:
            ax.set_ylim(top=args.sr_top)
        elif stacked:
            # Fixed ticks so side-by-side env sub-figures share one SR axis style.
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        else:
            yticks = ax.get_yticks()
            yticks = sorted(set([0.0, 1.0] + [t for t in yticks if 0.0 < t < 1.0]))
            ax.set_yticks(yticks)
        if args.csv:
            csv_parts.append(
                aggregate_for_csv(df, "smooth_sr", "success_rate", args.csv_points)
            )

    if show_crash:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        if "smooth_crash_rate" not in df.columns:
            print(
                "Warning: crash_rate not in data (re-run compute_eval_curves to add it)."
            )
        else:
            sns.lineplot(
                data=df,
                x="timestep",
                y="smooth_crash_rate",
                hue="name",
                style="name",
                markers=False,
                dashes=dashes,
                ax=ax,
                legend=legend and ax is legend_ax,
                palette=palette if palette else None,
                **SEABORN_ERRORBAR,
            )
            ax.set_xlabel("Num. Env. Interactions")
            ax.set_ylabel("Crash Rate")
            if args.csv:
                csv_parts.append(
                    aggregate_for_csv(
                        df, "smooth_crash_rate", "crash_rate", args.csv_points
                    )
                )

    if show_violation:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        if "smooth_violation_rate" not in df.columns:
            print(
                "Warning: violation_rate not in data (re-run compute_eval_curves to add it)."
            )
        else:
            sns.lineplot(
                data=df,
                x="timestep",
                y="smooth_violation_rate",
                hue="name",
                style="name",
                markers=False,
                dashes=dashes,
                ax=ax,
                legend=legend and ax is legend_ax,
                palette=palette if palette else None,
                **SEABORN_ERRORBAR,
            )
            ax.set_xlabel("Num. Env. Interactions")
            ax.set_ylabel("Violation Rate")
            if args.csv:
                csv_parts.append(
                    aggregate_for_csv(
                        df, "smooth_violation_rate", "violation_rate", args.csv_points
                    )
                )

    if show_timeout:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        if "smooth_timeout_rate" not in df.columns:
            print(
                "Warning: timeout_rate not in data (re-run compute_eval_curves to add it)."
            )
        else:
            sns.lineplot(
                data=df,
                x="timestep",
                y="smooth_timeout_rate",
                hue="name",
                style="name",
                markers=False,
                dashes=dashes,
                ax=ax,
                legend=legend and ax is legend_ax,
                palette=palette if palette else None,
                **SEABORN_ERRORBAR,
            )
            ax.set_xlabel("Num. Env. Interactions")
            ax.set_ylabel("Timeout Rate")
            if args.csv:
                csv_parts.append(
                    aggregate_for_csv(
                        df, "smooth_timeout_rate", "timeout_rate", args.csv_points
                    )
                )

    if show_length:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        sns.lineplot(
            data=df,
            x="timestep",
            y="smooth_length",
            hue="name",
            style="name",
            markers=False,
            dashes=dashes,
            ax=ax,
            legend=legend and ax is legend_ax,
            palette=palette if palette else None,
            **SEABORN_ERRORBAR,
        )
        ax.set_xlabel("Num. Env. Interactions")
        ax.set_ylabel("Avg. Episode Length")
        if args.csv:
            csv_parts.append(
                aggregate_for_csv(
                    df, "smooth_length", "avg_episode_length", args.csv_points
                )
            )

    if show_success_length:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        if "smooth_success_length" not in df.columns:
            print(
                "Warning: success_length not in data (re-run compute_eval_curves to add it)."
            )
        else:
            sns.lineplot(
                data=df,
                x="timestep",
                y="smooth_success_length",
                hue="name",
                style="name",
                markers=False,
                dashes=dashes,
                ax=ax,
                legend=legend and ax is legend_ax,
                palette=palette if palette else None,
                **SEABORN_ERRORBAR,
            )
            ax.set_xlabel("Num. Env. Interactions")
            ax.set_ylabel("Avg. Episode Length (Success)")
            if args.csv:
                csv_parts.append(
                    aggregate_for_csv(
                        df, "smooth_success_length", "success_length", args.csv_points
                    )
                )

    if stacked:
        # sharex: only the bottom panel carries the x label.
        for ax in axes_arr[:-1]:
            ax.set_xlabel("")

    # Same x tick treatment as plot_grid on every panel.
    x_max = df["timestep"].max()
    for ax in axes_arr[:ax_idx]:
        exp = _scaled_x_ticks(ax, x_max)
        if ax.get_xlabel():
            ax.set_xlabel(f"Num. Env. Interactions ($\\times 10^{{{exp}}}$)")

    if legend:
        handles, labels = legend_ax.get_legend_handles_labels()
        legend_ax.get_legend().remove()
        if args.legend_cols:
            cols = args.legend_cols
            n_legend_rows = -(-len(labels) // cols)
            bottom = expand_fig_for_legend(fig, n_legend_rows)
            if len(labels) % cols == 0:
                # matplotlib fills a multi-column legend column-major; permute so the
                # entries read left-to-right in the order the runs were given.
                order = [
                    i * cols + j for j in range(cols) for i in range(n_legend_rows)
                ]
                fig.legend(
                    [handles[k] for k in order],
                    [labels[k] for k in order],
                    loc="lower center",
                    bbox_to_anchor=(0.5, 0.0),
                    ncol=cols,
                )
            else:
                # A single grid legend cannot centre a short last row, so render one
                # frameless legend per row and frame their union.
                row_legends = []
                for r in range(n_legend_rows):
                    row = slice(r * cols, (r + 1) * cols)
                    row_legends.append(
                        fig.legend(
                            handles[row],
                            labels[row],
                            loc="lower center",
                            bbox_to_anchor=(
                                0.5,
                                bottom * (n_legend_rows - 1 - r) / n_legend_rows,
                            ),
                            ncol=cols,
                            frameon=False,
                        )
                    )
                frame_legend_rows(fig, row_legends)
        elif camera_ready:
            legend_ax.legend(handles, labels, title=None)
            if stacked:
                pass  # keep the in-axes loc="best" placement
            elif one_third and show_sr and not show_length:
                sns.move_legend(legend_ax, "center right", bbox_to_anchor=(1.0, 0.4))
            elif one_third and show_length and not show_sr:
                sns.move_legend(legend_ax, "center right", bbox_to_anchor=(1.0, 0.7))
            elif one_third:
                sns.move_legend(legend_ax, "center right")
            elif small:
                sns.move_legend(legend_ax, "center right", bbox_to_anchor=(1.0, 0.6))
            else:
                sns.move_legend(legend_ax, "center left", bbox_to_anchor=(1, 0.5))
        else:
            bottom = expand_fig_for_legend(fig, len(run_infos))
            fig.legend(
                handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1
            )

    if all_five:
        plt.tight_layout(
            rect=[0, bottom, 1, 1]
            if legend and (args.legend_cols or not camera_ready)
            else None
        )
        fig.subplots_adjust(wspace=0.55, hspace=0.5)
    else:
        plt.tight_layout(
            rect=[0, bottom, 1, 1]
            if legend and (args.legend_cols or not camera_ready)
            else None
        )

    if save:
        os.makedirs(Path(args.out).parent, exist_ok=True)
        plt.savefig(args.out, bbox_inches="tight")
        print(f"Saved plot to {args.out}")

    if args.csv:
        os.makedirs("plots", exist_ok=True)
        write_csv_export(csv_parts, "plots/eval.csv")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
