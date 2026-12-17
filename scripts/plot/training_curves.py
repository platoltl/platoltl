import argparse
import os
from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from platoltl.utils.plot_utils import (
    RUN_ARGS_HELP,
    SEABORN_ERRORBAR,
    add_common_plot_args,
    aggregate_for_csv,
    build_camera_ready_styles,
    build_run_file_path,
    expand_fig_for_legend,
    get_env_name,
    parse_plot_run_args,
    smooth,
    write_csv_export,
)

sns.set_theme(style="darkgrid")


def load_df(path: str | Path, display_name: str, num_bins: int = 1000) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"Warning: Could not find log file at {path}")
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()

    max_timestep = df["timestep"].max()
    bin_size = max(1, max_timestep // num_bins)
    df["bin"] = df["timestep"] // bin_size

    avg_data = (
        df.groupby(["seed", "bin"])[["return", "length", "curriculum_stage"]]
        .mean()
        .reset_index()
    )

    avg_data["timestep"] = avg_data["bin"] * bin_size

    for seed in avg_data["seed"].unique():
        mask = avg_data["seed"] == seed
        avg_data.loc[mask, "smooth_return"] = smooth(
            avg_data.loc[mask, "return"], radius=10
        )
        avg_data.loc[mask, "smooth_length"] = smooth(
            avg_data.loc[mask, "length"], radius=10
        )

    avg_data["name"] = display_name
    return avg_data


def main():  # noqa: PLR0912, PLR0915
    parser = argparse.ArgumentParser(description="Plot training curves from log files.")
    parser.add_argument(
        "run_args",
        nargs="+",
        help=RUN_ARGS_HELP,
    )
    add_common_plot_args(parser)
    parser.add_argument(
        "--avg-return",
        action="store_true",
        default=False,
        help="Plot average return (default: all plots).",
    )
    parser.add_argument(
        "--avg-episode-length",
        action="store_true",
        default=False,
        help="Plot average episode length (default: all plots).",
    )
    parser.add_argument(
        "--curriculum-stage",
        action="store_true",
        default=False,
        help="Plot curriculum stage (default: all plots).",
    )
    args = parser.parse_args()

    parsed_args = parse_plot_run_args(args.run_args, camera_ready=args.camera_ready)
    run_infos = parsed_args.run_infos
    palette = parsed_args.palette
    max_timesteps = args.max_timesteps
    camera_ready = args.camera_ready
    save = args.save
    small = args.small
    legend = not args.no_legend

    show_return = args.avg_return
    show_length = args.avg_episode_length
    show_curriculum = args.curriculum_stage
    if not show_return and not show_length and not show_curriculum:
        show_return = show_length = show_curriculum = True

    active_plots = []
    if show_return:
        active_plots.append("return")
    if show_length:
        active_plots.append("length")
    if show_curriculum:
        active_plots.append("curriculum")
    n_plots = len(active_plots)

    dfs = [
        load_df(
            build_run_file_path(run_info.run_spec, "logs.csv"), run_info.display_name
        )
        for run_info in run_infos
    ]

    if not any(not df.empty for df in dfs):
        raise ValueError(
            f"No data to plot: {[run_info.run_spec for run_info in run_infos]}"
        )

    df = pd.concat(dfs, ignore_index=True)

    dashes = None
    if camera_ready:
        palette, dashes = build_camera_ready_styles(run_infos, palette)

    if max_timesteps is not None:
        df = df[df["timestep"] <= max_timesteps]

    if small:
        fig, axes_arr = plt.subplots(
            1, n_plots, figsize=(8 * n_plots / 3, 2.5), squeeze=False
        )
    else:
        fig, axes_arr = plt.subplots(
            1, n_plots, figsize=(4 * n_plots, 3), squeeze=False
        )
    axes_arr = axes_arr[0]

    if args.title:
        env_name = get_env_name(run_infos[0].run_spec)
        if env_name is not None:
            fig.suptitle(env_name)

    ax_idx = 0
    legend_ax = axes_arr[-1]
    csv_parts: list = []

    if show_return:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        sns.lineplot(
            data=df,
            x="timestep",
            y="smooth_return",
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
        ax.set_ylabel("Avg. Return")
        if args.csv:
            csv_parts.append(
                aggregate_for_csv(df, "smooth_return", "avg_return", args.csv_points)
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

    if show_curriculum:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        sns.lineplot(
            data=df,
            x="timestep",
            y="curriculum_stage",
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
        ax.set_ylabel("Avg. Curriculum Stage")
        if args.csv:
            csv_parts.append(
                aggregate_for_csv(
                    df, "curriculum_stage", "curriculum_stage", args.csv_points
                )
            )

    if legend:
        handles, labels = legend_ax.get_legend_handles_labels()
        legend_ax.get_legend().remove()
        if camera_ready:
            legend_ax.legend(handles, labels, title=None)
            sns.move_legend(legend_ax, "upper right")
        else:
            bottom = expand_fig_for_legend(fig, len(run_infos))
            fig.legend(
                handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1
            )

    plt.tight_layout(rect=[0, bottom, 1, 1] if legend and not camera_ready else None)

    if save:
        os.makedirs("plots", exist_ok=True)
        plt.savefig("plots/train.pdf", bbox_inches="tight")
        print("Saved plot to plots/train.pdf")

    if args.csv:
        os.makedirs("plots", exist_ok=True)
        write_csv_export(csv_parts, "plots/train.csv")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
