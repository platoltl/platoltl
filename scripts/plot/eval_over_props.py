import argparse
import os
import re
from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

from platoltl.utils.plot_utils import (
    RUN_ARGS_HELP,
    SEABORN_ERRORBAR,
    add_common_plot_args,
    build_camera_ready_styles,
    build_run_file_path,
    expand_fig_for_legend,
    get_env_name,
    parse_plot_run_args,
    parse_run_info,
)

sns.set_theme(style="darkgrid")

_NXMXK_PATTERN = re.compile(r"^(\d+)x(\d+)x(\d+)")
_FINITE_PATTERN = re.compile(r"^finite_(\d+)$")


def num_props_from_run_name(run_name: str) -> int | None:
    m = _NXMXK_PATTERN.match(run_name)
    if m:
        return int(m.group(1)) * int(m.group(2)) * int(m.group(3))
    m = _FINITE_PATTERN.match(run_name)
    if m:
        return int(m.group(1))
    return None


def load_data_at_timestep(
    run_spec: str, target_timestep: float | None, formulas: str
) -> pd.DataFrame:
    path = build_run_file_path(run_spec, f"eval_results_checkpoints__{formulas}.csv")
    if not path.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    available_timesteps = df["timestep"].unique()
    if available_timesteps.size == 0:
        return pd.DataFrame()

    if target_timestep is None:
        selected_timestep = available_timesteps.max()
    else:
        selected_timestep = available_timesteps[
            abs(available_timesteps - target_timestep).argmin()
        ]

    return df[df["timestep"] == selected_timestep].copy()


def main():  # noqa: PLR0912, PLR0915
    parser = argparse.ArgumentParser(
        description="Plot evaluation results over number of propositions."
    )
    parser.add_argument(
        "run_args",
        nargs="+",
        help=RUN_ARGS_HELP,
    )
    parser.add_argument(
        "--timestep",
        type=float,
        default=None,
        help="Select results from the checkpoint nearest this timestep (default: final).",
    )
    parser.add_argument(
        "--formulas",
        type=str,
        default="reach_avoid",
        help="Default formula-set tag for run specs that do not include a FORMULAS "
        "suffix. Looks for eval_results_checkpoints__<formulas>.csv.",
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
    args = parser.parse_args()

    parsed_args = parse_plot_run_args(args.run_args, camera_ready=args.camera_ready)
    run_infos = [
        parse_run_info(ri.run_spec, camera_ready=args.camera_ready)
        for ri in parsed_args.run_infos
    ]
    palette = parsed_args.palette
    target_timestep = args.timestep
    camera_ready = args.camera_ready
    save = args.save
    small = args.small
    legend = not args.no_legend

    show_sr = args.success_rate
    show_length = args.avg_episode_length
    if not show_sr and not show_length:
        show_sr = show_length = True
    n_plots = sum([show_sr, show_length])

    # Infer finite mode from run names (any run with a finite_N name)
    finite = any(_FINITE_PATTERN.match(Path(ri.run_spec).name) for ri in run_infos)

    all_data = []
    for run_info in run_infos:
        run_name = Path(run_info.run_spec).name
        num_props = num_props_from_run_name(run_name)
        if num_props is None:
            print(
                f"Warning: Could not determine num_props from run name '{run_name}', skipping."
            )
            continue

        df_step = load_data_at_timestep(
            run_info.run_spec, target_timestep, run_info.formulas or args.formulas
        )
        if df_step.empty:
            print(f"Warning: No data found for {run_info.run_spec}")
            continue

        df_step["method"] = run_info.display_name
        df_step["num_props"] = num_props
        all_data.append(df_step)

    if not all_data:
        print("No valid data found matching criteria.")
        return

    df_final = pd.concat(all_data, ignore_index=True)

    dashes = None
    if camera_ready:
        palette, dashes = build_camera_ready_styles(run_infos, palette)

    if small:
        fig, axes_arr = plt.subplots(
            1, n_plots, figsize=(7.75 * n_plots / 2, 3.5), squeeze=False
        )
    else:
        fig, axes_arr = plt.subplots(
            1, n_plots, figsize=(6 * n_plots, 3), squeeze=False
        )
    axes_arr = axes_arr[0]

    if args.title:
        env_name = get_env_name(parsed_args.run_infos[0].run_spec)
        if env_name is not None:
            fig.suptitle(env_name)

    ax_idx = 0
    legend_ax = axes_arr[-1]

    if show_sr:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        sns.lineplot(
            data=df_final,
            x="num_props",
            y="metric",
            hue="method",
            style="method",
            markers=True,
            dashes=dashes,
            palette=palette if palette else None,
            ax=ax,
            legend=legend and ax is legend_ax,
            **SEABORN_ERRORBAR,
        )
        if not finite:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs="all"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(
                visible=True,
                which="minor",
                axis="x",
                linestyle="--",
                linewidth=0.5,
                color="white",
            )
        ax.set_xlabel("Num. Training Propositions")
        ax.set_ylabel("Success Rate")

    if show_length:
        ax = axes_arr[ax_idx]
        ax_idx += 1
        sns.lineplot(
            data=df_final,
            x="num_props",
            y="length",
            hue="method",
            style="method",
            markers=True,
            dashes=dashes,
            palette=palette if palette else None,
            ax=ax,
            legend=legend and ax is legend_ax,
            **SEABORN_ERRORBAR,
        )
        if not finite:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs="all"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(
                visible=True,
                which="minor",
                axis="x",
                linestyle="--",
                linewidth=0.5,
                color="white",
            )
        ax.set_xlabel("Num. Training Propositions")
        ax.set_ylabel("Avg. Episode Length (Steps)")

    if legend:
        handles, labels = legend_ax.get_legend_handles_labels()
        legend_ax.get_legend().remove()
        if camera_ready:
            legend_ax.legend(handles, labels, title=None)
            if small:
                sns.move_legend(legend_ax, "upper left")
            else:
                sns.move_legend(legend_ax, "center left", bbox_to_anchor=(1, 0.5))
        else:
            bottom = expand_fig_for_legend(fig, len(run_infos))
            fig.legend(
                handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1
            )

    plt.tight_layout(rect=[0, bottom, 1, 1] if legend and not camera_ready else None)

    if save:
        os.makedirs("plots", exist_ok=True)
        fname = f"plots/eval_over_props_timestep_{target_timestep or 'final'}.pdf"
        plt.savefig(fname, bbox_inches="tight")
        print(f"Saved plot to {fname}")

    plt.show()


if __name__ == "__main__":
    main()
