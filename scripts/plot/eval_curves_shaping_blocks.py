"""Eval-curve grid with one column per block of runs (e.g. unshaped vs shaped).

Each --block TITLE SPEC [SPEC ...] becomes a column titled TITLE. Runs are labelled and
styled by their embedding mode alone (the shaped plato run draws as "Plato"), so one
legend covers every block. Rows, shared y axes and legend placement follow
eval_curves.py --grid.
"""

import argparse
from pathlib import Path

from eval_curves import load_df, parse_formulas_spec, plot_grid

from platoltl.utils.plot_utils import (
    METHOD_LABELS,
    RUN_ARGS_HELP,
    RunInfo,
    build_camera_ready_styles,
    parse_run_info,
)


def method_run_info(spec: str) -> RunInfo:
    """RunInfo labelled by the spec's embedding mode; errors on an unknown mode."""
    info = parse_run_info(spec)
    mode = Path(info.run_spec).parts[-3].lower()
    label = METHOD_LABELS.get(mode)
    if label is None:
        raise SystemExit(f"no METHOD_LABELS entry for embedding mode {mode}: {spec}")
    return info._replace(display_name=label, method_label=label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--block",
        nargs="+",
        action="append",
        required=True,
        metavar="TITLE_THEN_SPECS",
        help="Column title followed by its run specs. " + RUN_ARGS_HELP,
    )
    parser.add_argument(
        "--formulas",
        default="finite",
        help="Default formula-set spec (tag[:weight],...) for run specs without a "
        "FORMULAS suffix.",
    )
    parser.add_argument("--panel-scale", type=float, default=1.0)
    parser.add_argument("--panel-height-scale", type=float, default=1.0)
    parser.add_argument("--max-timesteps", type=float, default=None)
    parser.add_argument("--out", default="plots/eval_shaping_blocks.pdf")
    args = parser.parse_args()
    args.save, args.no_show, args.csv = True, True, False

    run_infos, columns = [], []
    for title, *specs in args.block:
        if not specs:
            raise SystemExit(f"block {title} has no run specs")
        for spec in specs:
            run_infos.append(method_run_info(spec))
            columns.append(title)
    dfs = [
        load_df(
            info.run_spec,
            parse_formulas_spec(info.formulas or args.formulas),
            info.display_name,
        )
        for info in run_infos
    ]
    palette, dashes = build_camera_ready_styles(run_infos, {})
    panel_specs = [
        ("smooth_sr", "Success Rate", "success_rate"),
        ("smooth_length", "Avg. Episode Length", "avg_episode_length"),
    ]
    plot_grid(run_infos, dfs, panel_specs, palette, dashes, args, True, columns)


if __name__ == "__main__":
    main()
