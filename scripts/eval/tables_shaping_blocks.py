"""Build a LaTeX results table whose row blocks are titled groups of runs on one env.

Each --block TITLE SPEC [SPEC ...] becomes a row block with TITLE as its rotated label
(e.g. unshaped vs shaped runs of every method). Columns are methods in METHOD_LABELS
order, keyed by embedding mode alone, so the shaped plato run fills the Plato column.
Every block must cover the same methods and formulas; formula numbering starts at
--start-index in each block. Cells, bolding (per row within a block) and the N/A
rules follow scripts/eval/tables.py.
"""

import argparse
from pathlib import Path

import pandas as pd

from platoltl.utils.plot_utils import (
    METHOD_LABELS,
    RUN_ARGS_HELP,
    build_run_file_path,
    parse_run_info,
)
from platoltl.utils.stats import bootstrap_ci

# Fewest seeds with a success for which a length interval is quoted; below this the
# cell renders N/A.
MIN_SEEDS_FOR_LENGTH_CI = 2
# Seed-mean success rate (percent) below which the length cell renders N/A.
MIN_SR_PCT_FOR_LENGTH = 5.0

HEADER = r"""\begin{{table*}}[t]
    \caption{{{caption}}}
    \label{{{label}}}
    \begin{{center}}
    \begin{{tiny}}

    % Default \tabcolsep is 6pt; tighten to fit 12 columns.
    \setlength{{\tabcolsep}}{{{tabcolsep}}}

    \makeatletter
    \newcommand{{\tightscripts}}{{%
      \fontdimen14\textfont2=1.4pt   % superscript shift up
      \fontdimen16\textfont2=1.0pt   % subscript shift down
      \fontdimen17\textfont2=1.0pt   % subscript shift down (with superscript)
      \fontdimen8\textfont3=0.12pt   % min sup/sub gap = 4x this
    }}
    \makeatother

    \newcommand{{\res}}[3]{{\ensuremath{{\tightscripts #1^{{+#2}}_{{-#3}}}}}}

    \setlength{{\aboverulesep}}{{0.3ex}}
    \setlength{{\belowrulesep}}{{0.3ex}}
"""

FOOTER = r"""
        \bottomrule
    \end{tabular}
    \end{tiny}
    \end{center}
    \vskip -0.1in
\end{table*}
"""


def method_key(run_spec: str) -> str:
    """METHOD_LABELS key for a run spec's embedding mode; errors on an unknown mode."""
    mode = Path(run_spec).parts[-3].lower()
    if mode not in METHOD_LABELS:
        raise SystemExit(
            f"no METHOD_LABELS entry for embedding mode {mode}: {run_spec}"
        )
    return mode


def load_frame(run_spec: str, tags: list[str], suffix: str | None) -> pd.DataFrame:
    """Concatenate the run's per-set eval CSVs (stochastic rows only) in tag order."""
    frames = []
    for tag in tags:
        name = f"eval_results__{tag}" + (f"__{suffix}" if suffix else "") + ".csv"
        path = build_run_file_path(run_spec, name)
        df = pd.read_csv(path)
        frames.append(df[~df["greedy"]].copy())
    df = pd.concat(frames, ignore_index=True)
    df["sr"] = 1.0 - df["crash_rate"] - df["timeout_rate"] - df["violation_rate"]
    return df


def ci(vals) -> tuple[float, float, float]:
    c = bootstrap_ci(vals)
    return c.mean, c.lo, c.hi


def res(mean: float, lo: float, hi: float, bold: bool, dec: int) -> str:
    m = f"{mean:.{dec}f}"
    if bold:
        m = f"\\mathbf{{{m}}}"
    return f"\\res{{{m}}}{{{hi - mean:.{dec}f}}}{{{mean - lo:.{dec}f}}}"


def row_cells(
    stats: list[tuple[float, float, float] | None], higher_better: bool, dec: int = 1
) -> list[str]:
    means = [round(s[0], dec) for s in stats if s is not None]
    best = (max if higher_better else min)(means) if means else None
    return [
        "N/A" if s is None else res(*s, bold=round(s[0], dec) == best, dec=dec)
        for s in stats
    ]


def group_blocks(
    blocks: list[list[str]], default_tags: list[str]
) -> tuple[list[str], dict[str, dict[str, tuple[str, list[str]]]], list[str]]:
    """(block titles, title -> method -> (run_spec, tags), method column order)."""
    titles: list[str] = []
    cells: dict[str, dict[str, tuple[str, list[str]]]] = {}
    for title, *specs in blocks:
        if title in cells:
            raise SystemExit(f"duplicate block title: {title}")
        titles.append(title)
        cells[title] = {}
        for spec in specs:
            info = parse_run_info(spec)
            tags = info.formulas.split(",") if info.formulas else default_tags
            method = method_key(info.run_spec)
            if method in cells[title]:
                raise SystemExit(f"duplicate {title}/{method} cell: {spec}")
            cells[title][method] = (info.run_spec, tags)
    methods = [m for m in METHOD_LABELS if any(m in cells[t] for t in titles)]
    for title in titles:
        missing = [m for m in methods if m not in cells[title]]
        if missing:
            raise SystemExit(f"{title} is missing cells for: {', '.join(missing)}")
    return titles, cells, methods


def formula_order(frames: dict[str, pd.DataFrame], block: str) -> list[str]:
    order = list(dict.fromkeys(next(iter(frames.values()))["formula"]))
    for m, df in frames.items():
        if list(dict.fromkeys(df["formula"])) != order:
            raise SystemExit(
                f"{block}/{m}: formula list disagrees with the other methods"
            )
    return order


def block_header(title: str, n_rows: int) -> list[str]:
    return [
        "",
        f"        % ================= {title} =================",
        f"        \\multirow{{{n_rows}}}{{*}}{{\\rotatebox[origin=c]{{90}}{{{title}}}}}",
    ]


def build(args: argparse.Namespace) -> str:
    default_tags = args.formulas.split(",")
    titles, cells, methods = group_blocks(args.block, default_tags)
    heads = " & ".join(METHOD_LABELS[m] for m in methods)
    n = len(methods)
    finite = args.kind == "finite"
    symbol = "varphi" if finite else "psi"

    lines = [
        HEADER.format(caption=args.caption, label=args.label, tabcolsep=args.tabcolsep),
        f"    \\begin{{tabular}}{{ll {'c' * n}{' ' + 'c' * n if finite else ''}}}",
        r"        \toprule",
        "",
    ]
    if finite:
        lines += [
            rf"        & & \multicolumn{{{n}}}{{c}}{{Success Rate (\%) ($\uparrow$)}}"
            rf" & \multicolumn{{{n}}}{{c}}{{Average Episode Length on Success ($\downarrow$)}} \\",
            rf"        \cmidrule(lr){{3-{2 + n}}} \cmidrule(lr){{{3 + n}-{2 + 2 * n}}}",
            "",
            rf"        & $\{symbol}$ & {heads} & {heads} \\",
        ]
    else:
        lines += [
            rf"        & & \multicolumn{{{n}}}{{c}}{{Average Visits ($\uparrow$)}} \\",
            rf"        \cmidrule(lr){{3-{2 + n}}}",
            "",
            rf"        & $\{symbol}$ & {heads} \\",
        ]
    lines.append(r"        \midrule")

    first_formulas = None
    for bi, title in enumerate(titles):
        frames = {
            m: load_frame(spec, tags, args.suffix)
            for m, (spec, tags) in cells[title].items()
        }
        formulas = formula_order(frames, title)
        if first_formulas is not None and formulas != first_formulas:
            raise SystemExit(f"{title}: formula list disagrees with the first block")
        first_formulas = formulas
        lines += block_header(title, len(formulas))
        for k, formula in enumerate(formulas, start=args.start_index):
            subs = {m: frames[m][frames[m]["formula"] == formula] for m in methods}
            lines.append(f"        % {symbol}_{k} = {formula}")
            lines.append(f"        & $\\{symbol}_{{{k}}}$")
            if finite:
                sr = [ci(subs[m]["sr"].to_numpy() * 100.0) for m in methods]
                lengths = []
                for m, s in zip(methods, sr, strict=True):
                    vals = subs[m].loc[subs[m]["sr"] > 0, "length"].to_numpy()
                    quotable = (
                        len(vals) >= MIN_SEEDS_FOR_LENGTH_CI
                        and s[0] >= MIN_SR_PCT_FOR_LENGTH
                    )
                    lengths.append(ci(vals) if quotable else None)
                lines.append(
                    "        & " + " & ".join(row_cells(sr, higher_better=True))
                )
                lines.append(
                    "        & "
                    + " & ".join(row_cells(lengths, higher_better=False))
                    + r" \\"
                )
            else:
                visits = [ci(subs[m]["return"].to_numpy()) for m in methods]
                lines.append(
                    "        & "
                    + " & ".join(row_cells(visits, higher_better=True))
                    + r" \\"
                )
            lines.append("")
        if bi < len(titles) - 1:
            lines.append(r"        \midrule")
    lines.append(FOOTER)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--block",
        nargs="+",
        action="append",
        required=True,
        metavar="TITLE_THEN_SPECS",
        help="Row-block title followed by its run specs. " + RUN_ARGS_HELP,
    )
    parser.add_argument(
        "--kind",
        choices=["finite", "infinite"],
        required=True,
        help="finite: success rate + episode length on success; infinite: accepting visits.",
    )
    parser.add_argument(
        "--formulas",
        default=None,
        help="Default formula-set tag(s), comma-separated, for run specs without a "
        "trailing tag (default: the --kind name).",
    )
    parser.add_argument(
        "--suffix",
        default=None,
        help="Optional eval CSV suffix S, selecting eval_results__TAG__S.csv.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="Index of each block's first formula row.",
    )
    parser.add_argument("--caption", default=None, help="Table caption.")
    parser.add_argument("--label", default=None, help="Table \\label.")
    parser.add_argument(
        "--tabcolsep",
        default=None,
        help="Column separation (default 3.5pt/6pt by kind).",
    )
    parser.add_argument(
        "-o",
        "--out",
        default=None,
        help="Output path (default plots/results_blocks_KIND.tex).",
    )
    args = parser.parse_args()

    if args.formulas is None:
        args.formulas = args.kind
    if args.caption is None:
        args.caption = rf"Evaluation results for \textit{{{args.kind}}}-horizon LTL specifications."
    if args.label is None:
        args.label = f"tab:results_blocks_{args.kind}"
    if args.tabcolsep is None:
        args.tabcolsep = "3.5pt" if args.kind == "finite" else "6pt"
    if args.out is None:
        args.out = f"plots/results_blocks_{args.kind}.tex"

    table = build(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(table)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
