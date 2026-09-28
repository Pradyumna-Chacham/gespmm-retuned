"""Shared figure style for the report (static PNG + PDF).

Colors are fixed by role, never cycled (validated categorical palette, light mode):
ours = blue, paper / authors' kernels = orange, cuSPARSE = aqua, CPU = yellow. Aqua and
yellow are below 3:1 contrast on white, so every figure carries a legend or direct labels and
is written with a companion CSV (its table view).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OURS, PAPER, CUSPARSE, CPU, EXTRA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = "Blues"  # single-hue sequential ramp for heatmaps

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


class FigureWriter:
    """Saves figures (PNG + PDF) plus the data behind each one (CSV)."""

    def __init__(self, out_dir: str):
        self.dir = os.path.join(out_dir, "figures")
        self.tables = os.path.join(out_dir, "tables")
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(self.tables, exist_ok=True)

    def save(self, fig, name: str, data=None):
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(self.dir, f"{name}.{ext}"), bbox_inches="tight")
        plt.close(fig)
        if data is not None:
            data.to_csv(os.path.join(self.dir, f"{name}.csv"), index=False)
        return f"figures/{name}.png"

    def table(self, df, name: str, latex_cols=None, caption: str = "", fmt="{:.2f}"):
        df.to_csv(os.path.join(self.tables, f"{name}.csv"), index=False)
        with open(os.path.join(self.tables, f"{name}.tex"), "w") as f:
            f.write(to_latex(df[latex_cols or list(df.columns)], caption, fmt))
        return f"tables/{name}.csv"


def _cell(v, fmt):
    if isinstance(v, float):
        return "--" if v != v else fmt.format(v)
    return str(v)


def to_latex(df, caption="", fmt="{:.2f}") -> str:
    """Booktabs tabular without pandas' optional jinja2 dependency."""
    esc = lambda s: str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")  # noqa: E731
    lines = [f"% {caption}", "\\begin{tabular}{" + "l" * len(df.columns) + "}", "\\toprule",
             " & ".join(esc(c) for c in df.columns) + " \\\\", "\\midrule"]
    lines += [" & ".join(esc(_cell(v, fmt)) for v in row) + " \\\\" for row in df.itertuples(index=False)]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def to_markdown(df, fmt="{:.2f}") -> str:
    """Markdown table without pandas' optional tabulate dependency."""
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(_cell(v, fmt) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def short(name: str, n: int = 16) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"
