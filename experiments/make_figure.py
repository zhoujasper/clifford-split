"""Figure for E3: Bell states needed with one Bell state per crossing gate versus by the routine.

Drawn at 2.91 in wide, the width at which it appears in the report; lines are means
over the circuits of each size.
Usage:  python experiments/make_figure.py [results_dir]
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

HERE = os.path.dirname(__file__)

STYLE = {
    "font.family": "sans-serif", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "axes.titlelocation": "left", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.fontsize": 7, "legend.frameon": False, "patch.linewidth": 0.6,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
}


def main(results: str) -> None:
    with open(os.path.join(results, "e3_crossing_vs_gates.csv")) as f:
        rows = list(csv.DictReader(f))
    data = defaultdict(lambda: defaultdict(lambda: {"naive": [], "k": []}))
    for r in rows:
        d = data[r["family"]][int(r["gates"])]
        d["naive"].append(int(r["crossing_gates"]))
        d["k"].append(int(r["k"]))

    plt.rcParams.update(STYLE)
    colors = {"clifford": "#1f5fa6", "cnot": "#c0601a"}
    names = {"clifford": "Clifford", "cnot": "CNOT"}
    fig, ax = plt.subplots(figsize=(2.45, 2.0))
    for fam in ("clifford", "cnot"):
        gates = np.array(sorted(data[fam]))
        for kind, ls, lw, alpha in (("naive", "--", 1.0, 0.55), ("k", "-", 1.6, 1.0)):
            vals = [np.array(data[fam][g][kind]) for g in gates]
            mean = np.array([v.mean() for v in vals])
            ax.plot(gates, mean, ls=ls, lw=lw, color=colors[fam], alpha=alpha, marker="o", ms=2.2)
            if kind == "k":
                ax.annotate(names[fam], (gates[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                            va="center", color=colors[fam], fontsize=8)
    handles = [Line2D([], [], color="0.35", ls="--", lw=1.0, label="one per crossing gate"),
               Line2D([], [], color="0.35", ls="-", lw=1.6, label="routine")]
    ax.legend(handles=handles, loc="lower right", handlelength=1.8, borderaxespad=0.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8, 1250)
    ax.set_ylim(1, 1000)
    ax.xaxis.set_major_locator(FixedLocator([10, 100, 1000]))
    ax.xaxis.set_major_formatter(FixedFormatter(["10", "100", "1k"]))
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.yaxis.set_major_formatter(FixedFormatter(["1", "10", "100", "1k"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Gates in the circuit")
    ax.set_ylabel("Bell states")
    fig.savefig(os.path.join(results, "crossing_vs_gates.png"))
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results"))
