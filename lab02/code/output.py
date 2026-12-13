"""Оформление графиков и запись результатов."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIGS, RESULTS = ROOT / "figs", ROOT / "results"
FIGS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
COLORS = ["#1261A0", "#D65226", "#05816B", "#8A4FAD", "#AA7410", "#A13154"]
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.prop_cycle": plt.cycler(color=COLORS), "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.alpha": .24, "grid.linewidth": .65, "axes.edgecolor": "#647380",
    "lines.linewidth": 1.65, "lines.markersize": 4.5, "legend.fontsize": 8.5,
    "legend.framealpha": .94, "legend.edgecolor": "none",
    "savefig.dpi": 180, "figure.constrained_layout.use": True,
})


def save(fig, name):
    fig.savefig(FIGS / (name + ".png"), facecolor="white")
    plt.close(fig)


def table(name, header, rows):
    with (RESULTS / (name + ".csv")).open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(header.split())
        for row in rows:
            out.writerow(["" if isinstance(x, (float, np.floating)) and np.isnan(x)
                          else x for x in row])


def summary(values):
    text = "".join(f"{key} = {value:.6g}\n" for key, value in values.items())
    with (RESULTS / "summary.txt").open("w", encoding="utf-8", newline="\n") as file:
        file.write(text)


def orders(h, error):
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.diff(np.log(error)) / np.diff(np.log(h))
    return np.r_[np.nan, np.where(np.isfinite(p), p, np.nan)]


def slope(h, error):
    return np.polyfit(np.log(h), np.log(error), 1)[0]
