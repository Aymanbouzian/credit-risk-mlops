"""Rebuild the static figures from published aggregate results without scoring data."""

import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def main():
    report = json.loads(Path("reports/evaluation.json").read_text(encoding="utf-8"))
    curves = report["test"]["curves"]
    navy, green, orange, grey = "#103740", "#087E75", "#B85527", "#526676"
    fig = Figure(figsize=(12, 5.2), facecolor="white")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(top=.74, bottom=.19, left=.08, right=.97, wspace=.32)
    fig.text(.025, .91, "How well do the scores rank and calibrate?", color=navy,
             fontsize=18, weight="bold")
    fig.text(.025, .84, "German Credit    /    200 test records    /    60 adverse labels",
             color=grey, fontsize=11)
    for ax, title, xlabel, ylabel in [
        (left, "Precision and recall", "Recall", "Precision"),
        (right, "Calibration by score band", "Mean score", "Observed share"),
    ]:
        ax.set_title(title, loc="left", color=navy, fontsize=12, weight="bold", pad=12)
        ax.set(xlim=(-.01, 1.01), ylim=(-.01, 1.01), xlabel=xlabel, ylabel=ylabel)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, pad=6, colors=grey)
        ax.grid(color="#E3E9EB")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    left.axhline(.30, color=orange, ls="--", lw=1.4)
    left.text(.04, .235, "Sample prevalence 30%", color=orange, fontsize=9)
    left.step([p["recall"] for p in curves["pr"]], [p["precision"] for p in curves["pr"]],
              where="post", color=green, lw=2)
    right.plot([0, 1], [0, 1], color=orange, ls="--", lw=1.4)
    for group in curves["calibration"]:
        right.scatter(group["predicted"], group["observed"], s=group["n"] * 6,
                      color=green, edgecolor="white", linewidth=1.3, zorder=3)
    fig.text(.025, .035, "Larger circles represent more records. Points above the diagonal indicate underestimation.",
             color=grey, fontsize=10)
    fig.savefig("reports/performance.png", dpi=155)


if __name__ == "__main__":
    main()
