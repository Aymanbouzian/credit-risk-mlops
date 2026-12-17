"""Profile the Home Credit training split locally, before any imputation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import risk


AMOUNTS = {
    "AMT_INCOME_TOTAL": "Income", "AMT_CREDIT": "Credit",
    "AMT_ANNUITY": "Annuity", "AMT_GOODS_PRICE": "Goods price",
}


def amount_summary(values):
    """Flag the upper tail for inspection. A large amount alone is no error."""
    observed = values.dropna()
    if not np.isfinite(observed).all():
        raise ValueError(f"Non-finite amount in {values.name}")
    result = dict(n=len(observed), nonpositive=int((observed <= 0).sum()))
    if observed.empty:
        return result
    q1, median, q3, p95, p99 = observed.quantile([.25, .5, .75, .95, .99])
    upper = q3 + 1.5 * (q3 - q1)
    return dict(**result, min=float(observed.min()), q1=q1, median=median, q3=q3,
                p95=p95, p99=p99, max=float(observed.max()), upper_fence=upper,
                above_fence=int((observed > upper).sum()))


def plot_profile(x, report, path):
    """Save aggregate plots with a headless backend. No raw records are saved."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(11, 9), layout="constrained")
    labels, missing, *panels = fig.subplots(3, 2).flat
    fig.suptitle(f"Home Credit  /  {len(x):,} training applications", weight="bold")
    bars = labels.bar(["TARGET = 0", "TARGET = 1"], list(report["class_counts"].values()),
                      color=["#175577", "#C5652A"])
    labels.bar_label(bars, padding=2)
    labels.margins(y=.15)
    labels.set_title("Class counts")
    rates = x.isna().mean().sort_values()
    missing.barh(rates.index, rates, color="#175577")
    missing.set_xlim(0, 1)
    missing.xaxis.set_major_formatter(PercentFormatter(1))
    missing.set_title("Missing values")
    for ax, (column, title) in zip(panels, AMOUNTS.items()):
        positive = x.loc[x[column] > 0, column]
        ax.set_title(f"{title}  /  {len(positive):,} positive amounts")
        if len(positive):
            ax.hist(np.log10(positive), bins=35, color="#007B73")
            ax.set_xlabel("log10(amount)")
            ax.set_ylabel("Applications")
        else:
            ax.set_axis_off()
    fig.savefig(path, dpi=140)


def profile(plot=False):
    x, y = risk.load("home")
    train, _, _ = risk.split(x, y)
    x, y = x.loc[train].copy(), y.loc[train]
    for column in AMOUNTS:
        x[column] = pd.to_numeric(x[column], errors="raise")
    report = dict(
        dataset="home", split="train", rows=len(x),
        class_counts={str(label): int((y == label).sum()) for label in (0, 1)},
        positive_rate=float(y.mean()), missing=x.isna().sum().to_dict(),
        amounts={column: amount_summary(x[column]) for column in AMOUNTS},
    )
    folder = Path("artifacts")
    folder.mkdir(exist_ok=True)
    path = folder / "home_profile.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if plot:
        plot_profile(x, report, folder / "home_profile.png")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Also save a PNG with Matplotlib")
    args = parser.parse_args()
    if not Path("data/application_train.csv").is_file():
        parser.error("Missing data/application_train.csv")
    try:
        print(profile(args.plot))
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        parser.error("Install requirements-eda.txt to use --plot")
