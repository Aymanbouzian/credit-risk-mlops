"""Training-only summaries for the German Credit notebook."""

import pandas as pd
from scipy.stats import binomtest

import risk


def training_data():
    x, y = risk.load("german")
    train, _, _ = risk.split(x, y)
    frame = x.loc[train].copy()
    if not (frame[["months", "amount"]] > 0).all().all():
        raise ValueError("Expected positive loan terms and amounts")
    frame["bad"] = y.loc[train]
    return frame


def term_bands(months):
    return pd.cut(months, [0, 12, 24, 36, float("inf")],
                  labels=["1–12", "13–24", "25–36", "37+"])


def term_summary(frame):
    """Observed class proportions with pointwise 95% Wilson intervals."""
    groups = frame.groupby(term_bands(frame.months), observed=True, sort=True)
    summary = groups.bad.agg(n="size", bad="sum", rate="mean")
    intervals = [binomtest(row.bad, row.n).proportion_ci(method="wilson")
                 for row in summary.itertuples()]
    summary["low"] = [ci.low for ci in intervals]
    summary["high"] = [ci.high for ci in intervals]
    return summary


def amount_summary(frame):
    """Split once at the full training median, then reuse that cutoff within terms."""
    band = (frame.amount > frame.amount.median()).map(
        {True: "Above median", False: "At or below median"}).rename("amount group")
    overall = frame.groupby(band).bad.agg(n="size", bad="sum", rate="mean")
    groups = frame.groupby([term_bands(frame.months), band], observed=True)
    within = groups.bad.agg(n="size", bad="sum", rate="mean")
    return pd.concat([pd.concat({"All": overall}, names=["months"]), within])
