"""Simulate feature and score drift without inventing new outcome labels."""

from scipy.stats import ks_2samp


def simulate(model, train):
    shifted = train.copy()
    shifted["months"] = (shifted.months + 12).clip(upper=72)
    missing = train.copy()
    missing.loc[train.sample(frac=.20, random_state=42).index, "months"] = float("nan")
    rows = []
    for scenario, frame in [("Reference", train), ("Longer terms", shifted),
                            ("Missing terms", missing)]:
        rows.append({
            "scenario": scenario,
            "mean_months": float(frame.months.mean()),
            "missing_rate": float(frame.months.isna().mean()),
            "ks_months": float(ks_2samp(train.months, frame.months.dropna()).statistic),
            "mean_score": float(model.predict_proba(frame)[:, 1].mean()),
        })
    return rows
