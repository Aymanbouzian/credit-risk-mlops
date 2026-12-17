"""Local, read-only Streamlit viewer for the German Credit experiment."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import eda
import serving

REPORT = Path(__file__).resolve().parent / "reports" / "evaluation.json"
TEAL, RUST, SLATE = "#13857D", "#CA693E", "#8193AC"
METRICS = {"roc_auc": "ROC AUC", "average_precision": "Average precision", "brier": "Brier score"}


def percent(field, label):
    return alt.X(field, title=label, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"))


def overview(report):
    st.subheader(report["selected"])
    st.caption(f"{report['train']:,} training records · {report['validation']:,} validation "
               f"records · {report['reserved']:,} held-out records")
    test = report.get("test")
    if not test:
        st.info("The final test set is still reserved. See Performance for cross-validation results.")
        return
    for col, (key, label) in zip(st.columns(3), METRICS.items()):
        lo, hi = test["intervals"][key]
        with col.container(border=True):
            st.metric(label, f"{test['metrics'][key]:.3f}")
            st.caption(f"95% interval · {lo:.3f} – {hi:.3f}")
    st.caption("Held-out performance · 2,000 stratified bootstrap samples. Higher ROC AUC "
               "and average precision indicate better ranking. Lower Brier scores indicate "
               "smaller probability errors.")
    st.subheader("What does the ranking capture?")
    left, right = st.columns([3, 2], gap="large")
    review = pd.DataFrame(test["review"])
    with left:
        points = alt.Chart(review).encode(
            x=alt.X("capacity:O", title="Share of records reviewed", axis=alt.Axis(format=".0%", labelAngle=0)),
            y=alt.Y("recall:Q", title="Share of bad labels found", axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 1])),
        )
        bars = points.mark_bar(color=TEAL, size=46, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            tooltip=["reviewed:Q", "found:Q", alt.Tooltip("recall:Q", format=".1%")])
        random = points.mark_tick(color=RUST, thickness=3, size=62).encode(
            y=alt.Y("random_recall:Q", title=None))
        st.altair_chart((bars + random).properties(height=210), width="stretch")
        st.caption("Teal bars show model ranking. Orange marks show expected recall under random selection.")
    with right:
        choice = st.radio("Review capacity", review.capacity.tolist(), index=len(review) // 2,
                          format_func=lambda x: f"{x:.0%}", horizontal=True)
        row = review[review.capacity == choice].iloc[0]
        st.markdown(f"**{int(row.found)} of the {int(row.reviewed)} highest-scored records** "
                    f"had a bad-credit label. That captures **{row.recall:.1%}** of all "
                    "bad-credit labels in the test set.")
        st.write(f"Per 100 reviewed, this is {row.per_100:.1f} bad labels, compared with "
                 f"{row.random_per_100:.1f} expected under random selection.")


def explore():
    st.subheader("How do historical labels vary?")
    if not Path("data/german.data").is_file():
        st.info("Run `python train.py` in the project folder to prepare the training sample.")
        return
    frame = eda.training_data()
    st.caption(f"Training sample only · {len(frame):,} records · "
               f"{frame.bad.mean():.1%} carry a bad-credit label. These comparisons describe "
               "groups and cannot establish cause and effect.")
    options = {"months": "Loan term", "amount": "Loan amount", "checking": "Checking account",
               "employment": "Employment length", "purpose": "Loan purpose"}
    field = st.radio("Group by", list(options), horizontal=True, format_func=options.get)
    if field == "months":
        group = eda.term_bands(frame.months).cat.rename_categories(lambda s: f"{s} months")
    elif field == "amount":
        median = frame.amount.median()
        group = pd.cut(frame.amount, bins=[0, median, float("inf")],
                       labels=[f"Up to {median:,.0f} DM", f"Over {median:,.0f} DM"])
    else:
        group = frame[field]
    agg = frame.groupby(group.rename("group"), observed=True).bad.agg(
        Records="size", Bad="sum", Rate="mean").reset_index()
    if "choices" in serving.FIELDS[field]:
        agg["group"] = agg.group.map(serving.FIELDS[field]["choices"])
    chart = alt.Chart(agg).mark_bar(color=TEAL, size=21).encode(
        x=percent("Rate:Q", "Share with a bad-credit label"),
        y=alt.Y("group:N", title=None, sort=None, axis=alt.Axis(labelLimit=210)),
        tooltip=["group:N", "Records:Q", "Bad:Q", alt.Tooltip("Rate:Q", format=".1%")])
    base = alt.Chart(pd.DataFrame({"base": [frame.bad.mean()]})).mark_rule(
        color=RUST, strokeDash=[5, 4], strokeWidth=2).encode(x=alt.X("base:Q", title=None))
    st.altair_chart((chart + base).properties(height=max(140, 35 * len(agg))), width="stretch")
    st.caption("The dashed line marks the overall training rate. Estimates for small groups are less precise.")
    st.dataframe(agg.rename(columns={"group": options[field]}).assign(Rate=agg.Rate.map("{:.1%}".format)),
                 hide_index=True, width="stretch")


def scenario_input(name, default):
    meta = serving.FIELDS[name]
    key = f"scenario_{name}"
    if "choices" in meta:
        choices = list(meta["choices"])
        return st.selectbox(meta["label"], choices, index=choices.index(default),
                            format_func=meta["choices"].get, key=key)
    return st.number_input(meta["label"], min_value=meta["min"], max_value=meta["max"],
                           value=default, step=1, key=key)


def restore_example():
    for key, value in serving.example().items():
        st.session_state[f"scenario_{key}"] = value


def simulate(report):
    st.subheader("Try a fictional loan")
    st.caption("Use invented values only. The score updates as you edit. DM means Deutsche Mark.")
    inputs, output = st.columns([2, 3], gap="large")
    with inputs:
        example = serving.example()
        values = {k: scenario_input(k, example[k]) for k in ("amount", "months", "checking", "history")}
        with st.expander("Other model inputs"):
            for key, value in example.items():
                if key not in values:
                    values[key] = scenario_input(key, value)
        st.button("Restore example", on_click=restore_example)
    with output:
        try:
            result = serving.score(values)
        except (FileNotFoundError, ValueError):
            st.error("Could not score this example. Run `python train.py` and restart the dashboard.")
            return
        if result["version"] != report["version"]:
            st.error("The report and model versions differ. Restart with a matching model and report.")
            return
        st.metric("Estimated probability of a historical bad-credit label", f"{result['score']:.1%}")
        st.caption(f"Training reference score · {result['baseline']:.1%}. "
                   "Each bar shows a contribution in percentage points relative to that reference. "
                   "Contributions describe model behavior and cannot establish cause and effect.")
        effects = pd.DataFrame(result["contributions"])
        effects["label"] = effects.feature.map(lambda k: serving.FIELDS[k]["label"])
        effects["points"] = 100 * effects.contribution
        effects = effects.sort_values("points", key=abs, ascending=False)
        chart = alt.Chart(effects.head(6)).mark_bar(size=17).encode(
            x=alt.X("points:Q", title="Six largest contributions (percentage points)"),
            y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=155)),
            color=alt.condition("datum.points > 0", alt.value(RUST), alt.value(TEAL)),
            tooltip=[alt.Tooltip("label:N", title="Feature"),
                     alt.Tooltip("points:Q", title="Percentage points", format="+.2f")])
        st.altair_chart(chart.properties(height=215), width="stretch")
        with st.expander("All feature contributions"):
            st.dataframe(pd.DataFrame({"Feature": effects.label,
                                        "Percentage points": effects.points.map("{:+.2f}".format)}),
                         hide_index=True, width="stretch")


def performance(report):
    st.subheader("Model comparison")
    st.caption("The lowest mean Brier score across five training folds selected the model. "
               "Validation scores are shown for context only.")
    metric = st.radio("Comparison metric", list(METRICS), index=2, format_func=METRICS.get, horizontal=True)
    rows = []
    for candidate in report["candidates"]:
        cv = candidate["cv"][metric]
        rows.append({"Candidate": candidate["name"], "CV mean": cv["mean"],
                     "Fold SD": cv["sd"], "Validation": candidate["validation"][metric]})
    table = pd.DataFrame(rows).sort_values("CV mean", ascending=metric == "brier")
    st.dataframe(table.round(4), hide_index=True, width="stretch", height=260)
    if not report.get("test"):
        return
    curves = report["test"]["curves"]
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Calibration")
        st.caption("Points above the diagonal indicate underestimation. Larger points represent more test cases.")
        diagonal = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(
            color=SLATE, strokeDash=[5, 4]).encode(
                x=alt.X("x:Q", title=None), y=alt.Y("x:Q", title=None))
        points = alt.Chart(pd.DataFrame(curves["calibration"])).mark_circle(color=TEAL).encode(
            x=percent("predicted:Q", "Mean prediction"),
            y=alt.Y("observed:Q", title="Observed share", axis=alt.Axis(format=".0%")),
            size=alt.Size("n:Q", legend=None, scale=alt.Scale(range=[45, 360])),
            tooltip=[alt.Tooltip(f"{k}:Q", format=".1%") for k in ("predicted", "observed")] + ["n:Q"])
        st.altair_chart((points + diagonal).properties(height=245), width="stretch")
    with right:
        st.subheader("Precision and recall")
        st.caption("The curve shows the trade-off between finding more bad labels and avoiding false alarms.")
        data = pd.DataFrame(curves["pr"]).reset_index()
        curve = alt.Chart(data).mark_line(color=TEAL, strokeWidth=2.5).encode(
            x=percent("recall:Q", "Recall"),
            y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%")), order="index:Q")
        st.altair_chart(curve.properties(height=245), width="stretch")
    with st.expander("Test results at a 0.50 score threshold"):
        metrics = report["test"]["metrics"]
        for col, key in zip(st.columns(3), ("precision", "recall", "f1")):
            col.metric(key.capitalize(), f"{metrics[key]:.3f}")
        st.caption("A score of 0.50 or higher counts as positive. The overview instead reviews "
                   "a fixed share of the highest scores.")


def monitoring(report):
    st.subheader("Simulated changes to loan terms")
    st.caption("One scenario adds 12 months to every term, capped at 72 months. Another hides "
               "20% of terms at random. Both use only the training sample.")
    drift = pd.DataFrame(report["drift"])
    chart = alt.Chart(drift).mark_bar(color=TEAL, size=24).encode(
        x=percent("mean_score:Q", "Average model score"),
        y=alt.Y("scenario:N", title=None, sort=None, axis=alt.Axis(labelLimit=220)),
        tooltip=["scenario:N", alt.Tooltip("mean_score:Q", format=".2%")])
    st.altair_chart(chart.properties(height=max(130, len(drift) * 45)), width="stretch")
    st.dataframe(pd.DataFrame({
        "Scenario": drift.scenario, "Mean months": drift.mean_months.round(1),
        "Missing terms": drift.missing_rate.map("{:.1%}".format),
        "Term KS": drift.ks_months.round(3), "Mean score": drift.mean_score.map("{:.2%}".format),
    }), hide_index=True, width="stretch")
    st.write("The Kolmogorov–Smirnov (KS) statistic measures the largest gap between the "
             "cumulative distributions of observed loan terms in the scenario and the training sample. "
             "It ranges from zero to one. A distribution shift alone cannot tell us whether accuracy changed.")


def main():
    st.set_page_config(page_title="Credit risk lab · German Credit", layout="wide")
    st.html("""
    <header style="background:#11383f;color:#fff;padding:1.25rem 1.65rem;border-radius:12px">
      <div style="font-size:0.76rem;font-weight:600;letter-spacing:.14em;color:#94e2d2">
        UCI GERMAN CREDIT &nbsp; / &nbsp; HISTORICAL BENCHMARK
      </div>
      <h1 style="color:#fff;font-size:2.1rem;padding:.3rem 0">Credit risk lab</h1>
      <div style="color:#dbece9">These historical labels have no defined default horizon.
      For education only. Do not use for lending decisions.</div>
    </header>
    """)
    if not REPORT.exists():
        st.info("Restore reports/evaluation.json from the repository to view the experiment.")
        return
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    tabs = st.tabs(["Overview", "Explore", "Simulator", "Performance & calibration", "Monitoring"])
    with tabs[0]:
        overview(report)
    with tabs[1]:
        explore()
    with tabs[2]:
        simulate(report)
    with tabs[3]:
        performance(report)
    with tabs[4]:
        monitoring(report)
    st.caption(f"UCI Statlog German Credit · Hans Hofmann · Model version {report['version']}")


if __name__ == "__main__":
    main()
