"""Streamlit dashboard for ShiftLab."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from shiftlab.pipeline import artifact_paths, load_config, run_pipeline  # noqa: E402
from shiftlab.reporting import read_json  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "default.yaml"


def main() -> None:
    st.set_page_config(
        page_title="ShiftLab",
        page_icon="SL",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    config = load_config(CONFIG_PATH)
    paths = artifact_paths(config)

    with st.sidebar:
        st.markdown("## ShiftLab")
        st.caption("Local ML monitoring workflow")
        run_requested = st.button("Run pipeline", type="primary", use_container_width=True)
        st.divider()
        st.markdown("**Dataset**")
        st.write("CDC Diabetes Health Indicators")
        st.markdown("**Target**")
        st.write("Binary diabetes risk")
        st.markdown("**Artifacts**")
        st.code("artifacts/", language=None)

    if run_requested or not _artifacts_ready(paths):
        with st.spinner("Running ShiftLab workflow..."):
            run_pipeline(CONFIG_PATH)

    data_quality = read_json(paths["data_quality"])
    baseline = read_json(paths["baseline"])
    drift = read_json(paths["drift"])
    degradation = read_json(paths["degradation"])
    retraining = read_json(paths["retraining"])
    recommendation = read_json(paths["recommendation"])

    _header(data_quality, recommendation)
    tabs = st.tabs(["Overview", "Drift", "Degradation", "Retraining", "Report"])
    with tabs[0]:
        _overview(data_quality, baseline, drift, degradation, retraining, recommendation)
    with tabs[1]:
        _shift_section(drift)
        _drift_section(drift)
    with tabs[2]:
        _degradation_section(degradation)
    with tabs[3]:
        _retraining_section(retraining)
    with tabs[4]:
        _recommendation_section(recommendation, paths["html"], data_quality)


def _header(data_quality: dict, recommendation: dict) -> None:
    action = recommendation["action"].replace("_", " ").title()
    action_class = recommendation["action"].replace("_", "-")
    dataset = data_quality["dataset"]
    source = "Synthetic fallback" if dataset.get("fallback_used") else "UCI CDC Diabetes"
    st.markdown(
        f"""
        <div class="topbar">
          <div>
            <h1>ShiftLab</h1>
            <p>Dataset shift, degradation checks, and retraining comparison for tabular ML.</p>
          </div>
          <div class="status-pill {action_class}">{action}</div>
        </div>
        <div class="source-line">
          <span>{source}</span>
          <span>{data_quality["cleaning"]["rows_after"]:,} cleaned rows</span>
          <span>{data_quality["class_balance"]["prepared_positive_rate"]:.1%} positive class</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _overview(
    data_quality: dict,
    baseline: dict,
    drift: dict,
    degradation: dict,
    retraining: dict,
    recommendation: dict,
) -> None:
    metrics = baseline["historical_test"]
    incoming = degradation["incoming_test"]
    updated = retraining["retrained_on_incoming"]
    summary = drift["summary"]

    st.markdown("### Monitoring Snapshot")
    cols = st.columns(5)
    cols[0].metric("Baseline AUROC", _fmt(metrics["auroc"]))
    cols[1].metric("Shifted AUROC", _fmt(incoming["auroc"]), _delta(incoming["auroc"], metrics["auroc"]))
    cols[2].metric("Drifted Features", summary["drifted_features"])
    cols[3].metric("Retrained F2", _fmt(updated["fbeta_2"]))
    cols[4].metric("Incoming Test", f"{data_quality['splits']['incoming_test']:,}")

    left, right = st.columns([1.35, 1])
    with left:
        _baseline_section(baseline, compact=True)
    with right:
        _recommendation_panel(recommendation)

    st.markdown("### Workflow Counts")
    split_frame = pd.DataFrame(
        [
            {"split": "Historical train", "rows": data_quality["splits"]["historical_train"]},
            {"split": "Historical test", "rows": data_quality["splits"]["historical_test"]},
            {"split": "Incoming retrain", "rows": data_quality["splits"]["incoming_retrain"]},
            {"split": "Incoming test", "rows": data_quality["splits"]["incoming_test"]},
        ]
    )
    fig = px.bar(
        split_frame,
        x="rows",
        y="split",
        orientation="h",
        text="rows",
        color="split",
        color_discrete_sequence=["#335c67", "#6f7f87", "#2d6a4f", "#b75d00"],
        title="Data Used Across The Lifecycle",
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(showlegend=False, height=320, margin=dict(l=8, r=28, t=48, b=8))
    st.plotly_chart(fig, use_container_width=True)


def _baseline_section(baseline: dict, *, compact: bool = False) -> None:
    st.markdown("### Baseline Model Performance")
    metrics = baseline["historical_test"]
    cols = st.columns(5 if not compact else 4)
    cols[0].metric("AUROC", _fmt(metrics["auroc"]))
    cols[1].metric("Recall", _fmt(metrics["recall"]))
    cols[2].metric("F1", _fmt(metrics["f1"]))
    cols[3].metric("F2", _fmt(metrics["fbeta_2"]))
    if not compact:
        cols[4].metric("Threshold", _fmt(metrics["threshold"]))

    left, right = st.columns([2, 1])
    with left:
        df = _metric_frame(
            {
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "F2": metrics["fbeta_2"],
                "AUROC": metrics["auroc"],
                "Avg precision": metrics["average_precision"],
            },
            label="Historical test",
        )
        st.plotly_chart(_metric_bar(df, "Baseline metrics"), use_container_width=True)
    with right:
        st.plotly_chart(
            _confusion_matrix(metrics["confusion_matrix"], "Baseline confusion matrix"),
            use_container_width=True,
        )


def _shift_section(drift: dict) -> None:
    st.markdown("### Incoming Shift Scenario")
    shift = drift.get("shift", {})
    scenario = shift.get("scenario", {})
    st.info(scenario.get("description", "Shift scenario metadata was not found."))
    scenario_rows = []
    for line in shift.get("summary_text", []):
        if " changed from " in line:
            label, _, value = line.partition(" changed from ")
            scenario_rows.append({"finding": label.rstrip("."), "detail": value.rstrip(".")})
        elif "under-recorded" in line:
            scenario_rows.append(
                {
                    "finding": "Under-recorded risk indicators",
                    "detail": line.removeprefix("Risk indicators were ").rstrip("."),
                }
            )
        else:
            scenario_rows.append({"finding": "Scenario note", "detail": line.rstrip(".")})
    if scenario_rows:
        st.dataframe(pd.DataFrame(scenario_rows), hide_index=True, use_container_width=True)


def _drift_section(drift: dict) -> None:
    st.markdown("### Drift Detection")
    summary = drift["summary"]
    cols = st.columns(4)
    cols[0].metric("Features checked", summary["features_checked"])
    cols[1].metric("Drifted features", summary["drifted_features"])
    cols[2].metric("High drift", summary["high_drift_features"])
    cols[3].metric(
        "Target delta",
        f"{drift['target'].get('positive_rate_delta', 0):+.1%}",
    )

    features = pd.DataFrame(drift["features"])
    features["severity_score"] = features.apply(_severity_score, axis=1)
    features["missing_delta_pct"] = features["missing_rate_delta"].fillna(0) * 100
    top = features.head(12)
    fig = px.bar(
        top,
        x="severity_score",
        y="feature",
        color="drift_level",
        orientation="h",
        title="Largest Feature Shifts",
        labels={"severity_score": "Drift severity", "feature": ""},
        color_discrete_map={
            "high": "#b75d00",
            "medium": "#006d77",
            "low": "#779cab",
            "none": "#ccd5dc",
        },
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=430, margin=dict(l=8, r=8, t=48, b=8))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        features[
            [
                "feature",
                "feature_type",
                "drift_level",
                "psi",
                "ks_statistic",
                "js_divergence",
                "missing_rate_reference",
                "missing_rate_incoming",
                "missing_delta_pct",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def _degradation_section(degradation: dict) -> None:
    st.markdown("### Performance Degradation")
    historical = degradation["historical_test"]
    incoming = degradation["incoming_test"]
    comparison = pd.DataFrame(
        [
            {"metric": "AUROC", "Historical": historical["auroc"], "Incoming shifted": incoming["auroc"]},
            {"metric": "Recall", "Historical": historical["recall"], "Incoming shifted": incoming["recall"]},
            {"metric": "F1", "Historical": historical["f1"], "Incoming shifted": incoming["f1"]},
            {"metric": "F2", "Historical": historical["fbeta_2"], "Incoming shifted": incoming["fbeta_2"]},
            {
                "metric": "Avg precision",
                "Historical": historical["average_precision"],
                "Incoming shifted": incoming["average_precision"],
            },
        ]
    )
    fig = px.bar(
        comparison.melt(id_vars="metric", var_name="evaluation", value_name="score"),
        x="metric",
        y="score",
        color="evaluation",
        barmode="group",
        title="Original Model Before And After Shift",
        range_y=[0, 1],
        color_discrete_sequence=["#335c67", "#b75d00"],
    )
    fig.update_layout(height=430, margin=dict(l=8, r=8, t=48, b=8))
    st.plotly_chart(fig, use_container_width=True)
    status = "Degradation threshold crossed" if degradation["degraded"] else "No threshold crossed"
    st.warning(f"{status}. {' '.join(degradation['reasons'])}")

    cm_left, cm_right = st.columns(2)
    with cm_left:
        st.plotly_chart(
            _confusion_matrix(historical["confusion_matrix"], "Original on historical test"),
            use_container_width=True,
        )
    with cm_right:
        st.plotly_chart(
            _confusion_matrix(incoming["confusion_matrix"], "Original on shifted test"),
            use_container_width=True,
        )


def _retraining_section(retraining: dict) -> None:
    st.markdown("### Retraining Comparison")
    original = retraining["original_on_incoming"]
    updated = retraining["retrained_on_incoming"]
    comparison = pd.DataFrame(
        [
            {"metric": "AUROC", "Original": original["auroc"], "Retrained": updated["auroc"]},
            {"metric": "Recall", "Original": original["recall"], "Retrained": updated["recall"]},
            {"metric": "F1", "Original": original["f1"], "Retrained": updated["f1"]},
            {"metric": "F2", "Original": original["fbeta_2"], "Retrained": updated["fbeta_2"]},
            {
                "metric": "Avg precision",
                "Original": original["average_precision"],
                "Retrained": updated["average_precision"],
            },
        ]
    )
    left, right = st.columns([2, 1])
    with left:
        fig = px.bar(
            comparison.melt(id_vars="metric", var_name="model", value_name="score"),
            x="metric",
            y="score",
            color="model",
            barmode="group",
            title="Original vs Retrained on Shifted Test Data",
            range_y=[0, 1],
            color_discrete_sequence=["#52616b", "#2d6a4f"],
        )
        fig.update_layout(height=430, margin=dict(l=8, r=8, t=48, b=8))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.plotly_chart(
            _confusion_matrix(updated["confusion_matrix"], "Retrained confusion matrix"),
            use_container_width=True,
        )

    promotion = retraining["promotion_recommendation"]
    st.success(f"Retraining decision: {promotion['action'].replace('_', ' ').title()}.")
    st.dataframe(pd.DataFrame({"reason": promotion["reasons"]}), hide_index=True, use_container_width=True)


def _recommendation_section(recommendation: dict, html_path: Path, data_quality: dict) -> None:
    st.markdown("### Final Recommendation")
    _recommendation_panel(recommendation)
    st.markdown("### Cleaning Notes")
    cleaning = data_quality["cleaning"]
    st.dataframe(
        pd.DataFrame(
            [
                {"item": "Rows before cleaning", "value": cleaning["rows_before"]},
                {"item": "Rows after cleaning", "value": cleaning["rows_after"]},
                {"item": "Duplicates removed", "value": cleaning["duplicates_removed"]},
                {
                    "item": "Invalid values set missing",
                    "value": sum(cleaning.get("invalid_values_set_missing", {}).values()),
                },
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.link_button("Open HTML report", html_path.resolve().as_uri(), use_container_width=True)


def _recommendation_panel(recommendation: dict) -> None:
    action = recommendation["action"].replace("_", " ").title()
    st.markdown(f"#### Recommendation: {action}")
    st.dataframe(pd.DataFrame({"reason": recommendation["reasons"]}), hide_index=True, use_container_width=True)


def _metric_frame(values: dict[str, float], *, label: str) -> pd.DataFrame:
    return pd.DataFrame(
        [{"metric": metric, "score": score, "evaluation": label} for metric, score in values.items()]
    )


def _metric_bar(df: pd.DataFrame, title: str) -> go.Figure:
    fig = px.bar(
        df,
        x="metric",
        y="score",
        color="evaluation",
        title=title,
        range_y=[0, 1],
        color_discrete_sequence=["#335c67"],
    )
    fig.update_layout(height=350, margin=dict(l=8, r=8, t=48, b=8))
    return fig


def _confusion_matrix(matrix: dict[str, int], title: str) -> go.Figure:
    values = [
        [matrix["true_negative"], matrix["false_positive"]],
        [matrix["false_negative"], matrix["true_positive"]],
    ]
    fig = px.imshow(
        values,
        text_auto=True,
        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
        x=["No diabetes", "Diabetes"],
        y=["No diabetes", "Diabetes"],
        color_continuous_scale=["#f3f7f8", "#335c67"],
        title=title,
    )
    fig.update_layout(height=350, margin=dict(l=8, r=8, t=48, b=8))
    return fig


def _severity_score(row: pd.Series) -> float:
    level_base = {"none": 0, "low": 1, "medium": 2, "high": 3}[row["drift_level"]]
    values = [
        row.get("psi") or 0,
        row.get("ks_statistic") or 0,
        row.get("js_divergence") or 0,
        abs(row.get("missing_rate_delta") or 0),
    ]
    return level_base + max(values)


def _artifacts_ready(paths: dict[str, Path]) -> bool:
    required = [
        paths["data_quality"],
        paths["baseline"],
        paths["drift"],
        paths["degradation"],
        paths["retraining"],
        paths["recommendation"],
        paths["html"],
    ]
    return all(path.exists() for path in required)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _delta(current: float | None, reference: float | None) -> str | None:
    if current is None or reference is None:
        return None
    return f"{current - reference:+.3f}"


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --ink: #152026;
          --muted: #64727b;
          --line: #dbe3e8;
          --panel: #f6f8fa;
          --teal: #335c67;
          --orange: #b75d00;
          --green: #2d6a4f;
        }
        .block-container {
          padding-top: 2rem;
          padding-bottom: 3rem;
          max-width: 1220px;
        }
        .topbar {
          display: flex;
          align-items: flex-start;
          justify-content: space-between;
          gap: 1.5rem;
          padding-bottom: 1rem;
          border-bottom: 1px solid var(--line);
          margin-bottom: 0.75rem;
        }
        .topbar h1 {
          font-size: 2.35rem;
          margin: 0.1rem 0 0.2rem;
          letter-spacing: 0;
          color: var(--ink);
        }
        .topbar p {
          margin: 0;
          color: var(--muted);
          font-size: 1rem;
        }
        .eyebrow {
          color: var(--teal);
          font-size: 0.9rem;
          font-weight: 700;
          text-transform: none;
          letter-spacing: 0;
          margin-bottom: 0.15rem;
        }
        .source-line {
          display: flex;
          gap: 0.75rem;
          flex-wrap: wrap;
          margin: 0.8rem 0 1.1rem;
          color: var(--muted);
          font-size: 0.92rem;
        }
        .source-line span {
          border: 1px solid var(--line);
          background: var(--panel);
          border-radius: 6px;
          padding: 0.35rem 0.55rem;
        }
        .status-pill {
          border-radius: 6px;
          border: 1px solid var(--line);
          padding: 0.55rem 0.75rem;
          font-size: 0.9rem;
          font-weight: 700;
          white-space: nowrap;
          color: var(--ink);
          background: #ffffff;
        }
        .status-pill.retrain-candidate {
          color: #7a3d00;
          border-color: #e6b57a;
          background: #fff7ed;
        }
        .status-pill.promote-retrained {
          color: var(--green);
          border-color: #a8d5bd;
          background: #effaf4;
        }
        .status-pill.monitor {
          color: var(--teal);
          border-color: #a8c3ca;
          background: #f0f7f8;
        }
        .status-pill.keep-original {
          color: #48545b;
          background: #f6f8fa;
        }
        div[data-testid="stMetric"] {
          background: #ffffff;
          border: 1px solid var(--line);
          border-radius: 8px;
          padding: 0.75rem 0.85rem;
        }
        div[data-testid="stMetricLabel"] p {
          color: var(--muted);
          font-size: 0.82rem;
        }
        div[data-testid="stMetricValue"] {
          color: var(--ink);
          font-size: 1.45rem;
        }
        .stTabs [data-baseweb="tab-list"] {
          gap: 0.4rem;
          border-bottom: 1px solid var(--line);
        }
        .stTabs [data-baseweb="tab"] {
          border-radius: 6px 6px 0 0;
          padding: 0.55rem 0.8rem;
        }
        .stDataFrame {
          border: 1px solid var(--line);
          border-radius: 8px;
          overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
