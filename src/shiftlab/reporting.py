"""JSON and HTML report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Template

from shiftlab.schema import json_safe


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_html_report(path: Path, context: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    template = Template(HTML_TEMPLATE)
    path.write_text(template.render(**json_safe(context)), encoding="utf-8")


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ShiftLab Monitoring Report</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #182026;
      --muted: #52616b;
      --line: #d9e2e8;
      --panel: #f6f8fa;
      --accent: #006d77;
      --warn: #b75d00;
      --good: #26734d;
    }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: #ffffff;
      line-height: 1.5;
    }
    main {
      max-width: 1100px;
      margin: 0 auto;
      padding: 32px 24px 56px;
    }
    header {
      border-bottom: 1px solid var(--line);
      margin-bottom: 28px;
      padding-bottom: 18px;
    }
    h1, h2, h3 {
      line-height: 1.15;
      margin: 0 0 12px;
    }
    h1 {
      font-size: 34px;
    }
    h2 {
      margin-top: 30px;
      font-size: 22px;
    }
    p {
      color: var(--muted);
      margin: 0 0 12px;
    }
    table {
      border-collapse: collapse;
      width: 100%;
      margin: 12px 0 18px;
      font-size: 14px;
    }
    th, td {
      border: 1px solid var(--line);
      padding: 9px 10px;
      text-align: left;
    }
    th {
      background: var(--panel);
    }
    .summary {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin: 18px 0;
    }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      background: var(--panel);
    }
    .metric strong {
      display: block;
      font-size: 22px;
      color: var(--accent);
    }
    .badge {
      display: inline-block;
      border-radius: 999px;
      padding: 4px 10px;
      background: #e7f4f2;
      color: var(--accent);
      font-weight: 700;
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0;
    }
    .callout {
      border-left: 4px solid var(--accent);
      background: var(--panel);
      padding: 14px 16px;
      margin: 14px 0 18px;
    }
    ul {
      margin-top: 8px;
    }
  </style>
</head>
<body>
<main>
  <header>
    <span class="badge">{{ recommendation.action | replace("_", " ") }}</span>
    <h1>ShiftLab Monitoring Report</h1>
    <p>{{ dataset.source_note }}</p>
  </header>

  <section class="summary">
    <div class="metric"><span>Baseline AUROC</span><strong>{{ "%.3f"|format(baseline.auroc or 0) }}</strong></div>
    <div class="metric"><span>Shifted AUROC</span><strong>{{ "%.3f"|format(degradation.incoming_test.auroc or 0) }}</strong></div>
    <div class="metric"><span>Drifted Features</span><strong>{{ drift.summary.drifted_features }}</strong></div>
    <div class="metric"><span>Retrained Shifted F2</span><strong>{{ "%.3f"|format(retraining.retrained_on_incoming.fbeta_2 or 0) }}</strong></div>
  </section>

  <h2>Dataset And Task</h2>
  <p>ShiftLab predicts binary diabetes risk from patient-style health indicators, demographics, and survey responses. Each row represents one person. The workflow treats the original training period as historical data and the shifted batch as incoming production-like data.</p>

  <h2>Cleaning Summary</h2>
  <table>
    <tr><th>Rows before cleaning</th><td>{{ data_quality.cleaning.rows_before }}</td></tr>
    <tr><th>Rows after cleaning</th><td>{{ data_quality.cleaning.rows_after }}</td></tr>
    <tr><th>Duplicates removed</th><td>{{ data_quality.cleaning.duplicates_removed }}</td></tr>
    <tr><th>Fallback dataset used</th><td>{{ dataset.fallback_used }}</td></tr>
  </table>

  <h2>Baseline Model</h2>
  <table>
    <tr><th>Metric</th><th>Historical test</th></tr>
    <tr><td>AUROC</td><td>{{ "%.3f"|format(baseline.auroc or 0) }}</td></tr>
    <tr><td>Recall</td><td>{{ "%.3f"|format(baseline.recall) }}</td></tr>
    <tr><td>F1</td><td>{{ "%.3f"|format(baseline.f1) }}</td></tr>
    <tr><td>F2</td><td>{{ "%.3f"|format(baseline.fbeta_2) }}</td></tr>
  </table>

  <h2>Shift Scenario</h2>
  <div class="callout">{{ shift.scenario.description }}</div>
  <ul>
  {% for line in shift.summary_text %}
    <li>{{ line }}</li>
  {% endfor %}
  </ul>

  <h2>Drift Detection</h2>
  <p>Drift detected in {{ drift.summary.drifted_features }} of {{ drift.summary.features_checked }} checked features.</p>
  <table>
    <tr><th>Feature</th><th>Type</th><th>Level</th><th>PSI</th><th>JS</th><th>Missing delta</th></tr>
    {% for row in drift.features[:10] %}
    <tr>
      <td>{{ row.feature }}</td>
      <td>{{ row.feature_type }}</td>
      <td>{{ row.drift_level }}</td>
      <td>{{ "%.3f"|format(row.psi or 0) }}</td>
      <td>{{ "%.3f"|format(row.js_divergence or 0) }}</td>
      <td>{{ "%.1f%%"|format((row.missing_rate_delta or 0) * 100) }}</td>
    </tr>
    {% endfor %}
  </table>

  <h2>Performance Degradation</h2>
  <table>
    <tr><th>Metric</th><th>Historical</th><th>Incoming shifted</th><th>Drop</th></tr>
    <tr><td>AUROC</td><td>{{ "%.3f"|format(degradation.historical_test.auroc or 0) }}</td><td>{{ "%.3f"|format(degradation.incoming_test.auroc or 0) }}</td><td>{{ "%.3f"|format(degradation.metric_drops.auroc or 0) }}</td></tr>
    <tr><td>Recall</td><td>{{ "%.3f"|format(degradation.historical_test.recall) }}</td><td>{{ "%.3f"|format(degradation.incoming_test.recall) }}</td><td>{{ "%.3f"|format(degradation.metric_drops.recall) }}</td></tr>
    <tr><td>F1</td><td>{{ "%.3f"|format(degradation.historical_test.f1) }}</td><td>{{ "%.3f"|format(degradation.incoming_test.f1) }}</td><td>{{ "%.3f"|format(degradation.metric_drops.f1) }}</td></tr>
    <tr><td>F2</td><td>{{ "%.3f"|format(degradation.historical_test.fbeta_2) }}</td><td>{{ "%.3f"|format(degradation.incoming_test.fbeta_2) }}</td><td>{{ "%.3f"|format(degradation.metric_drops.fbeta_2) }}</td></tr>
  </table>

  <h2>Retraining Comparison</h2>
  <table>
    <tr><th>Metric on shifted test</th><th>Original</th><th>Retrained</th><th>Improvement</th></tr>
    <tr><td>AUROC</td><td>{{ "%.3f"|format(retraining.original_on_incoming.auroc or 0) }}</td><td>{{ "%.3f"|format(retraining.retrained_on_incoming.auroc or 0) }}</td><td>{{ "%.3f"|format(retraining.incoming_improvements.auroc or 0) }}</td></tr>
    <tr><td>Recall</td><td>{{ "%.3f"|format(retraining.original_on_incoming.recall) }}</td><td>{{ "%.3f"|format(retraining.retrained_on_incoming.recall) }}</td><td>{{ "%.3f"|format(retraining.incoming_improvements.recall) }}</td></tr>
    <tr><td>F1</td><td>{{ "%.3f"|format(retraining.original_on_incoming.f1) }}</td><td>{{ "%.3f"|format(retraining.retrained_on_incoming.f1) }}</td><td>{{ "%.3f"|format(retraining.incoming_improvements.f1) }}</td></tr>
    <tr><td>F2</td><td>{{ "%.3f"|format(retraining.original_on_incoming.fbeta_2) }}</td><td>{{ "%.3f"|format(retraining.retrained_on_incoming.fbeta_2) }}</td><td>{{ "%.3f"|format(retraining.incoming_improvements.fbeta_2) }}</td></tr>
  </table>

  <h2>Recommendation</h2>
  <div class="callout">
    <strong>{{ recommendation.action | replace("_", " ") }}</strong>
    <ul>
    {% for reason in recommendation.reasons %}
      <li>{{ reason }}</li>
    {% endfor %}
    </ul>
  </div>

  <h2>Limitations</h2>
  <p>This is a local applied ML monitoring prototype. The incoming data stream is simulated, labels are available for the demo batch, and retraining recommendations should be reviewed before production promotion.</p>
</main>
</body>
</html>
"""
