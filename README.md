# ShiftLab

ShiftLab is a local-first applied ML monitoring project that demonstrates how a healthcare-style prediction model can become less reliable when incoming data changes over time.

The project walks through the full lifecycle:

```text
messy data -> cleaning -> training -> evaluation -> monitoring -> drift detection -> retraining -> comparison
```

The MVP uses the UCI CDC Diabetes Health Indicators dataset for binary diabetes risk prediction. When the dataset cannot be downloaded, ShiftLab uses a deterministic synthetic fallback with the same feature shape so the workflow still runs locally.

## What It Shows

- A baseline model trained on historical patient-style data.
- A controlled incoming data shift that overrepresents older, higher-risk patients.
- Feature drift, missingness drift, and target distribution drift checks.
- Model degradation analysis on shifted incoming data.
- Retraining with updated labeled data.
- Original vs retrained model comparison.
- A Streamlit dashboard and generated HTML monitoring report.

## Project Structure

```text
configs/default.yaml          Workflow configuration
app.py                        Streamlit dashboard
src/shiftlab/data.py          Dataset loading, messy-data simulation, cleaning
src/shiftlab/modeling.py      Training and model artifact helpers
src/shiftlab/drift.py         Feature, missingness, and target drift detection
src/shiftlab/shift.py         Controlled incoming-data shift simulation
src/shiftlab/retraining.py    Retraining comparison and recommendation logic
src/shiftlab/reporting.py     JSON and HTML report generation
src/shiftlab/pipeline.py      CLI entrypoint
tests/                        Unit and smoke tests
artifacts/                    Generated local outputs
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run The Workflow

```bash
python -m shiftlab.pipeline run --config configs/default.yaml
```

This creates:

```text
artifacts/data/raw_diabetes.csv
artifacts/data/prepared_diabetes.parquet
artifacts/data/incoming_shifted.parquet
artifacts/models/original_model.joblib
artifacts/models/retrained_model.joblib
artifacts/reports/baseline_metrics.json
artifacts/reports/drift_report.json
artifacts/reports/degradation_report.json
artifacts/reports/retraining_comparison.json
artifacts/reports/shiftlab_report.html
```

Regenerate the HTML report from existing JSON artifacts:

```bash
python -m shiftlab.pipeline report --config configs/default.yaml
```

## Launch The Dashboard

```bash
streamlit run app.py
```

The dashboard shows the dataset/task, cleaning summary, baseline metrics, shift scenario, drift ranking, performance degradation, retraining comparison, and final recommendation.

![ShiftLab dashboard overview](docs/screenshots/dashboard-overview.png)

![ShiftLab drift dashboard](docs/screenshots/dashboard-drift.png)

## Demo Walkthrough

1. Run the pipeline from a clean checkout.
2. Open the Streamlit dashboard.
3. Start on `Overview` to see baseline performance, incoming shift impact, and the final recommendation.
4. Open `Drift` to review which features changed most between historical and incoming data.
5. Open `Degradation` to compare original model performance before and after shift.
6. Open `Retraining` to compare the original and retrained models on the same shifted holdout set.
7. Open `Report` to launch the generated HTML monitoring report.

Current generated run:

- Public UCI CSV cache: 253,680 rows.
- Demo workflow sample: 60,000 cleaned rows.
- Baseline AUROC: 0.829.
- Shifted AUROC: 0.638.
- Drift detected in 3 input features.
- Final recommendation: `promote_retrained`.

## Dataset And Task

ShiftLab is framed as a healthcare risk prediction workflow. The intended public dataset is:

> CDC Diabetes Health Indicators [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53919

Each row represents one survey respondent. The target is `Diabetes_binary`, where `1` means diabetes or prediabetes and `0` means no diabetes. Features include health indicators such as blood pressure, cholesterol, BMI, physical activity, general health, demographics, education, and income.

## Drift Scenario

The default scenario is `older_higher_risk_population`.

The incoming data batch is created by:

- Overrepresenting older respondents.
- Overrepresenting higher BMI respondents.
- Increasing prevalence of high blood pressure, high cholesterol, and poorer general health.
- Increasing missingness for selected health measurements.
- Under-recording selected risk indicators for some positive incoming cases.
- Increasing the positive class prevalence through stratified resampling.

This mimics a model trained on one historical population being used later in a higher-risk population.

## Metrics

ShiftLab reports more than accuracy because healthcare-style risk prediction needs recall-oriented evaluation.

Baseline and shifted evaluations include:

- Accuracy
- Precision
- Recall
- F1
- F2
- AUROC
- Average precision
- Brier score
- Confusion matrix

The operating threshold is selected on validation data by maximizing F2.

## Drift Detection

ShiftLab compares historical training data to incoming shifted data.

Numeric and ordinal features:

- Population Stability Index
- Kolmogorov-Smirnov statistic
- Missing-rate delta

Binary and categorical features:

- Jensen-Shannon divergence
- Proportion changes
- Missing-rate delta

Target drift is reported separately when labels are available.

## Recommendation Logic

The final recommendation combines:

- Number and severity of drifted features.
- Whether original model performance degraded on shifted data.
- Whether retraining improved shifted-population performance.
- Whether retraining caused historical performance regressions.

Possible actions:

- `keep_original`
- `monitor`
- `retrain_candidate`
- `promote_retrained`

## Testing

```bash
pytest
```

The tests cover schema validation, leak-free stratified splitting, shift simulation, drift detection, metric calculations, degradation flags, and a small full-pipeline smoke run.

## Limitations

- The incoming production stream is simulated.
- Labels are available for the demo incoming batch so degradation and retraining can be evaluated.
- The baseline model is intentionally simple and interpretable.
- The recommendation is a decision support output, not an automatic production promotion.
- The synthetic fallback is for offline reproducibility and should not replace the public dataset for final presentation.