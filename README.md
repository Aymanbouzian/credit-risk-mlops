# Credit risk lab

[![Credit lab checks](https://github.com/Aymanbouzian/credit-risk-mlops/actions/workflows/checks.yml/badge.svg)](https://github.com/Aymanbouzian/credit-risk-mlops/actions/workflows/checks.yml)

**How much can a team learn by reviewing just 10% of a sample?** In a holdout of 200 historical credit records, the 20 highest scores identified **13 of 60 adverse labels**, compared with 6 expected from random selection. The other 47 were outside that review budget.

[Watch the 26-second demo](reports/demo.mp4) · [Read the model card](MODEL_CARD.md) · [Explore the notebook](notebooks/01_eda.ipynb) · [Inspect all results](reports/evaluation.json)

![Dashboard with held-out results, confidence intervals and an interactive review budget](reports/dashboard.png)

This is an educational experiment using [UCI Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) by Hans Hofmann. It estimates a historical label with no specified default horizon. Use only fictional examples. The data and model are unsuitable for real lending decisions.

## What the experiment found

I compared logistic regression, random forest, XGBoost, LightGBM and CatBoost, each with raw scores, sigmoid calibration and isotonic calibration. Five shared training folds selected **random forest with sigmoid calibration** by the lowest mean Brier score. The 200 validation records informed earlier feature experiments. Only the frozen model was evaluated on the reserved 200 records.

| Test metric | Estimate | 95% stratified bootstrap interval |
| --- | ---: | ---: |
| ROC AUC | 0.779 | 0.705–0.847 |
| Average precision | 0.596 | 0.501–0.715 |
| Brier score | 0.166 | 0.140–0.193 |

Calibration helped the forest on average across the training folds, but the raw forest did slightly better on validation. The [model card](MODEL_CARD.md) explains that variation, subgroup uncertainty, three case explanations and the limits of the random split.

![Precision and recall alongside ten calibration bands on the reserved sample](reports/performance.png)

## Run the demo

From the repository root, use Docker Compose to build one image and run both local services. The image downloads the checksum-verified UCI data and trains the frozen model during the build. The raw data and trained artifact stay out of Git.

```sh
docker compose build api
docker compose up -d --wait
```

Open the [dashboard](http://127.0.0.1:8501) or [interactive API documentation](http://127.0.0.1:8000/docs). In **Simulator**, change the fictional loan term from 24 to 48 months and compare its contributions with the original example. Use **Restore example** to reset. Stop both services with `docker compose down`.

### Python 3.11 on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1
```

In a second PowerShell window, run the API from the same folder.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --no-access-log
```

On Linux or macOS, use `.venv/bin/python` in place of the Windows interpreter path. The dashboard and API call the same [scoring module](serving.py) independently. Both load the local artifact once. Restart them after retraining. Only load artifacts you built or trust.

### Try the API

Run `python smoke.py` against a running API, or try the following PowerShell example. The example contains all 17 required fields. Unknown categories, extra keys and out-of-range values return HTTP 422.

```powershell
$base = "http://127.0.0.1:8000"
$example = (Invoke-RestMethod "$base/model/info").example | ConvertTo-Json
Invoke-RestMethod "$base/predict" -Method Post -Body $example -ContentType "application/json"
Invoke-RestMethod "$base/explain" -Method Post -Body $example -ContentType "application/json"
```

| Endpoint | Result |
| --- | --- |
| GET `/health` | Model readiness and version |
| GET `/model/info` | Input dictionary, units, allowed values and fictional example |
| GET `/metrics` | Published test metrics |
| POST `/predict` | Estimated probability of the adverse label and model version |
| POST `/explain` | Score, reference probability and signed feature contributions |

## Data flow

```mermaid
flowchart LR
  U[UCI German Credit] --> S[Stratified split]
  S --> T[600 training]
  S --> V[200 validation]
  S --> H[200 reserved]
  T --> CV[Five-fold comparison]
  CV --> L[Local MLflow runs]
  CV --> F[Frozen model specification]
  T --> M[Fitted pipeline]
  F --> M
  M --> R[Evaluation report]
  V --> R
  H --> R
  M --> P[Shared scoring module]
  P --> A[FastAPI]
  P --> D[Streamlit]
  R --> D
  R --> A
```

## Reproduce the research

The default `train.py` command fits the recorded specification on the original 600 training rows. It leaves the test report untouched. For the full comparison, install the additional dependencies. With the demo environment activated, run

```sh
python -m pip install -r requirements-benchmark.txt
python benchmark.py --track
python train.py --evaluate
python plot_results.py
```

The benchmark logs model parameters, feature names, data hash, runtimes and fold metrics to `artifacts/experiments.db` using MLflow. Omit `--track` to skip logging. Local split indices and candidate results are in `artifacts/`. The [frozen protocol](reports/protocol.json) records the split hash, selected parameters, review budget and version. A mismatched winner or split stops evaluation. The explicit evaluation command reproduces the published report. Reusing this exposed holdout for tuning would bias future estimates.

[Feature engineering and SQL](EXPERIMENTS.md) covers the baseline, the loan-duration analysis and a separate **Home Credit** pipeline. Its PostgreSQL joins and data checks use synthetic fixtures. The real competition files were unavailable. No Home Credit results are claimed. GitHub Actions runs PostgreSQL tests, builds the model, exercises the UI and API, and checks both containers.
