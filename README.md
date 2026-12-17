# Credit risk lab

[![Credit lab checks](https://github.com/Aymanbouzian/credit-risk-mlops/actions/workflows/checks.yml/badge.svg)](https://github.com/Aymanbouzian/credit-risk-mlops/actions/workflows/checks.yml)

**[Open the live demo ↗](https://aymanbouzian.github.io/credit-risk-mlops/)** · [Watch the walkthrough](reports/demo.mp4) · [Read the model card](MODEL_CARD.md)

Try the [loan simulator](https://aymanbouzian.github.io/credit-risk-mlops/#simulator) with a fictional example. The browser runs the trained model and calculates feature contributions on your device. No sign-in or installation is required.

**How much can a team learn by reviewing just 10% of a sample?** In a holdout of 200 historical credit records, the 20 highest scores identified **13 of 60 adverse labels**, compared with 6 expected from random selection. The other 47 were outside that review budget.

[Adjust the review budget](https://aymanbouzian.github.io/credit-risk-mlops/#review) · [Explore the notebook](notebooks/01_eda.ipynb) · [Inspect all results](reports/evaluation.json)

[![CreditLab showing a 36.6% model estimate for a fictional 3,500 DM loan over 24 months, with controls to compare three terms](reports/dashboard.png)](https://aymanbouzian.github.io/credit-risk-mlops/)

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

## How the live demo works

[GitHub Actions](.github/workflows/pages.yml) trains the frozen model, exports all 250 trees, preprocessing parameters and sigmoid calibration, and publishes the interface on GitHub Pages. The [browser scorer](web/forest.js) uses the same feature order and explanation paths as Python. Before deployment, [parity checks](check_pages.py) compare scores and contributions with the fitted Python pipeline.

The published bundle includes aggregate data and model parameters. The simulator runs locally in the browser and sends no form values to a server. To use the Python API, run the project locally.

## Run the demo locally

From the repository root, use Docker Compose to build one image and run both local services. The image downloads the checksum-verified UCI data and trains the frozen model during the build. The raw data and trained artifact stay out of Git.

```sh
docker compose build api
docker compose up -d --wait
```

Open [CreditLab](http://127.0.0.1:8501) or the [interactive API documentation](http://127.0.0.1:8000/docs). Stop both services with `docker compose down`.

- Choose **48 mo** on the card. The estimate for the same fictional 3,500 DM loan changes from **36.6%** to **41.8%**. **Open simulator** carries the selected term into a form with all 17 inputs. Compare the feature contributions, then select **Restore example**.
- In [Data explorer](http://127.0.0.1:8501/#explore), compare historical label rates across the 600 training records. The browser receives group counts only.
- In [Performance](http://127.0.0.1:8501/#performance), adjust the review budget, check calibration and compare the 15 model variants. [Monitoring](http://127.0.0.1:8501/#monitoring) shows two simulated changes to loan terms.

### Python 3.11 on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m uvicorn dashboard:app --host 127.0.0.1 --port 8501 --no-access-log
```

In a second PowerShell window, run the API from the same folder.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --no-access-log
```

On Linux or macOS, use `.venv/bin/python` in place of the Windows interpreter path. The dashboard serves the [browser interface](web/) and scoring routes together on port 8501. It works independently of the separate API on port 8000. Both use the same [scoring module](serving.py) and load the local artifact once. Restart them after retraining. Only load artifacts you built or trust.

The interface uses HTML, CSS, JavaScript and a local copy of [DM Sans](web/OFL.txt). It requires no frontend build. For optional desktop and mobile checks, run the following with the dashboard running and the Python environment activated.

```sh
python -m pip install playwright
python -m playwright install chromium
python smoke_ui.py
```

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
  P --> D[CreditLab dashboard]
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
