# Credit risk scoring lab

How well can logistic regression distinguish historical good and bad credit labels? This repository contains a reproducible baseline and an [executed exploratory notebook](notebooks/01_eda.ipynb) using UCI German Credit. The labels have no specified default horizon. This educational example is unsuitable for real lending decisions.

## Loan amount looks different once you account for duration

In the 600 training records, **32%** of loans above the median amount had a bad-credit label, compared with **28%** of loans at or below the median. The higher-amount group had a *lower* share within each duration band that included both groups.

![Bad-credit labels increased from 19.4% for loans up to 12 months to 50.0% for loans over 36 months. The longest loans have the widest interval.](reports/duration.png)

Loan size and duration are related (Spearman correlation 0.62). All 56 loans longer than 36 months were above the median amount, so there is no smaller-loan comparison for that band. The [notebook](notebooks/01_eda.ipynb) shows counts, missing-value checks, distributions and uncertainty. These comparisons describe the sample and cannot establish cause and effect.

## Run from PowerShell with Python 3.11

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe risk.py german
    .\.venv\Scripts\python.exe -m unittest -v

The first run downloads [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) by Hans Hofmann from UCI if absent and verifies its SHA-256 digest. Original class 2 becomes 1 (bad credit). Age, personal status/sex and foreign worker status are omitted. Other features may still act as proxies.

### Reproduce the notebook and chart

    .\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
    .\.venv\Scripts\python.exe -m nbconvert --execute --to notebook --inplace notebooks/01_eda.ipynb

The notebook uses the same training indices as the model. It regenerates `reports/duration.png` and does not retrain the baseline.

### Optional Home Credit adapter

For [Home Credit](https://www.kaggle.com/competitions/home-credit-default-risk/data), follow Kaggle's access terms and extract application_train.csv into data/. Then run

    .\.venv\Scripts\python.exe risk.py home

Use the supplied TARGET for payment difficulties. Do not infer a 12-month default event. The starter uses eight application fields and checks the ID and target. The Home Credit adapter has only been tested with simulated rows. Keep raw files private.

## First experiment

See [validation report](reports/german.json). On 600 training and 200 validation rows, logistic regression achieved 0.724 ROC AUC, 0.528 average precision and 0.197 Brier score. Predicting the training prevalence for everyone yielded 0.500, 0.300 and 0.210 respectively. Lower Brier is better. The small validation set limits precision. The 200 test rows remain unevaluated.

Seed 42, stratified random splits, original row order required. Preprocessing learns medians, scales and categories on training rows only. Each run replaces the dataset-specific report and local joblib model. Load only trusted artifacts.
