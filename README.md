# Credit risk scoring lab

Can a model rank repayment difficulty and produce reliable probabilities on unseen applications? This educational study compares two separate datasets. Never use its scores for real lending.

## Run from PowerShell with Python 3.11

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe risk.py german
    .\.venv\Scripts\python.exe -m unittest -v

The first run downloads [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) by Hans Hofmann from UCI if absent. Original class 2 becomes 1 (bad credit). This historical label has no explicit default horizon. Age, personal status/sex and foreign worker status are omitted. Other features may still act as proxies.

For [Home Credit](https://www.kaggle.com/competitions/home-credit-default-risk/data), follow Kaggle's access terms and extract application_train.csv into data/. Then run

    .\.venv\Scripts\python.exe risk.py home

Use the supplied TARGET for payment difficulties. Do not infer a 12-month default event. The starter uses eight application fields and checks the ID and target. The Home Credit adapter has only been tested with simulated rows. Keep raw files private.

## First experiment

See [validation report](reports/german.json). On 600 training and 200 validation rows, logistic regression achieved 0.724 ROC AUC, 0.528 average precision and 0.197 Brier score. Predicting the training prevalence for everyone yielded 0.500, 0.300 and 0.210 respectively. Lower Brier is better. The small validation set limits precision. The 200 test rows remain unevaluated.

Seed 42, stratified random splits, original row order required. Preprocessing learns medians, scales and categories on training rows only. Each run replaces the dataset-specific report and local joblib model. Load only trusted artifacts. No API or deployment yet.

## Build plan and completion checks

### Week 1 | Establish the evidence

1. Reproduce the German run and tests. Explain why predicting 0.30 for everyone gives 0.50 AUC. Check the target mapping against german.doc.
2. Obtain Home Credit and run the same experiment separately. Record file hashes, row counts, package versions and split IDs locally. Freeze the split before comparing models. Never use application_test.csv as labeled evaluation data.
3. Profile training data. Plot class balance, missingness and distributions of income, credit and annuity. Investigate extreme values and document each exclusion. Record which features are available at application time.
4. Load application, bureau and installments_payments into PostgreSQL. Test primary keys and aggregate prior records by SK_ID_CURR before joining. Verify unchanged application count and inspect five joins manually.

### Week 2 | Improve predictions

5. Add credit/income and annuity/income with guards for zero denominators. Add historical late-payment frequency using only payments observed before application. Compare application-only, ratios and history in successive experiments.
6. Compare logistic regression and one gradient boosting model with five stratified folds inside training. Use identical folds. Log dataset hash, features, parameters, fold metrics and runtime in MLflow. Keep validation for comparing shortlisted models.
7. Compare predictions with and without EXT_SOURCE fields. Explain how reliance on unavailable external scores limits a standalone demo. Choose the demo model using only fields its caller can supply.
8. Plot precision-recall and calibration curves. Compare uncalibrated predictions with sigmoid calibration fitted inside training folds. Report Brier score, average precision and ROC AUC. Check variability across folds.

### Week 3 | Evaluate and explain

9. Simulate an analyst who can review 10% of applications. On validation, report positive cases found per 100 reviews and fraction of all positives captured. Compare with random selection and repeat at 5% and 20%.
10. Inspect false positives and negatives. Explain three examples using feature contributions. Audit error rates and calibration across age bands and gender where available, with group sizes and uncertainty. Keep audit fields separate. Document proxy risks and avoid causal claims.
11. Freeze features, estimator, calibration and review policy. Evaluate once on the reserved set with bootstrap confidence intervals. Write a model card covering intended use, data limitations and failure cases. A random split cannot establish future performance.

### Week 4 | Deliver a reproducible demo

12. Add FastAPI /health and /predict with typed inputs, units, range checks and model version. Test missing fields, unknown categories and agreement with offline scores. Return an experimental score with no approval decision.
13. Add a Streamlit page with synthetic examples, reliability plot and model limitations. Keep example data fictional and avoid logging inputs.
14. Package with Docker, run tests in GitHub Actions using synthetic fixtures, and simulate drift by shifting an input distribution. Monitor missingness and score changes. Measure performance only once labels arrive.
15. Rebuild from a clean checkout. Publish code, architecture diagram, aggregate results, limitations and a short demo after reviewing data permissions. Exclude datasets, credentials and trained artifacts from Git.
