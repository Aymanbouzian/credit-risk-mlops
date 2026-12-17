# Feature experiments and data preparation

## Loan amount looks different once you account for duration

In the 600 training records, **32%** of loans above the median amount had a bad-credit label, compared with **28%** of loans at or below the median. The higher-amount group had a *lower* share within each duration band that included both groups.

![Bad-credit labels increased from 19.4% for loans up to 12 months to 50.0% for loans over 36 months. The longest loans have the widest interval.](reports/duration.png)

Loan size and duration are related (Spearman correlation 0.62). All 56 loans longer than 36 months were above the median amount, so there is no smaller-loan comparison for that band. The [notebook](notebooks/01_eda.ipynb) shows counts, missing-value checks, distributions and uncertainty. These comparisons describe the sample and cannot establish cause and effect.

## Do amount and duration features improve predictions?

The training data suggested a relationship worth testing. I held the split, preprocessing and logistic regression settings fixed and added features in two steps. Each row includes the features above it.

| German Credit model | Inputs | ROC AUC ↑ | Average precision ↑ | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: |
| Original fields | 17 | **0.7242** | 0.5277 | **0.1969** |
| Add principal per month | 18 | 0.7237 | **0.5282** | 0.1974 |
| Add term band and amount × months | 20 | 0.7202 | 0.5201 | 0.2004 |

**I kept the original 17 inputs for model comparison.** The small gain in average precision from principal per month came with slightly worse ranking and probability error. The final variant performed worse on all three metrics. With just 200 validation cases, these differences are too small to establish which model will generalize best. This experiment used only training and validation records.

[SQLite query](sql/german.sql) · [Comparison code](features.py) · [Full results](reports/german_features.json)

Principal per month is the original amount divided by the term, excluding interest and fees. The term bands match the notebook (up to 12, 13–24, 25–36 and over 36 months). The product allows the relationship between amount and predicted log odds to vary with duration. German Credit lacks measured income and transaction histories, so the second experiment below uses a separate data source.

## Run from PowerShell with Python 3.11

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe risk.py german
    .\.venv\Scripts\python.exe features.py german
    .\.venv\Scripts\python.exe -m unittest -v

The first run downloads [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) by Hans Hofmann from UCI if absent and verifies its SHA-256 digest. Original class 2 becomes 1 (bad credit). Age, personal status/sex and foreign worker status are omitted. Other features may still act as proxies.

### Reproduce the notebook and chart

    .\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
    .\.venv\Scripts\python.exe -m nbconvert --execute --to notebook --inplace notebooks/01_eda.ipynb

The notebook uses the same training indices as the model. It regenerates `reports/duration.png` and does not retrain the baseline.

### Home Credit and PostgreSQL

The [PostgreSQL pipeline](sql/features.sql) has been tested on synthetic records. The results above are exclusively from German Credit. No real Home Credit performance is reported.

For the [Home Credit competition](https://www.kaggle.com/competitions/home-credit-default-risk/data), follow the access terms and place `application_train.csv`, `bureau.csv` and `installments_payments.csv` in the ignored `data/` folder. Use an authorized local PostgreSQL database with permission to create temporary tables. Set `CREDIT_RISK_DSN` for the current shell, using your own database name and connection settings. Keep passwords out of source files.

    .\.venv\Scripts\python.exe -m pip install -r requirements-postgres.txt
    $env:CREDIT_RISK_DSN = "host=localhost dbname=credit_risk user=postgres"
    .\.venv\Scripts\python.exe -m unittest -v test_features.HomeCreditSQL
    .\.venv\Scripts\python.exe features.py home

The SQL tests generate their own CSV files and work without Kaggle data. They skip when the connection variable is absent. The full command streams selected columns into [temporary tables](sql/schema.sql), checks application IDs and row order after joining, and writes aggregate validation results to `reports/home_features.json`. The database session closes before fitting models.

| Stage | Added inputs | Definition |
| --- | --- | --- |
| Application | 8 fields | Amounts, two external scores, contract type and income type. IDs and the target stay out of the inputs. |
| Ratios | 4 ratios | Credit / income, annuity / income, credit / goods price and annuity / credit. Missing or nonpositive denominators yield null. |
| History | 5 features | Prior loan count, debt / credit, number of settled installments, share settled late and mean days late across settled installments. |

Both bureau dates must precede the application. The debt ratio uses only loans with known nonnegative debt and positive credit. Each history is aggregated by applicant before the joins. A customer with no eligible history has zero counts and missing rates.

Only installments due and paid before day zero qualify. The query accumulates partial payments by loan, schedule version and installment number. It records the first day the balance was covered. An early or on-time settlement contributes zero days late. The rate excludes unsettled installments, so it cannot measure all missed obligations. Identical payment rows count once, which may undercount genuine equal payments on the same day.

For the following application-only checks, the single application file is sufficient. Install the plotting dependencies for the optional chart. The last command compares identical training folds with and without EXT_SOURCE_2 and EXT_SOURCE_3. These external scores may be unavailable at prediction time. Neither is used by the German Credit demo.

    .\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
    .\.venv\Scripts\python.exe home_profile.py --plot
    .\.venv\Scripts\python.exe benchmark.py --source home

The local profile and paired results are saved under `artifacts/`. To train the original Home Credit baseline, run the command below.

    .\.venv\Scripts\python.exe risk.py home

Use the supplied TARGET for payment difficulties. Do not infer a 12-month default event. Keep raw files private.

## German Credit baseline

See [validation report](reports/german.json). On 600 training and 200 validation rows, logistic regression achieved 0.724 ROC AUC, 0.528 average precision and 0.197 Brier score. Predicting the training prevalence for everyone yielded 0.500, 0.300 and 0.210 respectively. Lower Brier is better. The small validation set limits precision. The [final model](MODEL_CARD.md) was evaluated separately.

Seed 42, stratified random splits, original row order required. Preprocessing learns medians, scales and categories on training rows only. Running `risk.py` replaces the dataset-specific report and local joblib model. Running `features.py` writes a separate comparison report and leaves the baseline model unchanged. Load only trusted artifacts.
