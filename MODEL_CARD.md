# German Credit model card

**Version `german-e3eceb9601`** · [Frozen settings](reports/protocol.json) · [Evaluation report](reports/evaluation.json)

## Scope and data

This educational demo estimates how likely a fictional input is to receive the adverse historical label in [Hans Hofmann’s Statlog German Credit data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data). Original class 2 maps to 1. The label has no specified default horizon. The sample has 1,000 records, 300 with the adverse label. It provides no basis for a contemporary or Moroccan lending decision. Use fictional examples only.

The pipeline takes 17 fields. The [input dictionary](serving.py) documents categories, historical Deutsche Mark amounts and ranges. Age and the combined personal status and sex field enter only the audit. Foreign worker status is excluded. Other fields can still act as proxies. Savings and property codes sometimes combine missing information with absence.

## Selection and evaluation

The original row order and seed 42 define stratified partitions of 600 training, 200 validation and 200 reserved test records. The training analysis motivated new amount and term features. Those features failed to improve validation results consistently. The subsequent comparison retained all 17 original inputs. Prior use of validation for feature exploration makes its results descriptive.

All 15 variants share the same five training folds. Numeric medians, scales, categorical modes and one-hot encodings are fitted inside the pipeline. Sigmoid and isotonic variants fit the calibration map on three-fold out-of-fold predictions inside each outer training fold. The base pipeline is then refitted on that outer training fold. For the final fit, this procedure uses all 600 training records.

| Family | Raw Brier | Sigmoid Brier | Isotonic Brier |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.1675 | 0.1651 | 0.1677 |
| Random forest | 0.1644 | **0.1611** | 0.1632 |
| XGBoost | 0.1653 | 0.1666 | 0.1687 |
| LightGBM | 0.1625 | 0.1635 | 0.1628 |
| CatBoost | 0.1638 | 0.1637 | 0.1642 |

The lowest mean training-fold Brier score selected a 250-tree random forest with a minimum leaf size of four and sigmoid calibration. Its fold standard deviation was 0.0291. The difference from uncalibrated LightGBM was just 0.0014. On validation the raw forest actually had a lower Brier score (0.1784 versus 0.1814). The selection rule remained fixed. These data give little confidence that one method will consistently outperform the others.

## Held-out results

| Metric | Test estimate | 95% interval |
| --- | ---: | ---: |
| ROC AUC | 0.779 | 0.705–0.847 |
| Average precision | 0.596 | 0.501–0.715 |
| Brier score | 0.166 | 0.140–0.193 |

A constant 30% score has a Brier score of 0.210 on this stratified set. Log loss was 0.507. Intervals are percentile bounds from 2,000 bootstrap samples stratified by label. They condition on the fitted model and class balance, assume independent observations and omit selection and refitting variability. The random split cannot establish performance on future cohorts.

![Held-out precision–recall curve and reliability diagram](reports/performance.png)

At the fixed 0.50 diagnostic threshold, precision was 64.6%, recall was 51.7% and F1 was 0.574. There were 31 true positives, 17 false positives, 123 true negatives and 29 false negatives. The threshold measures classification error separately from the review experiment. No cost-optimized lending policy is claimed.

### Review simulation

How many positive labels appear among the highest scores? The primary budget is 10%. The other budgets illustrate sensitivity. Ties retain input order.

| Budget | Records | Validation hits | Test hits | Random expectation | Test recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% | 10 | 6 | 6 | 3 | 10.0% |
| 10% | 20 | 12 | 13 | 6 | 21.7% |
| 20% | 40 | 24 | 27 | 12 | 45.0% |

At 10% capacity that translates to 60 adverse labels per 100 reviewed on validation and 65 on test, versus 30 expected at random. The top 20 still missed 47 of the 60 adverse test labels. The analysis measures retrospective ranking. It cannot estimate the effect or value of intervention.

### Error analysis and explanations

The validation set had 20 false positives and 34 false negatives at 0.50. [Permutation Shapley estimates](attribution.py) start at a fixed reference constructed from training medians and modes (11.8% score). For each case, 64 random feature orders and their reversals allocate the score difference across the 17 fields. The same calculation with eight pairs per validation record gives an aggregate ranking. Checking account status had the largest mean absolute contribution at 22.7 percentage points, followed by term at 3.6 points.

| Validation example | Model score | Largest contributions in percentage points |
| --- | ---: | --- |
| Highest-scored false positive | 78.7% | Checking +56.8, term +8.9, amount +5.3 |
| Lowest-scored false negative | 7.4% | Purpose −2.6, savings −2.0, existing credits +1.0 |
| Correct case nearest the cutoff | 50.03% | Checking +37.7, other plans +22.0, history −11.3 |

The first error illustrates how one field can dominate a score. The third was barely above the cutoff despite large opposing contributions. The report includes all contributions without applicant inputs. Changing the reference can change the explanation. Intermediate feature combinations may be unrealistic and contributions cannot establish causation.

### Subgroup diagnostics

The historical personal status field combines marital status with binary sex codes. It cannot describe gender identity. Each person appears once per grouping. The intervals below are pointwise 95% Wilson intervals, with actual negatives as the false-positive denominator and actual positives as the false-negative denominator.

| Group | Records | False positive rate | False negative rate | Mean prediction | Observed |
| --- | ---: | --- | --- | ---: | ---: |
| Under 30 | 79 | 17.8% (9–31%) | 50.0% (34–66%) | 35.8% | 43.0% |
| 30–49 | 89 | 7.2% (3–16%) | 45.0% (26–66%) | 29.4% | 22.5% |
| 50 or older | 32 | 15.4% (6–34%) | 50.0% (19–81%) | 31.1% | 18.8% |
| Female code | 61 | 14.6% (7–28%) | 45.0% (26–66%) | 31.9% | 32.8% |
| Male code | 139 | 11.1% (6–19%) | 50.0% (35–65%) | 32.3% | 28.8% |

Only six records aged 50 or older had adverse labels. Their false-negative rate is based on three misses. The large uncertainty and possible proxies prevent a fairness conclusion. The report includes denominators, Brier scores and intervals for observed rates.

### Monitoring

Adding 12 months to each training term raised the mean score from 31.0% to 36.1%. Hiding a random 20% of terms produced 31.3%. These are offline simulations using [monitor.py](monitor.py). The dashboard shows missingness and the two-sample Kolmogorov–Smirnov statistic for observed terms. Measuring performance on new data requires new outcome labels. The demo does not store submitted scenarios or monitor live borrowers.
