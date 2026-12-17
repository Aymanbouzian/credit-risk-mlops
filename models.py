"""Fixed candidates and fold-local preprocessing for the benchmark."""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

import risk

SEED = 42
CANDIDATES = {
    "Logistic regression": {"max_iter": 1500},
    "Random forest": {"n_estimators": 250, "min_samples_leaf": 4, "n_jobs": 1,
                      "random_state": SEED},
    "XGBoost": {"n_estimators": 100, "max_depth": 3, "learning_rate": .05,
                "n_jobs": 1, "random_state": SEED},
    "LightGBM": {"n_estimators": 100, "num_leaves": 7, "learning_rate": .05,
                 "min_child_samples": 20, "random_state": SEED, "n_jobs": 1,
                 "verbosity": -1, "deterministic": True, "force_col_wise": True},
    "CatBoost": {"iterations": 100, "depth": 4, "learning_rate": .06, "random_seed": SEED,
                 "thread_count": 1, "verbose": False, "allow_writing_files": False},
}


def folds(n=5):
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=SEED)


def build(x, family, calibration="raw"):
    params = CANDIDATES[family]
    estimator = risk.pipeline(x)
    if family == "Logistic regression":
        estimator[-1].set_params(**params)
    else:
        if family == "Random forest":
            cls = RandomForestClassifier
        elif family == "XGBoost":
            from xgboost import XGBClassifier as cls
        elif family == "LightGBM":
            from lightgbm import LGBMClassifier as cls
            estimator[0].transformers[1][1][-1].set_params(sparse_output=False)
            estimator[0].set_output(transform="pandas")
        elif family == "CatBoost":
            from catboost import CatBoostClassifier as cls
        estimator.steps[-1] = ("classifier", cls(**params))
    if calibration == "raw":
        return estimator
    # Fit the calibrator on three-fold out-of-fold scores, then refit the
    # complete base pipeline on the same training partition.
    return CalibratedClassifierCV(estimator, method=calibration, cv=folds(3), ensemble=False)
