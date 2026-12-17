"""Select a German Credit model on training folds without scoring the test set."""

import argparse
import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import cross_val_predict
from threadpoolctl import threadpool_limits

import evaluation
import models
import risk

ART = Path("artifacts")
REPORTS = Path("reports")


def write(path, value):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tracking(source):
    # Use a local database by default. Never log applicants or local paths as parameters.
    os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = "false"
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow
    mlflow.set_tracking_uri("sqlite:///artifacts/experiments.db")
    mlflow.set_experiment(f"credit-risk-{source}")
    return mlflow


def run_candidate(train, y, val, val_y, family, method, splits):
    started = perf_counter()
    model = models.build(train, family, method)
    oof = cross_val_predict(model, train, y, cv=splits, method="predict_proba")[:, 1]
    scores = [evaluation.metrics(y.iloc[idx], oof[idx]) for _, idx in splits]
    cv = {}
    for metric in scores[0]:
        values = [s[metric] for s in scores]
        cv[metric] = {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}
    model.fit(train, y)
    validation = evaluation.metrics(val_y, model.predict_proba(val)[:, 1])
    result = dict(name=f"{family} · {method}", family=family, calibration=method,
                  folds=scores, cv=cv, validation=validation)
    return result, perf_counter() - started


def log_result(mlflow, result, seconds, fingerprint, fields):
    with mlflow.start_run(run_name=result["name"]):
        mlflow.log_params(dict(sha256=fingerprint, features=",".join(fields),
                               calibration=result["calibration"], seed=models.SEED,
                               **models.CANDIDATES[result["family"]]))
        for i, row in enumerate(result["folds"], start=1):
            mlflow.log_metrics({f"fold_{k}": v for k, v in row.items()}, step=i)
        mlflow.log_metrics({"elapsed_seconds": seconds,
                            **{f"mean_{k}": v["mean"] for k, v in result["cv"].items()},
                            **{f"validation_{k}": v for k, v in result["validation"].items()}})


def select(results):
    return min(results, key=lambda r: (r["cv"]["brier"]["mean"], r["name"]))


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def split_manifest(x, y):
    train, val, test = risk.split(x, y)
    folds = list(models.folds().split(x.loc[train], y.loc[train]))
    manifest = dict(train=train.tolist(), validation=val.tolist(), test=test.tolist(),
                    fold_validation=[train[idx].tolist() for _, idx in folds])
    return train, val, test, folds, manifest


@threadpool_limits.wrap(limits=1)
def benchmark(source="german", track=False):
    x, y = risk.load(source)
    tr, val, test, splits, manifest = split_manifest(x, y)
    fingerprint = risk.SHA if source == "german" else file_hash(Path("data/application_train.csv"))
    write(ART / f"{source}_split.json", manifest)
    logger = tracking(source) if track else None
    versions = {lib: version(lib) for lib in ["pandas", "scikit-learn", "numpy", "scipy", "joblib"]}
    versions["python"] = platform.python_version()
    results = []
    if source == "german":
        for lib in ("catboost", "lightgbm", "xgboost"):
            versions[lib] = version(lib)
        experiments = [(family, method, x) for family in models.CANDIDATES
                       for method in ("raw", "sigmoid", "isotonic")]
    else:
        # Paired application-only ablation. External scores are unavailable in the demo.
        experiments = [("Logistic regression", "raw", data) for data in
                       (x, x.drop(columns=["EXT_SOURCE_2", "EXT_SOURCE_3"]))]
    for family, method, frame in experiments:
        row, elapsed = run_candidate(frame.loc[tr], y.loc[tr], frame.loc[val], y.loc[val],
                                     family, method, splits)
        if source == "home":
            row["name"] += " · " + ("external scores" if "EXT_SOURCE_2" in frame else "no scores")
        results.append(row)
        write(ART / f"{source}_candidates.json", results)
        print(row["name"], round(row["cv"]["brier"]["mean"], 5), flush=True)
        if logger:
            log_result(logger, row, elapsed, fingerprint, frame.columns)
    summary = dict(dataset=source, sha256=fingerprint, split_sha256=digest(manifest),
                   train=len(tr), validation=len(val), reserved=len(test), versions=versions)
    if source == "home":
        write(ART / "home_ablation.json", {**summary, "candidates": results})
        return
    winner = select(results)
    protocol = dict(**summary, fields=list(x.columns), selected=winner["name"],
                    family=winner["family"], calibration=winner["calibration"],
                    parameters=models.CANDIDATES[winner["family"]], seed=models.SEED,
                    selection="Minimum mean five-fold training Brier, alphabetical tie break",
                    classification_cutoff=.5, primary_review_fraction=.10,
                    sensitivity=[.05, .20], bootstrap_draws=evaluation.BOOTSTRAP_DRAWS)
    protocol["version"] = "german-" + digest(protocol)[:10]
    write(ART / "candidate_protocol.json", protocol)
    print("Selected", winner["name"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["german", "home"], default="german")
    parser.add_argument("--track", action="store_true", help="Log runs to local MLflow SQLite")
    options = parser.parse_args()
    benchmark(options.source, options.track)
