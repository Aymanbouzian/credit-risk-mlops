"""Build the frozen demo locally. Only an explicit --evaluate scores the holdout."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from attribution import explain
from benchmark import ART, REPORTS, digest, select, split_manifest, write
import evaluation
import models
import monitor
import risk


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_row(train):
    return {name: (train[name].mode().iloc[0] if not pd.api.types.is_numeric_dtype(train[name])
                   else float(train[name].median())) for name in train}


def diagnose(model, reference, x, y, p):
    """Inspect validation errors, retaining only aggregate effects and three decompositions."""
    labels = y.to_numpy()
    groups = {
        "false_positive": (labels == 0) & (p >= .5),
        "false_negative": (labels == 1) & (p < .5),
        "correct": (p >= .5) == labels,
    }
    cases, means = {}, {}
    for key, mask in groups.items():
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        # The most confident error in each direction and a correctly classified
        # case closest to the cutoff. No original input records are serialized.
        idx = ids[np.argmax(np.abs(p[ids] - labels[ids]))]
        cases[key] = explain(model, reference, x.iloc[idx].to_dict())
    for name in x:
        means[name] = []
    for row in x.to_dict(orient="records"):
        for part in explain(model, reference, row, pairs=8)["contributions"]:
            means[part["feature"]].append(abs(part["contribution"]))
    importance = {name: float(np.mean(v)) for name, v in means.items()}
    return dict(counts={key: int(mask.sum()) for key, mask in groups.items()},
                examples=cases, mean_absolute_contribution=importance)


def validate_protocol(protocol, x, manifest):
    content = {k: v for k, v in protocol.items() if k != "version"}
    if (protocol["version"] != "german-" + digest(content)[:10]
            or protocol["sha256"] != risk.SHA or digest(manifest) != protocol["split_sha256"]
            or protocol["fields"] != list(x) or protocol["seed"] != models.SEED
            or models.CANDIDATES[protocol["family"]] != protocol["parameters"]
            or protocol["classification_cutoff"] != .5 or protocol["primary_review_fraction"] != .10
            or protocol["bootstrap_draws"] != evaluation.BOOTSTRAP_DRAWS):
        raise ValueError("Protocol mismatch. Check model, data and fold definitions.")


@threadpool_limits.wrap(limits=1)
def train(evaluate=False):
    protocol = read(REPORTS / "protocol.json")
    x, y = risk.load("german")
    tr, val, test, _, manifest = split_manifest(x, y)
    validate_protocol(protocol, x, manifest)
    write(ART / "german_split.json", manifest)
    model = models.build(x.loc[tr], protocol["family"], protocol["calibration"])
    model.fit(x.loc[tr], y.loc[tr])
    reference = reference_row(x.loc[tr])
    bundle = dict(model=model, reference=reference, version=protocol["version"])
    if evaluate:
        candidates = read(ART / "german_candidates.json")
        current = read(ART / "candidate_protocol.json")
        # A different Python patch version changes the run metadata. The
        # winner, split and all modelling decisions must still match.
        specification = {k for k in protocol if k not in ("versions", "version")}
        if (any(current[k] != protocol[k] for k in specification)
                or select(candidates)["name"] != protocol["selected"]):
            raise ValueError("The benchmark differs from the frozen specification")
        validation = model.predict_proba(x.loc[val])[:, 1]
        checks = diagnose(model, reference, x.loc[val], y.loc[val], validation)
        drift = monitor.simulate(model, x.loc[tr])
        metadata = pd.read_csv("data/german.data", sep=r"\s+", names=risk.GERMAN,
                               usecols=["age", "status"])
        scores = model.predict_proba(x.loc[test])[:, 1]
        target = y.loc[test]
        held_out = dict(
            metrics=evaluation.metrics(target, scores),
            intervals=evaluation.intervals(target, scores),
            curves=evaluation.curves(target, scores),
            review=evaluation.review(target, scores),
            audit=evaluation.audit(target, scores, metadata.loc[test, "age"], metadata.loc[test, "status"]),
        )
        write(REPORTS / "evaluation.json", {
            **protocol, "versions": current["versions"],
            "candidates": candidates, "test": held_out, "drift": drift,
            "diagnostics": checks, "validation_review": evaluation.review(y.loc[val], validation),
        })
        print(held_out["metrics"])
    joblib.dump(bundle, ART / "model.joblib", compress=3)
    print("Built", bundle["version"], protocol["selected"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Reproduce the locked holdout report")
    train(parser.parse_args().evaluate)
