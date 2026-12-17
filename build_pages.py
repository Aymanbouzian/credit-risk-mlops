"""Build the self-contained GitHub Pages demo after running python train.py."""

import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from sklearn.ensemble import RandomForestClassifier

import api
import dashboard
import serving


def export_tree(tree):
    """Internal nodes hold a test and two indices. Leaves hold P(label=1)."""
    return [
        [float(tree.value[i, 0, 1])] if left == -1 else
        [int(tree.feature[i]), float(tree.threshold[i]), int(left), int(tree.children_right[i])]
        for i, left in enumerate(tree.children_left)
    ]


def export_forest(bundle):
    """Export only the fitted transforms, scoring parameters and explanation recipe."""
    calibrated, = bundle["model"].calibrated_classifiers_
    sigmoid, = calibrated.calibrators
    (_, prep), (_, forest) = calibrated.estimator.steps
    if (calibrated.method != "sigmoid" or not isinstance(forest, RandomForestClassifier)
            or forest.classes_.tolist() != [0, 1]):
        raise ValueError("The browser scorer requires a binary, sigmoid-calibrated random forest")

    (_, numbers, numeric_names), (_, categories, categorical_names) = prep.transformers_
    scaler = numbers[-1]
    encoder = categories[-1]
    fields = list(serving.FIELDS)
    if (set(numeric_names + categorical_names) != set(fields) or encoder.drop is not None
            or len(numeric_names) + sum(map(len, encoder.categories_)) != forest.n_features_in_):
        raise ValueError("Browser and Python feature schemas differ")

    # Match attribution.explain, including field order and the reversed paths.
    rng = np.random.default_rng(42)
    orders = np.array([rng.permutation(len(fields)) for _ in range(64)])
    return {
        "version": bundle["version"],
        "fields": fields,
        "numeric": list(zip(numeric_names, scaler.mean_.tolist(), scaler.scale_.tolist())),
        "categorical": [[key, codes.tolist()]
                        for key, codes in zip(categorical_names, encoder.categories_)],
        "trees": [export_tree(estimator.tree_) for estimator in forest.estimators_],
        "a": float(sigmoid.a_), "b": float(sigmoid.b_),
        "reference": {key: bundle["reference"][key] for key in fields},
        "orders": np.concatenate([orders, orders[:, ::-1]]).tolist(),
    }


def build(output=Path("_site")):
    """Package the same dashboard with local JSON and in-browser predictions."""
    info = api.model_info()
    report = json.loads(api.REPORT.read_text(encoding="utf-8"))
    if report["version"] != info["version"]:
        raise ValueError("Train the model and publish the report for the same protocol")
    data = {"info": info, "report": report, "explore": dashboard.explore(),
            "forest": export_forest(serving.get_bundle())}
    web = dashboard.WEB
    html = (web / "index.html").read_text(encoding="utf-8")
    if '<html lang="en">' not in html:
        raise ValueError("Missing static mode insertion point in web/index.html")
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.css", "*.js", "*.svg", "*.woff2", "OFL.txt"):
        for source in web.glob(pattern):
            copyfile(source, assets / source.name)
    for name, content in data.items():
        payload = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        (assets / f"{name}.json").write_text(payload, encoding="utf-8")
    html = html.replace('<html lang="en">', '<html lang="en" data-static>', 1)
    (output / "index.html").write_text(html, encoding="utf-8")
    print(f"Built {output} for {info['version']}")


if __name__ == "__main__":
    build()
