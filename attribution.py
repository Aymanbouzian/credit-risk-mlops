"""Reference-based permutation Shapley estimates on the original feature scale."""

import numpy as np
import pandas as pd


def explain(model, reference, row, pairs=64):
    """Average marginal effects over random permutations and their reverses.

    One fixed reference keeps the explanation reproducible. Hybrid applicants
    can be unrealistic. This is a model decomposition, not a causal estimate.
    """
    names = list(reference)
    if set(row) != set(names) or pairs < 1:
        raise ValueError("Expected all model fields and a positive number of pairs")
    n = len(names)
    rng = np.random.default_rng(42)
    order = np.array([rng.permutation(n) for _ in range(pairs)])
    order = np.concatenate([order, order[:, ::-1]])
    # Each path starts at the reference and changes one field per step.
    positions = order.argsort(axis=1)
    steps = np.arange(n + 1)
    batch = pd.DataFrame({
        name: np.where(steps > positions[:, j, None], row[name], reference[name]).ravel()
        for j, name in enumerate(names)
    })
    paths = model.predict_proba(batch)[:, 1].reshape(len(order), n + 1)
    deltas = np.take_along_axis(np.diff(paths, axis=1), positions, axis=1).mean(axis=0)
    parts = [{"feature": name, "contribution": float(value)} for name, value in zip(names, deltas)]
    return {"score": float(paths[0, -1]), "baseline": float(paths[0, 0]),
            "contributions": sorted(parts, key=lambda part: -abs(part["contribution"]))}
