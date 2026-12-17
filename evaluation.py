"""Evaluate fixed, aligned binary predictions. Class 1 is the adverse label."""

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
    precision_recall_fscore_support, roc_auc_score,
)


BOOTSTRAP_DRAWS = 2000


def _inputs(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not y.size:
        raise ValueError("Expected nonempty, aligned one-dimensional arrays")
    if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Expected both binary classes 0 and 1")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities must be finite and between 0 and 1")
    return y.astype(int), p


def metrics(y, p):
    """Classify scores >= 0.5 as positive. Precision is zero if none qualify."""
    y, p = _inputs(y, p)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p >= .5, average="binary", zero_division=0)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def intervals(y, p, seed=42):
    """95% percentile intervals conditional on the fitted model and class counts.

    Resample within each class by drawing counts at distinct score levels. This
    is equivalent to resampling rows, including ties, without repeatedly sorting.
    Assumes independent rows and omits refitting and model-selection uncertainty.
    """
    y, p = _inputs(y, p)
    rng = np.random.default_rng(seed)
    scores, index = np.unique(p, return_inverse=True)
    # Descending score order makes cumulative counts equal the totals at >= t.
    scores = scores[::-1]
    pos = np.bincount(index[y == 1], minlength=len(scores))[::-1]
    neg = np.bincount(index[y == 0], minlength=len(scores))[::-1]
    n_pos, n_neg = pos.sum(), neg.sum()
    samples = np.empty((BOOTSTRAP_DRAWS, 3))
    batch_size = max(1, min(128, 500_000 // len(scores)))
    for start in range(0, BOOTSTRAP_DRAWS, batch_size):
        batch = samples[start:start + batch_size]
        a = rng.multinomial(n_pos, pos / n_pos, size=len(batch))
        b = rng.multinomial(n_neg, neg / n_neg, size=len(batch))
        tp, fp = a.cumsum(axis=1), b.cumsum(axis=1)
        # A positive beats every lower negative and earns half a point per tie.
        batch[:, 0] = (a * (n_neg - fp + .5 * b)).sum(axis=1) / (n_pos * n_neg)
        precision = tp / np.maximum(tp + fp, 1)
        batch[:, 1] = (a * precision).sum(axis=1) / n_pos
        batch[:, 2] = (a * (1 - scores)**2 + b * scores**2).sum(axis=1) / len(y)
    bounds = np.quantile(samples, [.025, .975], axis=0)
    return dict(zip(("roc_auc", "average_precision", "brier"), bounds.T.tolist()))


def curves(y, p):
    """Return PR points and ten equal-width reliability bins, skipping empty bins.

    Bins include their left endpoint. The final bin includes 1. Small bins are
    noisy and their counts should accompany any plot of observed proportions.
    """
    y, p = _inputs(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    pr = [{"precision": float(a), "recall": float(b)} for a, b in zip(precision, recall)]
    bins = np.minimum((10 * p).astype(int), 9)
    calibration = []
    for level in np.unique(bins):
        mask = bins == level
        calibration.append(dict(predicted=float(p[mask].mean()),
                                observed=float(y[mask].mean()), n=int(mask.sum())))
    return dict(pr=pr, calibration=calibration)


def review(y, p):
    """Simulate fixed review budgets and the expected yield of random sampling.

    Round each budget down to whole rows with a minimum of one. Equal scores
    retain input order, so results at a tied boundary can depend on row order.
    This measures retrospective label recovery, not intervention benefits.
    """
    y, p = _inputs(y, p)
    found = y[np.argsort(-p, kind="stable")].cumsum()
    results = []
    for capacity in (.05, .10, .20):
        k = max(1, int(len(y) * capacity))
        hits = int(found[k - 1])
        results.append(dict(capacity=capacity, reviewed=k, found=hits,
                            per_100=100 * hits / k, recall=hits / int(found[-1]),
                            random_per_100=100 * float(y.mean()), random_recall=k / len(y)))
    return results


def _wilson(events, total):
    if not total:
        return None
    ci = binomtest(events, total).proportion_ci(confidence_level=.95, method="wilson")
    return [float(ci.low), float(ci.high)]


def audit(y, p, age, status):
    """Summarize age and coded sex separately at a fixed threshold of 0.5.

    German Credit attribute 9 combines sex with marital status. Its historical
    binary codes do not represent gender identity. Each row contributes to one
    age and one sex group. Only groups present are returned. Undefined rates
    and intervals are null. Wilson 95% intervals are pointwise, conditional on
    independent observations. A group mean gap (predicted minus observed) can
    hide errors within the group. These summaries cannot establish fairness.
    """
    y, p = _inputs(y, p)
    age, status = np.asarray(age, dtype=float), np.asarray(status)
    if age.shape != y.shape or status.shape != y.shape:
        raise ValueError("Age and personal status must align with the labels")
    if not np.isfinite(age).all() or (age <= 0).any():
        raise ValueError("Expected positive ages")
    female = np.isin(status, ["A92", "A95"])
    male = np.isin(status, ["A91", "A93", "A94"])
    if not (female | male).all():
        raise ValueError("Unknown German Credit personal status code")
    groups = [
        ("age", "<30", age < 30), ("age", "30–49", (age >= 30) & (age < 50)),
        ("age", "50+", age >= 50), ("sex", "female", female), ("sex", "male", male),
    ]
    results = []
    for attribute, group, mask in groups:
        if not mask.any():
            continue
        labels, scores = y[mask], p[mask]
        n = len(labels)
        positives = int(labels.sum())
        negatives = n - positives
        fp = int(((scores >= .5) & (labels == 0)).sum())
        fn = int(((scores < .5) & (labels == 1)).sum())
        predicted, observed = float(scores.mean()), positives / n
        results.append(dict(
            attribute=attribute, group=group, n=n, positives=positives, negatives=negatives,
            fp=fp, fn=fn, fpr=fp / negatives if negatives else None,
            fpr_ci=_wilson(fp, negatives), fnr=fn / positives if positives else None,
            fnr_ci=_wilson(fn, positives), predicted=predicted, observed=observed,
            observed_ci=_wilson(positives, n), gap=predicted - observed,
            brier=float(np.mean((scores - labels)**2)),
        ))
    return results
