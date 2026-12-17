import json
import unittest
from unittest.mock import patch

import numpy as np

import evaluation as ev


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_threshold(self):
        result = ev.metrics([0, 0, 1, 1], [.1, .5, .4, .8])
        self.assertAlmostEqual(result["roc_auc"], .75)
        self.assertAlmostEqual(result["average_precision"], (1 + 2/3) / 2)
        self.assertAlmostEqual(result["brier"], .165)
        self.assertAlmostEqual(result["log_loss"], -np.log([.9, .5, .4, .8]).mean())
        for key in ("precision", "recall", "f1"):
            self.assertEqual(result[key], .5)
        self.assertEqual(ev.metrics([0, 1], [0, 0])["precision"], 0)
        json.dumps(result, allow_nan=False)

    def test_bootstrap_preserves_class_counts_and_handles_ties(self):
        result = ev.intervals([0, 0, 0, 1], [.25] * 4)
        self.assertEqual(result, {"roc_auc": [.5, .5], "average_precision": [.25, .25],
                                  "brier": [.1875, .1875]})
        self.assertGreaterEqual(ev.BOOTSTRAP_DRAWS, 1500)
        json.dumps(result, allow_nan=False)

    @patch.object(ev, "BOOTSTRAP_DRAWS", 48)
    def test_grouped_bootstrap_matches_expanded_samples(self):
        y, p = [1, 1, 0, 0, 0], [.9, .4, .4, .4, .1]
        result = ev.intervals(y, p, seed=12)
        rng = np.random.default_rng(12)
        positives = rng.multinomial(2, [.5, .5, 0], size=48)
        negatives = rng.multinomial(3, [0, 2/3, 1/3], size=48)
        scores = [.9, .4, .1]
        draws = [ev.metrics(y, np.r_[np.repeat(scores, pos), np.repeat(scores, neg)])
                 for pos, neg in zip(positives, negatives)]
        for key, bounds in result.items():
            expected = np.quantile([draw[key] for draw in draws], [.025, .975])
            np.testing.assert_allclose(bounds, expected)

    def test_curve_endpoints_and_bin_boundaries(self):
        result = ev.curves([0, 1, 1, 0, 1], [0, .09, .1, .9, 1])
        self.assertEqual(result["pr"][0], dict(precision=.6, recall=1.))
        self.assertEqual(result["pr"][-1], dict(precision=1., recall=0.))
        self.assertEqual(result["calibration"], [
            dict(n=2, predicted=.045, observed=.5), dict(n=1, predicted=.1, observed=1.),
            dict(n=2, predicted=.95, observed=.5)])
        json.dumps(result, allow_nan=False)

    def test_review_and_random_reference(self):
        rows = ev.review([0, 1, 1, 0] + [0] * 16, [.9, .9, 1., .8] + [0] * 16)
        self.assertEqual([row["reviewed"] for row in rows], [1, 2, 4])
        self.assertEqual([row["found"] for row in rows], [1, 1, 2])
        self.assertEqual(rows[1], dict(capacity=.1, reviewed=2, found=1, per_100=50.,
                                       recall=.5, random_per_100=10., random_recall=.1))
        json.dumps(rows, allow_nan=False)

    def test_audit_support_thresholds_and_undefined_rates(self):
        rows = ev.audit([0, 0, 1, 0, 1, 1], [.5, .1, .4, .6, .5, .9],
                        [29, 20, 30, 49, 50, 72], ["A91", "A92", "A93", "A94", "A95", "A92"])
        groups = {row["group"]: row for row in rows}
        self.assertEqual([groups[g]["n"] for g in ("<30", "30–49", "50+", "male", "female")],
                         [2, 2, 2, 3, 3])
        self.assertIsNone(groups["<30"]["fnr"])
        self.assertIsNone(groups["<30"]["fnr_ci"])
        self.assertIsNone(groups["50+"]["fpr"])
        self.assertIsNone(groups["50+"]["fpr_ci"])
        self.assertEqual(groups["male"]["fpr"], 1)
        self.assertEqual(groups["male"]["fnr"], 1)
        self.assertEqual(groups["female"]["fnr"], 0)
        self.assertAlmostEqual(groups["50+"]["gap"], -.3)
        self.assertAlmostEqual(groups["50+"]["brier"], .13)
        np.testing.assert_allclose(groups["<30"]["fpr_ci"], [.09453, .90547], atol=1e-5)
        self.assertEqual(groups["50+"]["observed_ci"][1], 1.)
        json.dumps(rows, allow_nan=False)

    def test_invalid_inputs_fail_closed(self):
        for y, p in [([0, 1], [.2]), ([0, 2], [.1, .2]), ([0, 0], [.1, .2]),
                     ([0, 1], [.2, np.nan]), ([0, 1], [-.1, .5]), ([0, 1], [.1, 1.1])]:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                ev.metrics(y, p)
        for ages, status in [([24], ["A91", "A92"]), ([24, 35], ["A91", "A99"]),
                             ([24, np.nan], ["A91", "A92"])]:
            with self.assertRaises(ValueError):
                ev.audit([0, 1], [.1, .7], ages, status)


if __name__ == "__main__":
    unittest.main()
