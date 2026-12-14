"""PostgreSQL tests use only fictional CSV rows and session-local tables."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

import features
import risk


class GermanFeatures(unittest.TestCase):
    def test_loan_term_and_alignment(self):
        x = pd.DataFrame({"amount": [150, 300, 360, 450], "months": [12, 15, 30, 45]},
                         index=[9, 3, 2, 8])
        out = features.german_features(x)
        self.assertEqual(out.index.tolist(), [9, 3, 2, 8])
        self.assertEqual(out.principal_per_month.tolist(), [12.5, 20, 12, 10])
        self.assertEqual(out.term_band.tolist(), ["01-12", "13-24", "25-36", "37+"])
        self.assertEqual(out.amount_x_months.tolist(), [1800, 4500, 10800, 20250])
        with self.assertRaises(ValueError):
            features.german_features(x.assign(months=0))

    def test_matches_baseline(self):
        x, y = risk.load("german")
        result = features.compare("german", x, y)
        self.assertEqual([result[k] for k in ("train", "validation", "reserved")], [600, 200, 200])
        scores = result["variants"]
        self.assertEqual([s["n_features"] for s in scores.values()], [17, 18, 20])
        self.assertAlmostEqual(scores["application"]["roc_auc"], 0.7241667, places=5)


@unittest.skipUnless(os.environ.get("CREDIT_RISK_DSN"), "Set CREDIT_RISK_DSN to run PostgreSQL tests")
class HomeCreditSQL(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.apps = [
            (51, 0, 1000, 500, 50, 400, .5, .3, "Cash, loans", "Working"),
            (32, 1, 0, 0, 50, 0, .1, .4, "Cash", "Working"),
            (93, 1, None, 400, None, 800, .2, None, "Cash", "Working"),
            (14, 0, -100, 80, 20, 50, .5, .9, "Cards", "Working"),
            (25, 0, 500, 200, 80, 150, .6, .7, "Cards", "Working"),
        ]
        self.bureau = [
            (51, 101, -300, -2, 100, 50), (51, 102, -120, -1, 300, 30),
            (51, 103, -40, 0, 100, 99), (51, 104, 1, -1, 200, 100),
            (93, 105, -20, -5, 100, None), (14, 106, -30, -4, 0, 100),
            (77, 107, -50, -10, 80, 5),
        ]
        self.payments = [
            (51, 1, 1.0, 1, -30, -31, 100, 60),
            (51, 1, 1.0, 1, -30, -31, 100, 60),  # duplicate
            (51, 1, 1.0, 1, -30, -26, 100, 40),  # settled four days late
            (51, 1, 1.0, 1, -30, -21, 100, 10),  # top-up
            (51, 2, 1.0, 1, -5, -5, 100, 100),
            (51, 1, 1.0, 2, -2, -3, 100, 30),   # unpaid remainder
            (51, 1, 1.0, 2, -2, 0, 100, 70),
            (93, 3, 1.0, 1, -1, 1, 100, 100),
            (93, 3, 1.0, 2, 1, -1, 100, 100),
            (14, 4, 1.0, 1, -4, -5, .3, .1),
            (14, 4, 1.0, 1, -4, -3, .3, .2),
            (25, 5, 1.0, 1, -7, -10, 100, 100),
            (25, 5, 1.0, 2, -3, -5, 100, 100),
            (25, 5, 1.0, 2, -3, -2, 100, -5),  # reversal
        ]

    def run_sql(self):
        for table, rows in zip(features.TABLES, [self.apps, self.bureau, self.payments]):
            with (self.path / f"{table}.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                # Extra columns and a different source order must not change the result.
                writer.writerow(["UNUSED", *reversed(features.TABLES[table])])
                writer.writerows([0, *reversed(row)] for row in rows)
        return features.home_features(self.path, os.environ["CREDIT_RISK_DSN"])

    def test_five_application_joins(self):
        x, y = self.run_sql()
        self.assertEqual(y.tolist(), [0, 1, 1, 0, 0])
        self.assertEqual(x.columns.tolist(), risk.HOME + features.RATIOS + features.HISTORY)
        self.assertEqual(x.NAME_CONTRACT_TYPE.iloc[0], "Cash, loans")
        self.assertEqual(x.loc[0, features.RATIOS].tolist(), [.5, .05, 1.25, .1])
        self.assertTrue(x.loc[1, features.RATIOS].isna().all())
        self.assertTrue(x.loc[[2, 3], "credit_to_income"].isna().all())
        self.assertEqual(x.bureau_count.tolist(), [2, 0, 1, 1, 0])
        self.assertAlmostEqual(x.debt_to_credit.iloc[0], .2)
        self.assertTrue(x.debt_to_credit.iloc[1:].isna().all())
        self.assertEqual(x.paid_installments.tolist(), [2, 0, 0, 1, 1])
        self.assertTrue(x.loc[[1, 2], ["late_payment_rate", "mean_days_late"]].isna().all().all())
        self.assertEqual(x.loc[[0, 3, 4], "late_payment_rate"].tolist(), [.5, 1., 0.])
        self.assertEqual(x.loc[[0, 3, 4], "mean_days_late"].tolist(), [2., 1., 0.])

    def test_future_rows_do_not_change_features(self):
        before, _ = self.run_sql()
        self.payments.append((51, 1, 1.0, 2, -2, 2, 100, 70))
        self.bureau.append((51, 108, -120, 5, 500, 200))
        after, _ = self.run_sql()
        pd.testing.assert_frame_equal(before, after)

    def test_duplicate_application_fails(self):
        import psycopg
        self.apps.append(self.apps[0])
        with self.assertRaises(psycopg.errors.UniqueViolation):
            self.run_sql()

    def test_three_variants(self):
        # Replicate the five scenarios under unique IDs for a split large enough to fit.
        def expand(rows):
            return [(row[0] + offset, *row[1:]) for offset in range(0, 2000, 100) for row in rows]
        self.apps = expand(self.apps)
        self.payments = expand(self.payments)
        self.bureau = [(row[0], i, *row[2:]) for i, row in enumerate(expand(self.bureau))]
        x, y = self.run_sql()
        result = features.compare("home", x, y)
        self.assertEqual([s["n_features"] for s in result["variants"].values()], [8, 12, 17])
        self.assertEqual(result["reserved"], 20)
