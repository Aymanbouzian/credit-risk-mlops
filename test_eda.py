import unittest

import pandas as pd

import eda
import risk


class EdaTests(unittest.TestCase):
    def test_only_training_rows(self):
        x, y = risk.load("german")
        train, val, test = risk.split(x, y)
        frame = eda.training_data()
        self.assertEqual(set(frame.index), set(train))
        self.assertTrue(set(frame.index).isdisjoint(val.union(test)))
        self.assertTrue(frame.bad.equals(y.loc[train]))

    def test_band_boundaries(self):
        months = pd.Series([1, 12, 13, 24, 25, 36, 37, 60])
        self.assertEqual(eda.term_bands(months).tolist(),
                         ["1–12", "1–12", "13–24", "13–24", "25–36", "25–36", "37+", "37+"])

    def test_aggregates(self):
        frame = eda.training_data()
        terms = eda.term_summary(frame)
        self.assertEqual(terms.n.tolist(), [222, 239, 83, 56])
        self.assertEqual(terms.bad.tolist(), [43, 78, 31, 28])
        self.assertTrue(terms.rate.between(terms.low, terms.high).all())
        amounts = eda.amount_summary(frame)
        self.assertEqual(amounts.loc["All"].n.sum(), len(frame))
        self.assertEqual(amounts.drop(index="All", level="months").bad.sum(), frame.bad.sum())
        self.assertNotIn(("37+", "At or below median"), amounts.index)
