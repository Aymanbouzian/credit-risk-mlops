import unittest
from unittest.mock import patch
import io
import joblib
import pandas as pd
import risk


class RiskTests(unittest.TestCase):
    def test_split(self):
        x, y = risk.load("german")
        self.assertEqual(y.sum(), 300)
        a, b, c = risk.split(x, y)
        self.assertEqual([len(a), len(b), len(c)], [600, 200, 200])
        self.assertEqual(len(set(a) | set(b) | set(c)), 1000)
        self.assertFalse({"label", "status", "foreign", "age"} & set(x))

    def test_unseen_and_reload(self):
        x, y = risk.load("german")
        tr, val, _ = risk.split(x, y)
        m = risk.pipeline(x).fit(x.loc[tr], y.loc[tr])
        sample = x.loc[val[:1]].assign(checking="unknown", months=float("nan"))
        buf = io.BytesIO()
        joblib.dump(m, buf)
        buf.seek(0)
        p = joblib.load(buf).predict_proba(sample)[0, 1]
        self.assertEqual(p, m.predict_proba(sample)[0, 1])
        self.assertTrue(0 <= p <= 1)

    @patch("risk.pd.read_csv")
    def test_home(self, read):
        df = pd.DataFrame({k: range(100) for k in risk.HOME})
        df["NAME_CONTRACT_TYPE"] = "Cash loans"
        df["NAME_INCOME_TYPE"] = "Working"
        df["SK_ID_CURR"] = range(100)
        df["TARGET"] = [0, 1] * 50
        read.return_value = df
        x, y = risk.load("home")
        self.assertEqual(list(x), risk.HOME)
        risk.pipeline(x).fit(x, y)
        df.loc[0, "TARGET"] = 3
        with self.assertRaises(ValueError):
            risk.load("home")
        df.loc[0, "TARGET"] = 0
        df.loc[0, "SK_ID_CURR"] = 1
        with self.assertRaises(ValueError):
            risk.load("home")
