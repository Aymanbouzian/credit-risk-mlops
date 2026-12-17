"""Exercise the optional profiler with fictional files in a temporary directory."""

from contextlib import chdir
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import home_profile
import risk


class HomeProfileTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        Path("data").mkdir()
        df = pd.DataFrame({key: [100.] * 100 for key in risk.HOME})
        df["SK_ID_CURR"] = range(800100, 800200)
        df["TARGET"] = [0, 0, 0, 0, 1] * 20
        df["NAME_INCOME_TYPE"] = "fictional category"
        df["AMT_ANNUITY"] = np.nan
        train, val, test = risk.split(df, df.TARGET)
        df.loc[train[0], "AMT_CREDIT"] = 500.
        df.loc[train[1], "AMT_CREDIT"] = 0.
        df.loc[train[2], "AMT_CREDIT"] = np.nan
        df.loc[val, "AMT_CREDIT"] = 999999.
        df.loc[test, "AMT_CREDIT"] = np.nan
        df.to_csv("data/application_train.csv", index=False)

    def test_training_only(self):
        path = home_profile.profile()
        self.assertEqual(path, Path("artifacts/home_profile.json"))
        text = path.read_text(encoding="utf-8")
        report = json.loads(text)
        self.assertEqual(report["rows"], 60)
        self.assertEqual(report["class_counts"], {"0": 48, "1": 12})
        self.assertEqual(report["positive_rate"], .2)
        self.assertEqual(report["missing"]["AMT_CREDIT"], 1)
        self.assertEqual(report["amounts"]["AMT_ANNUITY"]["n"], 0)
        amounts = report["amounts"]["AMT_CREDIT"]
        self.assertEqual(amounts["nonpositive"], 1)
        self.assertEqual(amounts["max"], 500.)
        self.assertEqual(amounts["above_fence"], 1)
        for field in ("SK_ID_CURR", "fictional category", "NaN"):
            self.assertNotIn(field, text)
        self.assertFalse(Path("artifacts/home_profile.png").exists())

    def test_invalid_amount(self):
        with self.assertRaises(ValueError):
            home_profile.amount_summary(pd.Series([1, np.inf]))

    @unittest.skipUnless(find_spec("matplotlib"), "Optional matplotlib dependency")
    def test_plot(self):
        home_profile.profile(plot=True)
        self.assertTrue(Path("artifacts/home_profile.png").read_bytes().startswith(b"\x89PNG"))
