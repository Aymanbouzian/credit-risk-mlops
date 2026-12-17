"""Checks for the published experiment and the serving boundary."""

import json
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from attribution import explain
from benchmark import select, split_manifest
import models
import monitor
import risk
from train import validate_protocol


class ReleaseTests(unittest.TestCase):
    def test_split_and_frozen_selection(self):
        data = Path("reports")
        report = json.loads((data / "evaluation.json").read_text(encoding="utf-8"))
        protocol = json.loads((data / "protocol.json").read_text(encoding="utf-8"))
        x, y = risk.load("german")
        tr, val, test, splits, manifest = split_manifest(x, y)
        validate_protocol(protocol, x, manifest)
        held_out = set(val) | set(test)
        self.assertEqual(len(splits), 5)
        fold_rows = []
        for fit, check in splits:
            self.assertTrue(set(tr[fit]).isdisjoint(tr[check]))
            self.assertTrue(set(tr[fit]).isdisjoint(held_out))
            fold_rows.extend(tr[check])
        self.assertCountEqual(fold_rows, tr)
        self.assertEqual(report["version"], protocol["version"])
        self.assertEqual(len(report["candidates"]), 15)
        self.assertEqual(select(report["candidates"])["name"], protocol["selected"])
        for result in report["candidates"]:
            self.assertEqual(len(result["folds"]), 5)
            brier = np.mean([row["brier"] for row in result["folds"]])
            self.assertAlmostEqual(result["cv"]["brier"]["mean"], brier)
        with self.assertRaises(ValueError):
            validate_protocol(protocol, x, dict(manifest, test=[]))

    def test_selection_ignores_validation(self):
        a = dict(name="A", cv={"brier": {"mean": .17}}, validation={"brier": .3})
        b = dict(name="B", cv={"brier": {"mean": .21}}, validation={"brier": .1})
        self.assertEqual(select([b, a]), a)

    def test_calibration_and_drift(self):
        x = pd.DataFrame({"months": [6, 12, 24, 36, 48] * 8,
                          "checking": ["A11", "A12"] * 20})
        y = np.array([0, 1, 0, 0, 1] * 8)
        original = x.copy()
        for method in ["raw", "sigmoid", "isotonic"]:
            model = models.build(x, "Logistic regression", method).fit(x, y)
            scenarios = monitor.simulate(model, x)
            self.assertEqual(scenarios[0]["ks_months"], 0)
            self.assertGreater(scenarios[1]["ks_months"], 0)
            self.assertEqual(scenarios[2]["missing_rate"], .20)
            self.assertTrue(all(0 <= s["mean_score"] <= 1 for s in scenarios))
        pd.testing.assert_frame_equal(original, x)

    def test_marginal_contributions(self):
        class Additive:
            @staticmethod
            def predict_proba(frame):
                p = .2 + .1 * frame.a + .05 * frame.b
                return np.column_stack([1 - p, p])

        ref = {"a": 0, "b": 0, "c": "same"}
        result = explain(Additive(), ref, dict(ref, a=2, b=-1))
        parts = {v["feature"]: v["contribution"] for v in result["contributions"]}
        self.assertAlmostEqual(parts["a"], .20)
        self.assertAlmostEqual(parts["b"], -.05)
        self.assertAlmostEqual(parts["c"], 0.)
        self.assertAlmostEqual(result["baseline"] + sum(parts.values()), result["score"])

    @unittest.skipUnless(find_spec("fastapi"), "Install demo dependencies to test the UI")
    def test_dashboard(self):
        from fastapi.testclient import TestClient
        import dashboard
        import serving

        risk.load("german")  # Prepare the verified local file even when this test runs alone.
        with TestClient(dashboard.app) as client:
            self.assertEqual(client.get("/_stcore/health").text, "ok")
            index = client.get("/")
            self.assertEqual(index.content, Path("web/index.html").read_bytes())
            self.assertEqual(client.get("/assets/index.html").content, index.content)
            for asset in ["app.js", "ui.js", "report.js", "simulator.js", "style.css",
                          "lab.css", "mark.svg", "dm-sans.woff2"]:
                response = client.get(f"/assets/{asset}")
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.content)
            self.assertEqual(client.get("/assets/data/german.data").status_code, 404)
            report = client.get("/lab/report")
            self.assertEqual(report.content, Path("reports/evaluation.json").read_bytes())
            groups = client.get("/lab/explore").json()
            self.assertEqual(set(groups), {"months", "amount", "checking", "employment", "purpose"})
            for rows in groups.values():
                self.assertEqual(sum(row["n"] for row in rows), 600)
                self.assertEqual(sum(row["bad"] for row in rows), 180)
                for row in rows:
                    self.assertEqual(set(row), {"label", "n", "bad"})
            self.assertEqual([r["bad"] for r in groups["months"]], [43, 78, 31, 28])
            self.assertEqual([r["bad"] for r in groups["amount"]], [84, 96])
            for field in ("checking", "employment", "purpose"):
                self.assertEqual([r["label"] for r in groups[field]],
                                 list(serving.FIELDS[field]["choices"].values()))
            invalid = client.post("/predict", json={"extra": "private-text"})
            self.assertEqual(invalid.status_code, 422)
            self.assertNotIn("private-text", invalid.text)

    @unittest.skipUnless(find_spec("fastapi") and Path("artifacts/model.joblib").exists(),
                         "Train the model to test the browser simulator")
    def test_dashboard_simulator(self):
        from fastapi.testclient import TestClient
        import dashboard

        with TestClient(dashboard.app) as client:
            info = client.get("/model/info").json()
            self.assertEqual(info["version"], client.get("/lab/report").json()["version"])
            original = info["example"]
            result = client.post("/predict", json=original).json()
            changed = client.post("/explain", json=dict(original, months=48)).json()
            self.assertNotEqual(result["score"], changed["score"])
            self.assertEqual(result, client.post("/predict", json=original).json())
