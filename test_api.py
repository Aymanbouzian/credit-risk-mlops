"""API tests use fictional rows and never fit on reserved data."""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("fastapi") is None:
    raise unittest.SkipTest("Install the API dependencies to test the serving routes")

from fastapi.testclient import TestClient
import joblib
import pandas as pd

import api
import risk
import serving


class DemoAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api.app)
        cls.addClassCleanup(cls.client.close)
        rows = pd.DataFrame([
            dict(serving.example(), months=m, checking=c)
            for m in (12, 24, 36) for c in ("A11", "A12")
        ])
        model = risk.pipeline(rows).fit(rows, [1, 0, 0, 0, 1, 1])
        cls.bundle = dict(model=model, version="fixture", reference=serving.example())

    def setUp(self):
        self.enterContext(patch.object(serving, "get_bundle", return_value=self.bundle))

    def test_documented_example(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "version": "fixture"})
        info = self.client.get("/model/info").json()
        expected = [k for k in risk.GERMAN if k not in {"status", "age", "foreign", "label"}]
        self.assertEqual(list(info["fields"]), expected)
        schema = self.client.get("/openapi.json").json()["components"]["schemas"]["Application"]
        self.assertEqual(schema["required"], expected)
        self.assertEqual(info["example"], schema["examples"][0])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(self.client.post("/predict", json=info["example"]).status_code, 200)

    def test_predict_and_explain_agree(self):
        row = dict(serving.example(), checking="A11", months=36)
        expected = self.bundle["model"].predict_proba(pd.DataFrame([row]))[0, 1]
        result = self.client.post("/predict", json=row).json()
        self.assertEqual(set(result), {"score", "version"})
        self.assertEqual(result["version"], "fixture")
        self.assertAlmostEqual(result["score"], expected)
        details = self.client.post("/explain", json=row).json()
        self.assertAlmostEqual(details["score"], expected)
        self.assertEqual(details["version"], result["version"])
        effects = details["contributions"]
        self.assertCountEqual([c["feature"] for c in effects], serving.FIELDS.keys())
        self.assertAlmostEqual(details["baseline"] + sum(c["contribution"] for c in effects),
                               expected, places=6)

    def test_invalid_payloads_are_redacted(self):
        missing = serving.example()
        del missing["housing"]
        for path in ("/predict", "/explain"):
            for row in (missing, dict(serving.example(), amount="3500"),
                        dict(serving.example(), months=0), dict(serving.example(), credits=True),
                        dict(serving.example(), purpose="private-text"),
                        dict(serving.example(), **{"private-key": "private-text"})):
                with self.subTest(path=path, fields=list(row)):
                    response = self.client.post(path, json=row)
                    self.assertEqual(response.status_code, 422)
                    self.assertNotIn("private", response.text)
                    self.assertNotIn("3500", response.text)
            response = self.client.post(path, content=b'{"private-text":',
                                        headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private", response.text)
        serving.get_bundle.assert_not_called()

    def test_metrics_only_returns_test_summary(self):
        folder = self.enterContext(TemporaryDirectory())
        path = Path(folder) / "report.json"
        self.enterContext(patch.object(api, "REPORT", path))
        self.assertEqual(self.client.get("/metrics").status_code, 503)
        path.write_text(json.dumps({"test": {"metrics": {"brier": .2}, "other": "ignored"}}))
        self.assertEqual(self.client.get("/metrics").json(), {"brier": .2})

    def test_missing_model(self):
        serving.get_bundle.side_effect = FileNotFoundError("private-path")
        self.assertEqual(self.client.get("/health").status_code, 503)
        result = self.client.post("/predict", json=serving.example())
        self.assertEqual(result.status_code, 503)
        self.assertNotIn("private-path", result.text)


class ArtifactParity(unittest.TestCase):
    @unittest.skipUnless(serving.ARTIFACT.exists(), "Train the model to check offline parity")
    def test_saved_model_matches_api(self):
        bundle = joblib.load(serving.ARTIFACT)
        row = serving.example()
        expected = bundle["model"].predict_proba(pd.DataFrame([row]))[0, 1]
        with TestClient(api.app) as client:
            for path in ("/predict", "/explain"):
                result = client.post(path, json=row).json()
                self.assertEqual(result["version"], bundle["version"])
                self.assertAlmostEqual(result["score"], expected)
