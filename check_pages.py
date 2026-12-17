"""Check the generated Pages bundle against the fitted Python pipeline before publishing."""

import json
import math
from pathlib import Path
import random
import subprocess

import pandas as pd

import serving

SITE = Path("_site")
JS = """
import {readFileSync} from 'node:fs';
import {score} from './_site/assets/forest.js';
const forest = JSON.parse(readFileSync('./_site/assets/forest.json', 'utf8'));
const rows = JSON.parse(readFileSync(0, 'utf8'));
const results = rows.map((row, i) => score(forest, row, i < 5));
process.stdout.write(JSON.stringify(results));
"""


def scenarios():
    # Include both limits of each numeric field and every known category.
    rows = [dict(serving.example(), months=m) for m in (12, 24, 48)]
    for bound in ("min", "max"):
        rows.append({key: spec[bound] if bound in spec else
                     list(spec["choices"])[0 if bound == "min" else -1]
                     for key, spec in serving.FIELDS.items()})
    for key, spec in serving.FIELDS.items():
        for code in spec.get("choices", {}):
            rows.append({**serving.example(), key: code})
    rng = random.Random(42)
    for _ in range(100):
        rows.append({key: rng.choice(list(spec["choices"])) if "choices" in spec else
                     rng.randint(spec["min"], spec["max"]) for key, spec in serving.FIELDS.items()})
    return rows


def verify():
    index = (SITE / "index.html").read_text(encoding="utf-8")
    assert "data-static" in index and 'src="./assets/app.js"' in index
    assert not any(p.suffix in {".data", ".csv", ".joblib", ".db"} for p in SITE.rglob("*"))
    assets = SITE / "assets"
    for name in ["app.js", "ui.js", "report.js", "simulator.js", "style.css", "lab.css",
                 "mark.svg", "dm-sans.woff2", "OFL.txt", "info.json", "explore.json", "report.json"]:
        assert (assets / name).stat().st_size, name

    rows = scenarios()
    output = subprocess.run(["node", "--input-type=module", "-e", JS], check=True,
                            text=True, input=json.dumps(rows), stdout=subprocess.PIPE)
    results = json.loads(output.stdout)
    bundle = serving.get_bundle()
    expected = bundle["model"].predict_proba(pd.DataFrame(rows))[:, 1]
    for i, (result, target) in enumerate(zip(results, expected, strict=True)):
        assert result["version"] == bundle["version"]
        assert math.isclose(result["score"], target, abs_tol=1e-10, rel_tol=0), i
        if i < 5:
            reference = serving.score(rows[i])
            assert abs(result["baseline"] - reference["baseline"]) < 1e-10
            contributions = {v["feature"]: v["contribution"] for v in result["contributions"]}
            assert len(contributions) == len(serving.FIELDS)
            for part in reference["contributions"]:
                key = part["feature"]
                assert abs(part["contribution"] - contributions[key]) < 1e-10, (i, key)
    print(f"Verified {len(rows)} scores and five complete explanations against Python.")


if __name__ == "__main__":
    verify()
