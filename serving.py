"""Shared inputs and scoring for the German Credit teaching demo."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import ConfigDict, Field, create_model

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "artifacts" / "model.joblib"
NOTICE = (
    "Fictional examples only. Scores estimate the historical UCI German Credit "
    "bad-credit label. The label has no specified default horizon. "
    "Do not use for lending decisions."
)

# Use the published file's codes and ranges. The original documentation mentions
# A47, but the data contain no such examples. DM means Deutsche Mark.
FIELDS = {
    "checking": {"label": "Checking account", "choices": {
        "A11": "Below 0 DM", "A12": "0 to under 200 DM",
        "A13": "At least 200 DM or salary assigned for ≥1 year", "A14": "No account"}},
    "months": {"label": "Term (months)", "min": 4, "max": 72},
    "history": {"label": "Credit history", "choices": {
        "A30": "No credit or all repaid on time", "A31": "All paid on time at this bank",
        "A32": "Current loans paid on time so far", "A33": "Past delay",
        "A34": "Critical account or credit elsewhere"}},
    "purpose": {"label": "Loan purpose", "choices": {
        "A40": "New car", "A41": "Used car", "A42": "Furniture or equipment",
        "A43": "Radio or television", "A44": "Domestic appliances", "A45": "Repairs",
        "A46": "Education", "A48": "Retraining", "A49": "Business", "A410": "Other"}},
    "amount": {"label": "Credit amount (DM)", "min": 250, "max": 18424},
    "savings": {"label": "Savings or bonds", "choices": {
        "A61": "Below 100 DM", "A62": "100 to under 500 DM", "A63": "500 to under 1,000 DM",
        "A64": "At least 1,000 DM", "A65": "Unknown or no savings account"}},
    "employment": {"label": "Time in current employment", "choices": {
        "A71": "Unemployed", "A72": "Under 1 year", "A73": "1 to under 4 years",
        "A74": "4 to under 7 years", "A75": "7 years or more"}},
    "installment": {"label": "Installment share of disposable income (code)", "min": 1, "max": 4},
    "guarantor": {"label": "Other debtor or guarantor", "choices": {
        "A101": "None", "A102": "Co-applicant", "A103": "Guarantor"}},
    "residence": {"label": "Time at current residence (code)", "min": 1, "max": 4},
    "property": {"label": "Property", "choices": {
        "A121": "Real estate", "A122": "Building society savings or life insurance",
        "A123": "Car or other property", "A124": "Unknown or no property"}},
    "other_plans": {"label": "Other installment plans", "choices": {
        "A141": "Bank", "A142": "Stores", "A143": "None"}},
    "housing": {"label": "Housing", "choices": {
        "A151": "Rent", "A152": "Own", "A153": "Rent-free"}},
    "credits": {"label": "Existing credits at this bank", "min": 1, "max": 4},
    "job": {"label": "Job category", "choices": {
        "A171": "Unemployed or unskilled non-resident", "A172": "Unskilled resident",
        "A173": "Skilled employee or official",
        "A174": "Management, self-employed, highly qualified or officer"}},
    "dependents": {"label": "People supported", "min": 1, "max": 2},
    "telephone": {"label": "Telephone", "choices": {
        "A191": "None", "A192": "Registered in own name"}},
}


def example() -> dict:
    """A fictional record for documentation and the interactive form."""
    return dict(checking="A12", months=24, history="A32", purpose="A42", amount=3500,
                savings="A62", employment="A73", installment=2, guarantor="A101",
                residence=3, property="A123", other_plans="A143", housing="A151",
                credits=1, job="A173", dependents=1, telephone="A192")


def _field(spec):
    if "choices" in spec:
        return Literal[*spec["choices"]], Field(title=spec["label"])
    return int, Field(title=spec["label"], ge=spec["min"], le=spec["max"])


# One source of truth for the form, validation and the OpenAPI contract.
Application = create_model(
    "Application",
    __config__=ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True,
                          json_schema_extra={"examples": [example()]}),
    **{name: _field(spec) for name, spec in FIELDS.items()},
)


@lru_cache(maxsize=1)
def get_bundle():
    """Load only the locally trained artifact. Restart after replacing it."""
    bundle = joblib.load(ARTIFACT)
    if not {"model", "reference", "version"}.issubset(bundle):
        raise ValueError("Incomplete model artifact")
    return bundle


def predict(row: dict) -> dict:
    values = Application.model_validate(row).model_dump()
    bundle = get_bundle()
    p = bundle["model"].predict_proba(pd.DataFrame([values]))[0, 1]
    return {"score": float(p), "version": bundle["version"]}


def score(row: dict) -> dict:
    """Compute a score and its feature contributions relative to the training reference."""
    from attribution import explain

    values = Application.model_validate(row).model_dump()
    bundle = get_bundle()
    reference = {field: bundle["reference"][field] for field in FIELDS}
    result = explain(bundle["model"], reference, values)
    return {**result, "version": bundle["version"]}
