"""Serve the German Credit demo locally with uvicorn api:app."""

import json

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import serving

REPORT = serving.ROOT / "reports" / "evaluation.json"
app = FastAPI(title="German Credit lab", description=serving.NOTICE)


class Prediction(BaseModel):
    score: float = Field(ge=0, le=1, description="Estimated probability of UCI label 2")
    version: str


class Contribution(BaseModel):
    feature: str
    contribution: float


class Explanation(Prediction):
    baseline: float = Field(ge=0, le=1)
    contributions: list[Contribution]


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    # Neither error messages nor unknown field names supplied by the caller are safe to echo.
    fields = sorted({loc[1] for err in exc.errors() if len(loc := err["loc"]) > 1
                     and loc[1] in serving.FIELDS})
    return JSONResponse(status_code=422, content={
        "detail": "Expected exactly the 17 fictional fields described at /model/info.",
        "invalid_fields": fields,
    })


def _bundle():
    try:
        return serving.get_bundle()
    except (OSError, ValueError, EOFError, KeyError, ImportError) as exc:
        raise HTTPException(503, "Model unavailable. Build the local artifact first.") from exc


@app.get("/health")
def health():
    """Verify that the model artifact is available."""
    return {"status": "ok", "version": _bundle()["version"]}


@app.get("/model/info")
def model_info():
    return {"version": _bundle()["version"], "dataset": "UCI Statlog German Credit",
            "notice": serving.NOTICE, "fields": serving.FIELDS, "example": serving.example()}


@app.get("/metrics")
def metrics():
    """Report held-out test metrics from the offline evaluation."""
    try:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        return report["test"]["metrics"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, "Test metrics unavailable. Run evaluation first.") from exc


@app.post("/predict")
def predict(application: serving.Application) -> Prediction:
    """Estimate the historical label probability for a fictional example."""
    _bundle()
    return Prediction(**serving.predict(application.model_dump()))


@app.post("/explain")
def explain(application: serving.Application) -> Explanation:
    """Compare a fictional example with a fixed training reference."""
    _bundle()
    return Explanation(**serving.score(application.model_dump()))
