"""Serve the browser lab and its same-origin API on port 8501."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd

import api
import eda
import serving

WEB = serving.ROOT / "web"
app = FastAPI(title="Credit risk lab", description=serving.NOTICE,
              exception_handlers=api.app.exception_handlers)
app.include_router(api.app.router)
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/_stcore/health", response_class=PlainTextResponse, include_in_schema=False)
def dashboard_health():
    """Retain the original launcher and container health probe."""
    return "ok"


@app.get("/lab/report", response_class=FileResponse)
def report():
    """Return the published evaluation without recomputing it."""
    if not api.REPORT.is_file():
        raise HTTPException(503, "Evaluation report unavailable.")
    return FileResponse(api.REPORT, media_type="application/json")


@app.get("/lab/explore")
def explore():
    """Summarize the original 600 training records without exposing individual rows."""
    if not Path("data/german.data").is_file():
        raise HTTPException(503, "Run python train.py to prepare the training sample.")
    frame = eda.training_data()
    median = frame.amount.median()
    groups = {
        "months": eda.term_bands(frame.months).cat.rename_categories(lambda s: f"{s} months"),
        "amount": pd.cut(frame.amount, [0, median, float("inf")],
                         labels=[f"Up to {median:,.0f} DM", f"Over {median:,.0f} DM"]),
    }
    for field in ("checking", "employment", "purpose"):
        labels = serving.FIELDS[field]["choices"]
        groups[field] = pd.Categorical(frame[field], categories=list(labels)).rename_categories(labels)

    result = {}
    for field, labels in groups.items():
        counts = frame.bad.groupby(labels, observed=True, sort=True).agg(n="size", bad="sum")
        result[field] = counts.rename_axis("label").reset_index().to_dict("records")
    return result
