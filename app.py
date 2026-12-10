"""FastAPI application connecting the trained severity model to the web interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predictor import SeverityPredictor

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

app = FastAPI(
    title="Traffic Accident Severity Analysis & Risk Studio",
    description="Data mining insights and interactive accident severity prediction.",
    version="1.0.0",
)

_predictor: SeverityPredictor | None = None


def get_predictor() -> SeverityPredictor:
    """Lazy-load the trained model bundle from artifacts/."""
    global _predictor
    if _predictor is None:
        if not (ARTIFACTS_DIR / "model.joblib").exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model not found. Run `python -m src.train` first.",
            )
        _predictor = SeverityPredictor(ARTIFACTS_DIR)
    return _predictor


class PredictRequest(BaseModel):
    scenario: dict[str, Any] = Field(default_factory=dict)


class CompareRequest(BaseModel):
    scenario_a: dict[str, Any] = Field(default_factory=dict)
    scenario_b: dict[str, Any] = Field(default_factory=dict)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def read_index() -> FileResponse:
    """Serve the human-friendly web interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Verify server and model readiness."""
    predictor = get_predictor()
    return {
        "status": "ok",
        "model_name": predictor.model_name,
        "total_records_mined": predictor.insights["summary"]["total_records"],
    }


@app.get("/api/schema")
def get_schema() -> dict[str, Any]:
    """Return UI form schema, dropdown options, defaults, and scenario presets."""
    return get_predictor().schema


@app.get("/api/insights")
def get_insights() -> dict[str, Any]:
    """Return mined accident severity factors, breakdowns, and high-risk combinations."""
    return get_predictor().insights


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    """Return model comparison and held-out evaluation metrics."""
    return get_predictor().metrics


@app.post("/api/predict")
def predict_severity(payload: PredictRequest) -> dict[str, Any]:
    """Predict accident severity and explain key local risk drivers."""
    return get_predictor().predict(payload.scenario)


@app.post("/api/compare")
def compare_scenarios(payload: CompareRequest) -> dict[str, Any]:
    """Compare two accident scenarios side by side."""
    return get_predictor().compare(payload.scenario_a, payload.scenario_b)


@app.get("/api/sample-checks")
def sample_checks() -> dict[str, Any]:
    """Run live model predictions on unseen validation cases."""
    predictor = get_predictor()
    cases = predictor.evaluate_sample_cases()
    return {
        "model_name": predictor.model_name,
        "cases": cases,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
