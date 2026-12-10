"""Automated verification for data cleaning, no-local-dataset constraint, model inference, and FastAPI UI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app import (
    CompareRequest,
    PredictRequest,
    app,
    compare_scenarios,
    get_insights,
    get_metrics,
    get_schema,
    health,
    predict_severity,
    read_index,
    sample_checks,
)
from src.data_pipeline import SEVERITY_CLASSES, clean_accident_dataframe
from src.predictor import SeverityPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_no_dataset_files_stored_locally() -> None:
    """Verify no raw dataset files (.csv, .zip, .parquet) exist in the workspace."""
    forbidden_exts = {".csv", ".zip", ".parquet", ".tsv"}
    found = [
        p
        for p in PROJECT_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in forbidden_exts
    ]
    assert found == [], f"Unexpected dataset files on disk: {found}"


def test_clean_accident_dataframe_normalizes_and_removes_leakage() -> None:
    """Verify cleaning fixes known artifacts, derives Hour/Time_of_day, and drops leakage."""
    raw = pd.DataFrame(
        [
            {
                "Time": "23:15:00",
                "Day_of_week": "Saturday",
                "Type_of_vehicle": "Lorry (41?100Q)",
                "Pedestrian_movement": "Crossing near statioNot a Pedestrianry car",
                "Fitness_of_casuality": "NormalNormal",
                "Driving_experience": "na",
                "Casualty_severity": "3",
                "Number_of_vehicles_involved": 1,
                "Number_of_casualties": 2,
                "Accident_severity": "Fatal injury",
            }
        ]
    )
    X, y = clean_accident_dataframe(raw)

    assert "Time" not in X.columns
    assert "Casualty_severity" not in X.columns
    assert int(X.loc[0, "Hour"]) == 23
    assert X.loc[0, "Time_of_day"] == "Night (20-23)"
    assert X.loc[0, "Is_weekend"] == "Yes"
    assert X.loc[0, "Type_of_vehicle"] == "Lorry (41-100Q)"
    assert X.loc[0, "Pedestrian_movement"] == "Crossing near stationary car"
    assert X.loc[0, "Fitness_of_casuality"] == "Normal"
    assert X.loc[0, "Driving_experience"] == "Unknown"
    assert y.loc[0] == "Fatal Injury"


def test_predictor_outputs_valid_probabilities_and_drivers() -> None:
    """Verify trained model loads cleanly and returns valid predictions + explanations."""
    predictor = SeverityPredictor()
    result = predictor.predict(
        {
            "Hour": 2,
            "Day_of_week": "Sunday",
            "Light_conditions": "Darkness - no lighting",
            "Type_of_collision": "Rollover",
            "Number_of_vehicles_involved": 1,
            "Number_of_casualties": 3,
        }
    )

    assert result["predicted_severity"] in SEVERITY_CLASSES
    probs = result["probabilities_pct"]
    assert set(probs.keys()) == set(SEVERITY_CLASSES)
    assert abs(sum(probs.values()) - 100.0) < 0.2
    assert 0.0 <= result["severe_or_fatal_risk_pct"] <= 100.0
    assert result["risk_assessment"]["tier"] in {
        "Low Risk",
        "Moderate Risk",
        "Elevated Risk",
        "High Risk",
    }
    assert isinstance(result["top_drivers"], list)


def test_fastapi_endpoints_and_ui() -> None:
    """Verify HTML UI file, FastAPI route registration, and all endpoint handlers."""
    route_paths = {route.path for route in app.routes}
    assert {"/", "/api/health", "/api/schema", "/api/insights", "/api/metrics", "/api/predict", "/api/compare", "/api/sample-checks"}.issubset(route_paths)

    index_resp = read_index()
    html_text = Path(index_resp.path).read_text(encoding="utf-8")
    assert "RoadSafe Insights" in html_text

    assert health()["status"] == "ok"

    schema = get_schema()
    presets = schema["presets"]
    assert len(presets) >= 4

    insights = get_insights()
    assert insights["summary"]["total_records"] == 12316
    assert len(insights["factor_rankings"]) >= 10

    metrics = get_metrics()
    assert len(metrics["model_comparison"]) == 3

    pred_resp = predict_severity(PredictRequest(scenario=presets[1]["values"]))
    assert pred_resp["predicted_severity"] in SEVERITY_CLASSES

    comp_resp = compare_scenarios(
        CompareRequest(scenario_a=presets[0]["values"], scenario_b=presets[1]["values"])
    )
    assert "risk_change_pct" in comp_resp

    checks = sample_checks()
    assert len(checks["cases"]) >= 4
