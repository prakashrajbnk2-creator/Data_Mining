"""Model inference and live local risk-factor explanations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_pipeline import (
    FEATURE_METADATA,
    SEVERITY_CLASSES,
    get_feature_label,
    time_of_day_from_hour,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class SeverityPredictor:
    """Loads trained model artifacts and provides human-friendly predictions + explanations."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        bundle = joblib.load(artifacts_dir / "model.joblib")
        self.model = bundle["model"]
        self.model_name: str = bundle["model_name"]
        self.feature_columns: list[str] = bundle["feature_columns"]
        self.model_classes: list[str] = list(self.model.classes_)

        self.schema: dict[str, Any] = json.loads(
            (artifacts_dir / "schema.json").read_text(encoding="utf-8")
        )
        self.metrics: dict[str, Any] = json.loads(
            (artifacts_dir / "metrics.json").read_text(encoding="utf-8")
        )
        self.insights: dict[str, Any] = json.loads(
            (artifacts_dir / "insights.json").read_text(encoding="utf-8")
        )
        self.defaults: dict[str, Any] = self.schema["defaults"]
        self.numeric_cols = {
            f["name"] for f in self.schema["features"] if f["type"] == "numeric"
        }

    def _normalize_scenario(self, scenario: dict[str, Any]) -> dict[str, Any]:
        """Fill missing defaults and keep derived time/weekend fields synchronized."""
        merged = dict(self.defaults)
        for key, value in scenario.items():
            if key in self.feature_columns and value is not None and value != "":
                if key in self.numeric_cols:
                    merged[key] = int(round(float(value)))
                else:
                    merged[key] = str(value)

        hour = max(0, min(23, int(merged.get("Hour", 12))))
        merged["Hour"] = hour
        merged["Time_of_day"] = time_of_day_from_hour(hour)
        merged["Is_weekend"] = (
            "Yes"
            if merged.get("Day_of_week") in {"Saturday", "Sunday"}
            else "No"
        )
        return merged

    def _probabilities_from_row(self, row_proba: Any) -> dict[str, float]:
        """Map raw predict_proba array to canonical SEVERITY_CLASSES percentages."""
        probs = {
            cls: float(row_proba[self.model_classes.index(cls)])
            for cls in SEVERITY_CLASSES
        }
        return probs

    @staticmethod
    def _risk_assessment(severe_prob: float, fatal_prob: float) -> dict[str, str]:
        """Translate probabilities into a human-understandable risk tier and guidance."""
        if severe_prob >= 0.45 or fatal_prob >= 0.08:
            return {
                "tier": "High Risk",
                "badge": "high",
                "summary": (
                    "Substantially elevated likelihood of serious or fatal injury. "
                    "Multiple severe crash conditions align in this scenario."
                ),
            }
        if severe_prob >= 0.25 or fatal_prob >= 0.03:
            return {
                "tier": "Elevated Risk",
                "badge": "elevated",
                "summary": (
                    "Above-average chance of serious injury compared to typical urban "
                    "collisions. Extra caution or mitigation is warranted."
                ),
            }
        if severe_prob >= 0.14:
            return {
                "tier": "Moderate Risk",
                "badge": "moderate",
                "summary": (
                    "Near the historical baseline for road accidents—mostly slight injuries, "
                    "though specific factors still carry moderate risk."
                ),
            }
        return {
            "tier": "Low Risk",
            "badge": "low",
            "summary": (
                "Predicted conditions align closely with minor / slight-injury incidents "
                "and remain below the historical severe-injury baseline."
            ),
        }

    def _explain_scenario(
        self, normalized: dict[str, Any], base_severe_prob: float
    ) -> list[dict[str, Any]]:
        """Compute local feature impact by perturbing each differing feature to baseline."""
        candidate_features = [
            col
            for col in self.feature_columns
            if col not in {"Time_of_day", "Is_weekend"}
            and normalized[col] != self.defaults[col]
        ]
        # Always include top primary factors if nothing differed from default
        if not candidate_features:
            candidate_features = [
                f["name"] for f in self.schema["features"] if f.get("primary")
            ][:6]

        perturbed_rows: list[dict[str, Any]] = []
        for col in candidate_features:
            alt = dict(normalized)
            alt[col] = self.defaults[col]
            if col == "Hour":
                alt["Time_of_day"] = time_of_day_from_hour(int(alt["Hour"]))
            if col == "Day_of_week":
                alt["Is_weekend"] = (
                    "Yes" if alt["Day_of_week"] in {"Saturday", "Sunday"} else "No"
                )
            perturbed_rows.append(alt)

        batch_df = pd.DataFrame(perturbed_rows)[self.feature_columns]
        batch_proba = self.model.predict_proba(batch_df)
        serious_idx = self.model_classes.index("Serious Injury")
        fatal_idx = self.model_classes.index("Fatal Injury")

        explanations: list[dict[str, Any]] = []
        for col, row_proba in zip(candidate_features, batch_proba):
            alt_severe = float(row_proba[serious_idx] + row_proba[fatal_idx])
            delta_pct = round((base_severe_prob - alt_severe) * 100.0, 2)
            if abs(delta_pct) < 0.25:
                continue
            direction = "increases" if delta_pct > 0 else "reduces"
            explanations.append(
                {
                    "feature": col,
                    "label": get_feature_label(col),
                    "value": str(normalized[col]),
                    "baseline_value": str(self.defaults[col]),
                    "delta_severe_pct": delta_pct,
                    "direction": direction,
                    "message": (
                        f"{get_feature_label(col)} = '{normalized[col]}' {direction} "
                        f"serious/fatal risk by {abs(delta_pct):.1f}% vs typical "
                        f"('{self.defaults[col]}')."
                    ),
                }
            )

        explanations.sort(key=lambda x: abs(x["delta_severe_pct"]), reverse=True)
        return explanations[:7]

    def predict(self, scenario: dict[str, Any]) -> dict[str, Any]:
        """Predict severity probabilities, risk tier, and local factor explanations."""
        normalized = self._normalize_scenario(scenario)
        input_df = pd.DataFrame([normalized])[self.feature_columns]

        predicted_label = str(self.model.predict(input_df)[0])
        probs = self._probabilities_from_row(self.model.predict_proba(input_df)[0])
        severe_prob = probs["Serious Injury"] + probs["Fatal Injury"]
        risk = self._risk_assessment(severe_prob, probs["Fatal Injury"])
        explanations = self._explain_scenario(normalized, severe_prob)

        return {
            "predicted_severity": predicted_label,
            "probabilities_pct": {
                cls: round(val * 100.0, 2) for cls, val in probs.items()
            },
            "severe_or_fatal_risk_pct": round(severe_prob * 100.0, 2),
            "baseline_severe_pct": self.insights["summary"][
                "baseline_severe_or_fatal_pct"
            ],
            "risk_assessment": risk,
            "top_drivers": explanations,
            "normalized_input": normalized,
            "model_name": self.model_name,
        }

    def compare(
        self, scenario_a: dict[str, Any], scenario_b: dict[str, Any]
    ) -> dict[str, Any]:
        """Compare two scenarios side-by-side to inspect sensitivity to conditions."""
        res_a = self.predict(scenario_a)
        res_b = self.predict(scenario_b)
        diff = round(
            res_b["severe_or_fatal_risk_pct"] - res_a["severe_or_fatal_risk_pct"],
            2,
        )
        changed_fields = [
            {
                "feature": col,
                "label": get_feature_label(col),
                "scenario_a": str(res_a["normalized_input"][col]),
                "scenario_b": str(res_b["normalized_input"][col]),
            }
            for col in self.feature_columns
            if col not in {"Time_of_day", "Is_weekend"}
            and res_a["normalized_input"][col] != res_b["normalized_input"][col]
        ]
        return {
            "scenario_a": res_a,
            "scenario_b": res_b,
            "risk_change_pct": diff,
            "changed_fields": changed_fields,
        }

    def evaluate_sample_cases(self) -> list[dict[str, Any]]:
        """Run live predictions on the compact unseen test cases for model verification."""
        results: list[dict[str, Any]] = []
        for case in self.metrics.get("sample_test_cases", []):
            pred = self.predict(case["values"])
            results.append(
                {
                    "id": case["id"],
                    "title": case["title"],
                    "actual_severity": case["actual_severity"],
                    "predicted_severity": pred["predicted_severity"],
                    "correct": pred["predicted_severity"] == case["actual_severity"],
                    "severe_or_fatal_risk_pct": pred["severe_or_fatal_risk_pct"],
                    "probabilities_pct": pred["probabilities_pct"],
                    "values": case["values"],
                }
            )
        return results
