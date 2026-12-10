"""Train and evaluate traffic accident severity models strictly in memory.

Streams the public RTA dataset directly into RAM, mines severity factors,
benchmarks multiple classifiers, and persists only the trained pipeline and
lightweight JSON summaries to `artifacts/` (never saving the dataset CSV).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_pipeline import (
    DATASET_URL,
    FEATURE_METADATA,
    SEVERITY_CLASSES,
    clean_accident_dataframe,
    get_feature_label,
    load_dataset_in_memory,
)
from src.mining import mine_severity_factors

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def _build_candidate_pipelines(
    num_cols: list[str], cat_cols: list[str]
) -> dict[str, Pipeline]:
    """Create candidate classification pipelines with class-imbalance handling."""
    sparse_pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    dense_pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                min_frequency=5,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    return {
        "Logistic Regression (Balanced)": Pipeline(
            [
                ("pre", sparse_pre),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "Random Forest (Balanced)": Pipeline(
            [
                ("pre", sparse_pre),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=220,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (Balanced)": Pipeline(
            [
                ("pre", dense_pre),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.08,
                        max_iter=250,
                        max_leaf_nodes=31,
                        l2_regularization=2.0,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def _evaluate_model(
    model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, Any]:
    """Compute comprehensive multi-class evaluation metrics on the held-out split."""
    y_pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    classes = list(model.classes_)

    # Align probabilities to SEVERITY_CLASSES order for ROC-AUC & reporting
    col_idx = [classes.index(c) for c in SEVERITY_CLASSES]
    proba_aligned = proba[:, col_idx]
    y_test_idx = np.array([SEVERITY_CLASSES.index(val) for val in y_test])

    auc_ovr = float(
        roc_auc_score(y_test_idx, proba_aligned, multi_class="ovr", average="macro")
    )
    report = classification_report(
        y_test, y_pred, labels=SEVERITY_CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=SEVERITY_CLASSES).tolist()

    per_class = {
        cls: {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }
        for cls in SEVERITY_CLASSES
    }

    return {
        "accuracy": round(float((y_pred == y_test).mean()), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "roc_auc_ovr": round(auc_ovr, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": SEVERITY_CLASSES,
            "matrix": cm,
        },
    }


def _build_schema(X: pd.DataFrame) -> dict[str, Any]:
    """Build UI schema, valid option lists, baseline defaults, and realistic presets."""
    features: list[dict[str, Any]] = []
    defaults: dict[str, Any] = {}

    ordered_cols = list(FEATURE_METADATA.keys()) + [
        c for c in X.columns if c not in FEATURE_METADATA
    ]
    for col in ordered_cols:
        if col not in X.columns:
            continue
        meta = FEATURE_METADATA.get(col, {})
        is_num = bool(pd.api.types.is_numeric_dtype(X[col]))
        if is_num:
            median_val = int(round(float(X[col].median())))
            min_val = int(X[col].min())
            max_val = int(X[col].max())
            defaults[col] = median_val
            features.append(
                {
                    "name": col,
                    "label": get_feature_label(col),
                    "group": meta.get("group", "Additional Context"),
                    "primary": bool(meta.get("primary", False)),
                    "description": meta.get("description", ""),
                    "type": "numeric",
                    "min": min_val,
                    "max": max_val,
                    "default": median_val,
                }
            )
        else:
            counts = X[col].astype(str).value_counts()
            options = counts.index.tolist()
            non_unknown = [opt for opt in options if opt != "Unknown"]
            default_val = non_unknown[0] if non_unknown else options[0]
            defaults[col] = default_val
            features.append(
                {
                    "name": col,
                    "label": get_feature_label(col),
                    "group": meta.get("group", "Additional Context"),
                    "primary": bool(meta.get("primary", False)),
                    "description": meta.get("description", ""),
                    "type": "categorical",
                    "options": options,
                    "default": default_val,
                }
            )

    def _pick_valid(col: str, preferred: str) -> Any:
        opts = set(X[col].astype(str).unique())
        return preferred if preferred in opts else defaults[col]

    presets = [
        {
            "id": "daytime_commute",
            "name": "Clear Daytime Commute",
            "subtitle": "2-car urban fender-bender in daylight on dry asphalt",
            "values": {
                **defaults,
                "Hour": 14,
                "Day_of_week": "Wednesday",
                "Area_accident_occured": _pick_valid("Area_accident_occured", "Office areas"),
                "Light_conditions": _pick_valid("Light_conditions", "Daylight"),
                "Weather_conditions": _pick_valid("Weather_conditions", "Normal"),
                "Road_surface_conditions": _pick_valid("Road_surface_conditions", "Dry"),
                "Types_of_Junction": _pick_valid("Types_of_Junction", "Y Shape"),
                "Type_of_collision": _pick_valid("Type_of_collision", "Vehicle with vehicle collision"),
                "Cause_of_accident": _pick_valid("Cause_of_accident", "Changing lane to the right"),
                "Type_of_vehicle": _pick_valid("Type_of_vehicle", "Automobile"),
                "Number_of_vehicles_involved": 2,
                "Number_of_casualties": 1,
                "Age_band_of_driver": _pick_valid("Age_band_of_driver", "31-50"),
                "Driving_experience": _pick_valid("Driving_experience", "5-10yr"),
            },
        },
        {
            "id": "unlit_night_single",
            "name": "Late-Night Unlit Road",
            "subtitle": "Single-vehicle crash after midnight with no street lighting",
            "values": {
                **defaults,
                "Hour": 2,
                "Day_of_week": "Saturday",
                "Area_accident_occured": _pick_valid("Area_accident_occured", "Other"),
                "Light_conditions": _pick_valid("Light_conditions", "Darkness - no lighting"),
                "Weather_conditions": _pick_valid("Weather_conditions", "Raining"),
                "Road_surface_conditions": _pick_valid("Road_surface_conditions", "Wet or damp"),
                "Types_of_Junction": _pick_valid("Types_of_Junction", "No junction"),
                "Type_of_collision": _pick_valid("Type_of_collision", "Rollover"),
                "Cause_of_accident": _pick_valid("Cause_of_accident", "Driving at high speed"),
                "Type_of_vehicle": _pick_valid("Type_of_vehicle", "Automobile"),
                "Number_of_vehicles_involved": 1,
                "Number_of_casualties": 2,
                "Age_band_of_driver": _pick_valid("Age_band_of_driver", "18-30"),
                "Driving_experience": _pick_valid("Driving_experience", "Below 1yr"),
            },
        },
        {
            "id": "pedestrian_evening",
            "name": "Evening Rush Pedestrian Impact",
            "subtitle": "Heavy vehicle collision near crossing during dusk rush hour",
            "values": {
                **defaults,
                "Hour": 18,
                "Day_of_week": "Friday",
                "Area_accident_occured": _pick_valid("Area_accident_occured", "Market areas"),
                "Light_conditions": _pick_valid("Light_conditions", "Darkness - lights lit"),
                "Weather_conditions": _pick_valid("Weather_conditions", "Normal"),
                "Road_surface_conditions": _pick_valid("Road_surface_conditions", "Dry"),
                "Types_of_Junction": _pick_valid("Types_of_Junction", "Crossing"),
                "Type_of_collision": _pick_valid("Type_of_collision", "Collision with pedestrians"),
                "Cause_of_accident": _pick_valid("Cause_of_accident", "No priority to pedestrian"),
                "Type_of_vehicle": _pick_valid("Type_of_vehicle", "Public (> 45 seats)"),
                "Number_of_vehicles_involved": 1,
                "Number_of_casualties": 2,
                "Casualty_class": _pick_valid("Casualty_class", "Pedestrian"),
                "Age_band_of_driver": _pick_valid("Age_band_of_driver", "31-50"),
                "Driving_experience": _pick_valid("Driving_experience", "2-5yr"),
            },
        },
        {
            "id": "rainy_intersection",
            "name": "Rainy Morning Junction",
            "subtitle": "Multi-vehicle wet-road collision at a busy T-junction",
            "values": {
                **defaults,
                "Hour": 8,
                "Day_of_week": "Monday",
                "Area_accident_occured": _pick_valid("Area_accident_occured", "Residential areas"),
                "Light_conditions": _pick_valid("Light_conditions", "Daylight"),
                "Weather_conditions": _pick_valid("Weather_conditions", "Raining"),
                "Road_surface_conditions": _pick_valid("Road_surface_conditions", "Wet or damp"),
                "Types_of_Junction": _pick_valid("Types_of_Junction", "T Shape"),
                "Type_of_collision": _pick_valid("Type_of_collision", "Vehicle with vehicle collision"),
                "Cause_of_accident": _pick_valid("Cause_of_accident", "No distancing"),
                "Type_of_vehicle": _pick_valid("Type_of_vehicle", "Lorry (41-100Q)"),
                "Number_of_vehicles_involved": 3,
                "Number_of_casualties": 3,
                "Age_band_of_driver": _pick_valid("Age_band_of_driver", "31-50"),
                "Driving_experience": _pick_valid("Driving_experience", "1-2yr"),
            },
        },
    ]

    return {
        "feature_columns": list(X.columns),
        "features": features,
        "defaults": defaults,
        "presets": presets,
    }


def _select_sample_test_cases(
    X_test: pd.DataFrame, y_test: pd.Series, per_class: int = 2
) -> list[dict[str, Any]]:
    """Select compact unseen test examples (2 per class) for interactive model checks."""
    samples: list[dict[str, Any]] = []
    for cls in SEVERITY_CLASSES:
        mask = y_test == cls
        subset = X_test[mask].head(per_class)
        for idx, row in subset.iterrows():
            record = {
                k: (int(v) if isinstance(v, (np.integer, int)) else str(v))
                for k, v in row.to_dict().items()
            }
            samples.append(
                {
                    "id": f"case_{idx}",
                    "actual_severity": cls,
                    "title": (
                        f"{record['Time_of_day']} · {record['Light_conditions']} · "
                        f"{record['Type_of_collision']}"
                    ),
                    "values": record,
                }
            )
    return samples


def run_training(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Stream dataset into memory, train & evaluate models, mine factors, and save artifacts."""
    print(f"Streaming dataset in memory from: {DATASET_URL}")
    raw_df = load_dataset_in_memory()
    print(f"Loaded {raw_df.shape[0]:,} records with {raw_df.shape[1]} columns into RAM.")

    X, y = clean_accident_dataframe(raw_df)
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    candidates = _build_candidate_pipelines(num_cols, cat_cols)
    comparison: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}
    eval_results: dict[str, dict[str, Any]] = {}

    for name, pipe in candidates.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train)
        metrics = _evaluate_model(pipe, X_test, y_test)
        trained_models[name] = pipe
        eval_results[name] = metrics
        comparison.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "roc_auc_ovr": metrics["roc_auc_ovr"],
            }
        )
        print(
            f"  -> acc={metrics['accuracy']:.4f}, bal_acc={metrics['balanced_accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}, auc={metrics['roc_auc_ovr']:.4f}"
        )

    best_name = max(comparison, key=lambda item: item["macro_f1"])["model"]
    best_model = trained_models[best_name]
    best_metrics = eval_results[best_name]
    print(f"Selected best model: {best_name} (Macro F1 = {best_metrics['macro_f1']:.4f})")

    print("Computing permutation feature importance on held-out test split...")
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="f1_macro",
        n_repeats=5,
        random_state=42,
    )
    perm_map = {
        col: max(0.0, float(score))
        for col, score in zip(X.columns, perm.importances_mean)
    }

    print("Mining severity factors and high-risk combinations...")
    insights = mine_severity_factors(X, y, permutation_importance_map=perm_map)
    schema = _build_schema(X)
    sample_cases = _select_sample_test_cases(X_test, y_test, per_class=2)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": list(X.columns),
            "classes": SEVERITY_CLASSES,
        },
        artifacts_dir / "model.joblib",
        compress=3,
    )

    metrics_payload = {
        "selected_model": best_name,
        "dataset_source": "In-memory stream from public RTA Police Records (no CSV stored locally)",
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "feature_count": int(X.shape[1]),
        "best_metrics": best_metrics,
        "model_comparison": comparison,
        "sample_test_cases": sample_cases,
    }
    (artifacts_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "insights.json").write_text(
        json.dumps(insights, indent=2), encoding="utf-8"
    )
    (artifacts_dir / "schema.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )

    print(f"Saved model and analysis artifacts to: {artifacts_dir}")
    return metrics_payload


if __name__ == "__main__":
    run_training()
