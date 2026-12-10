"""In-memory data loading, cleaning, and feature metadata for traffic accident analysis.

The dataset is streamed over HTTP directly into RAM and is never saved to disk.
"""

from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import pandas as pd
import requests

DATASET_URL = (
    "https://raw.githubusercontent.com/avikumart/"
    "Road-Traffic-Severity-Classification-Project/main/RTA%20Dataset.csv"
)
TARGET_COLUMN = "Accident_severity"
SEVERITY_CLASSES = ["Slight Injury", "Serious Injury", "Fatal Injury"]

# Human-friendly metadata for UI organization, labels, and plain-English descriptions.
FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "Time_of_day": {
        "label": "Time of Day",
        "group": "When & Where",
        "primary": True,
        "description": "Broad time window derived from the recorded hour of the crash.",
    },
    "Hour": {
        "label": "Hour of Crash (0-23)",
        "group": "When & Where",
        "primary": True,
        "description": "Hour of the day (0 = midnight, 17 = 5 PM).",
    },
    "Day_of_week": {
        "label": "Day of Week",
        "group": "When & Where",
        "primary": True,
        "description": "Day on which the collision occurred.",
    },
    "Is_weekend": {
        "label": "Weekend",
        "group": "When & Where",
        "primary": False,
        "description": "Derived indicator for Saturday or Sunday.",
    },
    "Area_accident_occured": {
        "label": "Area Type",
        "group": "When & Where",
        "primary": True,
        "description": "Surrounding land use where the incident happened.",
    },
    "Light_conditions": {
        "label": "Lighting Conditions",
        "group": "Road & Weather",
        "primary": True,
        "description": "Natural daylight or street lighting visibility at the scene.",
    },
    "Weather_conditions": {
        "label": "Weather",
        "group": "Road & Weather",
        "primary": True,
        "description": "Weather at the time of the accident.",
    },
    "Road_surface_conditions": {
        "label": "Road Surface Condition",
        "group": "Road & Weather",
        "primary": True,
        "description": "Dry, wet, or flooded road surface state.",
    },
    "Road_surface_type": {
        "label": "Road Surface Type",
        "group": "Road & Weather",
        "primary": False,
        "description": "Pavement construction (asphalt, earth, gravel).",
    },
    "Road_allignment": {
        "label": "Road Alignment",
        "group": "Road & Weather",
        "primary": False,
        "description": "Slope and curvature of the roadway.",
    },
    "Types_of_Junction": {
        "label": "Junction Type",
        "group": "Road & Weather",
        "primary": True,
        "description": "Intersection layout at or near the crash site.",
    },
    "Lanes_or_Medians": {
        "label": "Lanes & Median",
        "group": "Road & Weather",
        "primary": False,
        "description": "Lane division or median barrier configuration.",
    },
    "Type_of_collision": {
        "label": "Collision Type",
        "group": "Crash Dynamics",
        "primary": True,
        "description": "Primary impact pattern (vehicle-to-vehicle, pedestrian, rollover, etc.).",
    },
    "Cause_of_accident": {
        "label": "Primary Contributing Cause",
        "group": "Crash Dynamics",
        "primary": True,
        "description": "Reported driving maneuver or error leading to the crash.",
    },
    "Number_of_vehicles_involved": {
        "label": "Vehicles Involved",
        "group": "Crash Dynamics",
        "primary": True,
        "description": "Total number of vehicles involved in the collision.",
    },
    "Number_of_casualties": {
        "label": "People Injured / Casualties",
        "group": "Crash Dynamics",
        "primary": True,
        "description": "Number of casualties recorded at the crash.",
    },
    "Vehicle_movement": {
        "label": "Vehicle Movement",
        "group": "Crash Dynamics",
        "primary": False,
        "description": "Vehicle maneuver immediately prior to impact.",
    },
    "Pedestrian_movement": {
        "label": "Pedestrian Movement",
        "group": "Crash Dynamics",
        "primary": False,
        "description": "Pedestrian action if a pedestrian was involved.",
    },
    "Type_of_vehicle": {
        "label": "Vehicle Type",
        "group": "Driver & Vehicle",
        "primary": True,
        "description": "Category of the primary vehicle involved.",
    },
    "Age_band_of_driver": {
        "label": "Driver Age Band",
        "group": "Driver & Vehicle",
        "primary": True,
        "description": "Age group of the driver.",
    },
    "Driving_experience": {
        "label": "Driving Experience",
        "group": "Driver & Vehicle",
        "primary": True,
        "description": "Years of licensed driving experience.",
    },
    "Sex_of_driver": {
        "label": "Driver Sex",
        "group": "Driver & Vehicle",
        "primary": False,
        "description": "Recorded sex of the driver.",
    },
    "Educational_level": {
        "label": "Driver Education Level",
        "group": "Driver & Vehicle",
        "primary": False,
        "description": "Highest education level recorded for the driver.",
    },
    "Vehicle_driver_relation": {
        "label": "Driver-Vehicle Relation",
        "group": "Driver & Vehicle",
        "primary": False,
        "description": "Whether the driver owns or operates the vehicle as an employee.",
    },
    "Owner_of_vehicle": {
        "label": "Vehicle Ownership",
        "group": "Driver & Vehicle",
        "primary": False,
        "description": "Private, organizational, or governmental ownership.",
    },
    "Service_year_of_vehicle": {
        "label": "Vehicle Age (Service Years)",
        "group": "Driver & Vehicle",
        "primary": False,
        "description": "Approximate age of the vehicle in service.",
    },
    "Defect_of_vehicle": {
        "label": "Vehicle Mechanical Defect",
        "group": "Driver & Vehicle",
        "primary": False,
        "description": "Whether a mechanical defect was reported.",
    },
    "Casualty_class": {
        "label": "Casualty Role",
        "group": "Additional Context",
        "primary": False,
        "description": "Whether the primary casualty was a driver, passenger, or pedestrian.",
    },
    "Sex_of_casualty": {
        "label": "Casualty Sex",
        "group": "Additional Context",
        "primary": False,
        "description": "Recorded sex of the casualty.",
    },
    "Age_band_of_casualty": {
        "label": "Casualty Age Band",
        "group": "Additional Context",
        "primary": False,
        "description": "Age group of the casualty.",
    },
    "Work_of_casuality": {
        "label": "Casualty Occupation",
        "group": "Additional Context",
        "primary": False,
        "description": "Recorded occupation status of the casualty.",
    },
    "Fitness_of_casuality": {
        "label": "Casualty Physical Fitness",
        "group": "Additional Context",
        "primary": False,
        "description": "Reported physical condition of the casualty.",
    },
}


def load_dataset_in_memory(url: str = DATASET_URL, timeout: int = 30) -> pd.DataFrame:
    """Stream the public RTA traffic accident CSV directly into a DataFrame in RAM.

    No file is written to the local filesystem.
    """
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text))


def _normalize_text_value(value: Any) -> Any:
    """Clean whitespace, encoding artifacts, and inconsistent unknown markers."""
    if pd.isna(value):
        return "Unknown"
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text or text.lower() in {"na", "n/a", "unknown", "nan", "none"}:
        return "Unknown"

    # Fix known encoding/string-replacement artifacts in the source dataset
    text = text.replace("statioNot a Pedestrianry", "stationary")
    text = text.replace("NormalNormal", "Normal")
    text = re.sub(r"(\d)\?(\d)", r"\1-\2", text)
    return text


def time_of_day_from_hour(hour: int) -> str:
    """Map an integer hour (0-23) to a human-readable time window."""
    if hour <= 5:
        return "Late Night (00-05)"
    if hour <= 9:
        return "Morning Rush (06-09)"
    if hour <= 15:
        return "Daytime (10-15)"
    if hour <= 19:
        return "Evening Rush (16-19)"
    return "Night (20-23)"


def clean_accident_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean raw RTA records and engineer interpretable time features.

    Drops `Time` (replaced by `Hour` and `Time_of_day`) and `Casualty_severity`
    (post-outcome casualty rating) to avoid target leakage.
    """
    df = raw_df.copy()

    # Parse Hour from HH:MM:SS before dropping raw Time
    if "Time" in df.columns:
        parsed_hour = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce").dt.hour
        df["Hour"] = parsed_hour.fillna(12).astype(int)
        df = df.drop(columns=["Time"])
    elif "Hour" not in df.columns:
        df["Hour"] = 12

    df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce").fillna(12).clip(0, 23).astype(int)
    df["Time_of_day"] = df["Hour"].apply(time_of_day_from_hour)

    if "Casualty_severity" in df.columns:
        df = df.drop(columns=["Casualty_severity"])

    target_raw = df[TARGET_COLUMN].astype(str).str.strip()
    y = target_raw.replace({"Fatal injury": "Fatal Injury"})
    X = df.drop(columns=[TARGET_COLUMN])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in X.columns:
        if col not in numeric_cols:
            X[col] = X[col].map(_normalize_text_value)

    if "Day_of_week" in X.columns:
        X["Is_weekend"] = X["Day_of_week"].isin(["Saturday", "Sunday"]).map(
            {True: "Yes", False: "No"}
        )
    else:
        X["Is_weekend"] = "No"

    return X, y


def get_feature_label(feature_name: str) -> str:
    """Return a readable display label for a feature column."""
    meta = FEATURE_METADATA.get(feature_name)
    if meta:
        return str(meta["label"])
    return feature_name.replace("_", " ").title()
