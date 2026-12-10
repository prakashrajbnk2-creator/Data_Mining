"""Data mining routines to quantify factors associated with accident severity."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder

from src.data_pipeline import FEATURE_METADATA, get_feature_label

SEVERE_CLASSES = {"Serious Injury", "Fatal Injury"}


def _discretize_series(series: pd.Series, feature_name: str) -> pd.Series:
    """Convert numeric features into interpretable bins for categorical mining."""
    if not pd.api.types.is_numeric_dtype(series):
        return series.astype(str)

    if feature_name == "Hour":
        return series.astype(int).map(
            lambda h: (
                "Late Night (00-05)"
                if h <= 5
                else "Morning Rush (06-09)"
                if h <= 9
                else "Daytime (10-15)"
                if h <= 15
                else "Evening Rush (16-19)"
                if h <= 19
                else "Night (20-23)"
            )
        )
    if feature_name in {"Number_of_vehicles_involved", "Number_of_casualties"}:
        return series.fillna(1).astype(int).map(lambda v: "4+" if v >= 4 else str(v))
    return pd.qcut(series.fillna(series.median()), q=4, duplicates="drop").astype(str)


def cramers_v_corrected(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Compute bias-corrected Cramer's V and chi-square p-value."""
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0, 1.0

    chi2, p_value, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    if n <= 1:
        return 0.0, 1.0

    phi2 = chi2 / n
    r, k = table.shape
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0, float(p_value)
    return float(np.sqrt(phi2_corr / denom)), float(p_value)


def _compute_mutual_information(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Compute mutual information between each feature and Accident_severity."""
    X_enc = pd.DataFrame(index=X.index)
    discrete_mask: list[bool] = []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X_enc[col] = X[col].fillna(X[col].median())
            discrete_mask.append(False)
        else:
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            X_enc[col] = enc.fit_transform(X[[col]].astype(str)).ravel()
            discrete_mask.append(True)

    mi_scores = mutual_info_classif(
        X_enc,
        y,
        discrete_features=discrete_mask,
        random_state=42,
    )
    return {col: float(score) for col, score in zip(X.columns, mi_scores)}


def _category_risk_breakdown(
    series: pd.Series,
    y: pd.Series,
    baseline_severe_rate: float,
    min_count: int = 25,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Compute severity counts, severe/fatal rates, and risk lift per category."""
    df_tmp = pd.DataFrame({"level": series.astype(str), "severity": y.astype(str)})
    grouped = df_tmp.groupby("level", observed=False)["severity"]

    rows: list[dict[str, Any]] = []
    total_n = len(df_tmp)
    for level, grp in grouped:
        count = int(len(grp))
        if count < min_count:
            continue
        fatal_count = int((grp == "Fatal Injury").sum())
        serious_count = int((grp == "Serious Injury").sum())
        slight_count = int((grp == "Slight Injury").sum())
        severe_rate = (fatal_count + serious_count) / count
        fatal_rate = fatal_count / count
        risk_lift = severe_rate / baseline_severe_rate if baseline_severe_rate > 0 else 1.0
        rows.append(
            {
                "value": str(level),
                "count": count,
                "share_pct": round(100.0 * count / total_n, 2),
                "slight_count": slight_count,
                "serious_count": serious_count,
                "fatal_count": fatal_count,
                "severe_or_fatal_pct": round(100.0 * severe_rate, 2),
                "fatal_pct": round(100.0 * fatal_rate, 2),
                "risk_lift": round(risk_lift, 2),
            }
        )

    rows.sort(key=lambda r: r["severe_or_fatal_pct"], reverse=True)
    return rows[:top_n]


def _mine_high_risk_combinations(
    X_binned: pd.DataFrame,
    y: pd.Series,
    baseline_severe_rate: float,
    min_support: int = 40,
    top_n: int = 8,
) -> list[dict[str, Any]]:
    """Discover high-risk 2-factor combinations with strong severe/fatal lift."""
    candidate_pairs = [
        ("Light_conditions", "Weather_conditions"),
        ("Light_conditions", "Type_of_collision"),
        ("Time_of_day", "Number_of_vehicles_involved"),
        ("Road_surface_conditions", "Types_of_Junction"),
        ("Type_of_collision", "Number_of_vehicles_involved"),
        ("Driving_experience", "Light_conditions"),
        ("Area_accident_occured", "Type_of_vehicle"),
        ("Cause_of_accident", "Number_of_vehicles_involved"),
    ]
    is_severe = y.isin(SEVERE_CLASSES).astype(int)
    combos: list[dict[str, Any]] = []

    for f1, f2 in candidate_pairs:
        if f1 not in X_binned.columns or f2 not in X_binned.columns:
            continue
        pair_df = pd.DataFrame({"f1": X_binned[f1], "f2": X_binned[f2], "sev": is_severe})
        grouped = pair_df.groupby(["f1", "f2"], observed=False)["sev"].agg(["count", "mean"])
        grouped = grouped[grouped["count"] >= min_support]
        for (v1, v2), row in grouped.iterrows():
            if "Unknown" in {str(v1), str(v2)}:
                continue
            rate = float(row["mean"])
            lift = rate / baseline_severe_rate if baseline_severe_rate > 0 else 1.0
            if lift >= 1.25:
                combos.append(
                    {
                        "factor_a": get_feature_label(f1),
                        "value_a": str(v1),
                        "factor_b": get_feature_label(f2),
                        "value_b": str(v2),
                        "records": int(row["count"]),
                        "severe_or_fatal_pct": round(100.0 * rate, 2),
                        "risk_lift": round(lift, 2),
                    }
                )

    combos.sort(key=lambda c: (c["risk_lift"], c["records"]), reverse=True)
    return combos[:top_n]


def mine_severity_factors(
    X: pd.DataFrame,
    y: pd.Series,
    permutation_importance_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run statistical and model-assisted data mining over all accident records."""
    total_records = int(len(y))
    class_counts = y.value_counts().to_dict()
    severe_count = int(y.isin(SEVERE_CLASSES).sum())
    baseline_severe_rate = severe_count / total_records if total_records > 0 else 0.0
    fatal_rate = int(class_counts.get("Fatal Injury", 0)) / total_records if total_records else 0.0

    mi_map = _compute_mutual_information(X, y)
    X_binned = pd.DataFrame(
        {col: _discretize_series(X[col], col) for col in X.columns},
        index=X.index,
    )

    factor_rankings: list[dict[str, Any]] = []
    factor_breakdowns: dict[str, list[dict[str, Any]]] = {}

    for col in X.columns:
        v_score, p_val = cramers_v_corrected(X_binned[col], y)
        mi_score = mi_map.get(col, 0.0)
        perm_score = float(permutation_importance_map.get(col, 0.0)) if permutation_importance_map else 0.0
        breakdown = _category_risk_breakdown(
            X_binned[col], y, baseline_severe_rate=baseline_severe_rate
        )
        factor_breakdowns[col] = breakdown

        highest = breakdown[0] if breakdown else None
        lowest = breakdown[-1] if breakdown else None
        factor_rankings.append(
            {
                "feature": col,
                "label": get_feature_label(col),
                "group": FEATURE_METADATA.get(col, {}).get("group", "Other"),
                "cramers_v": round(v_score, 4),
                "mutual_info": round(mi_score, 4),
                "p_value": float(p_val),
                "model_importance": round(perm_score, 4),
                "highest_risk_level": highest,
                "lowest_risk_level": lowest,
            }
        )

    # Rank primarily by a combined normalized score of Cramer's V and model importance
    max_v = max((f["cramers_v"] for f in factor_rankings), default=1.0) or 1.0
    max_mi = max((f["mutual_info"] for f in factor_rankings), default=1.0) or 1.0
    max_imp = max((f["model_importance"] for f in factor_rankings), default=1.0) or 1.0

    for item in factor_rankings:
        combined = (
            0.40 * (item["cramers_v"] / max_v)
            + 0.25 * (item["mutual_info"] / max_mi)
            + 0.35 * (item["model_importance"] / max_imp)
        )
        item["association_score"] = round(100.0 * combined, 1)

    factor_rankings.sort(key=lambda r: r["association_score"], reverse=True)

    high_risk_combos = _mine_high_risk_combinations(
        X_binned, y, baseline_severe_rate=baseline_severe_rate
    )

    # Generate concise, data-verified human takeaways
    key_findings: list[str] = [
        (
            f"Across {total_records:,} real police accident records, "
            f"{100.0 * baseline_severe_rate:.1f}% resulted in Serious or Fatal injuries "
            f"({100.0 * fatal_rate:.2f}% Fatal)."
        )
    ]
    for item in factor_rankings[:5]:
        hi = item.get("highest_risk_level")
        lo = item.get("lowest_risk_level")
        if hi and lo and hi["value"] != lo["value"]:
            key_findings.append(
                f"{item['label']} is a top severity driver (score {item['association_score']}/100): "
                f"'{hi['value']}' carries {hi['severe_or_fatal_pct']}% severe/fatal risk "
                f"({hi['risk_lift']}x baseline) vs {lo['severe_or_fatal_pct']}% for '{lo['value']}'."
            )

    if high_risk_combos:
        top_c = high_risk_combos[0]
        key_findings.append(
            f"Strongest risk combination: {top_c['factor_a']} = '{top_c['value_a']}' + "
            f"{top_c['factor_b']} = '{top_c['value_b']}' shows {top_c['severe_or_fatal_pct']}% "
            f"severe/fatal rate ({top_c['risk_lift']}x baseline across {top_c['records']} crashes)."
        )

    return {
        "summary": {
            "total_records": total_records,
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
            "baseline_severe_or_fatal_pct": round(100.0 * baseline_severe_rate, 2),
            "baseline_fatal_pct": round(100.0 * fatal_rate, 2),
        },
        "factor_rankings": factor_rankings,
        "factor_breakdowns": factor_breakdowns,
        "high_risk_combinations": high_risk_combos,
        "key_findings": key_findings,
    }
