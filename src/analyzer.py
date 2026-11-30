


import numpy as np

Z_CUTOFF = 3.0
RULE_PERCENTILE = 95
EXCLUDED_CROP = "Coconut"



def derive_features(area, fertilizer, pesticide, production):
   
    area = np.asarray(area, dtype=float)
    fertilizer = np.asarray(fertilizer, dtype=float)
    pesticide = np.asarray(pesticide, dtype=float)
    production = np.asarray(production, dtype=float)

    if not (
        area.ndim == 1
        and fertilizer.ndim == 1
        and pesticide.ndim == 1
        and production.ndim == 1
    ):
        raise ValueError("All inputs must be 1D arrays.")

 
    if not (
        area.shape == fertilizer.shape
        == pesticide.shape == production.shape
    ):
        raise ValueError("All input arrays must have matching shapes.")

    if not (
        np.all(np.isfinite(area))
        and np.all(np.isfinite(fertilizer))
        and np.all(np.isfinite(pesticide))
        and np.all(np.isfinite(production))
    ):
        raise ValueError("Inputs must contain only finite values.")

 
    if np.any(area <= 0):
        raise ValueError("Area must be strictly positive.")

    
    features = {
        "fertilizer_per_area": fertilizer / area,
        "pesticide_per_area": pesticide / area,
        "production_per_area": production / area
    }

    return features

import numpy as np

Z_CUTOFF = 3.0
RULE_PERCENTILE = 95
EXCLUDED_CROP = "Coconut"


def compute_z_scores(values, mask=None):
    
    values = np.asarray(values, dtype=float)

    if values.ndim != 1:
        raise ValueError("values must be a one-dimensional array.")

    if not np.all(np.isfinite(values)):
        raise ValueError("values must contain only finite numbers.")

    if mask is None:
        selected_mask = np.ones(values.shape, dtype=bool)
    else:
        selected_mask = np.asarray(mask)

        if selected_mask.dtype != bool:
            raise ValueError("mask must contain Boolean values.")

        if selected_mask.shape != values.shape:
            raise ValueError("mask must have the same shape as values.")

    selected_values = values[selected_mask]

    if selected_values.size == 0:
        raise ValueError("No values selected for Z-score calculation.")

    mean = selected_values.mean()
    std = selected_values.std()  

    if std == 0:
        raise ValueError("Standard deviation is zero; Z-scores cannot be calculated.")

    z_scores = np.full(values.shape, np.nan, dtype=float)

    z_scores[selected_mask] = (
        values[selected_mask] - mean
    ) / std

    return z_scores


def analyze_outliers(features, crops, rainfall):
    
    production_per_area = np.asarray(
        features["production_per_area"], dtype=float
    )

    fertilizer_per_area = np.asarray(
        features["fertilizer_per_area"], dtype=float
    )

    pesticide_per_area = np.asarray(
        features["pesticide_per_area"], dtype=float
    )

    crops = np.char.strip(np.asarray(crops, dtype=str))
    rainfall = np.asarray(rainfall, dtype=float)

    arrays = [
        production_per_area,
        fertilizer_per_area,
        pesticide_per_area,
        crops,
        rainfall
    ]


    if any(arr.ndim != 1 for arr in arrays):
        raise ValueError("All inputs must be one-dimensional arrays.")

   
    if any(arr.shape != crops.shape for arr in arrays):
        raise ValueError("All input arrays must have the same length.")


    numerical_arrays = [
        production_per_area,
        fertilizer_per_area,
        pesticide_per_area,
        rainfall
    ]

    if not all(np.all(np.isfinite(arr)) for arr in numerical_arrays):
        raise ValueError("Numerical inputs must contain only finite values.")

  
    non_coconut = crops != EXCLUDED_CROP

    excluded_coconut_count = int(np.sum(~non_coconut))
    analyzed_rows = int(np.sum(non_coconut))

    if analyzed_rows == 0:
        raise ValueError("No non-coconut records available for analysis.")

    
    production_z = compute_z_scores(
        production_per_area,
        mask=non_coconut
    )

    fertilizer_z = compute_z_scores(fertilizer_per_area)
    pesticide_z = compute_z_scores(pesticide_per_area)
    rainfall_z = compute_z_scores(rainfall)

    production_outlier = (
        (np.abs(production_z) > Z_CUTOFF) & non_coconut
    )

    fertilizer_outlier = (
        (np.abs(fertilizer_z) > Z_CUTOFF) & non_coconut
    )

    pesticide_outlier = (
        (np.abs(pesticide_z) > Z_CUTOFF) & non_coconut
    )

    rainfall_outlier = (
        (np.abs(rainfall_z) > Z_CUTOFF) & non_coconut
    )

    
    multivariate_anomaly = (
        production_outlier & rainfall_outlier
    )

    
    normal_rows = (
        non_coconut
        & ~(production_outlier | rainfall_outlier)
    )

   
    percentile_threshold = np.percentile(
        production_per_area[non_coconut],
        RULE_PERCENTILE
    )

    percentile_rule = (
        (production_per_area > percentile_threshold)
        & non_coconut
    )

    
    z_indices = set(np.flatnonzero(production_outlier))
    rule_indices = set(np.flatnonzero(percentile_rule))

    intersection = z_indices & rule_indices
    z_only = z_indices - rule_indices
    rule_only = rule_indices - z_indices
    symmetric_difference = z_indices ^ rule_indices

    
    masks = {
        "production_outlier": production_outlier,
        "fertilizer_outlier": fertilizer_outlier,
        "pesticide_outlier": pesticide_outlier,
        "rainfall_outlier": rainfall_outlier,
        "multivariate_anomaly": multivariate_anomaly,
        "percentile_rule": percentile_rule,
        "normal_rows": normal_rows,
        "non_coconut": non_coconut
    }

    counts = {
        name: int(np.sum(mask))
        for name, mask in masks.items()
    }


    percentages = {
        name: (count / analyzed_rows) * 100
        for name, count in counts.items()
        if name != "non_coconut"
    }

    return {
        "masks": masks,
        "counts": counts,
        "percentages": percentages,
        "percentile_threshold": float(percentile_threshold),
        "excluded_coconut_count": excluded_coconut_count,
        "analyzed_rows": analyzed_rows,
        "set_comparison": {
            "intersection": len(intersection),
            "z_only": len(z_only),
            "rule_only": len(rule_only),
            "symmetric_difference": len(symmetric_difference),
            "equal": z_indices == rule_indices
        },
        "indices": {
            "multivariate": np.flatnonzero(multivariate_anomaly),
            "production_outliers": np.flatnonzero(production_outlier),
            "rainfall_outliers": np.flatnonzero(rainfall_outlier),
            "normal_rows": np.flatnonzero(normal_rows)
        }
    }

import numpy as np


def fit_cobb_douglas_ols(yield_values, fertilizer_per_area, rainfall):
    
    yield_arr = np.asarray(yield_values, dtype=float)
    fert_arr = np.asarray(fertilizer_per_area, dtype=float)
    rain_arr = np.asarray(rainfall, dtype=float)

    arrays = [yield_arr, fert_arr, rain_arr]

    if any(arr.ndim != 1 for arr in arrays):
        raise ValueError("All inputs must be one-dimensional arrays.")

    if any(arr.shape != yield_arr.shape for arr in arrays):
        raise ValueError("All input arrays must have the same length.")

    if not all(np.all(np.isfinite(arr)) for arr in arrays):
        raise ValueError("All inputs must contain only finite values.")


    valid_mask = (yield_arr > 0) & (fert_arr > 0) & (rain_arr > 0)
    valid_rows = int(np.sum(valid_mask))
    excluded_non_positive = int(yield_arr.size - valid_rows)

    if valid_rows < 3:
        raise ValueError(
            "At least 3 strictly positive rows are required to fit the model."
        )

   
    log_y = np.log(yield_arr[valid_mask])
    log_fert = np.log(fert_arr[valid_mask])
    log_rain = np.log(rain_arr[valid_mask])

    X = np.column_stack((np.ones(valid_rows, dtype=float), log_fert, log_rain))

    coefficients, _, rank, _ = np.linalg.lstsq(X, log_y, rcond=None)
    b0, b1, b2 = coefficients

  
    log_y_pred = X @ coefficients
    residuals = log_y - log_y_pred

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2))

    if ss_tot == 0.0:
        raise ValueError("Total sum of squares is zero; R-squared is undefined.")

    r_squared = 1.0 - (ss_res / ss_tot)

    return {
        "intercept_b0": float(b0),
        "fertilizer_elasticity_b1": float(b1),
        "rainfall_elasticity_b2": float(b2),
        "returns_to_scale": float(b1 + b2),
        "r_squared": float(r_squared),
        "valid_rows": valid_rows,
        "excluded_non_positive_rows": excluded_non_positive,
        "matrix_rank": int(rank),
        "valid_mask": valid_mask,
        "log_y_pred": log_y_pred,
        "residuals": residuals,
    }


import pandas as pd

SOUTH_INDIAN_STATES = (
    "Andhra Pradesh",
    "Karnataka",
    "Kerala",
    "Puducherry",
    "Tamil Nadu",
    "Telangana",
)

MAJOR_CROPS = ("Rice", "Coconut", "Tapioca", "Sugarcane")
EXPECTED_YEARS = 24


def audit_south_indian_crops(
    df,
    states=SOUTH_INDIAN_STATES,
    major_crops=MAJOR_CROPS,
    expected_years=EXPECTED_YEARS,
):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    required_cols = {"State", "Crop", "Crop_Year", "Yield"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise KeyError(f"Missing required columns: {sorted(missing_cols)}")

    if expected_years <= 0:
        raise ValueError("expected_years must be a positive integer.")

    clean_df = df.copy()
    clean_df["State"] = clean_df["State"].astype(str).str.strip()
    clean_df["Crop"] = clean_df["Crop"].astype(str).str.strip()


    south_df = clean_df[clean_df["State"].isin(states)]
    if south_df.empty:
        raise ValueError("No records found for the specified South Indian states.")

    
    missing_values_south = south_df.isna().sum()

    annual_record_counts = (
        south_df.groupby(["State", "Crop_Year"])["Crop"]
        .count()
        .unstack(fill_value=0)
    )

  
    annual_record_counts = annual_record_counts.reindex(list(states), fill_value=0)


    years_present = (annual_record_counts > 0).sum(axis=1)
    missing_years = expected_years - years_present
    completeness_pct = (years_present / expected_years) * 100.0
    total_records = annual_record_counts.sum(axis=1)

    temporal_completeness = pd.DataFrame(
        {
            "total_records": total_records,
            "years_present": years_present,
            "missing_years": missing_years,
            "completeness_pct": completeness_pct,
        }
    )

 
    kerala_annual_records = (
        annual_record_counts.loc["Kerala"]
        if "Kerala" in annual_record_counts.index
        else pd.Series(dtype=int)
    )


    major_df = south_df[south_df["Crop"].isin(major_crops)]

    major_crop_record_counts = (
        major_df.groupby(["State", "Crop"])["Yield"]
        .count()
        .unstack(fill_value=0)
        .reindex(index=list(states), columns=list(major_crops), fill_value=0)
    )

    major_crop_year_coverage = (
        major_df.groupby(["State", "Crop"])["Crop_Year"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=list(states), columns=list(major_crops), fill_value=0)
    )

    return {
        "missing_values_south": missing_values_south,
        "annual_record_counts": annual_record_counts,
        "temporal_completeness": temporal_completeness,
        "kerala_annual_records": kerala_annual_records,
        "major_crop_record_counts": major_crop_record_counts,
        "major_crop_year_coverage": major_crop_year_coverage,
    }
#q8

import pandas as pd


def _flatten_col(col) -> str:
    """Convert a MultiIndex column tuple into a clean snake_case string."""
    if not isinstance(col, tuple):
        return str(col).strip().lower().replace(" ", "_")
    parts = [
        str(p).strip().lower().replace(" ", "_")
        for p in col
        if str(p).strip() != ""
    ]
    return "_".join(parts)


def analyze_discretization_and_pivots(df: pd.DataFrame) -> dict:
    """
    Q8: Discretize continuous predictors and seasons, build State-by-Season
    pivot tables with marginal totals, and summarize risk/distribution patterns.
    """
    work = df.copy()

   
    for col in ["State", "Crop", "Season"]:
        if col in work.columns:
            work[col] = work[col].astype(str).str.strip()

    if "Annual_Rainfall" in work.columns:
        work["rainfall_regime"] = pd.cut(
            work["Annual_Rainfall"],
            bins=[-np.inf, 750, 1500, 2500, np.inf],
            labels=["low_rain", "moderate_rain", "high_rain", "very_high_rain"],
        )


    if {"Fertilizer", "Area"}.issubset(work.columns):
        fert_per_ha = work["Fertilizer"] / work["Area"].replace(0, np.nan)
        work["fertilizer_tier"] = pd.qcut(
            fert_per_ha.dropna(),
            q=3,
            labels=["low_fert", "medium_fert", "high_fert"],
        ).reindex(work.index)


    target_seasons = ["Kharif", "Rabi", "Whole Year"]
    target_crops = ["Rice", "Coconut"]

    subset = work[
        work["Season"].isin(target_seasons) & work["Crop"].isin(target_crops)
    ].copy()


    pivot_raw = pd.pivot_table(
        subset,
        values="Yield",
        index="State",
        columns=["Crop", "Season"],
        aggfunc="mean",
        margins=True,
        margins_name="All",
    )

    
    # -------------------------------------------------------------------------
    pivot_flat = pivot_raw.copy()
    pivot_flat.columns = [
        "overall_mean_yield" if col == ("All", "") else f"{_flatten_col(col)}_mean_yield"
        for col in pivot_flat.columns
    ]
    pivot_flat = pivot_flat.round(3)

    rainfall_summary = (
        subset.groupby(["Crop", "rainfall_regime"], observed=False)["Yield"]
        .agg(
            record_count="count",
            mean_yield="mean",
            median_yield="median",
            std_yield="std",
        )
        .reset_index()
        .round(3)
    )

    # -------------------------------------------------------------------------
    #
    # -------------------------------------------------------------------------
    print("\n=== Q8: State-by-Season Mean Yield Pivot Table (Rice & Coconut) ===")
    print(pivot_flat.to_string())

    print("\n=== Q8: Yield Distribution by Rainfall Regime (.groupby().agg()) ===")
    print(rainfall_summary.to_string(index=False))


    rice_cols = [c for c in pivot_flat.columns if c.startswith("rice_")]
    coconut_cols = [c for c in pivot_flat.columns if c.startswith("coconut_")]
    missing_cells = int(pivot_flat.drop(index="All", errors="ignore").isna().sum().sum())

    summary = {
        "states_analyzed": len(pivot_flat) - 1,  # exclude 'All' margin row
        "missing_state_crop_season_cells": missing_cells,
        "rice_overall_mean": (
            float(subset.loc[subset["Crop"] == "Rice", "Yield"].mean())
            if not subset.empty else np.nan
        ),
        "coconut_overall_mean": (
            float(subset.loc[subset["Crop"] == "Coconut", "Yield"].mean())
            if not subset.empty else np.nan
        ),
        "rice_columns": rice_cols,
        "coconut_columns": coconut_cols,
    }

    print("\n=== Q8: Risk & Distribution Pattern Summary ===")
    print(
        f"- States analyzed: {summary['states_analyzed']} | "
        f"Empty State-Crop-Season cells (NaN): {summary['missing_state_crop_season_cells']}"
    )
    print(
        f"- Scale disparity: Coconut mean yield ({summary['coconut_overall_mean']:.2f}) "
        f"is orders of magnitude higher than Rice ({summary['rice_overall_mean']:.2f}) "
        f"because Coconut is typically recorded in nuts/ha rather than tonnes/ha."
    )
    print(
        "- Marginal caution: The 'overall_mean_yield' column blends Rice and Coconut "
        "scales; interpret crop-specific columns separately when comparing states."
    )
    print(
        "- Seasonal sparsity: Coconut appears almost exclusively under 'Whole Year', "
        "leaving Kharif/Rabi Coconut cells as NaN, whereas Rice spans Kharif, Rabi, and Whole Year."
    )

    return {
        "pivot_table": pivot_flat,
        "rainfall_summary": rainfall_summary,
        "summary_metrics": summary,
    }
#q9
import pandas as pd


def rank_agricultural_inputs_via_melt(
    df: pd.DataFrame,
    top_n: int = 5,
    value_vars: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Q9: Reshape wide agricultural input metrics into tidy long format via pd.melt()
    and extract the top N states with the highest input usage per crop and input type.
    """
    if value_vars is None:
        value_vars = ["Fertilizer_kg", "Pesticide_kg", "Area_ha"]

    missing_cols = [c for c in ["State", "Crop", *value_vars] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for Q9: {missing_cols}")

    work = df.copy()
    work["State"] = work["State"].astype(str).str.strip()
    work["Crop"] = work["Crop"].astype(str).str.strip()


    state_crop_totals = (
        work.groupby(["State", "Crop"], as_index=False)[value_vars]
        .sum(min_count=1)
    )

    # -------------------------------------------------------------------------
    
    # -------------------------------------------------------------------------
    melted_df = pd.melt(
        state_crop_totals,
        id_vars=["State", "Crop"],
        value_vars=value_vars,
        var_name="Input_Type",
        value_name="Input_Value",
    ).dropna(subset=["Input_Value"])

    # -------------------------------------------------------------------------
   
    top_states = (
        melted_df.set_index("State")
        .groupby(["Crop", "Input_Type"])["Input_Value"]
        .nlargest(top_n)
        .reset_index()
    )

    top_states["Rank"] = (
        top_states.groupby(["Crop", "Input_Type"]).cumcount() + 1
    )
    top_states = top_states[["Crop", "Input_Type", "Rank", "State", "Input_Value"]]

  
    # -------------------------------------------------------------------------
    print(f"\n=== Q9: Top {top_n} States by Agricultural Input Usage per Crop ===")
    # Show a clean preview (e.g., top 15 rows) or filter to key crops if the dataset has 50+ crops
    print(top_states.head(15).to_string(index=False))

    peak_per_input = (
        top_states.sort_values("Input_Value", ascending=False)
        .groupby("Input_Type", as_index=False)
        .first()
    )
    print("\n=== Q9: Peak State-Crop Record per Input Parameter ===")
    print(peak_per_input.to_string(index=False))

    return {
        "melted_df": melted_df,
        "top_states": top_states,
        "peak_per_input": peak_per_input,
    }
