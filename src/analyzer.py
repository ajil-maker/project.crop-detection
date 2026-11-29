

# Contributor : <suryakanth> / @suryakanthtscs26-ui


#q4 
import numpy as np

Z_CUTOFF = 3.0
RULE_PERCENTILE = 95
EXCLUDED_CROP = "Coconut"



def derive_features(area, fertilizer, pesticide, production):
   
    area = np.asarray(area, dtype=float)
    fertilizer = np.asarray(fertilizer, dtype=float)
    pesticide = np.asarray(pesticide, dtype=float)
    production = np.asarray(production, dtype=float)

    # Require one-dimensional arrays
    if not (
        area.ndim == 1
        and fertilizer.ndim == 1
        and pesticide.ndim == 1
        and production.ndim == 1
    ):
        raise ValueError("All inputs must be 1D arrays.")

    # Require matching shapes
    if not (
        area.shape == fertilizer.shape
        == pesticide.shape == production.shape
    ):
        raise ValueError("All input arrays must have matching shapes.")

    # Reject NaN and infinity
    if not (
        np.all(np.isfinite(area))
        and np.all(np.isfinite(fertilizer))
        and np.all(np.isfinite(pesticide))
        and np.all(np.isfinite(production))
    ):
        raise ValueError("Inputs must contain only finite values.")

    # Area must be positive
    if np.any(area <= 0):
        raise ValueError("Area must be strictly positive.")

    # Vectorized feature derivation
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
    std = selected_values.std()  # Population standard deviation (ddof=0)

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

    # Validate dimensions
    if any(arr.ndim != 1 for arr in arrays):
        raise ValueError("All inputs must be one-dimensional arrays.")

    # Validate equal lengths
    if any(arr.shape != crops.shape for arr in arrays):
        raise ValueError("All input arrays must have the same length.")

    # Validate numerical arrays
    numerical_arrays = [
        production_per_area,
        fertilizer_per_area,
        pesticide_per_area,
        rainfall
    ]

    if not all(np.all(np.isfinite(arr)) for arr in numerical_arrays):
        raise ValueError("Numerical inputs must contain only finite values.")

    # Exclude Coconut from production-per-area analysis
    non_coconut = crops != EXCLUDED_CROP

    excluded_coconut_count = int(np.sum(~non_coconut))
    analyzed_rows = int(np.sum(non_coconut))

    if analyzed_rows == 0:
        raise ValueError("No non-coconut records available for analysis.")

    # Z-scores
    production_z = compute_z_scores(
        production_per_area,
        mask=non_coconut
    )

    fertilizer_z = compute_z_scores(fertilizer_per_area)
    pesticide_z = compute_z_scores(pesticide_per_area)
    rainfall_z = compute_z_scores(rainfall)

    # Z-score outlier masks (scoped to non-coconut rows to match analyzed_rows)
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

    # Multivariate anomaly:
    # A record is flagged only when BOTH production and rainfall
    # are statistical outliers.
    multivariate_anomaly = (
        production_outlier & rainfall_outlier
    )

    # Normal rows: analyzed non-coconut records with neither anomaly
    normal_rows = (
        non_coconut
        & ~(production_outlier | rainfall_outlier)
    )

    # Percentile-based upper-tail rule (NOT an agronomic threshold)
    percentile_threshold = np.percentile(
        production_per_area[non_coconut],
        RULE_PERCENTILE
    )

    percentile_rule = (
        (production_per_area > percentile_threshold)
        & non_coconut
    )

    # Compare the two masks for the SAME feature:
    # production_per_area
    z_indices = set(np.flatnonzero(production_outlier))
    rule_indices = set(np.flatnonzero(percentile_rule))

    intersection = z_indices & rule_indices
    z_only = z_indices - rule_indices
    rule_only = rule_indices - z_indices
    symmetric_difference = z_indices ^ rule_indices

    # Counts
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

    # Use non-coconut rows as the denominator for ALL percentages.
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

    # Log-transformation requires strictly positive values
    valid_mask = (yield_arr > 0) & (fert_arr > 0) & (rain_arr > 0)
    valid_rows = int(np.sum(valid_mask))
    excluded_non_positive = int(yield_arr.size - valid_rows)

    if valid_rows < 3:
        raise ValueError(
            "At least 3 strictly positive rows are required to fit the model."
        )

    # Log-transform variables
    log_y = np.log(yield_arr[valid_mask])
    log_fert = np.log(fert_arr[valid_mask])
    log_rain = np.log(rain_arr[valid_mask])

    # Design matrix: [1, log(Fertilizer/ha), log(Rainfall)]
    X = np.column_stack((np.ones(valid_rows, dtype=float), log_fert, log_rain))

    # Ordinary Least Squares via np.linalg.lstsq
    coefficients, _, rank, _ = np.linalg.lstsq(X, log_y, rcond=None)
    b0, b1, b2 = coefficients

    # Predictions and residuals via matrix product (@)
    log_y_pred = X @ coefficients
    residuals = log_y - log_y_pred

    # Coefficient of determination (R^2)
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