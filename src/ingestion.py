"""
src/ingestion.py

Q1 - Agricultural Range & Division-by-Zero Audit
Q2 - Curated State Crop Yield Export & Audit Log
Q3 - AgriEfficiencyAuditor Class

Usage (from project root):
    python src/ingestion.py                      # uses default raw path
    python src/ingestion.py path/to/raw.csv      # custom raw path
"""

import csv
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
YEAR_MIN, YEAR_MAX = 1997, 2020

DEFAULT_RAW_PATH = "data/raw/crop_yield_indian_states_raw.csv"
DEFAULT_CLEAN_PATH = "data/processed/clean_crop_yield_states.csv"
DEFAULT_LOG_PATH = "crop_yield_audit.log"

COL_CROP = "Crop"
COL_YEAR = "Crop_Year"
COL_SEASON = "Season"
COL_STATE = "State"
COL_AREA = "Area"
COL_PROD = "Production"
COL_RAIN = "Annual_Rainfall"
COL_FERT = "Fertilizer"
COL_PEST = "Pesticide"
COL_YIELD = "Yield"

# Columns that must exist in the raw file for ingestion to make sense.
REQUIRED_COLUMNS = [COL_CROP, COL_YEAR, COL_STATE, COL_AREA, COL_PROD]

CLEAN_FIELDS = [
    COL_CROP, COL_YEAR, COL_SEASON, COL_STATE,
    COL_AREA, COL_PROD, COL_RAIN, COL_FERT, COL_PEST, COL_YIELD,
]

LOGGER_NAME = "crop_audit"


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _clean_str(value) -> str:
    """Return a stripped string; None becomes ''."""
    return str(value).strip() if value is not None else ""


def _parse_float(value, field: str, *, allow_negative: bool = False) -> float:
    """
    Parse a required numeric field.
    Rejects blanks, NaN, infinity and (by default) negative numbers.
    Raises ValueError with a readable message.
    """
    text = _clean_str(value)
    if not text:
        raise ValueError(f"{field} is missing")
    number = float(text)  # ValueError if not numeric
    if not math.isfinite(number):
        raise ValueError(f"{field} is not a finite number: {text!r}")
    if number < 0 and not allow_negative:
        raise ValueError(f"{field} is negative: {number}")
    return number


def _opt_float(value, field: str) -> Optional[float]:
    """Parse an optional numeric field: blank -> None, otherwise validated."""
    if not _clean_str(value):
        return None
    return _parse_float(value, field)


def _get_logger(log_path: str) -> logging.Logger:
    """Create (or reset) the audit logger writing to log_path."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)

    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    logger.addHandler(handler)
    return logger


def _close_logger() -> None:
    """Flush and release the log file (important on Windows)."""
    logger = logging.getLogger(LOGGER_NAME)
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)


# ----------------------------------------------------------------------
# Q1 - Validation (try-except, range checks, division-by-zero guard)
# ----------------------------------------------------------------------
def validate_row(row: Dict[str, str]) -> Dict[str, object]:
    """
    Validate and clean one raw CSV row.

    Raises
    ------
    ValueError          bad / missing / out-of-range values
    ZeroDivisionError   zero or negative cultivation Area
    """
    # --- Crop_Year must be a whole number inside [1997, 2020] ---
    year_f = _parse_float(row.get(COL_YEAR), COL_YEAR)
    if not year_f.is_integer():
        raise ValueError(f"{COL_YEAR} is not a whole year: {year_f}")
    year = int(year_f)
    if not (YEAR_MIN <= year <= YEAR_MAX):
        raise ValueError(f"{COL_YEAR} {year} outside [{YEAR_MIN}, {YEAR_MAX}]")

    # --- Area must be strictly positive (guards division by zero) ---
    area_text = _clean_str(row.get(COL_AREA))
    if not area_text:
        raise ValueError(f"{COL_AREA} is missing")
    area = float(area_text)
    if not math.isfinite(area):
        raise ValueError(f"{COL_AREA} is not a finite number: {area_text!r}")
    if area <= 0:
        raise ZeroDivisionError(f"Zero or negative cultivation area: {area}")

    # --- Production must be a finite, non-negative number ---
    production = _parse_float(row.get(COL_PROD), COL_PROD)

    # --- Identifiers ---
    crop = _clean_str(row.get(COL_CROP))
    state = _clean_str(row.get(COL_STATE))
    if not crop:
        raise ValueError("Crop is missing")
    if not state:
        raise ValueError("State is missing")

    # --- Optional numeric fields: blank stays blank (never faked as 0) ---
    fertilizer = _opt_float(row.get(COL_FERT), COL_FERT)
    pesticide = _opt_float(row.get(COL_PEST), COL_PEST)
    rainfall = _opt_float(row.get(COL_RAIN), COL_RAIN)

    # --- Yield: keep the original if valid, otherwise derive it ---
    yield_val = _opt_float(row.get(COL_YIELD), COL_YIELD)
    if yield_val is None:
        yield_val = production / area  # safe: area > 0 is guaranteed above

    return {
        COL_CROP: crop,
        COL_YEAR: year,
        COL_SEASON: _clean_str(row.get(COL_SEASON)),
        COL_STATE: state,
        COL_AREA: area,
        COL_PROD: production,
        COL_RAIN: rainfall,
        COL_FERT: fertilizer,
        COL_PEST: pesticide,
        COL_YIELD: yield_val,
    }


def read_and_validate(
    csv_path: str, logger: logging.Logger
) -> Tuple[List[Dict[str, object]], int]:
    """
    Read the raw CSV row by row, validating each one.
    Corrupt rows are logged and skipped, never crash the run.

    Returns (valid_records, corrupt_count).
    """
    valid: List[Dict[str, object]] = []
    corrupt = 0

    try:
        # utf-8-sig silently strips a BOM if Excel added one
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)

            if reader.fieldnames is None:
                raise ValueError("Input file is empty")
            # Tolerate stray spaces in header names
            reader.fieldnames = [_clean_str(n) for n in reader.fieldnames]
            missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
            if missing:
                raise ValueError(f"Missing required column(s): {missing}")

            for line_no, row in enumerate(reader, start=2):
                try:
                    valid.append(validate_row(row))
                except (ValueError, ZeroDivisionError, KeyError,
                        TypeError, AttributeError) as exc:
                    corrupt += 1
                    logger.error(
                        "Line %d skipped (%s): %s",
                        line_no, type(exc).__name__, exc,
                    )
    except FileNotFoundError:
        logger.critical("Input file not found: %s", csv_path)
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        logger.critical("Cannot read %s: %s", csv_path, exc)
        raise

    return valid, corrupt


# ----------------------------------------------------------------------
# Q2 - Curated export + audit log
# ----------------------------------------------------------------------
def export_clean(
    records: List[Dict[str, object]],
    out_path: str = DEFAULT_CLEAN_PATH,
    corrupt: int = 0,
) -> str:
    """
    Write validated records to a clean CSV and log data-quality warnings
    (zero production, missing fertilizer) plus a final summary line.
    """
    logger = logging.getLogger(LOGGER_NAME)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    zero_prod = 0
    missing_fert = 0

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CLEAN_FIELDS)
        writer.writeheader()

        for r in records:
            if r[COL_PROD] == 0:
                zero_prod += 1
                logger.warning(
                    "Zero production | %s | %s | %s",
                    r[COL_CROP], r[COL_STATE], r[COL_YEAR],
                )
            if r[COL_FERT] is None:
                missing_fert += 1
                logger.warning(
                    "Missing fertilizer | %s | %s | %s",
                    r[COL_CROP], r[COL_STATE], r[COL_YEAR],
                )
            writer.writerow(
                {k: ("" if r[k] is None else r[k]) for k in CLEAN_FIELDS}
            )

    logger.info(
        "SUMMARY | total_rows=%d | valid=%d | corrupt=%d | "
        "zero_production=%d | missing_fertilizer=%d",
        len(records) + corrupt, len(records), corrupt, zero_prod, missing_fert,
    )
    return out_path


# ----------------------------------------------------------------------
# Q3 - AgriEfficiencyAuditor
# ----------------------------------------------------------------------
class AgriEfficiencyAuditor:
    """
    Encapsulated auditor for crop yield efficiency.

    Typical use:
        auditor = AgriEfficiencyAuditor().load_from_csv(clean_csv_path)
        auditor.compute_yield_elasticity(crop="Rice")
        print(auditor.summary_report())
    """

    def __init__(self) -> None:
        self._records: List[Dict[str, object]] = []

    # -- loading -------------------------------------------------------
    def load_from_csv(self, path: str) -> "AgriEfficiencyAuditor":
        """
        Load a clean CSV (as produced by export_clean).
        Raises FileNotFoundError if missing, ValueError if malformed.
        """
        records: List[Dict[str, object]] = []
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            needed = {COL_CROP, COL_AREA, COL_PROD, COL_YIELD}
            if reader.fieldnames is None or not needed.issubset(
                {_clean_str(n) for n in reader.fieldnames}
            ):
                raise ValueError(
                    f"{path} must contain columns: {sorted(needed)}"
                )
            for line_no, row in enumerate(reader, start=2):
                try:
                    records.append({
                        COL_CROP: _clean_str(row[COL_CROP]),
                        COL_AREA: _parse_float(row[COL_AREA], COL_AREA),
                        COL_PROD: _parse_float(row[COL_PROD], COL_PROD),
                        COL_FERT: _opt_float(row.get(COL_FERT), COL_FERT),
                        COL_YIELD: _parse_float(row[COL_YIELD], COL_YIELD),
                    })
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path} line {line_no}: {exc}") from exc
        self._records = records
        return self

    # -- internals -----------------------------------------------------
    def _crop_rows(self, crop: str) -> List[Dict[str, object]]:
        """Return rows for a crop (case-insensitive) or raise ValueError."""
        name = _clean_str(crop).lower()
        rows = [r for r in self._records
                if str(r[COL_CROP]).lower() == name]
        if not name or not rows:
            raise ValueError(f"Invalid crop: {crop!r}")
        return rows

    # -- analysis ------------------------------------------------------
    def compute_yield_elasticity(
        self, crop: str = "Rice", per_area: bool = False
    ) -> float:
        """
        Fertilizer elasticity of yield for one crop: the slope of
        ln(Yield) on ln(Fertilizer), i.e. the % change in yield per
        1% change in fertilizer.

        per_area=True uses Fertilizer / Area (intensity) instead of total
        fertilizer, which removes the effect of farm size.

        Raises ValueError for an invalid crop or insufficient data.
        """
        pairs = []
        for r in self._crop_rows(crop):
            fert = r[COL_FERT]
            if fert is None or fert <= 0 or r[COL_YIELD] <= 0:
                continue
            x = fert / r[COL_AREA] if per_area else fert
            pairs.append((math.log(x), math.log(r[COL_YIELD])))

        if len(pairs) < 2:
            raise ValueError(
                f"Not enough valid fertilizer/yield data for crop {crop!r}"
            )

        n = len(pairs)
        mean_x = sum(p[0] for p in pairs) / n
        mean_y = sum(p[1] for p in pairs) / n
        var_x = sum((p[0] - mean_x) ** 2 for p in pairs)
        if var_x == 0:
            raise ValueError("Fertilizer has zero variation; elasticity undefined")
        cov = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
        return cov / var_x

    def summary_report(self) -> str:
        """Human-readable overview: record count and average yield per crop."""
        if not self._records:
            return "No records loaded."

        grouped: Dict[str, List[float]] = defaultdict(list)
        for r in self._records:
            grouped[str(r[COL_CROP])].append(float(r[COL_YIELD]))

        lines = [
            f"Records loaded : {len(self._records)}",
            f"Unique crops   : {len(grouped)}",
            "-" * 52,
        ]
        for crop in sorted(grouped):
            ys = grouped[crop]
            lines.append(
                f"{crop:25s} | {len(ys):6d} rows | avg yield {sum(ys) / len(ys):9.3f}"
            )
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Pipeline runner + CLI
# ----------------------------------------------------------------------
def run_ingestion(
    raw_path: str = DEFAULT_RAW_PATH,
    clean_path: str = DEFAULT_CLEAN_PATH,
    log_path: str = DEFAULT_LOG_PATH,
) -> str:
    """Run Q1 + Q2 end to end; returns the clean CSV path."""
    logger = _get_logger(log_path)
    try:
        records, corrupt = read_and_validate(raw_path, logger)
        return export_clean(records, clean_path, corrupt)
    finally:
        _close_logger()


if __name__ == "__main__":
    import sys

    raw = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RAW_PATH
    clean = run_ingestion(raw)
    print(f"Done. Clean file -> {clean}")
    print(f"Audit log        -> {DEFAULT_LOG_PATH}")
