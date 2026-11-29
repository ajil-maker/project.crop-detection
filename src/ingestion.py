"""
src/ingestion.py

Q1 - Agricultural Range & Division-by-Zero Audit
Q2 - Curated State Crop Yield Export & Audit Log
Q3 - AgriEfficiencyAuditor Class

Usage (from project root):
    python src/ingestion.py                      # uses default raw path
    python src/ingestion.py path/to/raw.csv      # custom raw path
"""

# ==== SECTION: IMPORTS_AND_CONSTANTS ====
import csv
import logging
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Column names (must match the raw CSV header)
# ----------------------------------------------------------------------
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

# ----------------------------------------------------------------------
# Domain feasibility bounds (None = unbounded on that side)
#   Crop_Year  : inclusive [1997, 2020]
#   Area       : strictly greater than 0 (guards division by zero)
#   Production : greater than or equal to 0
# ----------------------------------------------------------------------
FEASIBILITY_BOUNDS = {
    COL_YEAR: (1997, 2020),
    COL_AREA: (0.0, None),
    COL_PROD: (0.0, None),
}
YEAR_MIN, YEAR_MAX = FEASIBILITY_BOUNDS[COL_YEAR]

# ----------------------------------------------------------------------
# File locations
# ----------------------------------------------------------------------
DEFAULT_RAW_PATH = "data/raw/crop_yield_indian_states_raw.csv"
DEFAULT_CLEAN_PATH = "data/processed/clean_crop_yield_states.csv"
DEFAULT_LOG_PATH = "crop_yield_audit.log"

# Columns that must exist in the raw file for ingestion to make sense.
REQUIRED_COLUMNS = [COL_CROP, COL_YEAR, COL_STATE, COL_AREA, COL_PROD]

CLEAN_FIELDS = [
    COL_CROP, COL_YEAR, COL_SEASON, COL_STATE,
    COL_AREA, COL_PROD, COL_RAIN, COL_FERT, COL_PEST, COL_YIELD,
]

LOGGER_NAME = "crop_audit"
# ==== END SECTION ====


# ==== SECTION: Q1 ====
# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _clean_str(value) -> str:
    """Return a stripped string, treating None as empty.

    Args:
        value (object): Any raw cell value (str, None, number).

    Returns:
        str: The stripped text, or '' when value is None.

    Raises:
        None.
    """
    return str(value).strip() if value is not None else ""


def _parse_float(value, field: str, *, allow_negative: bool = False) -> float:
    """Parse a required numeric field and reject unusable values.

    Args:
        value (object): Raw cell value to convert.
        field (str): Column name, used in error messages.
        allow_negative (bool): If True, negative numbers are accepted.

    Returns:
        float: The parsed finite number.

    Raises:
        ValueError: If the value is blank, not numeric, NaN, infinite,
            or negative (when allow_negative is False).
    """
    text = _clean_str(value)
    if not text:
        raise ValueError(f"{field} is missing")
    number = float(text)  # raises ValueError if not numeric
    if not math.isfinite(number):
        raise ValueError(f"{field} is not a finite number: {text!r}")
    if number < 0 and not allow_negative:
        raise ValueError(f"{field} is negative: {number}")
    return number


def _opt_float(value, field: str) -> Optional[float]:
    """Parse an optional numeric field, keeping blanks as None.

    Args:
        value (object): Raw cell value to convert.
        field (str): Column name, used in error messages.

    Returns:
        Optional[float]: None if the cell is blank, otherwise the parsed number.

    Raises:
        ValueError: If a non-blank value is not a valid finite,
            non-negative number.
    """
    if not _clean_str(value):
        return None
    return _parse_float(value, field)


def _get_logger(log_path: str) -> logging.Logger:
    """Create (or reset) the audit logger that writes to a file.

    Args:
        log_path (str): Destination path of the audit log file.

    Returns:
        logging.Logger: Configured logger named 'crop_audit'.

    Raises:
        OSError: If the log file or its folder cannot be created.
    """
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
    """Flush and release the audit log file (important on Windows).

    Args:
        None.

    Returns:
        None.

    Raises:
        None.
    """
    logger = logging.getLogger(LOGGER_NAME)
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)


# ----------------------------------------------------------------------
# Q1 - Validation (try-except, range checks, division-by-zero guard)
# ----------------------------------------------------------------------
def validate_row(row: Dict[str, str]) -> Dict[str, object]:
    """Validate and clean one raw CSV row.

    Checks that Crop_Year is a whole year inside [1997, 2020], that Area
    is strictly positive (so Yield = Production / Area can never divide
    by zero), that Production is finite and non-negative, and that Crop
    and State are present. Optional numeric fields stay None when blank.

    Args:
        row (Dict[str, str]): One row from csv.DictReader.

    Returns:
        Dict[str, object]: Cleaned record keyed by the CLEAN_FIELDS names.

    Raises:
        ValueError: If a value is missing, non-numeric, non-finite,
            negative, or outside its feasibility bounds.
        ZeroDivisionError: If Area is zero or negative.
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
    """Read the raw CSV row by row, validating each one.

    Corrupt rows are logged with their line number and root cause, then
    skipped, so a single bad line never crashes the run.

    Args:
        csv_path (str): Path to the raw CSV file.
        logger (logging.Logger): Audit logger used to record rejected rows.

    Returns:
        Tuple[List[Dict[str, object]], int]: The valid cleaned records and
            the number of rejected rows.

    Raises:
        FileNotFoundError: If csv_path does not exist.
        ValueError: If the file is empty or required columns are missing.
        UnicodeDecodeError: If the file is not valid UTF-8 text.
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
# ==== END SECTION ====


# ==== SECTION: Q2 ====
# ----------------------------------------------------------------------
# Q2 - Curated export + audit log
# ----------------------------------------------------------------------
def export_clean(
    records: List[Dict[str, object]],
    out_path: str = DEFAULT_CLEAN_PATH,
    corrupt: int = 0,
) -> str:
    """Write validated records to a clean CSV and log data-quality issues.

    Logs a WARNING for every record with zero production or missing
    fertilizer, then a final SUMMARY line with the totals.

    Args:
        records (List[Dict[str, object]]): Valid records from read_and_validate.
        out_path (str): Destination path of the clean CSV file.
        corrupt (int): Number of rejected rows, used in the SUMMARY line.

    Returns:
        str: The path of the clean CSV that was written.

    Raises:
        OSError: If the output file or its folder cannot be written.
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


def run_ingestion(
    raw_path: str = DEFAULT_RAW_PATH,
    clean_path: str = DEFAULT_CLEAN_PATH,
    log_path: str = DEFAULT_LOG_PATH,
) -> str:
    """Run the full Q1 + Q2 pipeline: validate, export, and audit.

    Args:
        raw_path (str): Path to the raw CSV file.
        clean_path (str): Destination of the clean CSV file.
        log_path (str): Destination of the audit log file.

    Returns:
        str: The path of the clean CSV that was written.

    Raises:
        FileNotFoundError: If raw_path does not exist.
        ValueError: If the raw file is empty or required columns are missing.
        OSError: If an output file cannot be written.
    """
    logger = _get_logger(log_path)
    try:
        records, corrupt = read_and_validate(raw_path, logger)
        return export_clean(records, clean_path, corrupt)
    finally:
        _close_logger()
# ==== END SECTION ====


# ==== SECTION: Q3 ====
# ----------------------------------------------------------------------
# Q3 - AgriEfficiencyAuditor
# ----------------------------------------------------------------------
class AgriEfficiencyAuditor:
    """Encapsulated auditor for crop yield efficiency.

    Loads the clean crop yield CSV, estimates the fertilizer elasticity of
    yield for a chosen crop, and produces a per-crop summary report. All
    data lives in private attributes, so callers cannot corrupt it from
    outside, and every analysis method refuses to run before data is loaded.

    Attributes (private):
        __records (List[dict]): Loaded rows (Crop, Area, Production,
            Fertilizer, Yield).
        __is_loaded (bool): True once load_from_csv has succeeded.
        __results (dict): Stored elasticity values, keyed by crop name.

    Public interface:
        load_from_csv(path), compute_yield_elasticity(crop, per_area),
        summary_report(), get_results(), is_loaded.

    Example:
        >>> auditor = AgriEfficiencyAuditor().load_from_csv(clean_csv_path)
        >>> auditor.compute_yield_elasticity(crop="Rice")
        >>> print(auditor.summary_report())
    """

    def __init__(self, data_path: Optional[str] = None) -> None:
        """Create an auditor, optionally loading data immediately.

        Args:
            data_path (Optional[str]): Path to a clean CSV. If given, the
                data is loaded straight away.

        Returns:
            None.

        Raises:
            FileNotFoundError: If data_path is given but does not exist.
            ValueError: If data_path is given but the file is malformed.
        """
        self.__records: List[Dict[str, object]] = []
        self.__is_loaded: bool = False
        self.__results: Dict[str, Dict[str, object]] = {"elasticity": {}}
        if data_path is not None:
            self.load_from_csv(data_path)

    # -- state ---------------------------------------------------------
    @property
    def is_loaded(self) -> bool:
        """Report whether data has been loaded.

        Returns:
            bool: True if load_from_csv has succeeded, otherwise False.
        """
        return self.__is_loaded

    def __require_loaded(self) -> None:
        """Guard that stops analysis methods from running without data.

        Args:
            None.

        Returns:
            None.

        Raises:
            RuntimeError: If no data has been loaded yet.
        """
        if not self.__is_loaded:
            raise RuntimeError(
                "No data loaded. Call load_from_csv(path) first."
            )

    # -- loading -------------------------------------------------------
    def load_from_csv(self, path: str) -> "AgriEfficiencyAuditor":
        """Load a clean CSV (as produced by export_clean) into the auditor.

        Loading is all-or-nothing: if any row is bad, previously loaded
        data is left untouched.

        Args:
            path (str): Path to the clean CSV file.

        Returns:
            AgriEfficiencyAuditor: self, so calls can be chained.

        Raises:
            FileNotFoundError: If path does not exist.
            ValueError: If required columns are missing, a row is invalid,
                or the file contains no data rows.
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

        if not records:
            raise ValueError(f"{path} contains no data rows")

        self.__records = records
        self.__results = {"elasticity": {}}
        self.__is_loaded = True
        return self

    # -- internals -----------------------------------------------------
    def __crop_rows(self, crop: str) -> List[Dict[str, object]]:
        """Return all rows for one crop (case-insensitive).

        Args:
            crop (str): Crop name, for example 'Rice'.

        Returns:
            List[Dict[str, object]]: Matching rows.

        Raises:
            ValueError: If crop is blank or no rows match it.
        """
        name = _clean_str(crop).lower()
        rows = [r for r in self.__records
                if str(r[COL_CROP]).lower() == name]
        if not name or not rows:
            raise ValueError(f"Invalid crop: {crop!r}")
        return rows

    # -- analysis ------------------------------------------------------
    def compute_yield_elasticity(
        self, crop: str = "Rice", per_area: bool = False
    ) -> float:
        """Estimate the fertilizer elasticity of yield for one crop.

        The elasticity is the slope of ln(Yield) on ln(Fertilizer): the
        percentage change in yield for a 1% change in fertilizer. Rows
        with missing or non-positive fertilizer or yield are skipped.

        Args:
            crop (str): Crop name (case-insensitive). Defaults to 'Rice'.
            per_area (bool): If True, use Fertilizer / Area (intensity)
                instead of total fertilizer, removing the farm-size effect.

        Returns:
            float: The elasticity (unitless). The value is also stored and
                available through get_results().

        Raises:
            RuntimeError: If no data has been loaded.
            ValueError: If the crop is invalid, fewer than 2 usable rows
                exist, or fertilizer has zero variation.
        """
        self.__require_loaded()

        pairs = []
        for r in self.__crop_rows(crop):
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
        elasticity = cov / var_x

        self.__results["elasticity"][_clean_str(crop).lower()] = {
            "value": elasticity,
            "rows_used": n,
            "per_area": per_area,
        }
        return elasticity

    def summary_report(self) -> str:
        """Build a human-readable overview of the loaded data.

        Args:
            None.

        Returns:
            str: Multi-line text with the record count and, for each crop,
                its row count and average yield.

        Raises:
            RuntimeError: If no data has been loaded.
        """
        self.__require_loaded()

        grouped: Dict[str, List[float]] = defaultdict(list)
        for r in self.__records:
            grouped[str(r[COL_CROP])].append(float(r[COL_YIELD]))

        lines = [
            f"Records loaded : {len(self.__records)}",
            f"Unique crops   : {len(grouped)}",
            "-" * 52,
        ]
        for crop in sorted(grouped):
            ys = grouped[crop]
            lines.append(
                f"{crop:25s} | {len(ys):6d} rows | avg yield {sum(ys) / len(ys):9.3f}"
            )
        return "\n".join(lines)

    def get_results(self) -> Dict[str, Dict[str, object]]:
        """Return a defensive copy of the stored analysis results.

        Args:
            None.

        Returns:
            Dict[str, Dict[str, object]]: Deep copy of the results, so
                changing it cannot alter the auditor's internal state.

        Raises:
            RuntimeError: If no data has been loaded.
        """
        self.__require_loaded()
        return deepcopy(self.__results)
# ==== END SECTION ====


# ----------------------------------------------------------------------
# CLI entry point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    raw = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RAW_PATH
    clean = run_ingestion(raw)
    print(f"Done. Clean file -> {clean}")
    print(f"Audit log        -> {DEFAULT_LOG_PATH}")
