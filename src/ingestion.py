


import csv
import logging
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple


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


FEASIBILITY_BOUNDS = {
    COL_YEAR: (1997, 2020),
    COL_AREA: (0.0, None),
    COL_PROD: (0.0, None),
}
YEAR_MIN, YEAR_MAX = FEASIBILITY_BOUNDS[COL_YEAR]

DEFAULT_RAW_PATH = "data/raw/crop_yield_indian_states_raw.csv"
DEFAULT_CLEAN_PATH = "data/processed/clean_crop_yield_states.csv"
DEFAULT_LOG_PATH = "crop_yield_audit.log"


REQUIRED_COLUMNS = [COL_CROP, COL_YEAR, COL_STATE, COL_AREA, COL_PROD]

CLEAN_FIELDS = [
    COL_CROP, COL_YEAR, COL_SEASON, COL_STATE,
    COL_AREA, COL_PROD, COL_RAIN, COL_FERT, COL_PEST, COL_YIELD,
]

LOGGER_NAME = "crop_audit"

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
   
    logger = logging.getLogger(LOGGER_NAME)
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)


def validate_row(row: Dict[str, str]) -> Dict[str, object]:
    
    
    year_f = _parse_float(row.get(COL_YEAR), COL_YEAR)
    if not year_f.is_integer():
        raise ValueError(f"{COL_YEAR} is not a whole year: {year_f}")
    year = int(year_f)
    if not (YEAR_MIN <= year <= YEAR_MAX):
        raise ValueError(f"{COL_YEAR} {year} outside [{YEAR_MIN}, {YEAR_MAX}]")

  
    area_text = _clean_str(row.get(COL_AREA))
    if not area_text:
        raise ValueError(f"{COL_AREA} is missing")
    area = float(area_text)
    if not math.isfinite(area):
        raise ValueError(f"{COL_AREA} is not a finite number: {area_text!r}")
    if area <= 0:
        raise ZeroDivisionError(f"Zero or negative cultivation area: {area}")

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

def export_clean(
    records: List[Dict[str, object]],
    out_path: str = DEFAULT_CLEAN_PATH,
    corrupt: int = 0,
) -> str:
    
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
   
    logger = _get_logger(log_path)
    try:
        records, corrupt = read_and_validate(raw_path, logger)
        return export_clean(records, clean_path, corrupt)
    finally:
        _close_logger()

class AgriEfficiencyAuditor:
    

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

   
    @property
    def is_loaded(self) -> bool:
        """Report whether data has been loaded.

        Returns:
            bool: True if load_from_csv has succeeded, otherwise False.
        """
        return self.__is_loaded

    def __require_loaded(self) -> None:
        
        if not self.__is_loaded:
            raise RuntimeError(
                "No data loaded. Call load_from_csv(path) first."
            )

    # -- loading -------------------------------------------------------
    def load_from_csv(self, path: str) -> "AgriEfficiencyAuditor":
       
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
       
        self.__require_loaded()
        return deepcopy(self.__results)

if __name__ == "__main__":
    import sys

    raw = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RAW_PATH
    clean = run_ingestion(raw)
    print(f"Done. Clean file -> {clean}")
    print(f"Audit log        -> {DEFAULT_LOG_PATH}")
