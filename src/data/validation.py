from dataclasses import dataclass, field
from typing import Any
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DataQualityReport:
    """Structured data quality audit report."""

    n_rows: int
    n_cols: int
    missing_counts: dict[str, int]
    duplicate_rows: int
    funnel_mismatches: int
    conversions_without_visit: int
    arm_counts: dict[str, int]
    passed: bool
    errors: list[str] = field(default_factory=list)


def validate_hillstrom_dataframe(df: pd.DataFrame, config: dict[str, Any]) -> DataQualityReport:
    """Validate schema, data types, domain values, and funnel invariants."""
    errors: list[str] = []
    val_cfg = config.get("data_validation", {})

    expected_cols = val_cfg.get("expected_columns", [])
    if list(df.columns) != expected_cols:
        errors.append(f"Column mismatch. Expected {expected_cols}, got {list(df.columns)}")

    expected_rows = val_cfg.get("expected_rows")
    if expected_rows is not None and len(df) != expected_rows:
        errors.append(f"Row count mismatch. Expected {expected_rows}, got {len(df)}")

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = sum(missing_counts.values())
    if total_missing > 0:
        errors.append(f"Found {total_missing} missing values: {missing_counts}")

    duplicate_rows = int(df.duplicated().sum())

    # Domain checks
    allowed_segments = set(val_cfg.get("allowed_segments", []))
    if allowed_segments and not set(df["segment"].unique()).issubset(allowed_segments):
        errors.append(f"Unexpected segment values: {set(df['segment'].unique()) - allowed_segments}")

    allowed_channels = set(val_cfg.get("allowed_channels", []))
    if allowed_channels and not set(df["channel"].unique()).issubset(allowed_channels):
        errors.append(f"Unexpected channel values: {set(df['channel'].unique()) - allowed_channels}")

    allowed_zips = set(val_cfg.get("allowed_zip_codes", []))
    if allowed_zips and not set(df["zip_code"].unique()).issubset(allowed_zips):
        errors.append(f"Unexpected zip_code values: {set(df['zip_code'].unique()) - allowed_zips}")

    # Funnel invariant checks
    funnel_mismatches = int(
        (((df["spend"] > 0) & (df["conversion"] == 0)) | ((df["spend"] == 0) & (df["conversion"] == 1))).sum()
    )
    if funnel_mismatches > 0:
        errors.append(f"Found {funnel_mismatches} rows where spend > 0 does not match conversion == 1.")

    conversions_without_visit = int(((df["conversion"] == 1) & (df["visit"] == 0)).sum())
    if conversions_without_visit > 0:
        errors.append(f"Found {conversions_without_visit} conversions without an observed visit.")

    arm_counts = {str(k): int(v) for k, v in df["segment"].value_counts().to_dict().items()}
    passed = len(errors) == 0

    if passed:
        logger.info("Data validation PASSED: %d rows, %d columns, 0 invariant violations.", len(df), df.shape[1])
    else:
        logger.error("Data validation FAILED with %d errors: %s", len(errors), errors)

    return DataQualityReport(
        n_rows=len(df),
        n_cols=df.shape[1],
        missing_counts=missing_counts,
        duplicate_rows=duplicate_rows,
        funnel_mismatches=funnel_mismatches,
        conversions_without_visit=conversions_without_visit,
        arm_counts=arm_counts,
        passed=passed,
        errors=errors,
    )
