from pathlib import Path
import sqlite3
from typing import Any
import pandas as pd
import yaml

from src.data.validation import DataQualityReport, validate_hillstrom_dataframe
from src.utils.logger import get_logger

logger = get_logger(__name__)

ARM_MAPPING = {
    "No E-Mail": (0, 0, "Control group receiving no marketing email"),
    "Mens E-Mail": (1, 1, "Treatment 1: Mens merchandise email campaign"),
    "Womens E-Mail": (2, 1, "Treatment 2: Womens merchandise email campaign"),
}


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw_data(raw_path: str | Path) -> pd.DataFrame:
    """Load raw Hillstrom CSV dataset without mutating the source file."""
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path.resolve()}")
    logger.info("Loading raw dataset from %s", path)
    return pd.read_csv(path)


def ingest_to_database(
    df: pd.DataFrame,
    db_uri: str,
    schema_path: str | Path = "sql/schema.sql",
) -> None:
    """Create relational schema and load validated data into SQL database."""
    if not db_uri.startswith("sqlite:///"):
        raise ValueError(f"Only sqlite:/// URIs are supported in local mode; got {db_uri}")

    db_file = Path(db_uri.replace("sqlite:///", ""))
    db_file.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = Path(schema_path).read_text(encoding="utf-8")

    with sqlite3.connect(db_file) as conn:
        conn.executescript(schema_sql)

        # Populate treatment_arms lookup table
        arms_df = pd.DataFrame(
            [
                {"arm_id": arm_id, "segment_name": seg, "is_treatment": is_trt, "description": desc}
                for seg, (arm_id, is_trt, desc) in ARM_MAPPING.items()
            ]
        )
        arms_df.to_sql("treatment_arms", con=conn, if_exists="append", index=False)

        # Assign deterministic customer_id (1-indexed)
        df_indexed = df.copy()
        df_indexed.insert(0, "customer_id", range(1, len(df_indexed) + 1))

        # Populate customers table (pre-treatment covariates only)
        customer_cols = [
            "customer_id",
            "recency",
            "history_segment",
            "history",
            "mens",
            "womens",
            "zip_code",
            "newbie",
            "channel",
        ]
        df_indexed[customer_cols].to_sql("customers", con=conn, if_exists="append", index=False, chunksize=5000)

        # Populate campaign_outcomes table
        outcomes_df = pd.DataFrame(
            {
                "customer_id": df_indexed["customer_id"],
                "arm_id": df_indexed["segment"].map(lambda s: ARM_MAPPING[s][0]),
                "visit": df_indexed["visit"],
                "conversion": df_indexed["conversion"],
                "spend": df_indexed["spend"],
            }
        )
        outcomes_df.to_sql("campaign_outcomes", con=conn, if_exists="append", index=False, chunksize=5000)

    logger.info("Successfully ingested %d records into database (%s).", len(df), db_uri)


def run_ingestion_pipeline(config_path: str | Path = "configs/config.yaml") -> DataQualityReport:
    """Execute end-to-end Phase 1 ingestion and validation pipeline."""
    config = load_config(config_path)
    df = load_raw_data(config["paths"]["raw_data"])
    report = validate_hillstrom_dataframe(df, config)
    if not report.passed:
        raise ValueError(f"Data validation failed: {report.errors}")

    ingest_to_database(
        df=df,
        db_uri=config["database"]["uri"],
        schema_path=config["database"]["schema_file"],
    )
    return report


if __name__ == "__main__":
    run_ingestion_pipeline()
