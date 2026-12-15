import sqlite3
import pandas as pd
import pytest

from src.data.ingestion import ingest_to_database, load_config, load_raw_data
from src.data.validation import validate_hillstrom_dataframe


def test_raw_data_validation_passes():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    report = validate_hillstrom_dataframe(df, config)

    assert report.passed is True
    assert report.n_rows == 64000
    assert report.n_cols == 12
    assert sum(report.missing_counts.values()) == 0
    assert report.funnel_mismatches == 0
    assert report.conversions_without_visit == 0


def test_validation_catches_funnel_leakage_or_mismatch():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"]).head(100).copy()
    # Force an invalid row: conversion=1 but visit=0
    df.loc[0, "conversion"] = 1
    df.loc[0, "visit"] = 0
    df.loc[0, "spend"] = 50.0

    report = validate_hillstrom_dataframe(df, config)
    assert report.passed is False
    assert report.conversions_without_visit >= 1


def test_ingestion_pipeline_and_sql_queries(tmp_path):
    config = load_config("configs/config.yaml")
    db_path = tmp_path / "test_ci.db"
    db_uri = f"sqlite:///{db_path.as_posix()}"

    df = load_raw_data(config["paths"]["raw_data"])
    ingest_to_database(df, db_uri=db_uri, schema_path=config["database"]["schema_file"])

    with sqlite3.connect(db_path) as conn:
        cust_count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        out_count = conn.execute("SELECT COUNT(*) FROM campaign_outcomes").fetchone()[0]
        arm_count = conn.execute("SELECT COUNT(*) FROM treatment_arms").fetchone()[0]

        assert cust_count == 64000
        assert out_count == 64000
        assert arm_count == 3

        # Verify SQL analytical query (first query in customer_analysis.sql)
        with open(config["database"]["analysis_sql_file"], "r", encoding="utf-8") as f:
            sql_text = f.read()
        first_query = sql_text.split(";")[0]
        res = pd.read_sql_query(first_query, conn)
        assert len(res) == 3
        assert set(res["segment_name"]) == {"No E-Mail", "Mens E-Mail", "Womens E-Mail"}
