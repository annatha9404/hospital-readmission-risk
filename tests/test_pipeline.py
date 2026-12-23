"""Unit and data-integrity tests for the hospital readmission risk pipeline."""

from __future__ import annotations

import sqlite3

import numpy as np

from src.build_db import DB_PATH, EXCLUDED_DISCHARGE_IDS, load_sql_features, map_icd9_group
from src.models import evaluate_predictions, expected_calibration_error
from src.train_and_evaluate import ALL_FEATURES, prepare_patient_grouped_splits


def test_icd9_clinical_grouping() -> None:
    assert map_icd9_group("428") == "Circulatory"
    assert map_icd9_group("250.83") == "Diabetes"
    assert map_icd9_group("486") == "Respiratory"
    assert map_icd9_group("585") == "Genitourinary"
    assert map_icd9_group("V45") == "External_Supplementary"
    assert map_icd9_group("?") == "Missing"


def test_excluded_dispositions_removed_by_sql() -> None:
    df = load_sql_features(DB_PATH)
    assert len(df) > 95_000
    assert set(df["discharge_disposition_id"].unique()).isdisjoint(EXCLUDED_DISCHARGE_IDS)
    assert set(df["readmitted_30d"].unique()) == {0, 1}


def test_sql_window_history_has_zero_target_leakage() -> None:
    """Verify prior_readmit_30d_count strictly excludes the current encounter's outcome."""
    df = load_sql_features(DB_PATH)
    first_encounters = df[df["prior_encounter_count"] == 0]
    assert (first_encounters["prior_readmit_30d_count"] == 0).all()
    assert (first_encounters["prior_avg_los"] == 0.0).all()

    # Spot-check multi-encounter patient ordering against raw SQLite table
    multi = df.groupby("patient_nbr").filter(lambda g: len(g) >= 3)
    sample_pid = int(multi["patient_nbr"].iloc[0])
    sub = df[df["patient_nbr"] == sample_pid].sort_values("encounter_id")
    expected_prior_readmits = sub["readmitted_30d"].cumsum().shift(1, fill_value=0).to_numpy()
    np.testing.assert_array_equal(sub["prior_readmit_30d_count"].to_numpy(), expected_prior_readmits)


def test_patient_grouped_splits_have_no_patient_overlap() -> None:
    df = load_sql_features(DB_PATH)
    train_df, val_df, test_df = prepare_patient_grouped_splits(df, seed=42)
    train_p = set(train_df["patient_nbr"])
    val_p = set(val_df["patient_nbr"])
    test_p = set(test_df["patient_nbr"])
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_race_is_excluded_from_model_inputs() -> None:
    assert "race" not in ALL_FEATURES


def test_database_tables_exist() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    expected = {
        "patients",
        "encounters",
        "encounter_diagnoses",
        "encounter_medications",
        "dim_admission_type",
        "dim_discharge_disposition",
        "dim_admission_source",
    }
    assert expected.issubset(tables)


def test_metrics_helper_sanity() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.12, 0.2, 0.7, 0.8, 0.15, 0.25, 0.9, 0.95])
    metrics = evaluate_predictions(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["precision_at_10pct"] == 1.0
    assert 0.0 <= expected_calibration_error(y_true, y_prob) <= 1.0
