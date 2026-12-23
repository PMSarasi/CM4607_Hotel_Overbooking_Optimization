
"""
CM4607 Computational Intelligence Coursework

Stage 08A - Probability Calibration Input Preparation
and Verification

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Objectives:
1. Load and verify the frozen Random Forest model.
2. Validate development dataset compatibility.
3. Verify reservation and target alignment.
4. Check chronological separation and outcome maturity.
5. Generate uncalibrated cancellation probabilities.
6. Replay previously verified validation predictions.
7. Preserve all original input files.

No base model training, calibration fitting or reserved
test evaluation is performed in this stage.
"""

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score,
)


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = (
    ROOT / "data" / "processed" / "feature_engineering"
)

MODEL_DIR = ROOT / "models" / "temporal_robustness"

TABLE_DIR = ROOT / "results" / "tables"

OUTPUT_DIR = (
    ROOT / "data" / "processed" / "probability_calibration"
)

CONFIG_PATH = (
    MODEL_DIR / "ml_robust_selection_config.json"
)

ARTIFACT_INVENTORY = (
    TABLE_DIR / "ml_robust_model_artifacts.csv"
)

PREVIOUS_PREDICTIONS = (
    TABLE_DIR / "ml_robust_validation_predictions.csv"
)

EXPECTED_CANDIDATE = (
    "planned_departure__random_forest__alpha_1.00"
)

EXPECTED_COUNTS = {
    "validation": 1823,
    "calibration": 2254,
}

EXPECTED_CANCELLED = {
    "validation": 527,
    "calibration": 889,
}

EXPECTED_FEATURE_COUNT = 16

TARGET = "is_canceled"

CHECKS = []

FORBIDDEN_FEATURES = {
    "is_canceled",
    "actual_cancelled",
    "reservation_status",
    "reservation_status_date",
    "outcome_date",
    "assigned_room_type",
    "booking_changes",
    "days_in_waiting_list",
    "deposit_type",
    "adr",
    "record_id",
    "p_cancel",
    "p_show",
}


# =========================================================
# 2. GENERAL UTILITIES
# =========================================================

def file_hash(path):
    """Calculate SHA-256 without modifying the file."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def check(name, condition, details=""):
    """Record a verification result and stop on failure."""

    passed = bool(condition)

    status = "PASS" if passed else "FAIL"

    CHECKS.append({
        "check": name,
        "status": status,
        "details": str(details),
    })

    print(f"[{status}] {name}")

    if details:
        print(f"       {details}")

    if not passed:
        raise AssertionError(
            f"{name}: {details}"
        )


def save_table(frame, filename):
    """Save a Stage 08 audit table."""

    path = TABLE_DIR / filename

    frame.to_csv(path, index=False)

    print(f"[SAVED] {path.name}")


# =========================================================
# 3. PROTECTED INPUT FILES
# =========================================================

def protected_input_paths(model_path):
    """Identify inputs that must remain unchanged."""

    paths = [
        CONFIG_PATH,
        model_path,
        ARTIFACT_INVENTORY,
        PREVIOUS_PREDICTIONS,
        FEATURE_DIR / "feature_configuration.json",
        FEATURE_DIR / "partition_assignments.csv",
        ROOT / "data" / "processed"
        / "city_hotel_optimization_preparation.csv",
    ]

    for partition in ["validation", "calibration"]:
        paths.extend([
            FEATURE_DIR / f"X_{partition}.csv",
            FEATURE_DIR / f"y_{partition}.csv",
            FEATURE_DIR / f"metadata_{partition}.csv",
        ])

    return paths


# =========================================================
# 4. LOAD FROZEN MODEL
# =========================================================

def load_frozen_model():

    with open(
        CONFIG_PATH, "r", encoding="utf-8"
    ) as file:
        config = json.load(file)

    candidate = config["selection"]["best_ml"]

    check(
        "Frozen candidate matches Stage 07 selection",
        candidate == EXPECTED_CANDIDATE,
        candidate,
    )

    features = config["features"]

    check(
        "Expected number of model predictors",
        len(features) == EXPECTED_FEATURE_COUNT,
        len(features),
    )

    check(
        "Model predictors are unique",
        len(features) == len(set(features)),
    )

    check(
        "No forbidden predictors",
        not set(features).intersection(
            FORBIDDEN_FEATURES
        ),
    )

    model_path = MODEL_DIR / f"{candidate}.joblib"

    check(
        "Frozen model artifact exists",
        model_path.is_file(),
        model_path.name,
    )

    # Verify artifact hash before deserialization.
    inventory = pd.read_csv(ARTIFACT_INVENTORY)

    selected = inventory.loc[
        inventory["candidate"] == candidate
    ]

    check(
        "Unique frozen artifact inventory entry",
        len(selected) == 1,
    )

    actual_hash = file_hash(model_path)

    expected_hash = str(
        selected.iloc[0]["sha256"]
    )

    check(
        "Frozen model SHA-256 matches Stage 07",
        actual_hash == expected_hash,
        actual_hash,
    )

    # Load only our locally generated trusted artifact.
    artifact = joblib.load(model_path)

    check(
        "Artifact candidate identity",
        artifact["candidate"] == candidate,
    )

    check(
        "Artifact feature order matches configuration",
        list(artifact["features"]) == features,
    )

    check(
        "Artifact uses Random Forest",
        artifact["model"] == "random_forest",
    )

    check(
        "Artifact uses planned-departure maturity",
        artifact["maturity_method"]
        == "planned_departure",
    )

    check(
        "Recovered training population preserved",
        int(artifact["training_records"]) == 14803,
        artifact["training_records"],
    )

    check(
        "Frozen shrinkage weight preserved",
        np.isclose(float(artifact["alpha"]), 1.0),
    )

    training_cutoff = pd.Timestamp(
        artifact["training_cutoff"]
    )

    check(
        "Frozen training cutoff preserved",
        training_cutoff
        == pd.Timestamp("2016-07-01"),
        training_cutoff,
    )

    pipeline = artifact["pipeline"]

    check(
        "Pipeline provides probability predictions",
        hasattr(pipeline, "predict_proba"),
    )

    classes = np.asarray(pipeline.classes_)

    check(
        "Binary class labels are correct",
        np.array_equal(classes, np.array([0, 1])),
        classes.tolist(),
    )

    model_parameters = (
        pipeline.named_steps["model"].get_params()
    )

    for name, expected in config[
        "model_parameters"
    ]["random_forest"].items():

        check(
            f"Frozen Random Forest parameter: {name}",
            model_parameters[name] == expected,
            model_parameters[name],
        )

    return config, artifact, model_path


# =========================================================
# 5. LOAD AND VERIFY DEVELOPMENT PARTITIONS
# =========================================================

def load_partition(partition, features):

    print("\n" + "=" * 65)
    print(f"VERIFYING {partition.upper()} PARTITION")
    print("=" * 65)

    X = pd.read_csv(
        FEATURE_DIR / f"X_{partition}.csv"
    )

    y_frame = pd.read_csv(
        FEATURE_DIR / f"y_{partition}.csv"
    )

    metadata = pd.read_csv(
        FEATURE_DIR / f"metadata_{partition}.csv"
    )

    check(
        f"{partition}: target column exists",
        TARGET in y_frame.columns,
    )

    y = y_frame[TARGET].to_numpy()

    check(
        f"{partition}: expected record count",
        len(X) == EXPECTED_COUNTS[partition],
        len(X),
    )

    check(
        f"{partition}: feature-target-metadata lengths",
        len(X) == len(y) == len(metadata),
    )

    check(
        f"{partition}: required model features exist",
        set(features).issubset(X.columns),
    )

    check(
        f"{partition}: no duplicate column names",
        X.columns.is_unique,
    )

    X_model = X.loc[:, features].copy()

    check(
        f"{partition}: exact model feature order",
        list(X_model.columns) == features,
    )

    check(
        f"{partition}: no missing model predictors",
        not X_model.isna().any().any(),
    )

    numeric = X_model.select_dtypes(
        include=[np.number]
    )

    check(
        f"{partition}: numeric predictors are finite",
        np.isfinite(numeric.to_numpy()).all(),
    )

    check(
        f"{partition}: binary cancellation targets",
        np.isin(y, [0, 1]).all(),
    )

    check(
        f"{partition}: expected cancellation count",
        int(y.sum())
        == EXPECTED_CANCELLED[partition],
        int(y.sum()),
    )

    check(
        f"{partition}: reservation IDs are unique",
        metadata["record_id"].is_unique,
    )

    check(
        f"{partition}: reservation IDs are present",
        metadata["record_id"].notna().all(),
    )

    check(
        f"{partition}: targets match metadata",
        np.array_equal(
            y, metadata[TARGET].to_numpy()
        ),
    )

    for column in [
        "estimated_booking_date",
        "arrival_date",
        "departure_date",
        "outcome_date",
    ]:
        metadata[column] = pd.to_datetime(
            metadata[column],
            errors="raise",
        )

        check(
            f"{partition}: valid {column}",
            metadata[column].notna().all(),
        )

    check(
        f"{partition}: chronological booking order",
        metadata[
            "estimated_booking_date"
        ].is_monotonic_increasing,
    )

    check(
        f"{partition}: booking before or on arrival",
        (
            metadata["estimated_booking_date"]
            <= metadata["arrival_date"]
        ).all(),
    )

    check(
        f"{partition}: positive stay duration",
        (
            metadata["departure_date"]
            > metadata["arrival_date"]
        ).all(),
    )

    check(
        f"{partition}: outcome after booking",
        (
            metadata["outcome_date"]
            >= metadata["estimated_booking_date"]
        ).all(),
    )

    check(
        f"{partition}: outcome available by departure",
        (
            metadata["outcome_date"]
            <= metadata["departure_date"]
        ).all(),
    )

    check(
        f"{partition}: room scope A, D and F",
        metadata["reserved_room_type"].isin(
            ["A", "D", "F"]
        ).all(),
    )

    check(
        f"{partition}: room metadata alignment",
        np.array_equal(
            X_model["reserved_room_type"].to_numpy(),
            metadata["reserved_room_type"].to_numpy(),
        ),
    )

    check(
        f"{partition}: stay metadata alignment",
        np.array_equal(
            X_model["total_nights"].to_numpy(),
            metadata["total_nights"].to_numpy(),
        ),
    )

    reconstructed_lead = (
        metadata["arrival_date"]
        - metadata["estimated_booking_date"]
    ).dt.days.to_numpy()

    reconstructed_stay = (
        metadata["departure_date"]
        - metadata["arrival_date"]
    ).dt.days.to_numpy()

    check(
        f"{partition}: reconstructed lead time alignment",
        np.array_equal(
            reconstructed_lead,
            X_model["lead_time"].to_numpy(),
        ),
    )

    check(
        f"{partition}: reconstructed stay alignment",
        np.array_equal(
            reconstructed_stay,
            X_model["total_nights"].to_numpy(),
        ),
    )

    check(
        f"{partition}: lead time within operational scope",
        X_model["lead_time"].between(0, 60).all(),
    )

    check(
        f"{partition}: stay within operational scope",
        X_model["total_nights"].between(1, 14).all(),
    )

    return {
        "X": X_model,
        "y": y.astype(int),
        "metadata": metadata,
    }


# =========================================================
# 6. VERIFY PARTITION SEPARATION
# =========================================================

def verify_temporal_separation(
    validation, calibration, artifact
):

    val = validation["metadata"]
    cal = calibration["metadata"]

    training_cutoff = pd.Timestamp(
        artifact["training_cutoff"]
    )

    check(
        "Validation begins after training cutoff",
        val["estimated_booking_date"].min()
        >= training_cutoff,
    )

    check(
        "Validation and calibration IDs are disjoint",
        set(val["record_id"]).isdisjoint(
            set(cal["record_id"])
        ),
    )

    check(
        "Validation precedes calibration",
        val["estimated_booking_date"].max()
        < cal["estimated_booking_date"].min(),
    )

    check(
        "Validation outcomes mature before calibration",
        val["outcome_date"].max()
        < cal["estimated_booking_date"].min(),
        val["outcome_date"].max(),
    )

    check(
        "Calibration outcomes mature before test cutoff",
        cal["outcome_date"].max()
        < pd.Timestamp("2017-03-01"),
        cal["outcome_date"].max(),
    )

    assignments = pd.read_csv(
        FEATURE_DIR / "partition_assignments.csv"
    )

    check(
        "Partition assignment IDs are unique",
        assignments["record_id"].is_unique,
    )

    for name, metadata in [
        ("validation", val),
        ("calibration", cal),
    ]:

        expected = assignments.loc[
            assignments["partition"] == name,
            "record_id",
        ]

        check(
            f"{name}: IDs match frozen partition assignment",
            set(expected) == set(metadata["record_id"]),
        )


# =========================================================
# 7. GENERATE RAW PROBABILITIES
# =========================================================

def generate_probabilities(
    partition, data, artifact
):

    pipeline = artifact["pipeline"]

    probabilities = pipeline.predict_proba(
        data["X"]
    )

    check(
        f"{partition}: probability matrix dimensions",
        probabilities.shape == (len(data["y"]), 2),
    )

    check(
        f"{partition}: probability matrix is finite",
        np.isfinite(probabilities).all(),
    )

    check(
        f"{partition}: probabilities within bounds",
        (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all(),
    )

    check(
        f"{partition}: class probabilities sum to one",
        np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-12,
            rtol=0,
        ),
    )

    alpha = float(artifact["alpha"])

    prior = float(artifact["historical_prior"])

    p_cancel = (
        alpha * probabilities[:, 1]
        + (1.0 - alpha) * prior
    )

    p_show = 1.0 - p_cancel

    check(
        f"{partition}: cancellation probabilities finite",
        np.isfinite(p_cancel).all(),
    )

    check(
        f"{partition}: cancellation probabilities bounded",
        ((p_cancel >= 0) & (p_cancel <= 1)).all(),
    )

    check(
        f"{partition}: show probabilities bounded",
        ((p_show >= 0) & (p_show <= 1)).all(),
    )

    check(
        f"{partition}: cancellation/show complement",
        np.allclose(
            p_cancel + p_show,
            1.0,
            atol=1e-12,
            rtol=0,
        ),
    )

    return pd.DataFrame({
        "record_id": data["metadata"]["record_id"],
        "partition": partition,
        "actual_cancelled": data["y"],
        "p_cancel_raw": p_cancel,
        "p_show_raw": p_show,
    })


# =========================================================
# 8. REPLAY PREVIOUS VALIDATION PREDICTIONS
# =========================================================

def verify_validation_replay(predictions):

    previous = pd.read_csv(PREVIOUS_PREDICTIONS)

    previous = previous.loc[
        previous["candidate"] == EXPECTED_CANDIDATE,
        ["record_id", "actual_cancelled", "p_cancel"],
    ].copy()

    check(
        "Previous validation prediction count",
        len(previous) == EXPECTED_COUNTS["validation"],
        len(previous),
    )

    check(
        "Previous validation prediction IDs unique",
        previous["record_id"].is_unique,
    )

    merged = predictions.merge(
        previous,
        on="record_id",
        how="inner",
        suffixes=("_current", "_previous"),
        validate="one_to_one",
    )

    check(
        "All validation predictions matched by ID",
        len(merged) == len(predictions),
    )

    check(
        "Validation replay target consistency",
        np.array_equal(
            merged["actual_cancelled_current"],
            merged["actual_cancelled_previous"],
        ),
    )

    differences = np.abs(
        merged["p_cancel_raw"]
        - merged["p_cancel"]
    )

    max_difference = float(differences.max())

    check(
        "Frozen validation predictions reproduced",
        max_difference <= 1e-10,
        f"Maximum difference: {max_difference:.12e}",
    )

    return pd.DataFrame([{
        "candidate": EXPECTED_CANDIDATE,
        "records": len(merged),
        "maximum_absolute_difference": max_difference,
        "mean_absolute_difference": float(
            differences.mean()
        ),
        "status": "PASS",
    }])


# =========================================================
# 9. RAW PROBABILITY METRICS
# =========================================================

def summarize_probabilities(predictions):

    y = predictions["actual_cancelled"].to_numpy()

    p = predictions["p_cancel_raw"].to_numpy()

    observed = float(y.mean())

    predicted = float(p.mean())

    return {
        "partition": predictions["partition"].iloc[0],
        "records": len(y),
        "cancelled": int(y.sum()),
        "observed_cancellation_rate": observed,
        "mean_predicted_probability": predicted,
        "calibration_bias": predicted - observed,
        "brier_score": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(
            y, p
        ),
        "minimum_probability": float(p.min()),
        "maximum_probability": float(p.max()),
        "probability_std": float(p.std()),
    }


# =========================================================
# 10. MAIN EXECUTION
# =========================================================

def main():

    CHECKS.clear()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("STAGE 08A - CALIBRATION INPUT VERIFICATION")
    print("=" * 70)

    try:

        model_path = (
            MODEL_DIR / f"{EXPECTED_CANDIDATE}.joblib"
        )

        protected = protected_input_paths(model_path)

        before_hashes = {}

        for path in protected:

            check(
                f"Required input exists: {path.name}",
                path.is_file(),
            )

            before_hashes[path] = file_hash(path)

        config, artifact, _ = load_frozen_model()

        validation = load_partition(
            "validation", config["features"]
        )

        calibration = load_partition(
            "calibration", config["features"]
        )

        verify_temporal_separation(
            validation,
            calibration,
            artifact,
        )

        validation_predictions = generate_probabilities(
            "validation",
            validation,
            artifact,
        )

        calibration_predictions = generate_probabilities(
            "calibration",
            calibration,
            artifact,
        )

        replay = verify_validation_replay(
            validation_predictions
        )

        summary = pd.DataFrame([
            summarize_probabilities(
                validation_predictions
            ),
            summarize_probabilities(
                calibration_predictions
            ),
        ])

        population_summary = []

        for name, data in [
            ("validation", validation),
            ("calibration", calibration),
        ]:

            metadata = data["metadata"]

            population_summary.append({
                "partition": name,
                "records": len(metadata),
                "cancelled": int(data["y"].sum()),
                "cancellation_rate": float(
                    data["y"].mean()
                ),
                "booking_start": metadata[
                    "estimated_booking_date"
                ].min(),
                "booking_end": metadata[
                    "estimated_booking_date"
                ].max(),
                "latest_outcome": metadata[
                    "outcome_date"
                ].max(),
            })

        integrity_rows = []

        for path, original_hash in before_hashes.items():

            final_hash = file_hash(path)

            unchanged = original_hash == final_hash

            check(
                f"Protected input unchanged: {path.name}",
                unchanged,
            )

            integrity_rows.append({
                "file": str(path.relative_to(ROOT)),
                "sha256_before": original_hash,
                "sha256_after": final_hash,
                "unchanged": unchanged,
            })

        # Development-only predictions contain labels.
        # They must not be used as optimizer input files.

        validation_predictions.to_csv(
            OUTPUT_DIR
            / "validation_raw_predictions.csv",
            index=False,
        )

        calibration_predictions.to_csv(
            OUTPUT_DIR
            / "calibration_raw_predictions.csv",
            index=False,
        )

        save_table(
            summary,
            "cal_input_raw_probability_metrics.csv",
        )

        save_table(
            pd.DataFrame(population_summary),
            "cal_input_population_summary.csv",
        )

        save_table(
            replay,
            "cal_input_validation_replay.csv",
        )

        save_table(
            pd.DataFrame(integrity_rows),
            "cal_input_integrity.csv",
        )

        protocol = {
            "stage": "08A",
            "status": "input_verification_complete",
            "candidate": EXPECTED_CANDIDATE,
            "features": config["features"],
            "training_records": 14803,
            "base_model_sha256": before_hashes[
                model_path
            ],
            "candidate_methods": [
                "raw",
                "sigmoid",
                "isotonic",
            ],
            "calibrator_fitting_partition": "validation",
            "method_selection_partition": "calibration",
            "final_evaluation_partition": "test",
            "selection_metric": "brier_score",
            "tie_break_metric": "log_loss",
            "tie_break_preference": [
                "raw",
                "sigmoid",
                "isotonic",
            ],
            "metric_tolerance": 1e-12,
            "refit_after_selection": False,
            "base_model_refitted": False,
            "calibrator_fitted": False,
            "test_partition_loaded": False,
            "limitations": [
                "Validation was previously used during "
                "model development.",
                "Calibration and later test populations "
                "may exhibit temporal distribution shift.",
                "Earlier exploratory analyses inspected "
                "historical test-related information.",
                "Historical features may differ from "
                "original booking-time snapshots.",
                "Development predictions contain actual "
                "outcomes and are not optimizer inputs.",
            ],
        }

        protocol_path = (
            OUTPUT_DIR / "calibration_protocol.json"
        )

        with open(
            protocol_path, "w", encoding="utf-8"
        ) as file:
            json.dump(protocol, file, indent=4)

        print("\n" + "=" * 70)
        print("RAW PROBABILITY METRICS")
        print("=" * 70)

        print(summary.round(6).to_string(index=False))

        print("\n" + "=" * 70)
        print("STAGE 08A COMPLETED SUCCESSFULLY")
        print("=" * 70)

        print("Base model refitted: NO")
        print("Calibration fitted: NO")
        print("Reserved test dataset loaded: NO")
        print("Protected input files modified: NO")

        print(f"Outputs: {OUTPUT_DIR}")

    finally:

        checks_frame = pd.DataFrame(CHECKS)

        save_table(
            checks_frame,
            "cal_input_validation_checks.csv",
        )

        passed = sum(
            row["status"] == "PASS"
            for row in CHECKS
        )

        failed = sum(
            row["status"] == "FAIL"
            for row in CHECKS
        )

        print("\n" + "=" * 70)
        print("VERIFICATION SUMMARY")
        print("=" * 70)

        print(f"Total checks: {len(CHECKS)}")
        print(f"Passed: {passed}")
        print(f"Failed: {failed}")




# =========================================================
# STAGE 08B - PROBABILITY CALIBRATION AND METHOD SELECTION
# =========================================================

import argparse

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


FIGURE_DIR = ROOT / "results" / "figures"

CALIBRATION_MODEL_DIR = ROOT / "models" / "calibration"

PROTOCOL_PATH = (
    OUTPUT_DIR / "calibration_protocol.json"
)

METHODS = ["raw", "sigmoid", "isotonic"]

EPSILON = 1e-6

METRIC_TOLERANCE = 1e-12


# =========================================================
# 11. LOAD AND VERIFY CALIBRATION PROTOCOL
# =========================================================

def load_calibration_protocol():

    with open(
        PROTOCOL_PATH, "r", encoding="utf-8"
    ) as file:
        protocol = json.load(file)

    check(
        "Stage 08A input verification completed",
        protocol["status"]
        == "input_verification_complete",
    )

    check(
        "Frozen model candidate preserved",
        protocol["candidate"]
        == EXPECTED_CANDIDATE,
    )

    check(
        "Candidate methods match frozen protocol",
        protocol["candidate_methods"] == METHODS,
    )

    check(
        "Calibrator fitting partition is validation",
        protocol["calibrator_fitting_partition"]
        == "validation",
    )

    check(
        "Method selection partition is calibration",
        protocol["method_selection_partition"]
        == "calibration",
    )

    check(
        "Final evaluation partition is reserved test",
        protocol["final_evaluation_partition"]
        == "test",
    )

    check(
        "Primary selection metric is Brier score",
        protocol["selection_metric"]
        == "brier_score",
    )

    check(
        "Secondary selection metric is log loss",
        protocol["tie_break_metric"]
        == "log_loss",
    )

    check(
        "Method preference preserved",
        protocol["tie_break_preference"] == METHODS,
    )

    check(
        "Metric tolerance preserved",
        float(protocol["metric_tolerance"])
        == METRIC_TOLERANCE,
    )

    check(
        "No refitting after selection",
        protocol["refit_after_selection"] is False,
    )

    check(
        "Base model has not been refitted",
        protocol["base_model_refitted"] is False,
    )

    check(
        "Stage 08A did not fit calibrators",
        protocol["calibrator_fitted"] is False,
    )

    check(
        "Stage 08A did not load reserved test",
        protocol["test_partition_loaded"] is False,
    )

    model_path = (
        MODEL_DIR / f"{EXPECTED_CANDIDATE}.joblib"
    )

    check(
        "Base model hash matches calibration protocol",
        file_hash(model_path)
        == protocol["base_model_sha256"],
    )

    return protocol


# =========================================================
# 12. LOAD DEVELOPMENT PREDICTIONS
# =========================================================

def load_raw_predictions(partition):

    path = (
        OUTPUT_DIR
        / f"{partition}_raw_predictions.csv"
    )

    frame = pd.read_csv(path)

    required = {
        "record_id",
        "partition",
        "actual_cancelled",
        "p_cancel_raw",
        "p_show_raw",
    }

    check(
        f"{partition}: required prediction columns",
        required.issubset(frame.columns),
    )

    check(
        f"{partition}: expected prediction count",
        len(frame) == EXPECTED_COUNTS[partition],
        len(frame),
    )

    check(
        f"{partition}: no missing prediction values",
        not frame[list(required)].isna().any().any(),
    )

    check(
        f"{partition}: unique reservation IDs",
        frame["record_id"].is_unique,
    )

    check(
        f"{partition}: correct partition identity",
        frame["partition"].eq(partition).all(),
    )

    y = frame["actual_cancelled"].to_numpy()

    p = frame["p_cancel_raw"].to_numpy()

    q = frame["p_show_raw"].to_numpy()

    check(
        f"{partition}: binary outcomes",
        np.isin(y, [0, 1]).all(),
    )

    check(
        f"{partition}: cancellation count preserved",
        int(y.sum()) == EXPECTED_CANCELLED[partition],
    )

    check(
        f"{partition}: finite probabilities",
        np.isfinite(p).all()
        and np.isfinite(q).all(),
    )

    check(
        f"{partition}: probability bounds",
        ((p >= 0) & (p <= 1)).all()
        and ((q >= 0) & (q <= 1)).all(),
    )

    check(
        f"{partition}: complementary probabilities",
        np.allclose(
            p + q, 1.0,
            atol=1e-12,
            rtol=0,
        ),
    )

    # Verify prediction labels and IDs against metadata.
    metadata = pd.read_csv(
        FEATURE_DIR / f"metadata_{partition}.csv"
    )

    check(
        f"{partition}: metadata IDs unique",
        metadata["record_id"].is_unique,
    )

    check(
        f"{partition}: prediction and metadata ID sets",
        set(frame["record_id"])
        == set(metadata["record_id"]),
    )

    aligned = frame.merge(
        metadata[["record_id", TARGET]],
        on="record_id",
        how="inner",
        validate="one_to_one",
    )

    check(
        f"{partition}: labels match original metadata",
        np.array_equal(
            aligned["actual_cancelled"],
            aligned[TARGET],
        ),
    )

    return frame


# =========================================================
# 13. VERIFY RAW METRIC REPRODUCIBILITY
# =========================================================

def verify_raw_metrics(validation, calibration):

    previous = pd.read_csv(
        TABLE_DIR
        / "cal_input_raw_probability_metrics.csv"
    )

    for frame in [validation, calibration]:

        partition = frame["partition"].iloc[0]

        current = summarize_probabilities(frame)

        old = previous.loc[
            previous["partition"] == partition
        ]

        check(
            f"{partition}: unique previous metric row",
            len(old) == 1,
        )

        old = old.iloc[0]

        metrics = [
            "observed_cancellation_rate",
            "mean_predicted_probability",
            "calibration_bias",
            "brier_score",
            "log_loss",
            "roc_auc",
            "average_precision",
            "minimum_probability",
            "maximum_probability",
            "probability_std",
        ]

        for metric in metrics:

            difference = abs(
                float(current[metric])
                - float(old[metric])
            )

            check(
                f"{partition}: reproduce {metric}",
                difference <= 1e-10,
                f"Difference: {difference:.3e}",
            )


# =========================================================
# 14. FIT CANDIDATE CALIBRATORS
# =========================================================

def fit_candidate_calibrators(validation):

    p = validation["p_cancel_raw"].to_numpy()

    y = validation["actual_cancelled"].to_numpy()

    # Sigmoid calibration:
    # Logistic regression applied to raw RF probabilities.
    # A fixed weak regularization is used.
    # No hyperparameter tuning is performed.

    sigmoid = LogisticRegression(
        C=1000.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=42,
    )

    sigmoid.fit(
        p.reshape(-1, 1),
        y,
    )

    check(
        "Sigmoid calibration fitted successfully",
        hasattr(sigmoid, "coef_"),
    )

    check(
        "Sigmoid calibration coefficient is finite",
        np.isfinite(sigmoid.coef_).all(),
    )

    check(
        "Sigmoid calibration intercept is finite",
        np.isfinite(sigmoid.intercept_).all(),
    )

    check(
        "Sigmoid preserves increasing risk order",
        float(sigmoid.coef_[0, 0]) >= 0,
        float(sigmoid.coef_[0, 0]),
    )

    # Isotonic calibration:
    # Learn a non-decreasing probability mapping.
    # Values outside the fitted score range are clipped
    # to the nearest fitted boundary.

    isotonic = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        increasing=True,
        out_of_bounds="clip",
    )

    isotonic.fit(p, y)

    check(
        "Isotonic calibration fitted successfully",
        hasattr(isotonic, "X_thresholds_"),
    )

    check(
        "Isotonic thresholds are ordered",
        (
            np.diff(isotonic.X_thresholds_) > 0
        ).all(),
    )

    check(
        "Isotonic mapping is non-decreasing",
        (
            np.diff(isotonic.y_thresholds_)
            >= -1e-12
        ).all(),
    )

    return {
        "raw": None,
        "sigmoid": sigmoid,
        "isotonic": isotonic,
    }


# =========================================================
# 15. APPLY PROBABILITY TRANSFORMATIONS
# =========================================================

def apply_calibration(method, calibrator, probabilities):

    p = np.asarray(
        probabilities,
        dtype=float,
    )

    if method == "raw":

        transformed = p.copy()

    elif method == "sigmoid":

        transformed = calibrator.predict_proba(
            p.reshape(-1, 1)
        )[:, 1]

    elif method == "isotonic":

        transformed = calibrator.predict(p)

    else:

        raise ValueError(
            f"Unknown calibration method: {method}"
        )

    # Avoid exact zero/one probabilities for fitted
    # calibrators, particularly isotonic regression.
    # The raw RF probabilities remain unchanged.

    if method != "raw":

        transformed = np.clip(
            transformed,
            EPSILON,
            1.0 - EPSILON,
        )

    return transformed


def generate_candidate_predictions(
    frame, calibrators
):

    partition = frame["partition"].iloc[0]

    raw = frame["p_cancel_raw"].to_numpy()

    outputs = []

    for method in METHODS:

        p = apply_calibration(
            method,
            calibrators[method],
            raw,
        )

        q = 1.0 - p

        check(
            f"{partition}/{method}: prediction length",
            len(p) == len(frame),
        )

        check(
            f"{partition}/{method}: finite probabilities",
            np.isfinite(p).all(),
        )

        check(
            f"{partition}/{method}: probability bounds",
            ((p >= 0) & (p <= 1)).all(),
        )

        check(
            f"{partition}/{method}: complementary probabilities",
            np.allclose(
                p + q, 1.0,
                atol=1e-12,
                rtol=0,
            ),
        )

        # All transformations must preserve risk ordering.
        # Isotonic may introduce ties.

        order = np.argsort(raw)

        check(
            f"{partition}/{method}: non-decreasing mapping",
            (
                np.diff(p[order]) >= -1e-12
            ).all(),
        )

        if method == "raw":

            check(
                f"{partition}: raw probabilities unchanged",
                np.array_equal(p, raw),
            )

        outputs.append(
            pd.DataFrame({
                "record_id": frame["record_id"],
                "partition": partition,
                "method": method,
                "actual_cancelled":
                    frame["actual_cancelled"],
                "p_cancel_raw": raw,
                "p_cancel": p,
                "p_show": q,
            })
        )

    return pd.concat(
        outputs,
        ignore_index=True,
    )


# =========================================================
# 16. RELIABILITY BINS AND CALIBRATION ERROR
# =========================================================

def reliability_bins(y, p, n_bins=10):

    y = np.asarray(y)

    p = np.asarray(p)

    edges = np.linspace(
        0.0, 1.0, n_bins + 1
    )

    indices = np.searchsorted(
        edges,
        p,
        side="right",
    ) - 1

    indices = np.clip(
        indices, 0, n_bins - 1
    )

    rows = []

    for i in range(n_bins):

        mask = indices == i

        count = int(mask.sum())

        if count == 0:
            continue

        mean_p = float(p[mask].mean())

        observed = float(y[mask].mean())

        rows.append({
            "bin": i + 1,
            "lower_bound": float(edges[i]),
            "upper_bound": float(edges[i + 1]),
            "records": count,
            "mean_predicted_probability": mean_p,
            "observed_cancellation_rate": observed,
            "absolute_calibration_error":
                abs(mean_p - observed),
        })

    return pd.DataFrame(rows)


def expected_calibration_error(y, p):

    bins = reliability_bins(y, p)

    return float(
        (
            bins["records"]
            * bins["absolute_calibration_error"]
        ).sum() / len(y)
    )


# =========================================================
# 17. CALCULATE COMPARISON METRICS
# =========================================================

def calculate_calibration_metrics(frame, prior):

    y = frame["actual_cancelled"].to_numpy()

    p = frame["p_cancel"].to_numpy()

    binary_predictions = (p >= 0.5).astype(int)

    observed = float(y.mean())

    predicted = float(p.mean())

    brier = float(brier_score_loss(y, p))

    reference_brier = float(
        brier_score_loss(
            y,
            np.full(len(y), prior),
        )
    )

    return {
        "partition": frame["partition"].iloc[0],
        "method": frame["method"].iloc[0],
        "records": len(y),
        "cancelled": int(y.sum()),
        "observed_cancellation_rate": observed,
        "mean_predicted_probability": predicted,
        "calibration_bias": predicted - observed,
        "absolute_calibration_bias":
            abs(predicted - observed),
        "brier_score": brier,
        "log_loss": float(
            log_loss(y, p, labels=[0, 1])
        ),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(
            average_precision_score(y, p)
        ),
        "ece_10_bins":
            expected_calibration_error(y, p),
        "historical_prior": prior,
        "reference_brier": reference_brier,
        "brier_skill":
            1.0 - brier / reference_brier,
        "accuracy": accuracy_score(
            y, binary_predictions
        ),
        "precision": precision_score(
            y,
            binary_predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y,
            binary_predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y,
            binary_predictions,
            zero_division=0,
        ),
        "minimum_probability": float(p.min()),
        "maximum_probability": float(p.max()),
        "probability_std": float(p.std()),
    }


def evaluate_candidates(predictions, prior):

    rows = []

    for (_, _), frame in predictions.groupby(
        ["partition", "method"],
        sort=False,
    ):

        rows.append(
            calculate_calibration_metrics(
                frame, prior
            )
        )

    metrics = pd.DataFrame(rows)

    metrics["brier_improvement_over_raw"] = 0.0

    for partition in metrics["partition"].unique():

        mask = metrics["partition"] == partition

        raw_brier = float(
            metrics.loc[
                mask & metrics["method"].eq("raw"),
                "brier_score",
            ].iloc[0]
        )

        metrics.loc[
            mask,
            "brier_improvement_over_raw",
        ] = (
            raw_brier
            - metrics.loc[mask, "brier_score"]
        )

    return metrics


# =========================================================
# 18. SELECT METHOD USING CALIBRATION ONLY
# =========================================================

def select_calibration_method(metrics):

    comparison = metrics.loc[
        metrics["partition"] == "calibration"
    ].copy()

    check(
        "All three methods evaluated for selection",
        set(comparison["method"]) == set(METHODS)
        and len(comparison) == 3,
    )

    minimum_brier = float(
        comparison["brier_score"].min()
    )

    brier_tied = comparison.loc[
        comparison["brier_score"]
        <= minimum_brier + METRIC_TOLERANCE
    ].copy()

    minimum_log_loss = float(
        brier_tied["log_loss"].min()
    )

    final_tied = brier_tied.loc[
        brier_tied["log_loss"]
        <= minimum_log_loss + METRIC_TOLERANCE
    ].copy()

    preference = {
        method: index
        for index, method in enumerate(METHODS)
    }

    final_tied["preference"] = (
        final_tied["method"].map(preference)
    )

    selected = final_tied.sort_values(
        "preference"
    ).iloc[0]["method"]

    comparison["selected"] = (
        comparison["method"] == selected
    )

    comparison["within_brier_tolerance"] = (
        comparison["brier_score"]
        <= minimum_brier + METRIC_TOLERANCE
    )

    comparison["selection_preference"] = (
        comparison["method"].map(preference)
    )

    comparison = comparison.sort_values(
        [
            "brier_score",
            "log_loss",
            "selection_preference",
        ]
    )

    check(
        "Exactly one calibration method selected",
        int(comparison["selected"].sum()) == 1,
        selected,
    )

    return selected, comparison


# =========================================================
# 19. GENERATE RELIABILITY AUDIT
# =========================================================

def build_reliability_audit(predictions):

    rows = []

    for (partition, method), frame in (
        predictions.groupby(
            ["partition", "method"],
            sort=False,
        )
    ):

        bins = reliability_bins(
            frame["actual_cancelled"].to_numpy(),
            frame["p_cancel"].to_numpy(),
        )

        check(
            f"{partition}/{method}: reliability bin counts",
            int(bins["records"].sum())
            == len(frame),
        )

        bins.insert(0, "method", method)

        bins.insert(0, "partition", partition)

        rows.append(bins)

    return pd.concat(
        rows,
        ignore_index=True,
    )


# =========================================================
# 20. GENERATE CALIBRATION FIGURES
# =========================================================

def save_calibration_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[SAVED] {path.name}")


def generate_calibration_figures(
    metrics,
    reliability,
    calibrators,
    predictions,
    selected,
):

    selection = metrics.loc[
        metrics["partition"] == "calibration"
    ].set_index("method").loc[METHODS]

    # Figure 1: Brier score comparison.

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        METHODS,
        selection["brier_score"],
    )

    ax.bar_label(
        bars,
        fmt="%.5f",
        padding=3,
    )

    ax.set_ylabel("Brier score (lower is better)")

    ax.set_title(
        f"Calibration Method Comparison\n"
        f"Selected method: {selected}"
    )

    ax.set_ylim(
        0,
        selection["brier_score"].max() * 1.18,
    )

    save_calibration_figure(
        fig,
        "cal_01_method_brier_comparison.png",
    )

    # Figure 2: Log loss comparison.

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        METHODS,
        selection["log_loss"],
    )

    ax.bar_label(
        bars,
        fmt="%.5f",
        padding=3,
    )

    ax.set_ylabel("Log loss (lower is better)")

    ax.set_title("Calibration Method Log Loss")

    ax.set_ylim(
        0,
        selection["log_loss"].max() * 1.18,
    )

    save_calibration_figure(
        fig,
        "cal_02_method_log_loss.png",
    )

    # Figure 3: Reliability diagram on selection data.

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    for method in METHODS:

        subset = reliability.loc[
            reliability["partition"].eq("calibration")
            & reliability["method"].eq(method)
        ]

        ax.plot(
            subset["mean_predicted_probability"],
            subset["observed_cancellation_rate"],
            marker="o",
            label=method,
        )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1)

    ax.set_xlabel("Mean predicted cancellation probability")

    ax.set_ylabel("Observed cancellation frequency")

    ax.set_title("Calibration Population Reliability")

    ax.legend()

    ax.grid(alpha=0.2)

    save_calibration_figure(
        fig,
        "cal_03_reliability_comparison.png",
    )

    # Figure 4: Learned probability transformations.

    fig, ax = plt.subplots(figsize=(7, 6))

    grid = np.linspace(0, 1, 500)

    for method in METHODS:

        transformed = apply_calibration(
            method,
            calibrators[method],
            grid,
        )

        ax.plot(
            grid,
            transformed,
            label=method,
        )

    validation_raw = predictions.loc[
        predictions["partition"].eq("validation")
        & predictions["method"].eq("raw"),
        "p_cancel_raw",
    ]

    ax.axvspan(
        validation_raw.min(),
        validation_raw.max(),
        alpha=0.1,
        label="Observed fitting score range",
    )

    ax.set_xlabel("Raw Random Forest probability")

    ax.set_ylabel("Transformed probability")

    ax.set_title("Learned Calibration Transformations")

    ax.legend()

    save_calibration_figure(
        fig,
        "cal_04_probability_transformations.png",
    )

    # Figure 5: Aggregate probability bias.

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        METHODS,
        selection["calibration_bias"] * 100,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
    )

    ax.axhline(0, linestyle="--")

    ax.set_ylabel(
        "Calibration bias (percentage points)"
    )

    ax.set_title(
        "Mean Predicted Minus Observed Cancellation Rate"
    )

    ax.margins(y=0.2)

    save_calibration_figure(
        fig,
        "cal_05_probability_bias.png",
    )

    # Figure 6: Probability distributions.

    fig, ax = plt.subplots(figsize=(9, 5))

    for method in METHODS:

        subset = predictions.loc[
            predictions["partition"].eq("calibration")
            & predictions["method"].eq(method)
        ]

        ax.hist(
            subset["p_cancel"],
            bins=np.linspace(0, 1, 21),
            histtype="step",
            linewidth=2,
            label=method,
        )

    ax.set_xlabel("Cancellation probability")

    ax.set_ylabel("Reservations")

    ax.set_title("Calibration Probability Distributions")

    ax.legend()

    save_calibration_figure(
        fig,
        "cal_06_probability_distributions.png",
    )


# =========================================================
# 21. SAVE AND VERIFY SELECTED CALIBRATOR
# =========================================================

def save_selected_calibrator(
    selected,
    calibrators,
    protocol,
    comparison,
    predictions,
    prior,
):

    selected_row = comparison.loc[
        comparison["method"] == selected
    ].iloc[0]

    artifact = {
        "method": selected,
        "calibrator": calibrators[selected],
        "base_model_candidate": EXPECTED_CANDIDATE,
        "base_model_sha256":
            protocol["base_model_sha256"],
        "features": protocol["features"],
        "fitting_partition": "validation",
        "selection_partition": "calibration",
        "fitting_records": (
            0 if selected == "raw"
            else EXPECTED_COUNTS["validation"]
        ),
        "selection_records":
            EXPECTED_COUNTS["calibration"],
        "epsilon": EPSILON,
        "historical_prior": prior,
        "refitted_after_selection": False,
        "status": "frozen_before_test_evaluation",
    }

    artifact_path = (
        CALIBRATION_MODEL_DIR
        / "selected_calibrator.joblib"
    )

    joblib.dump(artifact, artifact_path)

    artifact_hash = file_hash(artifact_path)

    # Verify serialization by replaying the selected
    # transformation on development predictions.

    loaded = joblib.load(artifact_path)

    check(
        "Serialized calibrator method preserved",
        loaded["method"] == selected,
    )

    check(
        "Serialized calibrator base model hash preserved",
        loaded["base_model_sha256"]
        == protocol["base_model_sha256"],
    )

    selected_predictions = predictions.loc[
        predictions["method"] == selected
    ].copy()

    replay = apply_calibration(
        loaded["method"],
        loaded["calibrator"],
        selected_predictions[
            "p_cancel_raw"
        ].to_numpy(),
    )

    difference = float(
        np.max(
            np.abs(
                replay
                - selected_predictions[
                    "p_cancel"
                ].to_numpy()
            )
        )
    )

    check(
        "Serialized calibration prediction replay",
        difference <= 1e-10,
        f"Maximum difference: {difference:.3e}",
    )

    config = {
        "stage": "08B",
        "status": "frozen_before_test_evaluation",
        "base_model_candidate": EXPECTED_CANDIDATE,
        "base_model_sha256":
            protocol["base_model_sha256"],
        "selected_method": selected,
        "features": protocol["features"],
        "calibrator_path": (
            artifact_path.relative_to(ROOT).as_posix()
        ),
        "calibrator_sha256": artifact_hash,
        "calibrator_fitting_partition": "validation",
        "method_selection_partition": "calibration",
        "final_evaluation_partition": "test",
        "fitting_records": artifact["fitting_records"],
        "selection_records":
            EXPECTED_COUNTS["calibration"],
        "selection_metric": "brier_score",
        "selection_brier": float(
            selected_row["brier_score"]
        ),
        "selection_log_loss": float(
            selected_row["log_loss"]
        ),
        "selection_ece": float(
            selected_row["ece_10_bins"]
        ),
        "selection_calibration_bias": float(
            selected_row["calibration_bias"]
        ),
        "historical_prior": prior,
        "probability_clipping_epsilon": EPSILON,
        "sigmoid_input": "raw_probability",
        "sigmoid_parameters": {
            "C": 1000.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "random_state": 42,
        },
        "isotonic_out_of_bounds": "clip",
        "base_model_refitted": False,
        "refitted_after_selection": False,
        "test_partition_loaded": False,
        "test_performance_used_for_selection": False,
        "artifact_replay_max_difference": difference,
        "limitations": protocol["limitations"] + [
            "Validation calibration metrics are "
            "in-sample for fitted transformations.",
            "Calibration method selection metrics "
            "are not final independent test results.",
            "Probability transformations may not "
            "generalize under temporal distribution shift.",
            "Isotonic calibration may introduce ties.",
            "Fitted probabilities are clipped to "
            "[1e-6, 1-1e-6].",
        ],
    }

    config_path = (
        CALIBRATION_MODEL_DIR
        / "selected_calibration_config.json"
    )

    with open(
        config_path, "w", encoding="utf-8"
    ) as file:
        json.dump(config, file, indent=4)

    print(f"[SAVED] {artifact_path.name}")

    print(f"[SAVED] {config_path.name}")

    return config


# =========================================================
# 22. STAGE 08B MAIN EXECUTION
# =========================================================

def run_stage_08b():

    CHECKS.clear()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    CALIBRATION_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("STAGE 08B - CALIBRATION METHOD SELECTION")
    print("=" * 70)

    try:

        model_path = (
            MODEL_DIR / f"{EXPECTED_CANDIDATE}.joblib"
        )

        protected = protected_input_paths(model_path)

        protected.extend([
            PROTOCOL_PATH,
            OUTPUT_DIR / "validation_raw_predictions.csv",
            OUTPUT_DIR / "calibration_raw_predictions.csv",
            TABLE_DIR
            / "cal_input_raw_probability_metrics.csv",
            TABLE_DIR
            / "cal_input_validation_checks.csv",
        ])

        before_hashes = {}

        for path in protected:

            check(
                f"Required protected input: {path.name}",
                path.is_file(),
            )

            before_hashes[path] = file_hash(path)

        protocol = load_calibration_protocol()

        validation = load_raw_predictions(
            "validation"
        )

        calibration = load_raw_predictions(
            "calibration"
        )

        check(
            "Fitting and selection populations disjoint",
            set(validation["record_id"]).isdisjoint(
                set(calibration["record_id"])
            ),
        )

        verify_raw_metrics(
            validation,
            calibration,
        )

        # Use the fixed-gap training cancellation prior
        # as the historical reference baseline.

        prior = 3254 / 12594

        check(
            "Historical reference prior is valid",
            0 < prior < 1,
            prior,
        )

        # Fit using validation predictions only.

        calibrators = fit_candidate_calibrators(
            validation
        )

        validation_predictions = (
            generate_candidate_predictions(
                validation,
                calibrators,
            )
        )

        calibration_predictions = (
            generate_candidate_predictions(
                calibration,
                calibrators,
            )
        )

        predictions = pd.concat(
            [
                validation_predictions,
                calibration_predictions,
            ],
            ignore_index=True,
        )

        expected_predictions = (
            len(validation) + len(calibration)
        ) * len(METHODS)

        check(
            "Expected total candidate predictions",
            len(predictions) == expected_predictions,
            len(predictions),
        )

        check(
            "Unique reservation-method predictions",
            not predictions.duplicated(
                ["record_id", "method"]
            ).any(),
        )

        metrics = evaluate_candidates(
            predictions,
            prior,
        )

        check(
            "Expected number of metric rows",
            len(metrics) == 6,
        )

        selected, comparison = (
            select_calibration_method(metrics)
        )

        reliability = build_reliability_audit(
            predictions
        )

        # Verify candidate metrics independently
        # using the direct Brier score formula.

        for (partition, method), frame in (
            predictions.groupby(
                ["partition", "method"],
                sort=False,
            )
        ):

            y = frame[
                "actual_cancelled"
            ].to_numpy()

            p = frame["p_cancel"].to_numpy()

            manual_brier = float(
                np.mean((p - y) ** 2)
            )

            reported_brier = float(
                metrics.loc[
                    metrics["partition"].eq(partition)
                    & metrics["method"].eq(method),
                    "brier_score",
                ].iloc[0]
            )

            check(
                f"{partition}/{method}: Brier verification",
                abs(manual_brier - reported_brier)
                <= 1e-12,
            )

        parameters = pd.DataFrame([
            {
                "method": "raw",
                "parameter": "transformation",
                "value": "identity",
            },
            {
                "method": "sigmoid",
                "parameter": "coefficient",
                "value": float(
                    calibrators["sigmoid"].coef_[0, 0]
                ),
            },
            {
                "method": "sigmoid",
                "parameter": "intercept",
                "value": float(
                    calibrators["sigmoid"].intercept_[0]
                ),
            },
            {
                "method": "isotonic",
                "parameter": "number_of_thresholds",
                "value": len(
                    calibrators["isotonic"].X_thresholds_
                ),
            },
        ])

        isotonic_mapping = pd.DataFrame({
            "raw_probability":
                calibrators["isotonic"].X_thresholds_,
            "fitted_probability":
                calibrators["isotonic"].y_thresholds_,
        })

        integrity_rows = []

        for path, before in before_hashes.items():

            after = file_hash(path)

            check(
                f"Protected input unchanged: {path.name}",
                before == after,
            )

            integrity_rows.append({
                "file": str(path.relative_to(ROOT)),
                "sha256_before": before,
                "sha256_after": after,
                "unchanged": before == after,
            })

        config = save_selected_calibrator(
            selected,
            calibrators,
            protocol,
            comparison,
            predictions,
            prior,
        )

        save_table(
            metrics,
            "cal_method_metrics.csv",
        )

        save_table(
            comparison,
            "cal_method_selection.csv",
        )

        save_table(
            predictions,
            "cal_method_predictions.csv",
        )

        save_table(
            reliability,
            "cal_method_reliability_bins.csv",
        )

        save_table(
            parameters,
            "cal_method_parameters.csv",
        )

        save_table(
            isotonic_mapping,
            "cal_method_isotonic_mapping.csv",
        )

        save_table(
            pd.DataFrame(integrity_rows),
            "cal_method_input_integrity.csv",
        )

        generate_calibration_figures(
            metrics,
            reliability,
            calibrators,
            predictions,
            selected,
        )

        print("\n" + "=" * 70)
        print("CALIBRATION METHOD COMPARISON")
        print("=" * 70)

        columns = [
            "method",
            "brier_score",
            "log_loss",
            "roc_auc",
            "ece_10_bins",
            "calibration_bias",
            "brier_improvement_over_raw",
            "selected",
        ]

        print(
            comparison[columns]
            .round(6)
            .to_string(index=False)
        )

        print("\n" + "=" * 70)
        print("FINAL CALIBRATION METHOD SELECTION")
        print("=" * 70)

        print(f"Selected method: {selected}")

        print(
            f"Selection Brier score: "
            f"{config['selection_brier']:.6f}"
        )

        print(
            f"Selection log loss: "
            f"{config['selection_log_loss']:.6f}"
        )

        print("Base model refitted: NO")

        print("Selected calibrator refitted: NO")

        print("Reserved test dataset loaded: NO")

        print("Test performance used for selection: NO")

        print("Protected input files modified: NO")

        print(
            "\nSTAGE 08B COMPLETED SUCCESSFULLY"
        )

    finally:

        save_table(
            pd.DataFrame(CHECKS),
            "cal_method_validation_checks.csv",
        )

        passed = sum(
            row["status"] == "PASS"
            for row in CHECKS
        )

        failed = sum(
            row["status"] == "FAIL"
            for row in CHECKS
        )

        print("\n" + "=" * 70)
        print("STAGE 08B VERIFICATION SUMMARY")
        print("=" * 70)

        print(f"Total checks: {len(CHECKS)}")

        print(f"Passed: {passed}")

        print(f"Failed: {failed}")





# =========================================================
# STAGE 08C - RESERVED TEST EVALUATION
# =========================================================

from sklearn.metrics import confusion_matrix


TEST_RECORDS = 4564
TEST_CANCELLED = 1255
TEST_METHODS = ["historical_prior", "raw", "sigmoid"]

SELECTED_CONFIG_PATH = (
    CALIBRATION_MODEL_DIR
    / "selected_calibration_config.json"
)


# =========================================================
# 23. LOAD FROZEN PREDICTION SYSTEM
# =========================================================

def load_frozen_prediction_system():

    with SELECTED_CONFIG_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        config = json.load(file)

    check(
        "Calibration method frozen before test",
        config["status"]
        == "frozen_before_test_evaluation",
    )

    check(
        "Selected sigmoid method preserved",
        config["selected_method"] == "sigmoid",
    )

    check(
        "Selected base model preserved",
        config["base_model_candidate"]
        == EXPECTED_CANDIDATE,
    )

    check(
        "Base model not refitted",
        config["base_model_refitted"] is False,
    )

    check(
        "Calibrator not refitted after selection",
        config["refitted_after_selection"] is False,
    )

    check(
        "Test performance not used for selection",
        config["test_performance_used_for_selection"]
        is False,
    )

    base_path = (
        MODEL_DIR
        / f"{EXPECTED_CANDIDATE}.joblib"
    )

    calibrator_path = (
        ROOT / config["calibrator_path"]
    )

    check(
        "Base model artifact exists",
        base_path.is_file(),
    )

    check(
        "Calibrator artifact exists",
        calibrator_path.is_file(),
    )

    check(
        "Frozen base model hash verified",
        file_hash(base_path)
        == config["base_model_sha256"],
    )

    check(
        "Frozen calibrator hash verified",
        file_hash(calibrator_path)
        == config["calibrator_sha256"],
    )

    base = joblib.load(base_path)

    calibration = joblib.load(calibrator_path)

    check(
        "Loaded base model candidate matches",
        base["candidate"] == EXPECTED_CANDIDATE,
    )

    check(
        "Loaded calibration method matches",
        calibration["method"] == "sigmoid",
    )

    check(
        "Calibrator linked to correct base model",
        calibration["base_model_sha256"]
        == config["base_model_sha256"],
    )

    check(
        "Feature schema preserved",
        list(base["features"])
        == list(config["features"])
        == list(calibration["features"]),
    )

    check(
        "Frozen Random Forest training population",
        int(base["training_records"]) == 14803,
    )

    check(
        "Frozen shrinkage weight preserved",
        float(base["alpha"]) == 1.0,
    )

    check(
        "Calibrator fitting population preserved",
        int(calibration["fitting_records"]) == 1823,
    )

    check(
        "Historical reference prior preserved",
        np.isclose(
            config["historical_prior"],
            3254 / 12594,
            atol=1e-12,
            rtol=0,
        ),
    )

    check(
        "Calibrator clipping parameter preserved",
        float(calibration["epsilon"]) == EPSILON,
    )

    return config, base, calibration


# =========================================================
# 24. LOAD RESERVED TEST POPULATION
# =========================================================

def load_reserved_test_population(features):

    X = pd.read_csv(
        FEATURE_DIR / "X_test.csv"
    )

    y_frame = pd.read_csv(
        FEATURE_DIR / "y_test.csv"
    )

    metadata = pd.read_csv(
        FEATURE_DIR / "metadata_test.csv"
    )

    check(
        "Expected reserved test population",
        len(X) == len(y_frame)
        == len(metadata) == TEST_RECORDS,
    )

    check(
        "Required target column available",
        TARGET in y_frame.columns,
    )

    check(
        "All frozen predictors available",
        set(features).issubset(X.columns),
    )

    check(
        "Unique reserved test reservation IDs",
        metadata["record_id"].is_unique,
    )

    check(
        "Reserved test IDs not missing",
        metadata["record_id"].notna().all(),
    )

    y = y_frame[TARGET].to_numpy()

    check(
        "Reserved test labels are binary",
        np.isin(y, [0, 1]).all(),
    )

    check(
        "Reserved test cancellation count",
        int(y.sum()) == TEST_CANCELLED,
    )

    check(
        "Test labels aligned with metadata",
        np.array_equal(
            y,
            metadata[TARGET].to_numpy(),
        ),
    )

    X = X.loc[:, features].copy()

    forbidden = {
        "record_id",
        "is_canceled",
        "actual_cancelled",
        "reservation_status",
        "reservation_status_date",
        "outcome_date",
        "assigned_room_type",
        "booking_changes",
        "deposit_type",
        "adr",
    }

    check(
        "No prohibited predictors",
        not forbidden.intersection(X.columns),
    )

    check(
        "Expected frozen predictor count",
        X.shape[1] == 16,
    )

    check(
        "No missing reserved test predictors",
        not X.isna().any().any(),
    )

    numeric = X.select_dtypes(
        include=[np.number]
    )

    check(
        "Finite numerical predictors",
        np.isfinite(
            numeric.to_numpy()
        ).all(),
    )

    date_columns = [
        "estimated_booking_date",
        "arrival_date",
        "departure_date",
        "outcome_date",
    ]

    for column in date_columns:

        metadata[column] = pd.to_datetime(
            metadata[column],
            errors="raise",
        )

        check(
            f"Valid test dates: {column}",
            metadata[column].notna().all(),
        )

    check(
        "Reserved test begins after development",
        metadata["estimated_booking_date"]
        .ge(pd.Timestamp("2017-03-01"))
        .all(),
    )

    check(
        "Reserved test booking coverage respected",
        metadata["estimated_booking_date"]
        .le(pd.Timestamp("2017-07-02"))
        .all(),
    )

    check(
        "Outcome occurs after or on booking date",
        metadata["outcome_date"]
        .ge(metadata["estimated_booking_date"])
        .all(),
    )

    check(
        "Outcome available by planned departure",
        metadata["outcome_date"]
        .le(metadata["departure_date"])
        .all(),
    )

    check(
        "Operational lead-time scope preserved",
        X["lead_time"].between(0, 60).all(),
    )

    check(
        "Operational stay-length scope preserved",
        X["total_nights"].between(1, 14).all(),
    )

    check(
        "Operational room types preserved",
        X["reserved_room_type"]
        .isin(["A", "D", "F"]).all(),
    )

    reconstructed_lead = (
        metadata["arrival_date"]
        - metadata["estimated_booking_date"]
    ).dt.days

    check(
        "Lead time matches reconstructed dates",
        np.array_equal(
            X["lead_time"].to_numpy(),
            reconstructed_lead.to_numpy(),
        ),
    )

    reconstructed_stay = (
        metadata["departure_date"]
        - metadata["arrival_date"]
    ).dt.days

    check(
        "Stay length matches reconstructed dates",
        np.array_equal(
            X["total_nights"].to_numpy(),
            reconstructed_stay.to_numpy(),
        ),
    )

    check(
        "Room types aligned with metadata",
        np.array_equal(
            X["reserved_room_type"].to_numpy(),
            metadata["reserved_room_type"].to_numpy(),
        ),
    )

    test_ids = set(metadata["record_id"])

    for partition in [
        "train",
        "validation",
        "calibration",
    ]:

        development = pd.read_csv(
            FEATURE_DIR
            / f"metadata_{partition}.csv",
            usecols=["record_id", "outcome_date"],
        )

        check(
            f"Test IDs disjoint from {partition}",
            test_ids.isdisjoint(
                set(development["record_id"])
            ),
        )

        latest_outcome = pd.to_datetime(
            development["outcome_date"]
        ).max()

        check(
            f"{partition} outcomes mature before test",
            latest_outcome
            < pd.Timestamp("2017-03-01"),
        )

    # Verify separation from recovered training
    # reservations used by the final Random Forest.

    source = pd.read_csv(
        ROOT
        / "data"
        / "processed"
        / "city_hotel_optimization_preparation.csv",
        usecols=[
            "record_id",
            "estimated_booking_date",
            "departure_date",
            "reserved_room_type",
            "lead_time",
            "total_nights",
        ],
        low_memory=False,
    )

    booking = pd.to_datetime(
        source["estimated_booking_date"]
    )

    departure = pd.to_datetime(
        source["departure_date"]
    )

    recovered = source.loc[
        booking.ge(pd.Timestamp("2015-07-01"))
        & booking.lt(pd.Timestamp("2016-07-01"))
        & departure.lt(pd.Timestamp("2016-07-01"))
        & source["lead_time"].between(0, 60)
        & source["total_nights"].between(1, 14)
        & source["reserved_room_type"]
        .isin(["A", "D", "F"])
    ]

    check(
        "Recovered training population reconstructed",
        len(recovered) == 14803,
    )

    check(
        "Test IDs disjoint from recovered training",
        test_ids.isdisjoint(
            set(recovered["record_id"])
        ),
    )

    return X, y, metadata


# =========================================================
# 25. GENERATE FROZEN TEST PREDICTIONS
# =========================================================

def generate_reserved_test_predictions(
    X, y, metadata, config, base, calibration
):

    pipeline = base["pipeline"]

    classes = np.asarray(pipeline.classes_)

    check(
        "Frozen model binary class ordering",
        set(classes.tolist()) == {0, 1},
    )

    positive_index = int(
        np.where(classes == 1)[0][0]
    )

    raw = pipeline.predict_proba(
        X
    )[:, positive_index]

    # Preserve the frozen Stage 07 probability rule.

    alpha = float(base["alpha"])

    raw = (
        alpha * raw
        + (1.0 - alpha)
        * float(base["historical_prior"])
    )

    sigmoid = apply_calibration(
        calibration["method"],
        calibration["calibrator"],
        raw,
    )

    historical = np.full(
        len(X),
        float(config["historical_prior"]),
    )

    candidates = {
        "historical_prior": historical,
        "raw": raw,
        "sigmoid": sigmoid,
    }

    outputs = []

    for method, p in candidates.items():

        p = np.asarray(p, dtype=float)

        q = 1.0 - p

        check(
            f"{method}: expected test predictions",
            len(p) == TEST_RECORDS,
        )

        check(
            f"{method}: finite probabilities",
            np.isfinite(p).all(),
        )

        check(
            f"{method}: valid probability bounds",
            ((p >= 0) & (p <= 1)).all(),
        )

        check(
            f"{method}: complementary probabilities",
            np.allclose(
                p + q,
                1.0,
                atol=1e-12,
                rtol=0,
            ),
        )

        outputs.append(
            pd.DataFrame({
                "record_id":
                    metadata["record_id"].to_numpy(),
                "partition": "test",
                "method": method,
                "actual_cancelled": y,
                "p_cancel_raw": raw,
                "p_cancel": p,
                "p_show": q,
                "predicted_cancelled":
                    (p >= 0.5).astype(int),
                "estimated_booking_date":
                    metadata[
                        "estimated_booking_date"
                    ].to_numpy(),
                "arrival_date":
                    metadata["arrival_date"].to_numpy(),
                "reserved_room_type":
                    metadata[
                        "reserved_room_type"
                    ].to_numpy(),
                "lead_time":
                    X["lead_time"].to_numpy(),
                "total_nights":
                    X["total_nights"].to_numpy(),
            })
        )

    predictions = pd.concat(
        outputs,
        ignore_index=True,
    )

    check(
        "Expected total test predictions",
        len(predictions)
        == TEST_RECORDS * len(TEST_METHODS),
    )

    check(
        "Unique test reservation-method combinations",
        not predictions.duplicated(
            ["record_id", "method"]
        ).any(),
    )

    order = np.argsort(raw)

    check(
        "Sigmoid preserves increasing risk order",
        (np.diff(sigmoid[order]) >= -1e-12).all(),
    )

    check(
        "No missing test prediction values",
        not predictions.isna().any().any(),
    )

    return predictions


# =========================================================
# 26. EVALUATE TEST PROBABILITY PERFORMANCE
# =========================================================

def evaluate_reserved_test(
    predictions, config
):

    prior = float(config["historical_prior"])

    metrics = evaluate_candidates(
        predictions,
        prior,
    )

    metrics["selected_final_method"] = (
        metrics["method"]
        == config["selected_method"]
    )

    check(
        "Three test methods evaluated",
        len(metrics) == 3,
    )

    check(
        "Previously selected method preserved",
        metrics.loc[
            metrics["selected_final_method"],
            "method",
        ].tolist() == ["sigmoid"],
    )

    check(
        "All reported test metrics are finite",
        np.isfinite(
            metrics.select_dtypes(
                include=[np.number]
            ).to_numpy()
        ).all(),
    )

    confusion_rows = []

    for method, frame in predictions.groupby(
        "method",
        sort=False,
    ):

        y = frame[
            "actual_cancelled"
        ].to_numpy()

        p = frame["p_cancel"].to_numpy()

        binary = (
            p >= 0.5
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            binary,
            labels=[0, 1],
        ).ravel()

        check(
            f"{method}: confusion matrix total",
            int(tn + fp + fn + tp)
            == TEST_RECORDS,
        )

        check(
            f"{method}: actual cancellation total",
            int(fn + tp) == TEST_CANCELLED,
        )

        row = metrics.loc[
            metrics["method"] == method
        ].iloc[0]

        manual_brier = np.mean(
            (p - y) ** 2
        )

        check(
            f"{method}: independent Brier verification",
            abs(
                manual_brier
                - row["brier_score"]
            ) <= 1e-12,
        )

        manual_accuracy = (
            tn + tp
        ) / len(y)

        check(
            f"{method}: accuracy verification",
            abs(
                manual_accuracy
                - row["accuracy"]
            ) <= 1e-12,
        )

        confusion_rows.append({
            "method": method,
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "threshold": 0.5,
            "specificity": (
                tn / (tn + fp)
                if tn + fp > 0 else 0.0
            ),
        })

    baseline = metrics.loc[
        metrics["method"] == "historical_prior"
    ].iloc[0]

    check(
        "Historical baseline Brier skill equals zero",
        abs(baseline["brier_skill"]) <= 1e-12,
    )

    check(
        "Historical baseline ROC-AUC equals 0.5",
        abs(baseline["roc_auc"] - 0.5)
        <= 1e-12,
    )

    reliability = build_reliability_audit(
        predictions
    )

    return (
        metrics,
        pd.DataFrame(confusion_rows),
        reliability,
    )


# =========================================================
# 27. BUILD TEMPORAL PERFORMANCE COMPARISON
# =========================================================

def build_temporal_probability_comparison(
    test_metrics
):

    development = pd.read_csv(
        TABLE_DIR / "cal_method_metrics.csv"
    )

    development = development.loc[
        development["method"]
        .isin(["raw", "sigmoid"])
    ].copy()

    test = test_metrics.loc[
        test_metrics["method"]
        .isin(["raw", "sigmoid"])
    ].copy()

    columns = [
        "partition",
        "method",
        "records",
        "cancelled",
        "observed_cancellation_rate",
        "mean_predicted_probability",
        "calibration_bias",
        "brier_score",
        "log_loss",
        "roc_auc",
        "average_precision",
        "ece_10_bins",
    ]

    combined = pd.concat(
        [
            development[columns],
            test[columns],
        ],
        ignore_index=True,
    )

    combined["evaluation_role"] = (
        combined["partition"].map({
            "validation":
                "calibrator_fitting_diagnostic",
            "calibration":
                "method_selection",
            "test":
                "reserved_evaluation",
        })
    )

    check(
        "Expected temporal comparison rows",
        len(combined) == 6,
    )

    return combined


# =========================================================
# 28. GENERATE RESERVED TEST FIGURES
# =========================================================

def generate_test_figures(
    metrics,
    confusion,
    reliability,
    temporal,
):

    ordered = metrics.set_index(
        "method"
    ).loc[TEST_METHODS]

    labels = [
        "Historical prior",
        "Raw RF",
        "RF + sigmoid",
    ]

    # Figure 7: Test Brier score comparison.

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        labels,
        ordered["brier_score"],
    )

    ax.bar_label(
        bars,
        fmt="%.5f",
        padding=3,
    )

    ax.set_ylabel(
        "Brier score (lower is better)"
    )

    ax.set_title(
        "Reserved Test Probability Performance"
    )

    ax.set_ylim(
        0,
        ordered["brier_score"].max() * 1.18,
    )

    save_calibration_figure(
        fig,
        "cal_07_test_brier_comparison.png",
    )

    # Figure 8: Test log loss.

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        labels,
        ordered["log_loss"],
    )

    ax.bar_label(
        bars,
        fmt="%.5f",
        padding=3,
    )

    ax.set_ylabel(
        "Log loss (lower is better)"
    )

    ax.set_title(
        "Reserved Test Log Loss"
    )

    ax.set_ylim(
        0,
        ordered["log_loss"].max() * 1.18,
    )

    save_calibration_figure(
        fig,
        "cal_08_test_log_loss.png",
    )

    # Figure 9: Test reliability diagram.

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    for method in TEST_METHODS:

        subset = reliability.loc[
            reliability["method"] == method
        ]

        ax.plot(
            subset["mean_predicted_probability"],
            subset["observed_cancellation_rate"],
            marker="o",
            label=method,
        )

        for _, row in subset.iterrows():

            ax.annotate(
                f"n={int(row['records'])}",
                (
                    row["mean_predicted_probability"],
                    row["observed_cancellation_rate"],
                ),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=7,
            )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1)

    ax.set_xlabel(
        "Mean predicted cancellation probability"
    )

    ax.set_ylabel(
        "Observed cancellation frequency"
    )

    ax.set_title(
        "Reserved Test Reliability with Bin Counts"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    save_calibration_figure(
        fig,
        "cal_09_test_reliability.png",
    )

    # Figure 10: Aggregate probability bias.

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        labels,
        ordered["calibration_bias"] * 100,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
    )

    ax.axhline(0, linestyle="--")

    ax.set_ylabel(
        "Calibration bias (percentage points)"
    )

    ax.set_title(
        "Reserved Test Probability Bias"
    )

    ax.margins(y=0.25)

    save_calibration_figure(
        fig,
        "cal_10_test_probability_bias.png",
    )

    # Figure 11: Selected model confusion matrix.

    selected = confusion.loc[
        confusion["method"] == "sigmoid"
    ].iloc[0]

    matrix = np.array([
        [
            selected["true_negative"],
            selected["false_positive"],
        ],
        [
            selected["false_negative"],
            selected["true_positive"],
        ],
    ], dtype=int)

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(
        matrix,
        cmap="Blues",
    )

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j]
                    > matrix.max() / 2
                    else "black"
                ),
                fontsize=12,
            )

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        ["Show", "Cancel"]
    )

    ax.set_yticklabels(
        ["Show", "Cancel"]
    )

    ax.set_xlabel("Predicted outcome")

    ax.set_ylabel("Actual outcome")

    ax.set_title(
        "Selected Model Confusion Matrix\n"
        "Fixed threshold = 0.5"
    )

    fig.colorbar(image, ax=ax)

    save_calibration_figure(
        fig,
        "cal_11_test_confusion_matrix.png",
    )

    # Figure 12: Temporal probability comparison.

    fig, ax = plt.subplots(figsize=(9, 5))

    partitions = [
        "validation",
        "calibration",
        "test",
    ]

    raw = temporal.loc[
        temporal["method"] == "raw"
    ].set_index("partition").loc[partitions]

    sigmoid = temporal.loc[
        temporal["method"] == "sigmoid"
    ].set_index("partition").loc[partitions]

    ax.plot(
        partitions,
        raw["observed_cancellation_rate"] * 100,
        marker="o",
        label="Observed cancellation rate",
    )

    ax.plot(
        partitions,
        raw["mean_predicted_probability"] * 100,
        marker="s",
        label="Raw Random Forest",
    )

    ax.plot(
        partitions,
        sigmoid["mean_predicted_probability"] * 100,
        marker="^",
        label="Sigmoid calibration",
    )

    ax.set_ylabel(
        "Cancellation probability (%)"
    )

    ax.set_title(
        "Temporal Cancellation Probability Comparison"
    )

    ax.legend()

    ax.grid(alpha=0.2)

    save_calibration_figure(
        fig,
        "cal_12_temporal_probability_comparison.png",
    )


# =========================================================
# 29. STAGE 08C MAIN EXECUTION
# =========================================================

def run_stage_08c():

    CHECKS.clear()

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 70)
    print("STAGE 08C - RESERVED TEST EVALUATION")
    print("=" * 70)

    try:

        base_path = (
            MODEL_DIR
            / f"{EXPECTED_CANDIDATE}.joblib"
        )

        protected = protected_input_paths(
            base_path
        )

        protected.extend([
            SELECTED_CONFIG_PATH,
            CALIBRATION_MODEL_DIR
            / "selected_calibrator.joblib",
            FEATURE_DIR / "X_test.csv",
            FEATURE_DIR / "y_test.csv",
            FEATURE_DIR / "metadata_test.csv",
            FEATURE_DIR / "metadata_train.csv",
            FEATURE_DIR / "metadata_validation.csv",
            FEATURE_DIR / "metadata_calibration.csv",
            ROOT / "data" / "processed"
            / "city_hotel_optimization_preparation.csv",
            TABLE_DIR / "cal_method_metrics.csv",
            TABLE_DIR / "cal_method_selection.csv",
            TABLE_DIR / "cal_method_predictions.csv",
        ])

        protected = list(
            dict.fromkeys(protected)
        )

        before_hashes = {}

        for path in protected:

            check(
                f"Required protected file: {path.name}",
                path.is_file(),
            )

            before_hashes[path] = file_hash(path)

        config, base, calibration = (
            load_frozen_prediction_system()
        )

        X, y, metadata = (
            load_reserved_test_population(
                config["features"]
            )
        )

        predictions = (
            generate_reserved_test_predictions(
                X,
                y,
                metadata,
                config,
                base,
                calibration,
            )
        )

        metrics, confusion, reliability = (
            evaluate_reserved_test(
                predictions,
                config,
            )
        )

        temporal = (
            build_temporal_probability_comparison(
                metrics
            )
        )

        integrity_rows = []

        for path, before in before_hashes.items():

            after = file_hash(path)

            check(
                f"Protected file unchanged: {path.name}",
                before == after,
            )

            integrity_rows.append({
                "file":
                    path.relative_to(ROOT).as_posix(),
                "sha256_before": before,
                "sha256_after": after,
                "unchanged": before == after,
            })

        save_table(
            predictions,
            "cal_test_predictions.csv",
        )

        save_table(
            metrics,
            "cal_test_metrics.csv",
        )

        save_table(
            confusion,
            "cal_test_confusion_matrices.csv",
        )

        save_table(
            reliability,
            "cal_test_reliability_bins.csv",
        )

        save_table(
            temporal,
            "cal_test_temporal_comparison.csv",
        )

        save_table(
            pd.DataFrame(integrity_rows),
            "cal_test_input_integrity.csv",
        )

        generate_test_figures(
            metrics,
            confusion,
            reliability,
            temporal,
        )

        selected = metrics.loc[
            metrics["method"] == "sigmoid"
        ].iloc[0]

        raw = metrics.loc[
            metrics["method"] == "raw"
        ].iloc[0]

        baseline = metrics.loc[
            metrics["method"] == "historical_prior"
        ].iloc[0]

        summary = {
            "stage": "08C",
            "status": "reserved_test_evaluation_complete",
            "selected_method":
                config["selected_method"],
            "test_records": len(y),
            "test_cancelled": int(y.sum()),
            "test_non_cancelled":
                int(len(y) - y.sum()),
            "observed_cancellation_rate":
                float(y.mean()),
            "selected_brier":
                float(selected["brier_score"]),
            "raw_brier":
                float(raw["brier_score"]),
            "baseline_brier":
                float(baseline["brier_score"]),
            "selected_brier_skill":
                float(selected["brier_skill"]),
            "selected_log_loss":
                float(selected["log_loss"]),
            "selected_roc_auc":
                float(selected["roc_auc"]),
            "selected_ece":
                float(selected["ece_10_bins"]),
            "selected_calibration_bias":
                float(selected["calibration_bias"]),
            "brier_improvement_over_raw":
                float(
                    raw["brier_score"]
                    - selected["brier_score"]
                ),
            "base_model_sha256":
                config["base_model_sha256"],
            "calibrator_sha256":
                config["calibrator_sha256"],
            "selection_config_sha256":
                file_hash(SELECTED_CONFIG_PATH),
            "base_model_refitted": False,
            "calibrator_refitted": False,
            "test_partition_loaded": True,
            "test_performance_used_for_selection": False,
            "selected_method_changed": False,
            "classification_threshold": 0.5,
            "optimizer_export_created": False,
            "limitations": config["limitations"] + [
                "Reserved test performance is reported "
                "without changing the frozen method.",
                "Earlier exploratory work inspected "
                "test-related historical information.",
                "Reliability estimates may be uncertain "
                "in sparse probability bins.",
                "Probability uncertainty will be examined "
                "in Stage 08D and optimization experiments.",
            ],
        }

        summary_path = (
            TABLE_DIR / "cal_test_evaluation_summary.json"
        )

        with summary_path.open(
            "w", encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
            )

        print(
            f"[SAVED] {summary_path.name}"
        )

        print("\n" + "=" * 70)
        print("RESERVED TEST PERFORMANCE")
        print("=" * 70)

        display_columns = [
            "method",
            "brier_score",
            "brier_skill",
            "log_loss",
            "roc_auc",
            "average_precision",
            "ece_10_bins",
            "calibration_bias",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
        ]

        print(
            metrics[display_columns]
            .round(6)
            .to_string(index=False)
        )

        print("\n" + "=" * 70)
        print("TEST POPULATION SUMMARY")
        print("=" * 70)

        print(f"Reservations: {len(y)}")

        print(f"Cancelled: {int(y.sum())}")

        print(
            f"Non-cancelled: "
            f"{len(y) - int(y.sum())}"
        )

        print(
            f"Observed cancellation rate: "
            f"{y.mean():.4%}"
        )

        print(
            f"Selected method: "
            f"{config['selected_method']}"
        )

        print("Base model refitted: NO")

        print("Calibrator refitted: NO")

        print("Selected method changed: NO")

        print("Test used for model selection: NO")

        print("Protected inputs modified: NO")

        print("Optimizer export created: NO")

        print(
            "\nSTAGE 08C COMPLETED SUCCESSFULLY"
        )

    finally:

        save_table(
            pd.DataFrame(CHECKS),
            "cal_test_validation_checks.csv",
        )

        passed = sum(
            row["status"] == "PASS"
            for row in CHECKS
        )

        failed = sum(
            row["status"] == "FAIL"
            for row in CHECKS
        )

        print("\n" + "=" * 70)
        print("STAGE 08C VERIFICATION SUMMARY")
        print("=" * 70)

        print(f"Total checks: {len(CHECKS)}")

        print(f"Passed: {passed}")

        print(f"Failed: {failed}")


# =========================================================
# 30. COMMAND-LINE EXECUTION ENTRY POINT
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "CM4607 probability calibration workflow"
        )
    )

    parser.add_argument(
        "--stage",
        choices=["08a", "08b", "08c"],
        default="08a",
        help="Select calibration development substage",
    )

    args = parser.parse_args()

    if args.stage == "08a":

        main()

    elif args.stage == "08b":

        run_stage_08b()

    elif args.stage == "08c":

        run_stage_08c()
