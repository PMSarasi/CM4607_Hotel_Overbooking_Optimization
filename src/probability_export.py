
"""
CM4607 Computational Intelligence Coursework
Stage 08E - Final Probability Verification and Optimizer Export

Purpose:
    Connect the frozen machine learning system to the hotel
    environment, Monte Carlo simulation and Genetic Algorithm.

No model training, calibration refitting or test-driven
model selection is performed.
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data/processed/feature_engineering"
TABLE_DIR = ROOT / "results/tables"
CALIBRATION_DIR = ROOT / "models/calibration"

BASE_CONFIG = (
    ROOT
    / "models/temporal_robustness/ml_robust_selection_config.json"
)

CAL_CONFIG = CALIBRATION_DIR / "selected_calibration_config.json"

BASE_MODEL = (
    ROOT
    / "models/temporal_robustness"
    / "planned_departure__random_forest__alpha_1.00.joblib"
)

X_TEST = FEATURE_DIR / "X_test.csv"
META_TEST = FEATURE_DIR / "metadata_test.csv"
Y_TEST = FEATURE_DIR / "y_test.csv"

X_VALIDATION = FEATURE_DIR / "X_validation.csv"
META_VALIDATION = FEATURE_DIR / "metadata_validation.csv"

ASSIGNMENTS = FEATURE_DIR / "partition_assignments.csv"
ADR_TABLE = TABLE_DIR / "fe_training_adr_thresholds.csv"

TEST_PREDICTIONS = TABLE_DIR / "cal_test_predictions.csv"
SCORE_RANGE = TABLE_DIR / "cal_robust_score_range.csv"

EXPORT_PATH = ROOT / "data/processed/optimizer_reservations.csv"
CHECK_PATH = TABLE_DIR / "probability_export_checks.csv"
CONFIG_PATH = CALIBRATION_DIR / "probability_export_config.json"

EXPECTED_RECORDS = 4564
EXPECTED_FEATURES = 16
EXPECTED_ROOMS = {"A", "D", "F"}

TOLERANCE = 1e-10

CHECKS = []


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def file_hash(path):
    """Calculate SHA-256 without modifying the file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(name, condition, details=""):
    """Record validation results and stop on failure."""

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": str(details)
    })

    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    if not passed:
        raise AssertionError(f"{name}: {details}")


def maximum_difference(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)

    return float(np.max(np.abs(first - second)))


def positive_probability(estimator, features):
    """Extract the probability associated with class 1."""

    classes = np.asarray(estimator.classes_)

    check(
        "Estimator contains binary classes",
        set(classes.tolist()) == {0, 1}
    )

    positive_index = int(np.where(classes == 1)[0][0])

    return estimator.predict_proba(features)[:, positive_index]


def valid_probabilities(values):
    values = np.asarray(values, dtype=float)

    return (
        np.isfinite(values).all()
        and ((values >= 0) & (values <= 1)).all()
    )


# ============================================================
# 3. LOAD AND VERIFY FROZEN ARTIFACTS
# ============================================================

def load_artifacts():

    config = load_json(CAL_CONFIG)
    base_config = load_json(BASE_CONFIG)

    calibrator_path = ROOT / config["calibrator_path"]

    check(
        "Frozen calibration configuration",
        config["status"] == "frozen_before_test_evaluation"
    )

    check(
        "Selected calibration method is sigmoid",
        config["selected_method"] == "sigmoid"
    )

    check(
        "Selected base model preserved",
        config["base_model_candidate"]
        == base_config["selection"]["best_ml"]
    )

    check(
        "No test-driven method selection",
        config["test_performance_used_for_selection"] is False
    )

    check(
        "No base model refitting",
        config["base_model_refitted"] is False
    )

    check(
        "No calibration refitting after selection",
        config["refitted_after_selection"] is False
    )

    check(
        "Base model artifact exists",
        BASE_MODEL.is_file()
    )

    check(
        "Calibrator artifact exists",
        calibrator_path.is_file()
    )

    check(
        "Frozen base model SHA-256",
        file_hash(BASE_MODEL) == config["base_model_sha256"]
    )

    check(
        "Frozen calibrator SHA-256",
        file_hash(calibrator_path) == config["calibrator_sha256"]
    )

    base = joblib.load(BASE_MODEL)
    calibration = joblib.load(calibrator_path)

    check(
        "Base model candidate identity",
        base["candidate"] == config["base_model_candidate"]
    )

    check(
        "Calibrator method identity",
        calibration["method"] == "sigmoid"
    )

    check(
        "Calibrator linked to correct base model",
        calibration["base_model_candidate"] == base["candidate"]
        and calibration["base_model_sha256"]
        == config["base_model_sha256"]
    )

    check(
        "Feature configurations identical",
        base["features"]
        == calibration["features"]
        == config["features"]
        == base_config["features"]
    )

    check(
        "Expected selected feature count",
        len(config["features"]) == EXPECTED_FEATURES
    )

    check(
        "Selected model has no probability shrinkage",
        np.isclose(base["alpha"], 1.0)
    )

    check(
        "Sigmoid expects raw probability input",
        config["sigmoid_input"] == "raw_probability"
    )

    check(
        "Calibration fitting population preserved",
        calibration["fitting_partition"] == "validation"
        and calibration["fitting_records"] == 1823
        and calibration["fitting_records"]
        == config["fitting_records"]
    )

    check(
        "Calibration selection population preserved",
        calibration["selection_partition"] == "calibration"
        and calibration["selection_records"]
        == config["selection_records"]
    )

    check(
        "Probability clipping configuration consistent",
        np.isclose(
            calibration["epsilon"],
            config["probability_clipping_epsilon"]
        )
        and 0 < calibration["epsilon"] < 0.5
    )

    check(
        "Calibrator artifact not refitted",
        calibration["refitted_after_selection"] is False
    )

    check(
        "Historical prior configuration consistent",
        np.isclose(
            calibration["historical_prior"],
            config["historical_prior"]
        )
        and 0 <= config["historical_prior"] <= 1
    )

    return config, base, calibration, calibrator_path


# ============================================================
# 4. LOAD TEST RESERVATIONS
# ============================================================

def load_test_data(features):

    X = pd.read_csv(X_TEST)
    metadata = pd.read_csv(META_TEST)
    y = pd.read_csv(Y_TEST)

    check(
        "Expected test population size",
        len(X) == len(metadata) == len(y) == EXPECTED_RECORDS
    )

    check(
        "Unique reservation identifiers",
        metadata["record_id"].notna().all()
        and metadata["record_id"].is_unique
    )

    check(
        "All required model features available",
        set(features).issubset(X.columns)
    )

    check(
        "No missing selected predictors",
        X[features].notna().all().all()
    )

    numeric = X[features].select_dtypes(include="number")

    check(
        "Finite numerical predictors",
        np.isfinite(numeric.to_numpy()).all()
    )

    forbidden_features = {
        "record_id",
        "is_canceled",
        "actual_cancelled",
        "outcome_date",
        "reservation_status",
        "reservation_status_date",
        "assigned_room_type",
        "adr",
        "deposit_type",
        "booking_changes",
        "days_in_waiting_list"
    }

    check(
        "No prohibited model predictors",
        not set(features).intersection(forbidden_features)
    )

    check(
        "Room type alignment",
        X["reserved_room_type"].astype(str).equals(
            metadata["reserved_room_type"].astype(str)
        )
    )

    check(
        "Stay length alignment",
        np.array_equal(
            X["total_nights"].to_numpy(),
            metadata["total_nights"].to_numpy()
        )
    )

    check(
        "Target alignment for verification only",
        np.array_equal(
            y["is_canceled"].to_numpy(),
            metadata["is_canceled"].to_numpy()
        )
    )

    assignments = pd.read_csv(
        ASSIGNMENTS,
        usecols=["record_id", "partition"]
    )

    test_ids = set(
        assignments.loc[
            assignments["partition"] == "test",
            "record_id"
        ]
    )

    check(
        "Reservation IDs match test partition",
        set(metadata["record_id"]) == test_ids
    )

    check(
        "Supported room types",
        set(metadata["reserved_room_type"]) == EXPECTED_ROOMS
    )

    for column in [
        "estimated_booking_date",
        "arrival_date",
        "departure_date"
    ]:
        metadata[column] = pd.to_datetime(
            metadata[column],
            errors="raise"
        )

    check(
        "Valid reservation chronology",
        (
            metadata["estimated_booking_date"]
            <= metadata["arrival_date"]
        ).all()
        and (
            metadata["arrival_date"]
            < metadata["departure_date"]
        ).all()
    )

    calculated_stay = (
        metadata["departure_date"]
        - metadata["arrival_date"]
    ).dt.days

    calculated_lead = (
        metadata["arrival_date"]
        - metadata["estimated_booking_date"]
    ).dt.days

    check(
        "Stay duration matches dates",
        np.array_equal(
            calculated_stay.to_numpy(),
            X["total_nights"].to_numpy()
        )
    )

    check(
        "Lead time matches dates",
        np.array_equal(
            calculated_lead.to_numpy(),
            X["lead_time"].to_numpy()
        )
    )

    check(
        "Operational lead-time scope",
        X["lead_time"].between(0, 60).all()
    )

    check(
        "Operational stay-length scope",
        X["total_nights"].between(1, 14).all()
    )

    return X, metadata


# ============================================================
# 5. REPLAY FROZEN MODEL PREDICTIONS
# ============================================================

def replay_probabilities(X, config, base, calibration):

    features = config["features"]
    epsilon = float(calibration["epsilon"])

    raw = positive_probability(
        base["pipeline"],
        X[features]
    )

    raw = np.clip(raw, epsilon, 1 - epsilon)

    sigmoid = positive_probability(
        calibration["calibrator"],
        raw.reshape(-1, 1)
    )

    sigmoid = np.clip(sigmoid, epsilon, 1 - epsilon)

    historical = np.full(
        len(X),
        config["historical_prior"],
        dtype=float
    )

    check(
        "Valid raw cancellation probabilities",
        valid_probabilities(raw)
    )

    check(
        "Valid sigmoid cancellation probabilities",
        valid_probabilities(sigmoid)
    )

    check(
        "Valid historical probabilities",
        valid_probabilities(historical)
    )

    return {
        "raw": raw,
        "sigmoid": sigmoid,
        "historical_prior": historical
    }


# ============================================================
# 6. VERIFY AGAINST PREVIOUS TEST PREDICTIONS
# ============================================================

def verify_prediction_replay(metadata, probabilities):

    saved = pd.read_csv(TEST_PREDICTIONS)

    check(
        "Expected saved prediction count",
        len(saved) == EXPECTED_RECORDS * 3
    )

    check(
        "Saved predictions contain expected methods",
        set(saved["method"]) == set(probabilities)
    )

    check(
        "Unique saved reservation-method pairs",
        not saved.duplicated(
            ["record_id", "method"]
        ).any()
    )

    check(
        "Saved predictions belong to test partition",
        set(saved["partition"]) == {"test"}
    )

    replay_differences = {}

    for method, values in probabilities.items():

        subset = saved.loc[
            saved["method"] == method
        ].set_index("record_id")

        check(
            f"{method}: reservation population matches",
            set(subset.index) == set(metadata["record_id"])
        )

        subset = subset.loc[
            metadata["record_id"].tolist()
        ]

        check(
            f"{method}: historical label alignment",
            np.array_equal(
                subset["actual_cancelled"].to_numpy(),
                metadata["is_canceled"].to_numpy()
            )
        )

        difference = maximum_difference(
            values,
            subset["p_cancel"].to_numpy()
        )

        replay_differences[method] = difference

        check(
            f"{method}: cancellation probability replay",
            difference <= TOLERANCE,
            f"Maximum difference: {difference:.12g}"
        )

        show_difference = maximum_difference(
            1 - values,
            subset["p_show"].to_numpy()
        )

        check(
            f"{method}: show probability replay",
            show_difference <= TOLERANCE,
            f"Maximum difference: {show_difference:.12g}"
        )

    return replay_differences


# ============================================================
# 7. CALIBRATION EXTRAPOLATION AUDIT
# ============================================================

def audit_extrapolation(raw, config, base):

    validation = pd.read_csv(X_VALIDATION)
    validation_meta = pd.read_csv(META_VALIDATION)

    check(
        "Expected calibration fitting records",
        len(validation) == len(validation_meta)
        == config["fitting_records"]
    )

    validation_raw = positive_probability(
        base["pipeline"],
        validation[config["features"]]
    )

    epsilon = config["probability_clipping_epsilon"]

    validation_raw = np.clip(
        validation_raw,
        epsilon,
        1 - epsilon
    )

    fitting_min = float(validation_raw.min())
    fitting_max = float(validation_raw.max())

    score_range = pd.read_csv(SCORE_RANGE)

    test_range = score_range.loc[
        score_range["partition"] == "test"
    ]

    check(
        "Unique test score-range audit",
        len(test_range) == 1
    )

    test_range = test_range.iloc[0]

    check(
        "Calibration fitting range reproduced",
        np.isclose(
            fitting_min,
            test_range["fitting_min"],
            atol=TOLERANCE,
            rtol=0
        )
        and np.isclose(
            fitting_max,
            test_range["fitting_max"],
            atol=TOLERANCE,
            rtol=0
        )
    )

    below = raw < fitting_min - TOLERANCE
    above = raw > fitting_max + TOLERANCE

    outside = below | above

    check(
        "Extrapolation counts reproduced",
        int(below.sum()) == int(test_range["below"])
        and int(above.sum()) == int(test_range["above"])
    )

    print(
        "Reservations outside calibration fitting range:",
        int(outside.sum())
    )

    return outside, fitting_min, fitting_max


# ============================================================
# 8. CONSTRUCT OUTCOME-FREE OPTIMIZER DATA
# ============================================================

def construct_export(X, metadata, probabilities, extrapolation):

    export = pd.DataFrame({
        "record_id": metadata["record_id"],
        "estimated_booking_date":
            metadata["estimated_booking_date"],
        "arrival_date": metadata["arrival_date"],
        "departure_date": metadata["departure_date"],
        "reserved_room_type": metadata["reserved_room_type"],
        "lead_time": X["lead_time"].astype(int),
        "total_nights": X["total_nights"].astype(int),
        "total_guests": X["total_guests"].astype(int)
    })

    # Use fixed room-level representative prices derived from
    # the Stage 06 training population.
    #
    # Unlike per-reservation historical ADR, these simulated
    # rates do not depend on future realized booking prices.
    #
    # Values are verified against positive training ADRs below.

    room_rates = {
        "A": 88.50,
        "D": 114.30,
        "F": 171.00
    }

    training = pd.read_csv(
        FEATURE_DIR / "metadata_train.csv",
        usecols=["reserved_room_type", "adr"]
    )

    calculated_rates = (
        training.loc[training["adr"] > 0]
        .groupby("reserved_room_type")["adr"]
        .median()
        .to_dict()
    )

    check(
        "Representative rates match training medians",
        all(
            room in calculated_rates
            and np.isclose(
                rate,
                calculated_rates[room],
                atol=TOLERANCE,
                rtol=0
            )
            for room, rate in room_rates.items()
        )
    )

    export["simulated_nightly_rate"] = (
        export["reserved_room_type"].map(room_rates)
    )

    export["simulated_stay_revenue"] = (
        export["simulated_nightly_rate"]
        * export["total_nights"]
    )

    export["p_cancel"] = probabilities["sigmoid"]
    export["p_show"] = 1 - export["p_cancel"]

    export["p_cancel_raw"] = probabilities["raw"]
    export["p_show_raw"] = 1 - export["p_cancel_raw"]

    export["p_cancel_historical"] = (
        probabilities["historical_prior"]
    )

    export["p_show_historical"] = (
        1 - export["p_cancel_historical"]
    )

    export["calibration_extrapolation_flag"] = (
        extrapolation.astype(int)
    )

    # One explicit probability interpretation for all rows.

    export["probability_basis"] = (
        "estimated_booking_time_unconditional"
    )

    return export, room_rates


# ============================================================
# 9. FINAL OPTIMIZER INPUT VALIDATION
# ============================================================

def validate_export(export):

    allowed_columns = [
        "record_id",
        "estimated_booking_date",
        "arrival_date",
        "departure_date",
        "reserved_room_type",
        "lead_time",
        "total_nights",
        "total_guests",
        "simulated_nightly_rate",
        "simulated_stay_revenue",
        "p_cancel",
        "p_show",
        "p_cancel_raw",
        "p_show_raw",
        "p_cancel_historical",
        "p_show_historical",
        "calibration_extrapolation_flag",
        "probability_basis"
    ]

    check(
        "Explicit optimizer column allowlist",
        export.columns.tolist() == allowed_columns
    )

    check(
        "All test reservations exported",
        len(export) == EXPECTED_RECORDS
    )

    check(
        "Unique exported reservation IDs",
        export["record_id"].is_unique
    )

    check(
        "No missing optimizer inputs",
        export.notna().all().all()
    )

    check(
        "Finite numerical optimizer inputs",
        np.isfinite(
            export.select_dtypes(include="number").to_numpy()
        ).all()
    )

    forbidden = {
        "is_canceled",
        "actual_cancelled",
        "predicted_cancelled",
        "outcome_date",
        "reservation_status",
        "reservation_status_date",
        "assigned_room_type",
        "adr",
        "adjusted_adr",
        "representative_adr",
        "is_zero_rate_booking",
        "raw_stay_revenue_proxy",
        "adjusted_stay_revenue_proxy",
        "representative_stay_revenue_proxy"
    }

    check(
        "No outcome or realized price columns exported",
        not forbidden.intersection(export.columns)
    )

    probability_pairs = [
        ("p_cancel", "p_show"),
        ("p_cancel_raw", "p_show_raw"),
        ("p_cancel_historical", "p_show_historical")
    ]

    for cancel, show in probability_pairs:

        check(
            f"Valid probabilities: {cancel} and {show}",
            valid_probabilities(export[cancel])
            and valid_probabilities(export[show])
        )

        check(
            f"Complementary probabilities: {cancel}",
            np.allclose(
                export[cancel] + export[show],
                1.0,
                atol=TOLERANCE,
                rtol=0
            )
        )

    check(
        "Positive simulated nightly rates",
        (export["simulated_nightly_rate"] > 0).all()
    )

    check(
        "Valid simulated full-stay revenue",
        np.allclose(
            export["simulated_stay_revenue"],
            export["simulated_nightly_rate"]
            * export["total_nights"],
            atol=TOLERANCE,
            rtol=0
        )
    )

    check(
        "Valid extrapolation indicators",
        set(
            export["calibration_extrapolation_flag"]
        ).issubset({0, 1})
    )

    check(
        "Valid probability interpretation",
        set(export["probability_basis"])
        == {"estimated_booking_time_unconditional"}
    )


# ============================================================
# 10. SAVE FINAL EXPORT AND CONFIGURATION
# ============================================================

def save_outputs(
    export,
    config,
    room_rates,
    replay_differences,
    fitting_min,
    fitting_max,
    protected_hashes
):

    EXPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

    export = export.sort_values(
        ["estimated_booking_date", "record_id"]
    ).reset_index(drop=True)

    export.to_csv(
        EXPORT_PATH,
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.15g"
    )

    # Confirm that the serialized CSV preserves the inputs.

    reloaded = pd.read_csv(EXPORT_PATH)

    check(
        "Export CSV row count verified",
        len(reloaded) == len(export)
    )

    check(
        "Export CSV schema verified",
        reloaded.columns.tolist() == export.columns.tolist()
    )

    check(
        "Export CSV reservation order verified",
        reloaded["record_id"].equals(export["record_id"])
    )

    numeric_columns = export.select_dtypes(
        include="number"
    ).columns

    check(
        "Export CSV numerical precision preserved",
        np.allclose(
            reloaded[numeric_columns].to_numpy(),
            export[numeric_columns].to_numpy(),
            atol=TOLERANCE,
            rtol=0
        )
    )

    for path, original_hash in protected_hashes.items():

        check(
            f"Unchanged: {path.name}",
            file_hash(path) == original_hash
        )

    summary = {
        "stage": "08E",
        "status": "optimizer_probability_export_complete",
        "source_partition": "test",
        "records": int(len(export)),
        "selected_base_model": config["base_model_candidate"],
        "selected_calibration_method": "sigmoid",
        "base_model_sha256": config["base_model_sha256"],
        "calibrator_sha256": config["calibrator_sha256"],
        "features": config["features"],
        "primary_cancellation_probability": "p_cancel",
        "primary_show_probability": "p_show",
        "raw_sensitivity_probability": "p_cancel_raw",
        "historical_baseline_probability":
            "p_cancel_historical",
        "historical_prior": config["historical_prior"],
        "mean_predicted_cancellation": float(
            export["p_cancel"].mean()
        ),
        "mean_predicted_show": float(
            export["p_show"].mean()
        ),
        "room_types": sorted(EXPECTED_ROOMS),
        "room_counts": {
            str(room): int(count)
            for room, count in export[
                "reserved_room_type"
            ].value_counts().items()
        },
        "simulated_nightly_rates": room_rates,
        "revenue_policy":
            "Fixed room-specific positive training ADR medians",
        "revenue_formula":
            "simulated_nightly_rate * total_nights",
        "currency_assumption":
            "EUR for simulated hotel economics",
        "calibration_fitting_min": fitting_min,
        "calibration_fitting_max": fitting_max,
        "extrapolation_records": int(
            export["calibration_extrapolation_flag"].sum()
        ),
        "prediction_replay_max_differences":
            replay_differences,
        "export_path":
            EXPORT_PATH.relative_to(ROOT).as_posix(),
        "export_sha256": file_hash(EXPORT_PATH),
        "export_columns": export.columns.tolist(),
        "booking_date_min": str(
            export["estimated_booking_date"].min().date()
        ),
        "booking_date_max": str(
            export["estimated_booking_date"].max().date()
        ),
        "actual_outcomes_exported": False,
        "base_model_refitted": False,
        "calibrator_refitted": False,
        "test_used_for_model_selection": False,
        "validation_checks_passed": len(CHECKS),
        "limitations": [
            "Historical reservation candidates are not the "
            "complete market demand population.",

            "Booking and departure dates are reconstructed.",

            "Historical feature snapshots may differ from "
            "original booking-time information.",

            "Probabilities represent unconditional estimated "
            "booking-time cancellation risk.",

            "These probabilities must not be treated as "
            "conditional cancellation risk for reservations "
            "already active at a later decision date.",

            "Fixed representative room rates are simulated "
            "economic assumptions, not actual realized prices.",

            "Historical zero-rate and complimentary booking "
            "economics are not represented by the primary "
            "fixed-rate revenue assumption.",

            "Calibration extrapolation flags indicate limited "
            "support, not necessarily incorrect predictions.",

            "Probability uncertainty and dependence must be "
            "evaluated during Monte Carlo simulation.",

            "Earlier exploratory test-related exposure "
            "remains a methodological limitation."
        ]
    }

    CONFIG_PATH.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    return summary


# ============================================================
# 11. DISPLAY FINAL RESULTS
# ============================================================

def print_summary(export, summary):

    print("\n" + "=" * 68)
    print("STAGE 08E - FINAL PROBABILITY EXPORT")
    print("=" * 68)

    print("Exported reservations:", len(export))

    print(
        "Selected calibration:",
        summary["selected_calibration_method"]
    )

    print(
        "Mean cancellation probability:",
        f"{export['p_cancel'].mean():.4%}"
    )

    print(
        "Mean show probability:",
        f"{export['p_show'].mean():.4%}"
    )

    print(
        "Calibration extrapolation records:",
        summary["extrapolation_records"]
    )

    print("\nRoom-level export summary:")

    room_summary = export.groupby(
        "reserved_room_type"
    ).agg(
        reservations=("record_id", "count"),
        mean_p_cancel=("p_cancel", "mean"),
        mean_p_show=("p_show", "mean"),
        nightly_rate=("simulated_nightly_rate", "first"),
        mean_stay=("total_nights", "mean")
    )

    print(room_summary.round(4).to_string())

    print("\nPrediction replay differences:")

    for method, difference in summary[
        "prediction_replay_max_differences"
    ].items():

        print(f"  {method}: {difference:.12g}")

    print("\nGenerated files:")

    for path in [EXPORT_PATH, CHECK_PATH, CONFIG_PATH]:
        print(" -", path.relative_to(ROOT).as_posix())

    print("\nValidation checks passed:", len(CHECKS))
    print("Actual outcomes exported: No")
    print("Base model refitted: No")
    print("Calibrator refitted: No")
    print("Test-driven model selection: No")

    print("\nStage 08E completed successfully.")
    print("Optimizer inputs ready for Stage 09.")


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    CHECKS.clear()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("STAGE 08E - OPTIMIZER PROBABILITY EXPORT")
    print("=" * 68)

    try:

        config = load_json(CAL_CONFIG)
        calibrator_path = ROOT / config["calibrator_path"]

        protected_files = [
            BASE_CONFIG,
            CAL_CONFIG,
            BASE_MODEL,
            calibrator_path,
            X_TEST,
            META_TEST,
            Y_TEST,
            X_VALIDATION,
            META_VALIDATION,
            ASSIGNMENTS,
            TEST_PREDICTIONS,
            SCORE_RANGE,
            FEATURE_DIR / "metadata_train.csv"
        ]

        for path in protected_files:
            check(
                f"Required input exists: {path.name}",
                path.is_file()
            )

        protected_hashes = {
            path: file_hash(path)
            for path in protected_files
        }

        config, base, calibration, _ = load_artifacts()

        X, metadata = load_test_data(config["features"])

        probabilities = replay_probabilities(
            X,
            config,
            base,
            calibration
        )

        replay_differences = verify_prediction_replay(
            metadata,
            probabilities
        )

        extrapolation, fitting_min, fitting_max = (
            audit_extrapolation(
                probabilities["raw"],
                config,
                base
            )
        )

        export, room_rates = construct_export(
            X,
            metadata,
            probabilities,
            extrapolation
        )

        validate_export(export)

        summary = save_outputs(
            export,
            config,
            room_rates,
            replay_differences,
            fitting_min,
            fitting_max,
            protected_hashes
        )

        print_summary(export, summary)

    finally:

        pd.DataFrame(CHECKS).to_csv(
            CHECK_PATH,
            index=False
        )


if __name__ == "__main__":
    main()
