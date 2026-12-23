"""
CM4607 Computational Intelligence Coursework

Stage 07F - Final ML Implementation and Diagnostic Audit

Purpose:
    Verify temporal integrity, training population recovery,
    feature governance and model artifact availability.

This script does not retrain models or perform test evaluation.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data" / "processed"
    / "city_hotel_optimization_preparation.csv"
)

FEATURE_DIR = (
    ROOT / "data" / "processed" / "feature_engineering"
)

TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "models"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_START = pd.Timestamp("2015-07-01")
VALIDATION_START = pd.Timestamp("2016-07-01")

MAX_LEAD = 60
MAX_STAY = 14
MATURITY_GAP = MAX_LEAD + MAX_STAY

ROOM_TYPES = ["A", "D", "F"]
TARGET = "is_canceled"

CHECKS = []


# ============================================================
# 2. Utility functions
# ============================================================

def file_hash(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha.update(block)

    return sha.hexdigest()


def check(name, condition, details=""):

    passed = bool(condition)

    CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": str(details)
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] "
        f"{name}: {details}"
    )


def save_table(df, filename):

    path = TABLE_DIR / filename

    df.to_csv(path, index=False)

    print(f"[SAVED] {path.name}")


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"[SAVED FIGURE] {filename}")


# ============================================================
# 3. Load source data
# ============================================================

def load_source():

    df = pd.read_csv(
        SOURCE,
        low_memory=False
    )

    date_columns = [
        "estimated_booking_date",
        "arrival_date",
        "departure_date",
        "outcome_date"
    ]

    for column in date_columns:

        df[column] = pd.to_datetime(
            df[column],
            errors="raise"
        )

    check(
        "Unique reservation identifiers",
        df["record_id"].is_unique,
        len(df)
    )

    check(
        "Binary cancellation target",
        df[TARGET].isin([0, 1]).all()
    )

    check(
        "Outcome not before booking",
        (
            df["outcome_date"]
            >= df["estimated_booking_date"]
        ).all()
    )

    check(
        "Outcome not after reconstructed departure",
        (
            df["outcome_date"]
            <= df["departure_date"]
        ).all()
    )

    return df


# ============================================================
# 4. Reconstruct training populations
# ============================================================

def recover_training_populations(df):

    scope = (
        df["reserved_room_type"].isin(ROOM_TYPES)
        & df["lead_time"].between(0, MAX_LEAD)
        & df["total_nights"].between(1, MAX_STAY)
        & (
            df["estimated_booking_date"]
            >= TRAIN_START
        )
        & (
            df["estimated_booking_date"]
            < VALIDATION_START
        )
    )

    eligible = df.loc[scope].copy()

    fixed_cutoff = (
        VALIDATION_START
        - pd.Timedelta(days=MATURITY_GAP)
    )

    fixed = eligible.loc[
        eligible["estimated_booking_date"]
        < fixed_cutoff
    ].copy()

    recovered = eligible.loc[
        eligible["departure_date"]
        < VALIDATION_START
    ].copy()

    check(
        "Fixed-gap training count",
        len(fixed) == 12594,
        len(fixed)
    )

    check(
        "Recovered training count",
        len(recovered) == 14803,
        len(recovered)
    )

    check(
        "Original training is retained",
        set(fixed["record_id"]).issubset(
            set(recovered["record_id"])
        )
    )

    check(
        "Recovered outcomes available before validation",
        (
            recovered["outcome_date"]
            < VALIDATION_START
        ).all()
    )

    check(
        "Recovered planned departures before validation",
        (
            recovered["departure_date"]
            < VALIDATION_START
        ).all()
    )

    additional = recovered.loc[
        ~recovered["record_id"].isin(
            fixed["record_id"]
        )
    ].copy()

    rows = []

    for name, population in [
        ("fixed_gap", fixed),
        ("planned_departure", recovered),
        ("additional_records", additional)
    ]:

        rows.append({
            "population": name,
            "records": len(population),
            "cancelled": int(population[TARGET].sum()),
            "cancellation_rate": population[TARGET].mean(),
            "mean_lead_time": population["lead_time"].mean(),
            "median_lead_time": population["lead_time"].median(),
            "mean_stay": population["total_nights"].mean(),
            "latest_booking": population[
                "estimated_booking_date"
            ].max(),
            "latest_departure": population[
                "departure_date"
            ].max(),
            "latest_outcome": population[
                "outcome_date"
            ].max()
        })

    summary = pd.DataFrame(rows)

    save_table(
        summary,
        "ml_final_audit_training_population.csv"
    )

    print("\nTRAINING POPULATION SUMMARY")
    print(summary.to_string(index=False))

    print(
        "\nAdditional training reservations:",
        len(additional)
    )

    print(
        "Training population increase:",
        f"{100 * len(additional) / len(fixed):.2f}%"
    )

    return fixed, recovered, additional


# ============================================================
# 5. Verify original training and validation features
# ============================================================

def audit_feature_files():

    forbidden = {
        "is_canceled",
        "reservation_status",
        "reservation_status_date",
        "outcome_date",
        "assigned_room_type",
        "booking_changes",
        "deposit_type",
        "days_in_waiting_list",
        "adr",
        "adjusted_adr",
        "representative_adr",
        "record_id",
        "raw_stay_revenue_proxy",
        "adjusted_stay_revenue_proxy",
        "representative_stay_revenue_proxy"
    }

    rows = []
    feature_columns = {}

    for partition in ["train", "validation"]:

        x_path = FEATURE_DIR / f"X_{partition}.csv"
        y_path = FEATURE_DIR / f"y_{partition}.csv"

        check(
            f"{partition} feature file exists",
            x_path.exists()
        )

        check(
            f"{partition} target file exists",
            y_path.exists()
        )

        if not x_path.exists() or not y_path.exists():
            continue

        X = pd.read_csv(x_path)
        y = pd.read_csv(y_path)

        feature_columns[partition] = list(X.columns)

        overlap = forbidden.intersection(X.columns)

        check(
            f"{partition} feature-target alignment by length",
            len(X) == len(y),
            f"X={len(X)}, y={len(y)}"
        )

        check(
            f"{partition} forbidden features absent",
            not overlap,
            sorted(overlap)
        )

        check(
            f"{partition} missing predictors",
            X.isna().sum().sum() == 0,
            int(X.isna().sum().sum())
        )

        numeric = X.select_dtypes(include=np.number)

        check(
            f"{partition} finite numerical predictors",
            np.isfinite(numeric.to_numpy()).all()
        )

        for column in X.columns:

            rows.append({
                "partition": partition,
                "feature": column,
                "dtype": str(X[column].dtype),
                "missing_values": int(
                    X[column].isna().sum()
                ),
                "unique_values": X[column].nunique(),
                "forbidden_feature": column in forbidden
            })

    if len(feature_columns) == 2:

        check(
            "Training-validation feature consistency",
            feature_columns["train"]
            == feature_columns["validation"]
        )

    save_table(
        pd.DataFrame(rows),
        "ml_final_audit_feature_integrity.csv"
    )


# ============================================================
# 6. Monthly temporal distribution analysis
# ============================================================

def temporal_distribution_analysis(recovered):

    df = recovered.copy()

    df["booking_month"] = (
        df["estimated_booking_date"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        df.groupby("booking_month")
        .agg(
            records=("record_id", "count"),
            cancelled=(TARGET, "sum"),
            cancellation_rate=(TARGET, "mean"),
            mean_lead_time=("lead_time", "mean"),
            median_lead_time=("lead_time", "median"),
            mean_stay=("total_nights", "mean")
        )
        .reset_index()
    )

    save_table(
        monthly,
        "ml_final_audit_monthly_distribution.csv"
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        monthly["booking_month"],
        monthly["cancellation_rate"] * 100,
        marker="o",
        linewidth=2,
        label="Monthly cancellation rate"
    )

    plt.axhline(
        recovered[TARGET].mean() * 100,
        linestyle="--",
        color="gray",
        label="Overall recovered training rate"
    )

    plt.xlabel("Estimated booking month")
    plt.ylabel("Cancellation rate (%)")
    plt.title("Temporal Variation in Cancellation Behaviour")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.25)
    plt.legend()

    save_figure(
        "ml_final_audit_01_monthly_cancellation.png"
    )

    return monthly


# ============================================================
# 7. Population distribution comparison
# ============================================================

def population_distribution_analysis(fixed, recovered):

    categorical_features = [
        "reserved_room_type",
        "market_segment",
        "distribution_channel",
        "customer_type",
        "meal"
    ]

    rows = []

    for feature in categorical_features:

        for name, population in [
            ("fixed_gap", fixed),
            ("planned_departure", recovered)
        ]:

            grouped = (
                population.groupby(
                    feature,
                    dropna=False
                )[TARGET]
                .agg(["size", "sum", "mean"])
                .reset_index()
            )

            for _, row in grouped.iterrows():

                rows.append({
                    "population": name,
                    "feature": feature,
                    "category": row[feature],
                    "records": int(row["size"]),
                    "population_share": (
                        row["size"] / len(population)
                    ),
                    "cancelled": int(row["sum"]),
                    "cancellation_rate": row["mean"]
                })

    distribution = pd.DataFrame(rows)

    save_table(
        distribution,
        "ml_final_audit_population_distribution.csv"
    )

    plt.figure(figsize=(10, 6))

    plt.hist(
        fixed["lead_time"],
        bins=np.arange(0, 66, 5),
        density=True,
        alpha=0.6,
        label="Fixed-gap training"
    )

    plt.hist(
        recovered["lead_time"],
        bins=np.arange(0, 66, 5),
        density=True,
        alpha=0.6,
        label="Recovered training"
    )

    plt.xlabel("Lead time (days)")
    plt.ylabel("Density")
    plt.title("Lead-Time Distribution After Population Recovery")
    plt.legend()
    plt.grid(alpha=0.2)

    save_figure(
        "ml_final_audit_02_lead_time_distribution.png"
    )


# ============================================================
# 8. Training recovery visualization
# ============================================================

def plot_population_recovery(fixed, recovered):

    additional = len(recovered) - len(fixed)

    plt.figure(figsize=(8, 6))

    bars = plt.bar(
        ["Fixed-gap", "Planned-departure"],
        [len(fixed), len(recovered)],
        color=["steelblue", "seagreen"]
    )

    plt.bar_label(
        bars,
        padding=4,
        fontsize=12
    )

    plt.ylim(0, len(recovered) * 1.15)
    plt.ylabel("Training reservations")

    plt.title(
        f"Training Population Recovery\n"
        f"{additional:,} Additional Reservations"
    )

    save_figure(
        "ml_final_audit_03_population_recovery.png"
    )


# ============================================================
# 9. Model artifact inventory
# ============================================================

def audit_model_artifacts():

    rows = []

    extensions = {
        ".joblib",
        ".pkl",
        ".pickle",
        ".json",
        ".cbm"
    }

    if MODEL_DIR.exists():

        for path in sorted(MODEL_DIR.rglob("*")):

            if (
                path.is_file()
                and path.suffix.lower() in extensions
            ):

                rows.append({
                    "artifact": str(
                        path.relative_to(ROOT)
                    ),
                    "extension": path.suffix,
                    "size_bytes": path.stat().st_size,
                    "sha256": file_hash(path)
                })

    inventory = pd.DataFrame(
        rows,
        columns=[
            "artifact",
            "extension",
            "size_bytes",
            "sha256"
        ]
    )

    save_table(
        inventory,
        "ml_final_audit_model_artifacts.csv"
    )

    print("\nMODEL ARTIFACT INVENTORY")
    print(inventory.to_string(index=False))

    check(
        "Model artifacts available",
        len(inventory) > 0,
        len(inventory)
    )

    if not inventory.empty:

        check(
            "Model artifacts are non-empty",
            (inventory["size_bytes"] > 0).all()
        )


# ============================================================
# 10. Stage 07E output discovery
# ============================================================

def discover_temporal_outputs():

    rows = []

    for path in sorted(TABLE_DIR.glob("*.csv")):

        name = path.name.lower()

        if (
            name.startswith("ml_robust_")
            or name.startswith("ml_selection_")
            or "temporal" in name
            or "robustness" in name
            or "shrinkage" in name
            or "shortlist" in name
        ) and "final_audit" not in name:

            df = pd.read_csv(path)

            rows.append({
                "filename": path.name,
                "records": len(df),
                "columns": len(df.columns),
                "column_names": " | ".join(df.columns)
            })

    inventory = pd.DataFrame(
        rows,
        columns=[
            "filename",
            "records",
            "columns",
            "column_names"
        ]
    )

    save_table(
        inventory,
        "ml_final_audit_temporal_output_inventory.csv"
    )

    print("\nTEMPORAL OUTPUT INVENTORY")
    print(inventory.to_string(index=False))


# ============================================================
# 11. Main execution
# ============================================================

def main():

    print("=" * 70)
    print("STAGE 07F - FINAL ML DIAGNOSTIC AUDIT")
    print("=" * 70)

    initial_hash = file_hash(SOURCE)

    df = load_source()

    fixed, recovered, additional = (
        recover_training_populations(df)
    )

    audit_feature_files()

    temporal_distribution_analysis(recovered)

    population_distribution_analysis(
        fixed,
        recovered
    )

    plot_population_recovery(
        fixed,
        recovered
    )

    audit_model_artifacts()

    discover_temporal_outputs()

    final_hash = file_hash(SOURCE)

    check(
        "Source dataset unchanged",
        initial_hash == final_hash
    )

    checks = pd.DataFrame(CHECKS)

    save_table(
        checks,
        "ml_final_audit_validation_checks.csv"
    )

    passed = int(
        (checks["status"] == "PASS").sum()
    )

    failed = int(
        (checks["status"] == "FAIL").sum()
    )

    summary = {
        "stage": "07F",
        "fixed_gap_training_records": len(fixed),
        "recovered_training_records": len(recovered),
        "additional_training_records": len(additional),
        "training_population_increase_percent": (
            100 * len(additional) / len(fixed)
        ),
        "fixed_gap_cancellation_rate": float(
            fixed[TARGET].mean()
        ),
        "recovered_cancellation_rate": float(
            recovered[TARGET].mean()
        ),
        "validation_checks": len(checks),
        "passed_checks": passed,
        "failed_checks": failed,
        "source_dataset_unchanged": (
            initial_hash == final_hash
        ),
        "model_retraining_performed": False,
        "calibration_performed": False,
        "test_evaluation_performed": False,
        "source_sha256": final_hash
    }

    summary_path = (
        TABLE_DIR / "ml_final_audit_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("FINAL AUDIT SUMMARY")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    if failed > 0:

        raise RuntimeError(
            "Audit checks failed. "
            "Review the validation checks CSV."
        )

    print("\nAll implemented audit checks passed.")
    print("No model retraining performed.")
    print("No calibration or test evaluation performed.")
    print("Source dataset has not been modified.")

    print("=" * 70)
    print("STAGE 07F INITIAL AUDIT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()