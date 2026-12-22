
"""
CM4607 - Computational Intelligence

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Stage 05: Data Cleaning and Preprocessing

Purpose:
    1. Validate the original dataset.
    2. Select City Hotel reservations.
    3. Investigate and flag data quality issues.
    4. Apply justified missing-value treatments.
    5. Derive operational date and duration attributes.
    6. Establish separate ML and optimization eligibility.
    7. Save reproducible intermediate datasets.
    8. Generate preprocessing audit reports.

The original dataset is not modified.
"""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "hotel_bookings.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

PRIMARY_HOTEL = "City Hotel"
TARGET_COLUMN = "is_canceled"

OPTIMIZATION_ROOM_TYPES = ["A", "D", "F"]

MONTH_MAPPING = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

REQUIRED_COLUMNS = [
    "hotel",
    "is_canceled",
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "assigned_room_type",
    "booking_changes",
    "deposit_type",
    "agent",
    "company",
    "days_in_waiting_list",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "reservation_status",
    "reservation_status_date",
]


# ============================================================
# 2. UTILITY FUNCTIONS
# ============================================================

def print_section(title):
    """Display a formatted terminal section heading."""

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def create_output_directories():
    """Create output directories if they do not exist."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def calculate_file_hash(file_path):
    """Calculate SHA-256 hash to verify raw-data integrity."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            sha256.update(block)

    return sha256.hexdigest()


def save_table(dataframe, filename):
    """Save an audit table."""

    output_path = TABLES_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"[SAVED TABLE] {filename}")


def save_dataset(dataframe, filename):
    """Save an intermediate processed dataset."""

    output_path = PROCESSED_DIR / filename

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"[SAVED DATASET] {filename} "
        f"({len(dataframe):,} rows, "
        f"{len(dataframe.columns)} columns)"
    )


# ============================================================
# 3. LOAD AND VALIDATE RAW DATA
# ============================================================

def load_raw_dataset():
    """Load the original hotel booking dataset."""

    print_section("SECTION 1 - RAW DATA LOADING")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATA_PATH}"
        )

    dataframe = pd.read_csv(
        RAW_DATA_PATH,
        low_memory=False,
    )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    if dataframe.empty:
        raise ValueError("The raw dataset is empty.")

    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values detected.")

    if not dataframe[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Invalid target values detected.")

    print(f"Raw records: {len(dataframe):,}")
    print(f"Raw attributes: {len(dataframe.columns)}")
    print("Required column validation: PASSED")
    print("Binary target validation: PASSED")

    return dataframe


# ============================================================
# 4. SELECT CITY HOTEL
# ============================================================

def select_city_hotel(dataframe):
    """Select the hotel used in the proposed system."""

    print_section("SECTION 2 - CITY HOTEL SELECTION")

    city = dataframe.loc[
        dataframe["hotel"] == PRIMARY_HOTEL
    ].copy()

    if city.empty:
        raise ValueError("No City Hotel records found.")

    # Technical identifier based on original row position.
    # This is not a real hotel reservation identifier.
    city.insert(
        0,
        "record_id",
        [
            f"HB_{index:06d}"
            for index in city.index
        ],
    )

    city = city.reset_index(drop=True)

    print(f"City Hotel records: {len(city):,}")

    print(
        f"Other hotel records excluded: "
        f"{len(dataframe) - len(city):,}"
    )

    print(
        f"Cancelled/no-show records: "
        f"{city[TARGET_COLUMN].sum():,}"
    )

    print(
        f"Non-cancelled records: "
        f"{(city[TARGET_COLUMN] == 0).sum():,}"
    )

    print(
        f"Cancellation rate: "
        f"{city[TARGET_COLUMN].mean() * 100:.2f}%"
    )

    return city


# ============================================================
# 5. ORIGINAL DATA QUALITY FLAGS
# ============================================================

def flag_original_data_quality(dataframe):
    """Flag data quality issues without deleting records."""

    print_section("SECTION 3 - DATA QUALITY FLAGS")

    df = dataframe.copy()

    # Exclude generated record_id from duplicate comparisons.
    df["flag_identical_beyond_first"] = df.duplicated(
        subset=REQUIRED_COLUMNS,
        keep="first",
    )

    df["flag_identical_group"] = df.duplicated(
        subset=REQUIRED_COLUMNS,
        keep=False,
    )

    df["flag_missing_children"] = df["children"].isna()
    df["flag_missing_country"] = df["country"].isna()
    df["flag_missing_agent"] = df["agent"].isna()
    df["flag_missing_company"] = df["company"].isna()

    df["flag_negative_adr"] = df["adr"].lt(0)
    df["flag_zero_adr"] = df["adr"].eq(0)

    df["flag_invalid_adr"] = (
        df["adr"].isna()
        | ~np.isfinite(df["adr"])
    )

    df["flag_negative_lead_time"] = df["lead_time"].lt(0)

    df["flag_invalid_lead_time"] = (
        df["lead_time"].isna()
        | ~np.isfinite(df["lead_time"])
        | df["lead_time"].lt(0)
        | df["lead_time"].mod(1).ne(0)
    )

    guest_columns = ["adults", "children", "babies"]

    df["flag_invalid_guest_counts"] = (
        df[guest_columns].lt(0).any(axis=1)
        | df[guest_columns].mod(1).ne(0)
        .where(df[guest_columns].notna(), False)
        .any(axis=1)
        | df["adults"].isna()
        | df["babies"].isna()
    )

    night_columns = [
        "stays_in_weekend_nights",
        "stays_in_week_nights",
    ]

    df["flag_invalid_stay_components"] = (
        df[night_columns].lt(0).any(axis=1)
        | df[night_columns].isna().any(axis=1)
        | df[night_columns].mod(1).ne(0).any(axis=1)
    )

    flag_columns = [
        column
        for column in df.columns
        if column.startswith("flag_")
    ]

    for column in flag_columns:
        print(f"{column}: {df[column].sum():,}")

    print(
        "\nIdentical records retained because genuine "
        "duplicate reservations cannot be established."
    )

    return df


# ============================================================
# 6. MISSING VALUE TREATMENT
# ============================================================

def treat_missing_values(dataframe):
    """Apply deterministic missing-category treatments."""

    print_section("SECTION 4 - MISSING VALUE TREATMENT")

    df = dataframe.copy()

    missing_before = df[REQUIRED_COLUMNS].isna().sum()

    # Missing children values remain missing.
    # Any fitted imputation must use training data only.

    df["country"] = (
        df["country"]
        .astype("string")
        .fillna("Unknown")
    )

    # Agent and company are categorical identifiers,
    # not continuous numerical measurements.
    df["agent"] = (
        df["agent"]
        .astype("Int64")
        .astype("string")
        .fillna("Missing_or_No_Agent")
    )

    df["company"] = (
        df["company"]
        .astype("Int64")
        .astype("string")
        .fillna("Missing_or_No_Company")
    )

    missing_after = df[REQUIRED_COLUMNS].isna().sum()

    missing_report = pd.DataFrame({
        "feature": REQUIRED_COLUMNS,
        "missing_before": missing_before.values,
        "missing_after": missing_after.values,
    })

    missing_report["treatment"] = (
        missing_report["feature"].map({
            "children": "Deferred to training-only imputation",
            "country": "Unknown category",
            "agent": "Explicit missing/no-agent category",
            "company": "Explicit missing/no-company category",
        }).fillna("No treatment applied")
    )

    save_table(
        missing_report,
        "prep_missing_value_treatment.csv",
    )

    print(
        missing_report.loc[
            missing_report["missing_before"] > 0
        ].to_string(index=False)
    )

    return df


# ============================================================
# 7. DERIVE DATES AND OPERATIONAL ATTRIBUTES
# ============================================================

def derive_operational_attributes(dataframe):
    """Derive dates, stay duration and operational proxies."""

    print_section("SECTION 5 - OPERATIONAL ATTRIBUTES")

    df = dataframe.copy()

    df["arrival_month_number"] = (
        df["arrival_date_month"].map(MONTH_MAPPING)
    )

    df["arrival_date"] = pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": df["arrival_month_number"],
            "day": df["arrival_date_day_of_month"],
        },
        errors="coerce",
    )

    df["total_nights"] = (
        df["stays_in_weekend_nights"]
        + df["stays_in_week_nights"]
    )

    df["flag_zero_nights"] = df["total_nights"].eq(0)

    valid_nights = df["total_nights"].where(
        ~df["flag_invalid_stay_components"]
    )

    df["departure_date"] = (
        df["arrival_date"]
        + pd.to_timedelta(valid_nights, unit="D")
    )

    valid_lead_time = df["lead_time"].where(
        ~df["flag_invalid_lead_time"]
    )

    df["estimated_booking_date"] = (
        df["arrival_date"]
        - pd.to_timedelta(valid_lead_time, unit="D")
    )

    df["outcome_date"] = pd.to_datetime(
        df["reservation_status_date"],
        errors="coerce",
    )

    # Retain missingness in the primary guest count.
    df["total_guests"] = df[
        ["adults", "children", "babies"]
    ].sum(axis=1, min_count=3)

    # Lower-bound count assumes missing children contribute
    # zero only for auditing and eligibility investigation.
    df["guest_count_lower_bound"] = (
        df["adults"]
        + df["children"].fillna(0)
        + df["babies"]
    )

    df["flag_zero_guests"] = df["total_guests"].eq(0)

    df["flag_possible_zero_guests"] = (
        df["guest_count_lower_bound"].eq(0)
    )

    df["flag_invalid_arrival_date"] = (
        df["arrival_date"].isna()
    )

    df["flag_invalid_departure_date"] = (
        df["departure_date"].isna()
    )

    df["flag_invalid_outcome_date"] = (
        df["outcome_date"].isna()
    )

    df["flag_outcome_before_estimated_booking"] = (
        df["outcome_date"] < df["estimated_booking_date"]
    )

    df["flag_selected_room"] = (
        df["reserved_room_type"].isin(
            OPTIMIZATION_ROOM_TYPES
        )
    )

    # This is an unadjusted historical revenue proxy,
    # not a final optimization revenue input.
    df["raw_stay_revenue_proxy"] = (
        df["adr"] * df["total_nights"]
    ).where(
        ~df["flag_negative_adr"]
        & ~df["flag_invalid_adr"]
        & ~df["flag_invalid_stay_components"]
    )

    print(
        f"Arrival period: "
        f"{df['arrival_date'].min().date()} to "
        f"{df['arrival_date'].max().date()}"
    )

    print(
        f"Estimated booking period: "
        f"{df['estimated_booking_date'].min().date()} to "
        f"{df['estimated_booking_date'].max().date()}"
    )

    print(f"Zero-night records: {df['flag_zero_nights'].sum():,}")

    print(
        f"Confirmed zero-guest records: "
        f"{df['flag_zero_guests'].sum():,}"
    )

    print(
        f"Possible zero-guest records: "
        f"{df['flag_possible_zero_guests'].sum():,}"
    )

    print(
        f"Selected room records: "
        f"{df['flag_selected_room'].sum():,}"
    )

    print(
        f"Invalid arrival dates: "
        f"{df['flag_invalid_arrival_date'].sum():,}"
    )

    print(
        f"Invalid outcome dates: "
        f"{df['flag_invalid_outcome_date'].sum():,}"
    )

    print(
        f"Outcomes before estimated booking date: "
        f"{df['flag_outcome_before_estimated_booking'].sum():,}"
    )

    return df


# ============================================================
# 8. TARGET AND OUTCOME VALIDATION
# ============================================================

def validate_outcomes(dataframe):
    """Check agreement between target and recorded status."""

    print_section("SECTION 6 - OUTCOME VALIDATION")

    df = dataframe.copy()

    expected_target = df["reservation_status"].map({
        "Canceled": 1,
        "No-Show": 1,
        "Check-Out": 0,
    })

    df["flag_outcome_inconsistent"] = (
        expected_target.isna()
        | expected_target.ne(df[TARGET_COLUMN])
    )

    status_report = (
        df.groupby(
            ["reservation_status", TARGET_COLUMN],
            dropna=False,
        )
        .size()
        .reset_index(name="records")
    )

    save_table(
        status_report,
        "prep_outcome_validation.csv",
    )

    print(status_report.to_string(index=False))

    print(
        f"Inconsistent outcome records: "
        f"{df['flag_outcome_inconsistent'].sum():,}"
    )

    return df


# ============================================================
# 9. ESTABLISH DATASET ELIGIBILITY
# ============================================================

def establish_eligibility(dataframe):
    """Define separate predictive and operational eligibility."""

    print_section("SECTION 7 - DATASET ELIGIBILITY")

    df = dataframe.copy()

    # These rules establish basic predictive-data validity.
    # They do not establish feature availability at booking time.
    ml_rules = {
        "valid_arrival_date":
            ~df["flag_invalid_arrival_date"],

        "valid_outcome_date":
            ~df["flag_invalid_outcome_date"],

        "consistent_outcome":
            ~df["flag_outcome_inconsistent"],

        "valid_lead_time":
            ~df["flag_invalid_lead_time"],

        "valid_stay_components":
            ~df["flag_invalid_stay_components"],

        "valid_guest_counts":
            ~df["flag_invalid_guest_counts"],

        "valid_estimated_booking_chronology":
            ~df["flag_outcome_before_estimated_booking"],
    }

    optimization_rules = {
        "selected_room_category":
            df["flag_selected_room"],

        "positive_stay_duration":
            df["total_nights"].gt(0),

        "positive_known_guest_count":
            df["guest_count_lower_bound"].gt(0),

        "valid_departure_date":
            ~df["flag_invalid_departure_date"],

        "non_negative_finite_adr":
            ~df["flag_negative_adr"]
            & ~df["flag_invalid_adr"],
    }

    audit_records = []

    ml_mask = pd.Series(True, index=df.index)

    for rule_name, condition in ml_rules.items():

        condition = condition.fillna(False)

        before = int(ml_mask.sum())

        ml_mask &= condition

        after = int(ml_mask.sum())

        audit_records.append({
            "dataset": "ML preparation",
            "rule": rule_name,
            "records_before": before,
            "records_excluded": before - after,
            "records_remaining": after,
        })

    df["eligible_for_ml"] = ml_mask

    optimization_mask = ml_mask.copy()

    for rule_name, condition in optimization_rules.items():

        condition = condition.fillna(False)

        before = int(optimization_mask.sum())

        optimization_mask &= condition

        after = int(optimization_mask.sum())

        audit_records.append({
            "dataset": "Optimization preparation",
            "rule": rule_name,
            "records_before": before,
            "records_excluded": before - after,
            "records_remaining": after,
        })

    df["eligible_for_optimization"] = optimization_mask

    eligibility_report = pd.DataFrame(audit_records)

    save_table(
        eligibility_report,
        "prep_eligibility_audit.csv",
    )

    print(eligibility_report.to_string(index=False))

    print(
        f"\nML-eligible records: "
        f"{df['eligible_for_ml'].sum():,}"
    )

    print(
        f"Optimization-eligible records: "
        f"{df['eligible_for_optimization'].sum():,}"
    )

    return df


# ============================================================
# 10. FEATURE GOVERNANCE
# ============================================================

def generate_feature_governance_report(dataframe):
    """Document preliminary feature roles and restrictions."""

    print_section("SECTION 8 - FEATURE GOVERNANCE")

    outcome_columns = {
        "is_canceled",
        "reservation_status",
        "reservation_status_date",
        "outcome_date",
    }

    restricted_columns = {
        "assigned_room_type",
        "booking_changes",
        "days_in_waiting_list",
        "deposit_type",
        "required_car_parking_spaces",
        "total_of_special_requests",
    }

    revenue_columns = {
        "adr",
        "raw_stay_revenue_proxy",
    }

    metadata_columns = {
        "record_id",
        "hotel",
        "arrival_date",
        "departure_date",
        "estimated_booking_date",
        "guest_count_lower_bound",
        "eligible_for_ml",
        "eligible_for_optimization",
    }

    records = []

    for column in dataframe.columns:

        if column == TARGET_COLUMN:
            role = "Prediction target"

        elif column in outcome_columns:
            role = "Outcome audit only - prohibited predictor"

        elif column in restricted_columns:
            role = "Excluded from primary ML - timing concern"

        elif column in revenue_columns:
            role = "Revenue proxy - excluded from primary ML"

        elif column in metadata_columns:
            role = "Metadata or operational use"

        elif column.startswith("flag_"):
            role = "Audit flag - not a default predictor"

        elif column == "company":
            role = "Excluded from primary ML"

        else:
            role = "Candidate - requires availability assessment"

        records.append({
            "feature": column,
            "preliminary_role": role,
            "data_type": str(dataframe[column].dtype),
            "missing_values": int(
                dataframe[column].isna().sum()
            ),
        })

    report = pd.DataFrame(records)

    save_table(
        report,
        "prep_feature_governance.csv",
    )

    print(
        "Preliminary feature roles documented. "
        "Final predictor whitelist will be established "
        "during feature engineering."
    )


# ============================================================
# 11. GENERATE PREPROCESSING AUDIT REPORTS
# ============================================================

def generate_audit_reports(
    raw,
    city,
    cleaned,
    ml_data,
    optimization_data,
):
    """Generate reproducible data quality and flow summaries."""

    print_section("SECTION 9 - PREPROCESSING AUDIT REPORTS")

    flow_records = []

    for name, dataset in [
        ("Original dataset", raw),
        ("City Hotel selection", city),
        ("Cleaned City Hotel", cleaned),
        ("ML preparation dataset", ml_data),
        ("Optimization preparation dataset", optimization_data),
    ]:

        cancelled = int(dataset[TARGET_COLUMN].sum())

        flow_records.append({
            "dataset": name,
            "records": len(dataset),
            "columns": len(dataset.columns),
            "cancelled_or_no_show": cancelled,
            "non_cancelled": len(dataset) - cancelled,
            "cancellation_rate_pct": round(
                dataset[TARGET_COLUMN].mean() * 100,
                4,
            ),
        })

    flow_report = pd.DataFrame(flow_records)

    save_table(
        flow_report,
        "prep_dataset_flow.csv",
    )

    print(flow_report.to_string(index=False))

    flag_columns = [
        column
        for column in cleaned.columns
        if column.startswith("flag_")
    ]

    quality_report = pd.DataFrame([
        {
            "quality_flag": column,
            "flagged_records": int(cleaned[column].sum()),
            "percentage": round(
                cleaned[column].mean() * 100,
                4,
            ),
        }
        for column in flag_columns
    ])

    save_table(
        quality_report,
        "prep_data_quality_flags.csv",
    )

    room_report = (
        optimization_data.groupby("reserved_room_type")
        .agg(
            records=(TARGET_COLUMN, "size"),
            cancelled=(TARGET_COLUMN, "sum"),
            mean_adr=("adr", "mean"),
            median_adr=("adr", "median"),
            maximum_adr=("adr", "max"),
            mean_stay=("total_nights", "mean"),
            median_stay=("total_nights", "median"),
        )
        .reset_index()
    )

    room_report["non_cancelled"] = (
        room_report["records"]
        - room_report["cancelled"]
    )

    room_report["cancellation_rate_pct"] = (
        room_report["cancelled"]
        / room_report["records"]
        * 100
    ).round(4)

    save_table(
        room_report,
        "prep_optimization_room_summary.csv",
    )

    print("\nOptimization room summary:")
    print(room_report.to_string(index=False))

    temporal_report = pd.DataFrame([
        {
            "dataset": name,
            "earliest_arrival": dataset["arrival_date"].min(),
            "latest_arrival": dataset["arrival_date"].max(),
            "earliest_estimated_booking":
                dataset["estimated_booking_date"].min(),
            "latest_estimated_booking":
                dataset["estimated_booking_date"].max(),
            "earliest_outcome": dataset["outcome_date"].min(),
            "latest_outcome": dataset["outcome_date"].max(),
        }
        for name, dataset in [
            ("Cleaned City Hotel", cleaned),
            ("ML preparation", ml_data),
            ("Optimization preparation", optimization_data),
        ]
    ])

    save_table(
        temporal_report,
        "prep_temporal_summary.csv",
    )

    print(
        "\nNo data-dependent ADR clipping or "
        "statistical imputation has been performed."
    )


# ============================================================
# 12. VALIDATE PREPROCESSED DATASETS
# ============================================================

def validate_processed_datasets(
    city,
    cleaned,
    ml_data,
    optimization_data,
):
    """Validate key preprocessing invariants."""

    print_section("SECTION 10 - FINAL VALIDATION")

    checks = {
        "City records preserved in cleaned dataset":
            len(city) == len(cleaned),

        "Cleaned dataset contains only City Hotel":
            cleaned["hotel"].eq(PRIMARY_HOTEL).all(),

        "Technical record IDs are unique":
            cleaned["record_id"].is_unique,

        "Original target values preserved":
            city[TARGET_COLUMN].equals(
                cleaned[TARGET_COLUMN]
            ),

        "ML dataset is non-empty":
            not ml_data.empty,

        "Optimization dataset is non-empty":
            not optimization_data.empty,

        "ML dataset contains both target classes":
            set(ml_data[TARGET_COLUMN].unique()) == {0, 1},

        "ML eligibility flags are valid":
            ml_data["eligible_for_ml"].all(),

        "Optimization eligibility flags are valid":
            optimization_data["eligible_for_optimization"].all(),

        "Optimization records are a subset of ML records":
            optimization_data["record_id"].isin(
                ml_data["record_id"]
            ).all(),

        "Optimization room categories are correct":
            set(
                optimization_data["reserved_room_type"].unique()
            ) == set(OPTIMIZATION_ROOM_TYPES),

        "Optimization stays are positive":
            optimization_data["total_nights"].gt(0).all(),

        "Optimization guest lower bounds are positive":
            optimization_data["guest_count_lower_bound"].gt(0).all(),

        "Optimization ADR is non-negative":
            optimization_data["adr"].ge(0).all(),

        "Optimization ADR is finite":
            np.isfinite(optimization_data["adr"]).all(),

        "ML arrival dates are valid":
            ml_data["arrival_date"].notna().all(),

        "ML outcome dates are valid":
            ml_data["outcome_date"].notna().all(),

        "ML estimated booking chronology is valid":
            (
                ml_data["estimated_booking_date"]
                <= ml_data["outcome_date"]
            ).all(),

        "Optimization departures follow arrivals":
            (
                optimization_data["departure_date"]
                > optimization_data["arrival_date"]
            ).all(),

        "Optimization date durations reconcile":
            (
                (
                    optimization_data["departure_date"]
                    - optimization_data["arrival_date"]
                ).dt.days
                == optimization_data["total_nights"]
            ).all(),

        "Optimization outcomes are consistent":
            not optimization_data[
                "flag_outcome_inconsistent"
            ].any(),
    }

    validation_report = pd.DataFrame([
        {
            "validation_check": name,
            "status": "PASSED" if passed else "FAILED",
        }
        for name, passed in checks.items()
    ])

    save_table(
        validation_report,
        "prep_validation_results.csv",
    )

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

        print(f"[{status}] {name}")

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    if failed_checks:
        raise AssertionError(
            f"Preprocessing validation failed: {failed_checks}"
        )

    print(
        f"\nAll {len(checks)} dataset validation "
        "checks passed."
    )


# ============================================================
# 13. MAIN PREPROCESSING PIPELINE
# ============================================================

def main():

    print_section(
        "CM4607 - STAGE 05: DATA CLEANING AND PREPROCESSING"
    )

    create_output_directories()

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(RAW_DATA_PATH)

    original_hash = calculate_file_hash(RAW_DATA_PATH)

    raw = load_raw_dataset()

    city = select_city_hotel(raw)

    cleaned = flag_original_data_quality(city)

    cleaned = treat_missing_values(cleaned)

    cleaned = derive_operational_attributes(cleaned)

    cleaned = validate_outcomes(cleaned)

    cleaned = establish_eligibility(cleaned)

    ml_data = cleaned.loc[
        cleaned["eligible_for_ml"]
    ].copy()

    optimization_data = cleaned.loc[
        cleaned["eligible_for_optimization"]
    ].copy()

    generate_feature_governance_report(cleaned)

    generate_audit_reports(
        raw,
        city,
        cleaned,
        ml_data,
        optimization_data,
    )

    validate_processed_datasets(
        city,
        cleaned,
        ml_data,
        optimization_data,
    )

    print_section("SECTION 11 - SAVE PROCESSED DATASETS")

    save_dataset(
        cleaned,
        "city_hotel_cleaned.csv",
    )

    save_dataset(
        ml_data,
        "city_hotel_ml_preparation.csv",
    )

    save_dataset(
        optimization_data,
        "city_hotel_optimization_preparation.csv",
    )

    final_hash = calculate_file_hash(RAW_DATA_PATH)

    raw_integrity_passed = original_hash == final_hash

    integrity_report = pd.DataFrame([{
        "file": RAW_DATA_PATH.name,
        "sha256_before": original_hash,
        "sha256_after": final_hash,
        "status": (
            "PASSED"
            if raw_integrity_passed
            else "FAILED"
        ),
    }])

    save_table(
        integrity_report,
        "prep_raw_data_integrity.csv",
    )

    if not raw_integrity_passed:
        raise RuntimeError(
            "Raw dataset integrity verification failed."
        )

    print_section("DATA PREPROCESSING COMPLETED SUCCESSFULLY")

    print(f"Original records: {len(raw):,}")
    print(f"City Hotel records: {len(city):,}")
    print(f"Cleaned City Hotel records: {len(cleaned):,}")
    print(f"ML preparation records: {len(ml_data):,}")

    print(
        f"Optimization preparation records: "
        f"{len(optimization_data):,}"
    )

    print("Processed datasets generated: 3")
    print("Preprocessing audit tables generated: 10")

    print(f"\nProcessed data directory: {PROCESSED_DIR}")
    print(f"Audit tables directory: {TABLES_DIR}")

    print("Raw dataset SHA-256 integrity check: PASSED")
    print("Original dataset remains unchanged.")

    print(
        "\nIMPORTANT: Intermediate datasets contain "
        "outcome and audit columns. They must not be "
        "passed directly to a machine learning model."
    )


if __name__ == "__main__":
    main()
