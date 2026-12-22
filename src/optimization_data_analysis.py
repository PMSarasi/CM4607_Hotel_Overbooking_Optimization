
"""
Stage 04 - Optimization-Specific Data Analysis

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms.

This module investigates City Hotel booking characteristics
to support data preprocessing, cancellation prediction,
Monte Carlo simulation and multi-period optimization.

The original dataset is not modified.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "hotel_bookings.csv"
)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_HOTEL = "City Hotel"

MONTH_ORDER = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

MONTH_MAPPING = {
    month: number
    for number, month in enumerate(MONTH_ORDER, start=1)
}

sns.set_theme(style="whitegrid", palette="deep")


# =========================================================
# 2. OUTPUT UTILITIES
# =========================================================

def print_section(title):
    """Print a formatted analysis section."""

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def save_table(df, filename):
    """Export an analysis table."""

    output_path = TABLES_DIR / filename

    df.to_csv(output_path, index=False)

    print(f"[SAVED TABLE] {filename}")


def save_figure(filename):
    """Export a report-quality figure."""

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"[SAVED FIGURE] {filename}")


# =========================================================
# 3. LOAD AND VALIDATE DATASET
# =========================================================

def load_city_hotel_data():
    """Load the original dataset and select City Hotel."""

    print_section("1. DATASET LOADING AND VALIDATION")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "hotel",
        "is_canceled",
        "lead_time",
        "arrival_date_year",
        "arrival_date_month",
        "arrival_date_day_of_month",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "adults",
        "children",
        "babies",
        "reserved_room_type",
        "assigned_room_type",
        "adr",
        "deposit_type",
        "market_segment",
        "customer_type",
        "reservation_status",
        "reservation_status_date",
        "country",
        "agent",
        "company",
        "previous_cancellations",
        "previous_bookings_not_canceled",
        "booking_changes",
        "days_in_waiting_list",
        "required_car_parking_spaces",
        "total_of_special_requests"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    if not df["is_canceled"].isin([0, 1]).all():
        raise ValueError(
            "The cancellation target contains invalid values."
        )

    city = df.loc[
        df["hotel"] == PRIMARY_HOTEL
    ].copy()

    if city.empty:
        raise ValueError("No City Hotel records found.")

    print(f"Original dataset records: {len(df):,}")
    print(f"City Hotel records: {len(city):,}")
    print(f"Original attributes: {df.shape[1]}")

    print(
        "City Hotel cancellation rate: "
        f"{city['is_canceled'].mean() * 100:.2f}%"
    )

    return city


# =========================================================
# 4. DERIVE TEMPORAL AND RESERVATION ATTRIBUTES
# =========================================================

def derive_reservation_attributes(df):
    """Construct dates and stay-related analytical attributes."""

    print_section("2. RESERVATION ATTRIBUTE DERIVATION")

    analysis_df = df.copy()

    month_numbers = (
        analysis_df["arrival_date_month"]
        .map(MONTH_MAPPING)
    )

    analysis_df["arrival_date"] = pd.to_datetime(
        {
            "year": analysis_df["arrival_date_year"],
            "month": month_numbers,
            "day": analysis_df["arrival_date_day_of_month"]
        },
        errors="coerce"
    )

    analysis_df["total_nights"] = (
        analysis_df["stays_in_weekend_nights"]
        + analysis_df["stays_in_week_nights"]
    )

    analysis_df["total_guests"] = (
        analysis_df["adults"]
        + analysis_df["children"].fillna(0)
        + analysis_df["babies"]
    )

    analysis_df["departure_date"] = (
        analysis_df["arrival_date"]
        + pd.to_timedelta(
            analysis_df["total_nights"],
            unit="D"
        )
    )

    # This is an estimated booking date, not a verified
    # historical booking-entry timestamp.
    analysis_df["estimated_booking_date"] = (
        analysis_df["arrival_date"]
        - pd.to_timedelta(
            analysis_df["lead_time"],
            unit="D"
        )
    )

    analysis_df["outcome_date"] = pd.to_datetime(
        analysis_df["reservation_status_date"],
        errors="coerce"
    )

    analysis_df["arrival_year_month"] = (
        analysis_df["arrival_date"]
        .dt.to_period("M")
        .astype(str)
    )

    analysis_df["outcome_days_before_arrival"] = (
        analysis_df["arrival_date"]
        - analysis_df["outcome_date"]
    ).dt.days

    # Gross stay revenue proxy, not verified realized revenue.
    analysis_df["stay_revenue_proxy"] = (
        analysis_df["adr"]
        * analysis_df["total_nights"]
    )

    print(
        "Arrival date range:",
        analysis_df["arrival_date"].min(),
        "to",
        analysis_df["arrival_date"].max()
    )

    print(
        "Estimated booking date range:",
        analysis_df["estimated_booking_date"].min(),
        "to",
        analysis_df["estimated_booking_date"].max()
    )

    print(
        "Invalid arrival dates:",
        analysis_df["arrival_date"].isna().sum()
    )

    print(
        "Invalid outcome dates:",
        analysis_df["outcome_date"].isna().sum()
    )

    print(
        "Average stay:",
        round(analysis_df["total_nights"].mean(), 4)
    )

    return analysis_df


# =========================================================
# 5. CITY HOTEL DATA QUALITY
# =========================================================

def analyze_city_data_quality(df):
    """Investigate City Hotel-specific data quality."""

    print_section("3. CITY HOTEL DATA QUALITY")

    derived_columns = [
        "arrival_date",
        "total_nights",
        "total_guests",
        "departure_date",
        "estimated_booking_date",
        "outcome_date",
        "arrival_year_month",
        "outcome_days_before_arrival",
        "stay_revenue_proxy"
    ]

    original_columns = [
        column for column in df.columns
        if column not in derived_columns
    ]

    duplicate_count = (
        df[original_columns].duplicated().sum()
    )

    quality = pd.DataFrame({
        "issue": [
            "Exact duplicate rows beyond first occurrence",
            "Zero-night bookings",
            "Negative stay duration",
            "Zero recorded guests",
            "Negative ADR",
            "Zero ADR",
            "ADR above City Hotel 99th percentile",
            "Negative lead time",
            "Invalid arrival date",
            "Invalid outcome date",
            "Outcome before estimated booking date",
            "Missing children",
            "Missing country",
            "Missing agent",
            "Missing company"
        ],
        "record_count": [
            duplicate_count,
            (df["total_nights"] == 0).sum(),
            (df["total_nights"] < 0).sum(),
            (df["total_guests"] == 0).sum(),
            (df["adr"] < 0).sum(),
            (df["adr"] == 0).sum(),
            (
                df["adr"] > df["adr"].quantile(0.99)
            ).sum(),
            (df["lead_time"] < 0).sum(),
            df["arrival_date"].isna().sum(),
            df["outcome_date"].isna().sum(),
            (
                df["outcome_date"]
                < df["estimated_booking_date"]
            ).sum(),
            df["children"].isna().sum(),
            df["country"].isna().sum(),
            df["agent"].isna().sum(),
            df["company"].isna().sum()
        ]
    })

    quality["percentage"] = (
        quality["record_count"] / len(df) * 100
    ).round(4)

    save_table(
        quality,
        "opt_eda_city_data_quality.csv"
    )

    print(quality.to_string(index=False))

    missing = pd.DataFrame({
        "feature": original_columns,
        "missing_count": (
            df[original_columns].isna().sum().values
        ),
        "missing_percentage": (
            df[original_columns].isna().mean().values * 100
        ).round(4)
    })

    missing = missing.loc[
        missing["missing_count"] > 0
    ].sort_values(
        "missing_percentage",
        ascending=False
    )

    save_table(
        missing,
        "opt_eda_city_missing_values.csv"
    )

    if not missing.empty:

        plt.figure(figsize=(10, 5))

        ax = sns.barplot(
            data=missing,
            x="missing_percentage",
            y="feature"
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.2f%%",
                padding=4
            )

        plt.xlim(0, 115)
        plt.title("City Hotel Missing Values")
        plt.xlabel("Missing Values (%)")
        plt.ylabel("Feature")

        save_figure(
            "opt_01_city_missing_values.png"
        )


# =========================================================
# 6. ROOM CATEGORY ANALYSIS
# =========================================================

def analyze_room_categories(df):
    """Analyze reserved room types and their characteristics."""

    print_section("4. CITY HOTEL ROOM CATEGORY ANALYSIS")

    summary = (
        df.groupby(
            "reserved_room_type",
            observed=True
        )
        .agg(
            total_bookings=("is_canceled", "size"),
            canceled_bookings=("is_canceled", "sum"),
            mean_adr=("adr", "mean"),
            median_adr=("adr", "median"),
            mean_stay=("total_nights", "mean"),
            median_stay=("total_nights", "median")
        )
        .reset_index()
    )

    summary["non_canceled_bookings"] = (
        summary["total_bookings"]
        - summary["canceled_bookings"]
    )

    summary["booking_share_pct"] = (
        summary["total_bookings"] / len(df) * 100
    ).round(4)

    summary["cancellation_rate_pct"] = (
        summary["canceled_bookings"]
        / summary["total_bookings"] * 100
    ).round(4)

    summary = summary.sort_values(
        "total_bookings",
        ascending=False
    ).reset_index(drop=True)

    summary["cumulative_booking_share_pct"] = (
        summary["total_bookings"].cumsum()
        / len(df) * 100
    ).round(4)

    save_table(
        summary,
        "opt_eda_city_room_categories.csv"
    )

    print(summary.round(4).to_string(index=False))

    # Identify candidates for the optimization environment.
    # Final selection will be made after reviewing the results.
    candidate_rooms = (
        summary.head(3)["reserved_room_type"].tolist()
    )

    candidate_share = (
        summary.head(3)["total_bookings"].sum()
        / len(df) * 100
    )

    print("\nCandidate room categories:", candidate_rooms)

    print(
        "Combined booking coverage: "
        f"{candidate_share:.2f}%"
    )

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        data=summary,
        x="reserved_room_type",
        y="total_bookings",
        order=summary["reserved_room_type"].tolist()
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            padding=4
        )

    ax.set_ylim(
        0,
        summary["total_bookings"].max() * 1.15
    )

    plt.title("City Hotel Reserved Room Distribution")
    plt.xlabel("Reserved Room Category")
    plt.ylabel("Number of Reservations")

    save_figure(
        "opt_02_city_room_distribution.png"
    )

    plt.figure(figsize=(10, 6))

    plot_df = summary.copy()

    plot_df["room_label"] = (
        plot_df["reserved_room_type"].astype(str)
        + " (n="
        + plot_df["total_bookings"].map(
            lambda n: f"{n:,}"
        )
        + ")"
    )

    ax = sns.barplot(
        data=plot_df,
        x="room_label",
        y="cancellation_rate_pct"
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=4
        )

    plt.ylim(0, 110)
    plt.xticks(rotation=35)
    plt.title("City Hotel Cancellation Rate by Reserved Room")
    plt.xlabel("Reserved Room Category")
    plt.ylabel("Cancellation Rate (%)")

    save_figure(
        "opt_03_city_room_cancellation_rates.png"
    )

    return candidate_rooms


# =========================================================
# 7. ROOM-SPECIFIC REVENUE CHARACTERISTICS
# =========================================================

def analyze_room_revenue(df, candidate_rooms):
    """Investigate ADR and gross stay revenue proxies."""

    print_section("5. ROOM-SPECIFIC REVENUE ANALYSIS")

    valid = df.loc[
        (df["total_nights"] > 0)
        & (df["adr"] >= 0)
    ].copy()

    summary = (
        valid.groupby("reserved_room_type")
        .agg(
            eligible_bookings=("adr", "size"),
            mean_adr=("adr", "mean"),
            median_adr=("adr", "median"),
            minimum_adr=("adr", "min"),
            maximum_adr=("adr", "max"),
            adr_p95=(
                "adr",
                lambda x: x.quantile(0.95)
            ),
            adr_p99=(
                "adr",
                lambda x: x.quantile(0.99)
            ),
            mean_stay_revenue_proxy=(
                "stay_revenue_proxy", "mean"
            ),
            median_stay_revenue_proxy=(
                "stay_revenue_proxy", "median"
            )
        )
        .reset_index()
    )

    save_table(
        summary,
        "opt_eda_city_room_revenue.csv"
    )

    print(summary.round(2).to_string(index=False))

    print(
        "\nCity Hotel ADR 99th percentile:",
        round(df["adr"].quantile(0.99), 2)
    )

    print(
        "Maximum City Hotel ADR:",
        df["adr"].max()
    )

    # Export extreme ADR observations for inspection.
    # No records are permanently removed.
    extreme_adr = (
        df.nlargest(20, "adr")[
            [
                "reserved_room_type",
                "assigned_room_type",
                "arrival_date",
                "total_nights",
                "total_guests",
                "adr",
                "is_canceled",
                "reservation_status",
                "stay_revenue_proxy"
            ]
        ]
    )

    save_table(
        extreme_adr,
        "opt_eda_city_extreme_adr.csv"
    )

    print("\nFive highest ADR observations:")

    print(
        extreme_adr.head(5).to_string(index=False)
    )

    upper_limit = valid["adr"].quantile(0.99)

    plot_df = valid.loc[
        valid["reserved_room_type"].isin(candidate_rooms)
        & (valid["adr"] <= upper_limit)
    ]

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=plot_df,
        x="reserved_room_type",
        y="adr",
        order=candidate_rooms
    )

    plt.title(
        "City Hotel ADR by Candidate Room Category\n"
        "(Non-negative ADR, positive stays, up to 99th percentile)"
    )

    plt.xlabel("Reserved Room Category")
    plt.ylabel("Average Daily Rate")

    save_figure(
        "opt_04_city_room_adr.png"
    )


# =========================================================
# 8. STAY DURATION BY ROOM CATEGORY
# =========================================================

def analyze_room_stays(df, candidate_rooms):
    """Investigate stay durations for multi-period modelling."""

    print_section("6. ROOM-SPECIFIC STAY DURATION")

    valid = df.loc[
        df["total_nights"] > 0
    ].copy()

    summary = (
        valid.groupby("reserved_room_type")["total_nights"]
        .describe(
            percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]
        )
        .reset_index()
    )

    save_table(
        summary,
        "opt_eda_city_room_stays.csv"
    )

    print(summary.round(2).to_string(index=False))

    stay_groups = pd.cut(
        valid["total_nights"],
        bins=[0, 1, 3, 7, 14, np.inf],
        labels=[
            "1 night",
            "2-3 nights",
            "4-7 nights",
            "8-14 nights",
            "15+ nights"
        ]
    )

    stay_summary = (
        stay_groups.value_counts(sort=False)
        .rename_axis("stay_group")
        .reset_index(name="bookings")
    )

    stay_summary["percentage"] = (
        stay_summary["bookings"] / len(valid) * 100
    ).round(4)

    save_table(
        stay_summary,
        "opt_eda_city_stay_groups.csv"
    )

    print("\nStay duration groups:")
    print(stay_summary.to_string(index=False))

    upper_limit = valid["total_nights"].quantile(0.99)

    plot_df = valid.loc[
        valid["reserved_room_type"].isin(candidate_rooms)
        & (valid["total_nights"] <= upper_limit)
    ]

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=plot_df,
        x="reserved_room_type",
        y="total_nights",
        order=candidate_rooms
    )

    plt.title(
        "Stay Duration by Candidate Room Category\n"
        "(Positive stays up to 99th percentile)"
    )

    plt.xlabel("Reserved Room Category")
    plt.ylabel("Number of Nights")

    save_figure(
        "opt_05_city_room_stay_duration.png"
    )


# =========================================================
# 9. CITY HOTEL CANCELLATION PATTERNS
# =========================================================

def analyze_city_cancellations(df):
    """Investigate City Hotel-specific cancellation behaviour."""

    print_section("7. CITY HOTEL CANCELLATION PATTERNS")

    analysis_df = df.copy()

    analysis_df["lead_time_group"] = pd.cut(
        analysis_df["lead_time"],
        bins=[-1, 7, 30, 90, 180, 365, np.inf],
        labels=[
            "0-7",
            "8-30",
            "31-90",
            "91-180",
            "181-365",
            "366+"
        ]
    )

    features = [
        "lead_time_group",
        "deposit_type",
        "market_segment",
        "customer_type",
        "previous_cancellations",
        "reserved_room_type"
    ]

    all_summaries = []

    for feature in features:

        summary = (
            analysis_df.groupby(
                feature,
                observed=True,
                dropna=False
            )
            .agg(
                total_bookings=("is_canceled", "size"),
                canceled_bookings=("is_canceled", "sum")
            )
            .reset_index()
        )

        summary["non_canceled_bookings"] = (
            summary["total_bookings"]
            - summary["canceled_bookings"]
        )

        summary["cancellation_rate_pct"] = (
            summary["canceled_bookings"]
            / summary["total_bookings"] * 100
        ).round(4)

        if feature == "lead_time_group":

            plt.figure(figsize=(10, 5))

            ax = sns.barplot(
                data=summary,
                x=feature,
                y="cancellation_rate_pct"
            )

            for container in ax.containers:
                ax.bar_label(
                    container,
                    fmt="%.2f%%",
                    padding=4
                )

            plt.ylim(0, 105)
            plt.title("City Hotel Cancellation Rate by Lead Time")
            plt.xlabel("Lead Time (Days)")
            plt.ylabel("Cancellation Rate (%)")

            save_figure(
                "opt_06_city_lead_time_cancellation.png"
            )

        if feature == "deposit_type":

            print("\nDeposit type cancellation summary:")

            print(summary.to_string(index=False))

        summary = summary.rename(
            columns={feature: "category"}
        )

        summary.insert(0, "feature", feature)

        all_summaries.append(summary)

    combined = pd.concat(
        all_summaries,
        ignore_index=True
    )

    save_table(
        combined,
        "opt_eda_city_cancellation_features.csv"
    )

    monthly = (
        df.groupby("arrival_year_month")
        .agg(
            total_bookings=("is_canceled", "size"),
            canceled_bookings=("is_canceled", "sum")
        )
        .reset_index()
        .sort_values("arrival_year_month")
    )

    monthly["cancellation_rate_pct"] = (
        monthly["canceled_bookings"]
        / monthly["total_bookings"] * 100
    ).round(4)

    save_table(
        monthly,
        "opt_eda_city_monthly_cancellations.csv"
    )

    plt.figure(figsize=(13, 6))

    sns.lineplot(
        data=monthly,
        x="arrival_year_month",
        y="cancellation_rate_pct",
        marker="o"
    )

    plt.xticks(rotation=60)
    plt.ylim(0, 100)

    plt.title(
        "City Hotel Monthly Cancellation Rates Over Time"
    )

    plt.xlabel("Arrival Year and Month")
    plt.ylabel("Cancellation Rate (%)")

    save_figure(
        "opt_07_city_monthly_cancellations.png"
    )


# =========================================================
# 10. TEMPORAL OUTCOME ANALYSIS
# =========================================================

def analyze_temporal_outcomes(df):
    """Investigate booking dates and outcome availability."""

    print_section("8. TEMPORAL OUTCOME ANALYSIS")

    status_summary = (
        df.groupby(
            ["reservation_status", "is_canceled"],
            dropna=False
        )
        .size()
        .reset_index(name="bookings")
    )

    save_table(
        status_summary,
        "opt_eda_city_reservation_status.csv"
    )

    print("\nReservation status and target relationship:")

    print(status_summary.to_string(index=False))

    canceled = df.loc[
        df["is_canceled"] == 1
    ].copy()

    conditions = [
        canceled["outcome_date"].isna()
        | canceled["arrival_date"].isna(),

        canceled["outcome_days_before_arrival"] > 1,

        canceled["outcome_days_before_arrival"] == 1,

        canceled["outcome_days_before_arrival"] == 0,

        canceled["outcome_days_before_arrival"] < 0
    ]

    labels = [
        "Invalid or missing date",
        "More than one day before arrival",
        "One day before arrival",
        "On arrival date",
        "After arrival date"
    ]

    canceled["outcome_timing"] = np.select(
        conditions,
        labels,
        default="Unclassified"
    )

    timing = (
        canceled["outcome_timing"]
        .value_counts()
        .reindex(labels + ["Unclassified"], fill_value=0)
        .rename_axis("outcome_timing")
        .reset_index(name="bookings")
    )

    timing["percentage_of_cancellations"] = (
        timing["bookings"] / len(canceled) * 100
    ).round(4)

    save_table(
        timing,
        "opt_eda_city_cancellation_timing.csv"
    )

    print("\nCancellation/no-show outcome timing:")

    print(timing.to_string(index=False))

    temporal_summary = pd.DataFrame({
        "attribute": [
            "arrival_date",
            "departure_date",
            "estimated_booking_date",
            "outcome_date"
        ],
        "minimum_date": [
            df["arrival_date"].min(),
            df["departure_date"].min(),
            df["estimated_booking_date"].min(),
            df["outcome_date"].min()
        ],
        "maximum_date": [
            df["arrival_date"].max(),
            df["departure_date"].max(),
            df["estimated_booking_date"].max(),
            df["outcome_date"].max()
        ],
        "missing_count": [
            df["arrival_date"].isna().sum(),
            df["departure_date"].isna().sum(),
            df["estimated_booking_date"].isna().sum(),
            df["outcome_date"].isna().sum()
        ]
    })

    save_table(
        temporal_summary,
        "opt_eda_city_temporal_summary.csv"
    )

    print("\nTemporal attribute summary:")

    print(temporal_summary.to_string(index=False))

    plt.figure(figsize=(11, 6))

    ax = sns.barplot(
        data=timing,
        x="percentage_of_cancellations",
        y="outcome_timing"
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=4
        )

    plt.xlim(0, 115)

    plt.title(
        "Cancellation/No-show Outcome Timing Relative to Arrival"
    )

    plt.xlabel("Percentage of Cancelled/No-show Reservations")
    plt.ylabel("Recorded Outcome Timing")

    save_figure(
        "opt_08_city_cancellation_timing.png"
    )


# =========================================================
# 11. DAILY ARRIVAL DEMAND
# =========================================================

def analyze_daily_arrivals(df, candidate_rooms):
    """Analyze recorded reservation arrivals by date and room."""

    print_section("9. DAILY ARRIVAL DEMAND")

    selected = df.loc[
        df["reserved_room_type"].isin(candidate_rooms)
        & df["arrival_date"].notna()
        & (df["total_nights"] > 0)
    ].copy()

    dates = pd.date_range(
        df["arrival_date"].min(),
        df["arrival_date"].max(),
        freq="D"
    )

    full_index = pd.MultiIndex.from_product(
        [dates, candidate_rooms],
        names=["arrival_date", "reserved_room_type"]
    )

    daily = (
        selected.groupby(
            ["arrival_date", "reserved_room_type"]
        )
        .agg(
            recorded_reservations=("is_canceled", "size"),
            canceled_reservations=("is_canceled", "sum")
        )
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    daily["non_canceled_reservations"] = (
        daily["recorded_reservations"]
        - daily["canceled_reservations"]
    )

    save_table(
        daily,
        "opt_eda_city_daily_arrivals.csv"
    )

    summary = (
        daily.groupby("reserved_room_type")
        .agg(
            mean_daily_reservations=(
                "recorded_reservations", "mean"
            ),
            max_daily_reservations=(
                "recorded_reservations", "max"
            ),
            mean_daily_non_canceled=(
                "non_canceled_reservations", "mean"
            ),
            max_daily_non_canceled=(
                "non_canceled_reservations", "max"
            ),
            daily_non_canceled_p95=(
                "non_canceled_reservations",
                lambda x: x.quantile(0.95)
            )
        )
        .reset_index()
    )

    save_table(
        summary,
        "opt_eda_city_daily_arrival_summary.csv"
    )

    print(summary.round(2).to_string(index=False))

    total_daily = (
        daily.groupby("arrival_date")[
            [
                "recorded_reservations",
                "non_canceled_reservations"
            ]
        ]
        .sum()
        .sort_index()
    )

    rolling = total_daily.rolling(
        window=7,
        min_periods=7
    ).mean()

    plt.figure(figsize=(14, 6))

    plt.plot(
        rolling.index,
        rolling["recorded_reservations"],
        label="Recorded reservations"
    )

    plt.plot(
        rolling.index,
        rolling["non_canceled_reservations"],
        label="Non-cancelled reservations"
    )

    plt.title(
        "City Hotel Daily Arrival Demand\n"
        "Candidate Rooms - Seven-Day Rolling Mean"
    )

    plt.xlabel("Arrival Date")
    plt.ylabel("Reservations per Day")
    plt.legend()

    save_figure(
        "opt_09_city_daily_arrival_demand.png"
    )


# =========================================================
# 12. MULTI-PERIOD ROOM-NIGHT DEMAND
# =========================================================

def build_room_night_series(bookings, dates):
    """
    Estimate concurrent room-night demand.

    Assumptions:
    - One room per reservation.
    - Reserved room category is used.
    - Arrival night is included.
    - Departure date is excluded.
    - Stay duration is taken from the recorded data.

    This is not verified physical occupancy.
    """

    if bookings.empty:

        return pd.Series(
            0,
            index=dates,
            dtype="int64"
        )

    arrival_events = (
        bookings.groupby("arrival_date").size()
    )

    departure_events = (
        bookings.groupby("departure_date").size()
    )

    events = arrival_events.subtract(
        departure_events,
        fill_value=0
    )

    events = events.reindex(
        dates,
        fill_value=0
    )

    occupancy = events.cumsum().astype("int64")

    if (occupancy < 0).any():

        raise ValueError(
            "Negative concurrent room-night demand detected."
        )

    if occupancy.iloc[-1] != 0:

        raise ValueError(
            "Room-night demand did not return to zero."
        )

    expected_room_nights = int(
        bookings["total_nights"].sum()
    )

    calculated_room_nights = int(
        occupancy.sum()
    )

    if calculated_room_nights != expected_room_nights:

        raise ValueError(
            "Room-night reconciliation failed: "
            f"{calculated_room_nights} != "
            f"{expected_room_nights}"
        )

    return occupancy


def analyze_concurrent_room_demand(df, candidate_rooms):
    """Investigate overlapping multi-night reservations."""

    print_section("10. MULTI-PERIOD ROOM-NIGHT DEMAND")

    valid = df.loc[
        df["reserved_room_type"].isin(candidate_rooms)
        & df["arrival_date"].notna()
        & df["departure_date"].notna()
        & (df["total_nights"] > 0)
    ].copy()

    if valid.empty:

        raise ValueError(
            "No eligible reservations for room-night analysis."
        )

    dates = pd.date_range(
        valid["arrival_date"].min(),
        valid["departure_date"].max(),
        freq="D"
    )

    all_daily = []

    validation_rows = []

    for room in candidate_rooms:

        room_bookings = valid.loc[
            valid["reserved_room_type"] == room
        ]

        non_canceled = room_bookings.loc[
            room_bookings["is_canceled"] == 0
        ]

        requested = build_room_night_series(
            room_bookings,
            dates
        )

        observed_proxy = build_room_night_series(
            non_canceled,
            dates
        )

        if (observed_proxy > requested).any():

            raise ValueError(
                f"Invalid room-night demand for room {room}."
            )

        daily = pd.DataFrame({
            "date": dates,
            "reserved_room_type": room,
            "recorded_requested_room_nights": requested.values,
            "non_canceled_room_night_proxy": observed_proxy.values
        })

        all_daily.append(daily)

        validation_rows.append({
            "reserved_room_type": room,
            "eligible_reservations": len(room_bookings),
            "non_canceled_reservations": len(non_canceled),
            "expected_requested_room_nights": int(
                room_bookings["total_nights"].sum()
            ),
            "calculated_requested_room_nights": int(
                requested.sum()
            ),
            "expected_non_canceled_room_nights": int(
                non_canceled["total_nights"].sum()
            ),
            "calculated_non_canceled_room_nights": int(
                observed_proxy.sum()
            ),
            "validation_status": "Passed"
        })

    daily_demand = pd.concat(
        all_daily,
        ignore_index=True
    )

    # Exclude boundary periods from the descriptive summary.
    # This reduces, but does not eliminate, truncation effects.
    first_arrival = df["arrival_date"].min()
    last_arrival = df["arrival_date"].max()

    boundary_buffer = 14

    analysis_start = (
        first_arrival
        + pd.Timedelta(days=boundary_buffer)
    )

    analysis_end = (
        last_arrival
        - pd.Timedelta(days=boundary_buffer)
    )

    daily_demand["within_summary_window"] = (
        daily_demand["date"].between(
            analysis_start,
            analysis_end
        )
    )

    save_table(
        daily_demand,
        "opt_eda_city_concurrent_room_demand.csv"
    )

    validation = pd.DataFrame(validation_rows)

    save_table(
        validation,
        "opt_eda_city_room_night_validation.csv"
    )

    print("\nRoom-night reconciliation:")

    print(validation.to_string(index=False))

    analysis_window = daily_demand.loc[
        daily_demand["within_summary_window"]
    ]

    if analysis_window.empty:

        raise ValueError(
            "The selected room-night summary window is empty."
        )

    summary = (
        analysis_window.groupby("reserved_room_type")
        .agg(
            mean_requested_rooms=(
                "recorded_requested_room_nights", "mean"
            ),
            max_requested_rooms=(
                "recorded_requested_room_nights", "max"
            ),
            mean_non_canceled_rooms=(
                "non_canceled_room_night_proxy", "mean"
            ),
            median_non_canceled_rooms=(
                "non_canceled_room_night_proxy", "median"
            ),
            max_non_canceled_rooms=(
                "non_canceled_room_night_proxy", "max"
            ),
            non_canceled_p90=(
                "non_canceled_room_night_proxy",
                lambda x: x.quantile(0.90)
            ),
            non_canceled_p95=(
                "non_canceled_room_night_proxy",
                lambda x: x.quantile(0.95)
            ),
            non_canceled_p99=(
                "non_canceled_room_night_proxy",
                lambda x: x.quantile(0.99)
            )
        )
        .reset_index()
    )

    save_table(
        summary,
        "opt_eda_city_room_demand_summary.csv"
    )

    print("\nConcurrent room-night demand summary:")

    print(summary.round(2).to_string(index=False))

    print(
        "\nDescriptive summary window:",
        analysis_start.date(),
        "to",
        analysis_end.date()
    )

    plt.figure(figsize=(14, 6))

    sns.lineplot(
        data=analysis_window,
        x="date",
        y="non_canceled_room_night_proxy",
        hue="reserved_room_type",
        hue_order=candidate_rooms
    )

    plt.title(
        "Concurrent Non-Cancelled Room-Night Demand Proxy"
    )

    plt.xlabel("Date")
    plt.ylabel("Concurrent Room Demand Proxy")

    plt.legend(title="Reserved Room")

    save_figure(
        "opt_10_city_concurrent_room_demand.png"
    )

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=analysis_window,
        x="reserved_room_type",
        y="non_canceled_room_night_proxy",
        order=candidate_rooms
    )

    plt.title(
        "Distribution of Concurrent Room-Night Demand"
    )

    plt.xlabel("Reserved Room Category")
    plt.ylabel("Concurrent Room Demand Proxy")

    save_figure(
        "opt_11_city_room_demand_distribution.png"
    )

    # Select an illustrative 14-day window with substantial
    # recorded demand. This is descriptive, not a test scenario.
    total_demand = (
        analysis_window.groupby("date")[
            "non_canceled_room_night_proxy"
        ]
        .sum()
        .sort_index()
    )

    rolling = total_demand.rolling(
        14,
        min_periods=14
    ).sum().dropna()

    if not rolling.empty:

        example_end = rolling.idxmax()

        example_start = (
            example_end - pd.Timedelta(days=13)
        )

        example = analysis_window.loc[
            analysis_window["date"].between(
                example_start,
                example_end
            )
        ].copy()

        save_table(
            example,
            "opt_eda_city_example_14_day_window.csv"
        )

        plt.figure(figsize=(12, 6))

        sns.lineplot(
            data=example,
            x="date",
            y="non_canceled_room_night_proxy",
            hue="reserved_room_type",
            hue_order=candidate_rooms,
            marker="o"
        )

        plt.title(
            "Illustrative High-Demand 14-Day Window"
        )

        plt.xlabel("Date")
        plt.ylabel("Concurrent Room Demand Proxy")
        plt.xticks(rotation=45)

        save_figure(
            "opt_12_city_example_14_day_demand.png"
        )

        print(
            "\nIllustrative 14-day window:",
            example_start.date(),
            "to",
            example_end.date()
        )

    print(
        "\nIMPORTANT: Historical room-night demand does not "
        "establish actual physical hotel capacity."
    )


# =========================================================
# 13. PRELIMINARY FEATURE AVAILABILITY ASSESSMENT
# =========================================================

def analyze_feature_availability():
    """
    Record preliminary methodological decisions.

    These classifications are proposed assessments,
    not verified booking-time feature availability.
    """

    print_section("11. FEATURE AVAILABILITY ASSESSMENT")

    feature_rows = [
        (
            "hotel",
            "Exclude after hotel selection",
            "Constant within the City Hotel environment"
        ),
        (
            "is_canceled",
            "Target only",
            "Cancellation/no-show outcome"
        ),
        (
            "lead_time",
            "Candidate predictor",
            "Booking-to-arrival interval"
        ),
        (
            "arrival_date_year",
            "Candidate temporal attribute",
            "Review generalization across years"
        ),
        (
            "arrival_date_month",
            "Candidate predictor",
            "Scheduled arrival season"
        ),
        (
            "arrival_date_week_number",
            "Candidate predictor",
            "Scheduled arrival week; potentially redundant"
        ),
        (
            "arrival_date_day_of_month",
            "Candidate predictor",
            "Scheduled arrival day"
        ),
        (
            "stays_in_weekend_nights",
            "Candidate with availability caveat",
            "Recorded stay duration may reflect amendments"
        ),
        (
            "stays_in_week_nights",
            "Candidate with availability caveat",
            "Recorded stay duration may reflect amendments"
        ),
        (
            "adults",
            "Candidate with availability caveat",
            "Guest count may change after booking"
        ),
        (
            "children",
            "Candidate with availability caveat",
            "Missing values and possible amendments"
        ),
        (
            "babies",
            "Candidate with availability caveat",
            "Guest count may change after booking"
        ),
        (
            "meal",
            "Candidate with availability caveat",
            "Meal plan may be amended"
        ),
        (
            "country",
            "Candidate predictor",
            "Missing and high-cardinality categories"
        ),
        (
            "market_segment",
            "Candidate predictor",
            "Booking market segment"
        ),
        (
            "distribution_channel",
            "Candidate predictor",
            "Booking distribution channel"
        ),
        (
            "is_repeated_guest",
            "Candidate with availability caveat",
            "Historical guest information"
        ),
        (
            "previous_cancellations",
            "Candidate with availability caveat",
            "Historical information must precede decision"
        ),
        (
            "previous_bookings_not_canceled",
            "Candidate with availability caveat",
            "Historical information must precede decision"
        ),
        (
            "reserved_room_type",
            "Candidate with availability caveat",
            "Reserved category may reflect amendments"
        ),
        (
            "assigned_room_type",
            "Exclude from primary ML",
            "Operational assignment may occur after booking"
        ),
        (
            "booking_changes",
            "Exclude from primary ML",
            "May contain post-booking information"
        ),
        (
            "deposit_type",
            "Exclude initially; investigate",
            "Strong outcome association and timing uncertainty"
        ),
        (
            "agent",
            "Candidate with availability caveat",
            "Categorical identifier; missingness requires review"
        ),
        (
            "company",
            "Exclude from primary ML initially",
            "High missingness and identifier characteristics"
        ),
        (
            "days_in_waiting_list",
            "Exclude from primary ML",
            "May contain post-booking information"
        ),
        (
            "customer_type",
            "Candidate with availability caveat",
            "Verify classification timing"
        ),
        (
            "adr",
            "Revenue proxy; exclude initially from primary ML",
            "Historical rate may reflect booking amendments"
        ),
        (
            "required_car_parking_spaces",
            "Exclude initially; investigate",
            "Request timing may be after booking"
        ),
        (
            "total_of_special_requests",
            "Exclude initially; investigate",
            "Requests may accumulate after booking"
        ),
        (
            "reservation_status",
            "Exclude from ML",
            "Direct outcome information"
        ),
        (
            "reservation_status_date",
            "Temporal audit only",
            "Outcome availability information"
        )
    ]

    assessment = pd.DataFrame(
        feature_rows,
        columns=[
            "feature",
            "preliminary_treatment",
            "justification"
        ]
    )

    save_table(
        assessment,
        "opt_eda_feature_availability.csv"
    )

    print(assessment.to_string(index=False))

    print(
        "\nFeature treatments remain preliminary until "
        "the preprocessing methodology is finalized."
    )


# =========================================================
# 14. MAIN EXECUTION
# =========================================================

def main():

    print("=" * 75)
    print("STAGE 04 - OPTIMIZATION-SPECIFIC DATA ANALYSIS")
    print("=" * 75)

    city = load_city_hotel_data()

    city = derive_reservation_attributes(city)

    analyze_city_data_quality(city)

    candidate_rooms = analyze_room_categories(city)

    analyze_room_revenue(city, candidate_rooms)

    analyze_room_stays(city, candidate_rooms)

    analyze_city_cancellations(city)

    analyze_temporal_outcomes(city)

    analyze_daily_arrivals(city, candidate_rooms)

    analyze_concurrent_room_demand(
        city,
        candidate_rooms
    )

    analyze_feature_availability()

    print_section(
        "OPTIMIZATION-SPECIFIC DATA ANALYSIS COMPLETED"
    )

    print(f"Hotel: {PRIMARY_HOTEL}")
    print(f"Analyzed reservations: {len(city):,}")
    print(f"Candidate room categories: {candidate_rooms}")

    print(f"\nFigures directory: {FIGURES_DIR}")
    print(f"Tables directory: {TABLES_DIR}")

    print("\nOriginal dataset remains unchanged.")

    print(
        "No permanent preprocessing, model training "
        "or capacity selection has been performed."
    )

    print(
        "Next step: Review outputs and finalize "
        "the preprocessing methodology."
    )


if __name__ == "__main__":
    main()
