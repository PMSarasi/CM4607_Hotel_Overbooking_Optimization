"""
Exploratory Data Analysis for Hotel Overbooking Optimization.

This module investigates historical booking patterns,
cancellation behaviour, revenue-related characteristics,
and data quality to support machine learning and
evolutionary optimization.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------
# 1. Project paths and visualization settings
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hotel_bookings.csv"

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")

HOTEL_ORDER = ["City Hotel", "Resort Hotel"]
HOTEL_PALETTE = {
    "City Hotel": "#4C72B0",
    "Resort Hotel": "#DD8452"
}

MONTH_ORDER = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]


# ---------------------------------------------------------
# 2. Load dataset
# ---------------------------------------------------------

def load_data():
    """Load the original hotel booking dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset loaded: {df.shape[0]:,} rows")
    print(f"Number of columns: {df.shape[1]}")

    return df


# ---------------------------------------------------------
# 3. Save figures
# ---------------------------------------------------------

def save_figure(filename):
    """Save the current figure at report-quality resolution."""

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Figure saved: {filename}")


# ---------------------------------------------------------
# 4. Cancellation summary
# ---------------------------------------------------------

def cancellation_summary(df, column):
    """Calculate booking counts and cancellation rates."""

    summary = (
        df.groupby(column, observed=True, dropna=False)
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
    ).round(2)

    return summary


# ---------------------------------------------------------
# 5. Overall cancellation distribution
# ---------------------------------------------------------

def analyze_cancellation_distribution(df):

    summary = cancellation_summary(df, "is_canceled")

    summary["booking_status"] = summary["is_canceled"].map({
        0: "Not Cancelled",
        1: "Cancelled"
    })

    summary["percentage"] = (
        summary["total_bookings"] / len(df) * 100
    ).round(2)

    summary.to_csv(
        TABLES_DIR / "eda_cancellation_summary.csv",
        index=False
    )

    plt.figure(figsize=(7, 5))

    ax = sns.barplot(
        data=summary,
        x="booking_status",
        y="total_bookings"
    )

    labels = [
        f"{count:,}\n({percentage:.2f}%)"
        for count, percentage in zip(
            summary["total_bookings"], summary["percentage"]
        )
    ]
    ax.bar_label(ax.containers[0], labels=labels, padding=4)
    ax.set_ylim(0, summary["total_bookings"].max() * 1.20)

    plt.title("Overall Booking Cancellation Distribution")
    plt.xlabel("Booking Status")
    plt.ylabel("Number of Bookings")

    save_figure("01_cancellation_distribution.png")

    print("\nOverall cancellation distribution:")
    print(summary.to_string(index=False))


# ---------------------------------------------------------
# 6. Hotel-specific cancellation analysis
# ---------------------------------------------------------

def analyze_hotel_cancellations(df):

    summary = cancellation_summary(df, "hotel")

    summary.to_csv(
        TABLES_DIR / "eda_hotel_summary.csv",
        index=False
    )

    plt.figure(figsize=(7, 5))

    ax = sns.barplot(
        data=summary,
        x="hotel",
        y="cancellation_rate_pct",
        hue="hotel",
        order=HOTEL_ORDER,
        hue_order=HOTEL_ORDER,
        palette=HOTEL_PALETTE,
        legend=False
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=3)

    plt.ylim(0, 100)
    plt.title("Cancellation Rate by Hotel Type")
    plt.xlabel("Hotel Type")
    plt.ylabel("Cancellation Rate (%)")

    save_figure("02_cancellation_by_hotel.png")

    print("\nHotel-specific cancellation summary:")
    print(summary.to_string(index=False))


# ---------------------------------------------------------
# 7. Lead time analysis
# ---------------------------------------------------------

def analyze_lead_time(df):

    analysis_df = df.copy()

    bins = [-1, 7, 30, 90, 180, 365, float("inf")]

    labels = [
        "0-7",
        "8-30",
        "31-90",
        "91-180",
        "181-365",
        "366+"
    ]

    analysis_df["lead_time_group"] = pd.cut(
        analysis_df["lead_time"],
        bins=bins,
        labels=labels
    )

    summary = cancellation_summary(
        analysis_df,
        "lead_time_group"
    )

    summary.to_csv(
        TABLES_DIR / "eda_lead_time_summary.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    ax = sns.barplot(
        data=summary,
        x="lead_time_group",
        y="cancellation_rate_pct",
        order=labels
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)

    plt.ylim(0, 100)
    plt.title("Cancellation Rate by Booking Lead Time")
    plt.xlabel("Lead Time (Days)")
    plt.ylabel("Cancellation Rate (%)")

    save_figure("03_cancellation_by_lead_time.png")

    print("\nLead time analysis:")
    print(summary.to_string(index=False))


# ---------------------------------------------------------
# 8. Monthly cancellation patterns
# ---------------------------------------------------------

def analyze_monthly_patterns(df):

    summary = (
        df.groupby(
            ["hotel", "arrival_date_month"],
            observed=True
        )
        .agg(
            total_bookings=("is_canceled", "size"),
            canceled_bookings=("is_canceled", "sum")
        )
        .reset_index()
    )

    summary["cancellation_rate_pct"] = (
        summary["canceled_bookings"]
        / summary["total_bookings"] * 100
    ).round(2)

    summary["arrival_date_month"] = pd.Categorical(
        summary["arrival_date_month"],
        categories=MONTH_ORDER,
        ordered=True
    )

    summary = summary.sort_values(
        ["hotel", "arrival_date_month"]
    )

    summary.to_csv(
        TABLES_DIR / "eda_monthly_summary.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=summary,
        x="arrival_date_month",
        y="cancellation_rate_pct",
        hue="hotel",
        hue_order=HOTEL_ORDER,
        palette=HOTEL_PALETTE,
        marker="o"
    )

    plt.title("Cancellation Rate by Arrival Month and Hotel")
    plt.xlabel("Arrival Month")
    plt.ylabel("Cancellation Rate (%)")
    plt.xticks(rotation=45)
    plt.ylim(0, 100)

    save_figure("04_monthly_cancellation_patterns.png")


# ---------------------------------------------------------
# 9. Categorical feature analysis
# ---------------------------------------------------------

def analyze_categorical_features(df):

    features = {
        "deposit_type": (
            "Deposit Type",
            "05_cancellation_by_deposit_type.png"
        ),
        "market_segment": (
            "Market Segment",
            "06_cancellation_by_market_segment.png"
        ),
        "customer_type": (
            "Customer Type",
            "07_cancellation_by_customer_type.png"
        ),
        "reserved_room_type": (
            "Reserved Room Type",
            "11_reserved_room_type.png"
        )
    }

    all_summaries = []

    for feature, (label, filename) in features.items():

        summary = cancellation_summary(df, feature)

        summary = summary.sort_values(
            "cancellation_rate_pct",
            ascending=False
        )

        plt.figure(figsize=(12, max(5, len(summary) * 0.65)))

        # Keep presentation labels separate from the exported summary.
        plot_summary = summary.assign(
            display_category=summary[feature].astype(str)
            + " (n=" + summary["total_bookings"].map(lambda n: f"{n:,}") + ")"
        )

        ax = sns.barplot(
            data=plot_summary,
            x="cancellation_rate_pct",
            y="display_category",
            order=plot_summary["display_category"].tolist()
        )

        for container in ax.containers:
            ax.bar_label(
                container,
                fmt="%.2f%%",
                padding=4
            )

        plt.xlim(0, 112)
        plt.title(f"Cancellation Rate by {label}")
        plt.xlabel("Cancellation Rate (%)")
        plt.ylabel(label)

        save_figure(filename)

        summary = summary.rename(
            columns={feature: "category"}
        )

        summary.insert(0, "feature", feature)

        all_summaries.append(summary)

    combined_summary = pd.concat(
        all_summaries,
        ignore_index=True
    )

    combined_summary.to_csv(
        TABLES_DIR / "eda_categorical_summary.csv",
        index=False
    )


# ---------------------------------------------------------
# 10. Previous cancellation behaviour
# ---------------------------------------------------------

def analyze_previous_cancellations(df):

    analysis_df = df.copy()

    analysis_df["previous_cancellation_group"] = (
        analysis_df["previous_cancellations"]
        .apply(
            lambda value: "0" if value == 0
            else "1" if value == 1
            else "2+"
        )
    )

    summary = cancellation_summary(
        analysis_df,
        "previous_cancellation_group"
    )

    summary.to_csv(
        TABLES_DIR / "eda_previous_cancellations.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    group_order = ["0", "1", "2+"]
    plot_summary = summary.set_index("previous_cancellation_group").reindex(group_order).dropna(subset=["total_bookings"]).reset_index()
    plot_summary["display_group"] = (
        plot_summary["previous_cancellation_group"]
        + "\n(n=" + plot_summary["total_bookings"].map(lambda n: f"{int(n):,}") + ")"
    )

    ax = sns.barplot(
        data=plot_summary,
        x="display_group",
        y="cancellation_rate_pct",
        order=plot_summary["display_group"].tolist()
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=4)

    plt.ylim(0, 105)
    plt.title("Cancellation Rate by Previous Cancellation History")
    plt.xlabel("Number of Previous Cancellations")
    plt.ylabel("Cancellation Rate (%)")

    save_figure("08_previous_cancellations.png")


# ---------------------------------------------------------
# 11. Average Daily Rate analysis
# ---------------------------------------------------------

def analyze_adr(df):

    summary = (
        df.groupby("hotel")["adr"]
        .describe()
        .reset_index()
    )

    summary.to_csv(
        TABLES_DIR / "eda_adr_summary.csv",
        index=False
    )

    # Limit the visualization to the central distribution.
    # The original dataset is not modified.

    upper_limit = df["adr"].quantile(0.99)

    plot_df = df[
        (df["adr"] >= 0)
        & (df["adr"] <= upper_limit)
    ]

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=plot_df,
        x="hotel",
        y="adr",
        hue="hotel",
        order=HOTEL_ORDER,
        hue_order=HOTEL_ORDER,
        palette=HOTEL_PALETTE,
        legend=False,
        flierprops={"markersize": 2, "alpha": 0.3}
    )

    plt.title(
        "ADR Distribution by Hotel "
        "(Non-negative Values up to 99th Percentile)"
    )

    plt.xlabel("Hotel Type")
    plt.ylabel("Average Daily Rate (ADR)")

    save_figure("09_adr_distribution.png")

    print("\nADR analysis:")
    print(f"Minimum ADR: {df['adr'].min():.2f}")
    print(f"Maximum ADR: {df['adr'].max():.2f}")
    print(f"Negative ADR records: {(df['adr'] < 0).sum()}")
    print(f"99th percentile ADR: {upper_limit:.2f}")


# ---------------------------------------------------------
# 12. Length-of-stay analysis
# ---------------------------------------------------------

def analyze_length_of_stay(df):

    analysis_df = df.copy()

    analysis_df["total_nights"] = (
        analysis_df["stays_in_weekend_nights"]
        + analysis_df["stays_in_week_nights"]
    )

    summary = (
        analysis_df.groupby("hotel")["total_nights"]
        .describe()
        .reset_index()
    )

    summary.to_csv(
        TABLES_DIR / "eda_length_of_stay_summary.csv",
        index=False
    )

    upper_limit = analysis_df["total_nights"].quantile(0.99)

    plot_df = analysis_df[
        analysis_df["total_nights"] <= upper_limit
    ]

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=plot_df,
        x="total_nights",
        hue="hotel",
        hue_order=HOTEL_ORDER,
        palette=HOTEL_PALETTE,
        discrete=True,
        multiple="layer",
        stat="probability",
        common_norm=False,
        alpha=0.5
    )

    plt.title(
        "Length-of-Stay Distribution "
        "(Up to 99th Percentile)"
    )

    plt.xlabel("Total Number of Nights")
    plt.ylabel("Proportion of Bookings")

    save_figure("10_length_of_stay.png")

    print("\nLength-of-stay analysis:")
    print(summary.to_string(index=False))

    print(
        "Zero-night bookings:",
        (analysis_df["total_nights"] == 0).sum()
    )


# ---------------------------------------------------------
# 13. Missing values and data quality
# ---------------------------------------------------------

def analyze_data_quality(df):

    missing_summary = pd.DataFrame({
        "feature": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean().values * 100
        ).round(4)
    })

    missing_summary = missing_summary[
        missing_summary["missing_count"] > 0
    ].sort_values(
        "missing_percentage",
        ascending=False
    )

    missing_summary.to_csv(
        TABLES_DIR / "eda_missing_values.csv",
        index=False
    )

    if not missing_summary.empty:

        plt.figure(figsize=(12, 5))

        ax = sns.barplot(
            data=missing_summary,
            x="missing_percentage",
            y="feature"
        )

        labels = [
            f"{percentage:.4f}% (n={count:,})"
            for percentage, count in zip(
                missing_summary["missing_percentage"],
                missing_summary["missing_count"]
            )
        ]
        ax.bar_label(ax.containers[0], labels=labels, padding=4)

        plt.xlim(0, 135)
        plt.title("Missing Values by Feature")
        plt.xlabel("Missing Values (%)")
        plt.ylabel("Feature")

        save_figure("12_missing_values.png")

    total_nights = (
        df["stays_in_weekend_nights"]
        + df["stays_in_week_nights"]
    )

    total_guests = (
        df["adults"]
        + df["children"].fillna(0)
        + df["babies"]
    )

    quality_summary = pd.DataFrame({
        "issue": [
            "Exact duplicate rows beyond first occurrence",
            "Negative ADR",
            "Zero ADR",
            "Zero-night bookings",
            "Zero recorded guests (missing children treated as zero)",
            "Missing children",
            "Missing country",
            "Missing agent",
            "Missing company"
        ],
        "record_count": [
            df.duplicated().sum(),
            (df["adr"] < 0).sum(),
            (df["adr"] == 0).sum(),
            (total_nights == 0).sum(),
            (total_guests == 0).sum(),
            df["children"].isna().sum(),
            df["country"].isna().sum(),
            df["agent"].isna().sum(),
            df["company"].isna().sum()
        ]
    })

    quality_summary["percentage"] = (
        quality_summary["record_count"]
        / len(df) * 100
    ).round(4)

    quality_summary.to_csv(
        TABLES_DIR / "eda_data_quality_summary.csv",
        index=False
    )

    print("\nData quality summary:")
    print(quality_summary.to_string(index=False))


# ---------------------------------------------------------
# 14. Main execution
# ---------------------------------------------------------

def main():

    print("=" * 70)
    print("HOTEL BOOKING DEMAND - EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    df = load_data()

    analyze_cancellation_distribution(df)
    analyze_hotel_cancellations(df)
    analyze_lead_time(df)
    analyze_monthly_patterns(df)
    analyze_categorical_features(df)
    analyze_previous_cancellations(df)
    analyze_adr(df)
    analyze_length_of_stay(df)
    analyze_data_quality(df)

    print("\n" + "=" * 70)
    print("EXPLORATORY DATA ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"Figures directory: {FIGURES_DIR}")
    print(f"Tables directory: {TABLES_DIR}")

    print("Original dataset remains unchanged.")


if __name__ == "__main__":
    main()