
"""
Initial dataset audit.

Investigates the original dataset without modifying it.
"""

import pandas as pd

from config import (
    RAW_DATA_PATH,
    TABLES_DIR,
    TARGET_COLUMN,
    HOTEL_COLUMN,
)


def main():

    print("=" * 70)
    print("HOTEL BOOKING DEMAND - INITIAL DATASET AUDIT")
    print("=" * 70)

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH, low_memory=False)

    print("\n1. DATASET OVERVIEW")
    print("-" * 70)
    print(f"Dataset path: {RAW_DATA_PATH}")
    print(f"Number of rows: {df.shape[0]:,}")
    print(f"Number of columns: {df.shape[1]}")

    print("\n2. COLUMN NAMES AND DATA TYPES")
    print("-" * 70)
    print(df.dtypes.to_string())

    print("\n3. FIRST FIVE RECORDS")
    print("-" * 70)
    print(df.head().to_string())

    print("\n4. MISSING VALUES")
    print("-" * 70)

    audit = pd.DataFrame({
        "column": df.columns,
        "data_type": df.dtypes.astype(str).values,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean() * 100
        ).round(4).values,
        "unique_values": df.nunique(dropna=True).values
    })

    print(
        audit[audit["missing_count"] > 0]
        .sort_values("missing_count", ascending=False)
        .to_string(index=False)
    )

    print("\n5. DUPLICATE RECORDS")
    print("-" * 70)
    print(f"Exact duplicate rows: {df.duplicated().sum():,}")

    print("\n6. TARGET VARIABLE DISTRIBUTION")
    print("-" * 70)

    print(df[TARGET_COLUMN].value_counts(dropna=False))

    print("\nTarget percentages:")
    print(
        df[TARGET_COLUMN]
        .value_counts(normalize=True, dropna=False)
        .mul(100)
        .round(2)
    )

    print("\n7. HOTEL DISTRIBUTION")
    print("-" * 70)
    print(df[HOTEL_COLUMN].value_counts(dropna=False))

    print("\n8. CANCELLATION RATE BY HOTEL")
    print("-" * 70)

    hotel_summary = (
        df.groupby(HOTEL_COLUMN)
        .agg(
            total_bookings=(TARGET_COLUMN, "size"),
            cancelled_bookings=(TARGET_COLUMN, "sum"),
            cancellation_rate=(TARGET_COLUMN, "mean")
        )
        .reset_index()
    )

    hotel_summary["cancellation_rate"] = (
        hotel_summary["cancellation_rate"] * 100
    ).round(2)

    print(hotel_summary.to_string(index=False))

    print("\n9. NUMERICAL SUMMARY")
    print("-" * 70)
    print(df.describe().T.to_string())

    print("\n10. CATEGORICAL FEATURE SUMMARY")
    print("-" * 70)

    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns

    for column in categorical_columns:
        print(f"\nColumn: {column}")
        print(f"Unique values: {df[column].nunique()}")
        print(df[column].value_counts(dropna=False).head(10))

    # Save audit results
    audit.to_csv(
        TABLES_DIR / "dataset_column_audit.csv",
        index=False
    )

    hotel_summary.to_csv(
        TABLES_DIR / "hotel_cancellation_summary.csv",
        index=False
    )

    df.describe().T.to_csv(
        TABLES_DIR / "numerical_feature_summary.csv"
    )

    print("\n" + "=" * 70)
    print("DATASET AUDIT COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Results saved to: {TABLES_DIR}")
    print("Original dataset has not been modified.")


if __name__ == "__main__":
    main()
