
"""
CM4607 - Computational Intelligence Coursework

Stage 07E:
Temporal Robustness and Training Population Sensitivity

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Objectives
----------
1. Compare fixed-gap and planned-departure maturity.
2. Investigate additional eligible training observations.
3. Evaluate conservative probability shrinkage.
4. Compare against historical cancellation baselines.
5. Assess chronological robustness.
6. Preserve calibration and reserved test isolation.
7. Generate reproducible experimental evidence.

Run:
    python -m src.ml_temporal_robustness
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 01. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "data"
    / "processed"
    / "city_hotel_optimization_preparation.csv"
)

FE_DIR = ROOT / "data" / "processed" / "feature_engineering"

TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "models" / "temporal_robustness"

SEED = 42

TARGET = "is_canceled"

ROOM_TYPES = ["A", "D", "F"]

MAX_LEAD = 60
MAX_STAY = 14
MATURITY_GAP = MAX_LEAD + MAX_STAY

COVERAGE_START = pd.Timestamp("2015-07-01")

COVERAGE_END = (
    pd.Timestamp("2017-08-31")
    - pd.Timedelta(days=MAX_LEAD)
)

TRAIN_START = pd.Timestamp("2015-07-01")
TRAIN_END = pd.Timestamp("2016-07-01")

VALIDATION_START = pd.Timestamp("2016-07-01")
VALIDATION_END = pd.Timestamp("2016-11-01")

RECENT_WINDOW_DAYS = 90
RECENT_MIN_RECORDS = 100

EPSILON = 1e-7

SHRINKAGE_WEIGHTS = [0.25, 0.50, 0.75, 1.00]

MATURITY_METHODS = [
    "fixed_gap",
    "planned_departure",
]

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
]

FOLD_WINDOWS = [
    ("2015-11-01", "2015-12-01"),
    ("2015-12-01", "2016-01-01"),
    ("2016-01-01", "2016-02-01"),
    ("2016-02-01", "2016-03-01"),
    ("2016-03-01", "2016-04-01"),
]

NUMERIC_FEATURES = [
    "lead_time",
    "lead_time_log",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "total_nights",
    "adults",
    "children",
    "babies",
    "total_guests",
    "arrival_weekday_sin",
    "arrival_weekday_cos",
]

CATEGORICAL_FEATURES = [
    "reserved_room_type",
    "meal",
    "market_segment",
    "distribution_channel",
    "customer_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_PARAMETERS = {
    "logistic_regression": {
        "C": 0.1,
        "max_iter": 2000,
        "solver": "lbfgs",
        "random_state": SEED,
    },
    "random_forest": {
        "n_estimators": 300,
        "max_depth": 8,
        "min_samples_leaf": 20,
        "max_features": "sqrt",
        "random_state": SEED,
        "n_jobs": -1,
    },
    "hist_gradient_boosting": {
        "max_iter": 100,
        "learning_rate": 0.1,
        "max_leaf_nodes": 7,
        "l2_regularization": 10.0,
        "min_samples_leaf": 20,
        "early_stopping": False,
        "random_state": SEED,
    },
}

CHECKS = []


# ============================================================
# 02. GENERAL UTILITIES
# ============================================================

def prepare_directories():
    for directory in [TABLE_DIR, FIGURE_DIR, MODEL_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def check(name, condition, details=""):
    passed = bool(condition)

    CHECKS.append(
        {
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "details": str(details),
        }
    )

    if not passed:
        pd.DataFrame(CHECKS).to_csv(
            TABLE_DIR / "ml_robust_validation_checks.csv",
            index=False,
        )

        raise AssertionError(f"{name}: {details}")


def save_table(data, filename):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    path = TABLE_DIR / filename
    data.to_csv(path, index=False)

    print(f"[SAVED TABLE] {filename}")

    return path


def save_figure(filename):
    path = FIGURE_DIR / filename

    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"[SAVED FIGURE] {filename}")


def candidate_id(method, model, alpha):
    return f"{method}__{model}__alpha_{alpha:.2f}"


def baseline_id(method, baseline):
    return f"{method}__{baseline}"


# ============================================================
# 03. LOAD DEVELOPMENT DATA ONLY
# ============================================================

def load_development_data():
    print("\n" + "=" * 70)
    print("LOADING DEVELOPMENT DATA")
    print("=" * 70)

    required = [
        "record_id",
        "estimated_booking_date",
        "arrival_date",
        "departure_date",
        "outcome_date",
        TARGET,
        "lead_time",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "total_nights",
        "adults",
        "children",
        "babies",
        "total_guests",
        *CATEGORICAL_FEATURES,
    ]

    required = list(dict.fromkeys(required))

    header = pd.read_csv(SOURCE, nrows=0)

    missing = sorted(set(required) - set(header.columns))

    check(
        "required_source_columns",
        len(missing) == 0,
        missing,
    )

    # Read the historical source in chunks.
    # Retain only bookings from the development period.
    # Calibration and test partition files are never loaded.

    development_chunks = []

    for chunk in pd.read_csv(
        SOURCE,
        usecols=required,
        chunksize=20000,
        low_memory=False,
    ):
        booking_dates = pd.to_datetime(
            chunk["estimated_booking_date"],
            errors="raise",
        )

        development_mask = (
            (booking_dates >= TRAIN_START)
            & (booking_dates < VALIDATION_END)
        )

        development_chunks.append(
            chunk.loc[development_mask].copy()
        )

    df = pd.concat(
        development_chunks,
        ignore_index=True,
    )

    date_columns = [
        "estimated_booking_date",
        "arrival_date",
        "departure_date",
        "outcome_date",
    ]

    for column in date_columns:
        df[column] = pd.to_datetime(
            df[column],
            errors="raise",
        )

    check(
        "unique_development_record_ids",
        df["record_id"].is_unique,
    )

    check(
        "development_dates_valid",
        not df[date_columns].isna().any().any(),
    )

    check(
        "development_period_only",
        df["estimated_booking_date"].lt(
            VALIDATION_END
        ).all(),
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="raise",
    ).astype(int)

    check(
        "binary_target",
        set(df[TARGET].unique()) == {0, 1},
    )

    # Preserve Stage 06 operational scope.

    scope_mask = (
        df["reserved_room_type"].isin(ROOM_TYPES)
        & df["lead_time"].between(0, MAX_LEAD)
        & df["total_nights"].between(1, MAX_STAY)
        & df["estimated_booking_date"].between(
            COVERAGE_START,
            COVERAGE_END,
        )
    )

    df = df.loc[scope_mask].copy()

    check(
        "planned_departure_consistency",
        (
            df["departure_date"]
            == df["arrival_date"]
            + pd.to_timedelta(
                df["total_nights"],
                unit="D",
            )
        ).all(),
    )

    check(
        "outcome_not_after_planned_departure",
        (
            df["outcome_date"]
            <= df["departure_date"]
        ).all(),
    )

    check(
        "outcome_not_before_booking",
        (
            df["outcome_date"]
            >= df["estimated_booking_date"]
        ).all(),
    )

    check(
        "booking_date_reconstruction",
        (
            df["estimated_booking_date"]
            == df["arrival_date"]
            - pd.to_timedelta(
                df["lead_time"],
                unit="D",
            )
        ).all(),
    )

    # Deterministic feature transformations.
    # No statistical preprocessing is fitted here.

    df["lead_time_log"] = np.log1p(
        df["lead_time"]
    )

    weekday = df["arrival_date"].dt.day_of_week

    df["arrival_weekday_sin"] = np.sin(
        2 * np.pi * weekday / 7
    )

    df["arrival_weekday_cos"] = np.cos(
        2 * np.pi * weekday / 7
    )

    for column in NUMERIC_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    for column in CATEGORICAL_FEATURES:
        df[column] = (
            df[column]
            .fillna("Unknown")
            .astype(str)
        )

    check(
        "no_missing_predictors",
        not df[FEATURES].isna().any().any(),
    )

    check(
        "finite_numeric_predictors",
        np.isfinite(
            df[NUMERIC_FEATURES].to_numpy()
        ).all(),
    )

    forbidden = {
        TARGET,
        "record_id",
        "outcome_date",
        "reservation_status",
        "reservation_status_date",
        "assigned_room_type",
        "booking_changes",
        "deposit_type",
        "adr",
        "days_in_waiting_list",
    }

    check(
        "forbidden_predictors_excluded",
        not bool(set(FEATURES) & forbidden),
    )

    df = df.sort_values(
        ["estimated_booking_date", "record_id"]
    ).reset_index(drop=True)

    print(f"Development scope records: {len(df):,}")
    print(f"Predictor count: {len(FEATURES)}")

    return df


# ============================================================
# 04. RECONSTRUCT AND VERIFY ORIGINAL PARTITIONS
# ============================================================

def verify_original_partitions(df):
    original_train = pd.read_csv(
        FE_DIR / "metadata_train.csv",
        usecols=["record_id", TARGET],
    )

    original_validation = pd.read_csv(
        FE_DIR / "metadata_validation.csv",
        usecols=["record_id", TARGET],
    )

    fixed_train = select_training(
        df,
        TRAIN_END,
        "fixed_gap",
    )

    validation_cutoff = (
        VALIDATION_END
        - pd.Timedelta(days=MATURITY_GAP)
    )

    validation = df.loc[
        (df["estimated_booking_date"] >= VALIDATION_START)
        & (
            df["estimated_booking_date"]
            < validation_cutoff
        )
    ].copy()

    check(
        "original_training_ids_reproduced",
        set(fixed_train["record_id"])
        == set(original_train["record_id"]),
        (
            f"Reconstructed={len(fixed_train)}, "
            f"original={len(original_train)}"
        ),
    )

    check(
        "original_validation_ids_reproduced",
        set(validation["record_id"])
        == set(original_validation["record_id"]),
        (
            f"Reconstructed={len(validation)}, "
            f"original={len(original_validation)}"
        ),
    )

    for name, reconstructed, original in [
        ("train", fixed_train, original_train),
        ("validation", validation, original_validation),
    ]:
        comparison = reconstructed[
            ["record_id", TARGET]
        ].merge(
            original,
            on="record_id",
            suffixes=("_new", "_original"),
            validate="one_to_one",
        )

        check(
            f"original_{name}_labels_reproduced",
            (
                comparison[f"{TARGET}_new"]
                == comparison[f"{TARGET}_original"]
            ).all(),
        )

        original_x = pd.read_csv(
            FE_DIR / f"X_{name}.csv"
        )

        check(
            f"original_{name}_feature_length",
            len(original_x) == len(original),
        )

        ordered = (
            reconstructed
            .set_index("record_id")
            .loc[original["record_id"]]
        )

        check(
            f"original_{name}_numeric_features",
            np.allclose(
                ordered[NUMERIC_FEATURES].to_numpy(
                    dtype=float
                ),
                original_x[NUMERIC_FEATURES].to_numpy(
                    dtype=float
                ),
                rtol=1e-8,
                atol=1e-8,
            ),
        )

        check(
            f"original_{name}_categorical_features",
            (
                ordered[CATEGORICAL_FEATURES]
                .astype(str)
                .to_numpy()
                == original_x[CATEGORICAL_FEATURES]
                .astype(str)
                .to_numpy()
            ).all(),
        )

    check(
        "validation_outcomes_available_before_calibration",
        validation["outcome_date"].lt(
            VALIDATION_END
        ).all(),
    )

    print(
        f"Original training population reproduced: "
        f"{len(fixed_train):,}"
    )

    print(
        f"Original validation population reproduced: "
        f"{len(validation):,}"
    )

    return fixed_train, validation


# ============================================================
# 05. TRAINING MATURITY APPROACHES
# ============================================================

def select_training(df, cutoff, method):
    cutoff = pd.Timestamp(cutoff)

    historical = (
        (df["estimated_booking_date"] >= TRAIN_START)
        & (df["estimated_booking_date"] < cutoff)
    )

    if method == "fixed_gap":
        maturity = (
            df["estimated_booking_date"]
            < cutoff - pd.Timedelta(days=MATURITY_GAP)
        )

    elif method == "planned_departure":
        maturity = (
            df["departure_date"] < cutoff
        )

    else:
        raise ValueError(
            f"Unknown maturity method: {method}"
        )

    # Actual outcomes are NOT used to select records.

    return df.loc[
        historical & maturity
    ].copy()


def verify_training_population(
    train,
    evaluation,
    cutoff,
    label,
):
    cutoff = pd.Timestamp(cutoff)

    check(
        f"{label}_nonempty_training",
        len(train) > 0,
    )

    check(
        f"{label}_training_both_classes",
        train[TARGET].nunique() == 2,
    )

    check(
        f"{label}_evaluation_both_classes",
        evaluation[TARGET].nunique() == 2,
    )

    check(
        f"{label}_booking_chronology",
        train["estimated_booking_date"].lt(
            cutoff
        ).all(),
    )

    check(
        f"{label}_planned_departure_maturity",
        train["departure_date"].lt(
            cutoff
        ).all(),
    )

    # Outcome dates are used only for auditing availability.

    check(
        f"{label}_outcome_availability",
        train["outcome_date"].lt(
            cutoff
        ).all(),
    )

    check(
        f"{label}_no_record_overlap",
        not bool(
            set(train["record_id"])
            & set(evaluation["record_id"])
        ),
    )


# ============================================================
# 06. CHRONOLOGICAL EVALUATION FOLDS
# ============================================================

def construct_folds(df, original_train):
    folds = []

    expected_counts = [
        919,
        728,
        1584,
        1954,
        1335,
    ]

    for index, (start, end) in enumerate(
        FOLD_WINDOWS,
        start=1,
    ):
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        # Preserve the original Stage 07 evaluation
        # population for each chronological fold.

        evaluation = original_train.loc[
            (
                original_train["estimated_booking_date"]
                >= start
            )
            & (
                original_train["estimated_booking_date"]
                < end
            )
        ].copy()

        check(
            f"fold_{index}_original_evaluation_count",
            len(evaluation)
            == expected_counts[index - 1],
            (
                f"Observed={len(evaluation)}, "
                f"expected={expected_counts[index - 1]}"
            ),
        )

        folds.append(
            {
                "fold": index,
                "start": start,
                "end": end,
                "evaluation": evaluation,
            }
        )

    return folds


# ============================================================
# 07. HISTORICAL PROBABILITY BASELINES
# ============================================================

def historical_priors(train, cutoff):
    cutoff = pd.Timestamp(cutoff)

    global_prior = float(
        train[TARGET].mean()
    )

    recent_start = (
        cutoff
        - pd.Timedelta(days=RECENT_WINDOW_DAYS)
    )

    # Recent bookings are drawn from the already
    # maturity-eligible training population.

    recent = train.loc[
        train["estimated_booking_date"]
        >= recent_start
    ]

    fallback = len(recent) < RECENT_MIN_RECORDS

    if fallback:
        recent_prior = global_prior
    else:
        recent_prior = float(
            recent[TARGET].mean()
        )

    return {
        "global_prior": global_prior,
        "recent_prior": recent_prior,
        "recent_records": len(recent),
        "recent_fallback": fallback,
    }


# ============================================================
# 08. MODEL PIPELINES
# ============================================================

def build_pipeline(model_name):
    if model_name == "logistic_regression":
        numeric_transformer = StandardScaler()

        estimator = LogisticRegression(
            **MODEL_PARAMETERS[model_name]
        )

    elif model_name == "random_forest":
        numeric_transformer = "passthrough"

        estimator = RandomForestClassifier(
            **MODEL_PARAMETERS[model_name]
        )

    elif model_name == "hist_gradient_boosting":
        numeric_transformer = "passthrough"

        estimator = HistGradientBoostingClassifier(
            **MODEL_PARAMETERS[model_name]
        )

    else:
        raise ValueError(model_name)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


# ============================================================
# 09. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):
    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    clipped = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON,
    )

    return {
        "records": len(y_true),
        "cancelled": int(y_true.sum()),
        "observed_cancellation_rate": float(
            y_true.mean()
        ),
        "mean_predicted_probability": float(
            probabilities.mean()
        ),
        "calibration_bias": float(
            probabilities.mean()
            - y_true.mean()
        ),
        "brier_score": brier_score_loss(
            y_true,
            probabilities,
        ),
        "log_loss": log_loss(
            y_true,
            clipped,
            labels=[0, 1],
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities,
        ),
        "average_precision": average_precision_score(
            y_true,
            probabilities,
        ),
        "accuracy": accuracy_score(
            y_true,
            predictions,
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
    }


def brier_skill(score, reference):
    if reference <= 0:
        return np.nan

    return 1 - score / reference


# ============================================================
# 10. PROBABILITY SHRINKAGE
# ============================================================

def shrink_probabilities(
    probabilities,
    historical_prior,
    alpha,
):
    return (
        alpha * probabilities
        + (1 - alpha) * historical_prior
    )


# ============================================================
# 11. EXPERIMENT EXECUTION
# ============================================================

def evaluate_experiment(
    df,
    evaluation,
    cutoff,
    period,
    fold_number,
    retain_models=False,
):
    metric_rows = []
    prediction_frames = []
    population_rows = []
    fitted_models = {}

    y_eval = evaluation[TARGET].to_numpy()

    fixed_train = select_training(
        df,
        cutoff,
        "fixed_gap",
    )

    planned_train = select_training(
        df,
        cutoff,
        "planned_departure",
    )

    check(
        f"{period}_{fold_number}_fixed_subset",
        set(fixed_train["record_id"]).issubset(
            set(planned_train["record_id"])
        ),
    )

    fixed_prior = float(
        fixed_train[TARGET].mean()
    )

    # Common reference for fair comparisons between
    # different training maturity approaches.

    reference_probabilities = np.full(
        len(evaluation),
        fixed_prior,
    )

    reference_brier = brier_score_loss(
        y_eval,
        reference_probabilities,
    )

    for method in MATURITY_METHODS:
        train = select_training(
            df,
            cutoff,
            method,
        )

        label = (
            f"{period}_{fold_number}_{method}"
        )

        verify_training_population(
            train,
            evaluation,
            cutoff,
            label,
        )

        priors = historical_priors(
            train,
            cutoff,
        )

        population_rows.append(
            {
                "period": period,
                "fold": fold_number,
                "cutoff": str(
                    pd.Timestamp(cutoff).date()
                ),
                "maturity_method": method,
                "training_records": len(train),
                "training_cancelled": int(
                    train[TARGET].sum()
                ),
                "training_cancellation_rate": (
                    train[TARGET].mean()
                ),
                "evaluation_records": len(
                    evaluation
                ),
                "additional_training_records": (
                    len(train) - len(fixed_train)
                ),
                "global_prior": priors[
                    "global_prior"
                ],
                "recent_prior": priors[
                    "recent_prior"
                ],
                "recent_records": priors[
                    "recent_records"
                ],
                "recent_fallback": priors[
                    "recent_fallback"
                ],
                "latest_training_outcome": str(
                    train["outcome_date"]
                    .max()
                    .date()
                ),
            }
        )

        print(
            f"{period} | fold={fold_number} | "
            f"{method} | train={len(train):,} | "
            f"evaluation={len(evaluation):,}"
        )

        def record_result(
            model_name,
            identifier,
            probabilities,
            alpha,
            prior_type,
            runtime,
        ):
            probabilities = np.asarray(
                probabilities,
                dtype=float,
            )

            check(
                f"{period}_{fold_number}_"
                f"{identifier}_probabilities",
                (
                    len(probabilities)
                    == len(evaluation)
                    and np.isfinite(
                        probabilities
                    ).all()
                    and (
                        probabilities >= 0
                    ).all()
                    and (
                        probabilities <= 1
                    ).all()
                ),
            )

            metrics = calculate_metrics(
                y_eval,
                probabilities,
            )

            metrics.update(
                {
                    "period": period,
                    "fold": fold_number,
                    "candidate": identifier,
                    "maturity_method": method,
                    "model": model_name,
                    "alpha": alpha,
                    "prior_type": prior_type,
                    "training_records": len(train),
                    "fit_seconds": runtime,
                    "reference_brier": (
                        reference_brier
                    ),
                    "brier_skill": brier_skill(
                        metrics["brier_score"],
                        reference_brier,
                    ),
                }
            )

            metric_rows.append(metrics)

            prediction_frames.append(
                pd.DataFrame(
                    {
                        "period": period,
                        "fold": fold_number,
                        "candidate": identifier,
                        "record_id": evaluation[
                            "record_id"
                        ].to_numpy(),
                        "actual_cancelled": y_eval,
                        "p_cancel": probabilities,
                        "p_show": (
                            1 - probabilities
                        ),
                    }
                )
            )

        # Historical baselines.

        for baseline in [
            "global_prior",
            "recent_prior",
        ]:
            probabilities = np.full(
                len(evaluation),
                priors[baseline],
            )

            record_result(
                model_name=baseline,
                identifier=baseline_id(
                    method,
                    baseline,
                ),
                probabilities=probabilities,
                alpha=0.0,
                prior_type=baseline,
                runtime=0.0,
            )

        # Fit each model once per maturity approach.
        # Reuse its probabilities for shrinkage variants.

        for model_name in MODEL_NAMES:
            pipeline = build_pipeline(
                model_name
            )

            start_time = time.perf_counter()

            pipeline.fit(
                train[FEATURES],
                train[TARGET],
            )

            runtime = (
                time.perf_counter()
                - start_time
            )

            classes = list(
                pipeline.classes_
            )

            positive_index = classes.index(1)

            raw_probabilities = (
                pipeline.predict_proba(
                    evaluation[FEATURES]
                )[:, positive_index]
            )

            for alpha in SHRINKAGE_WEIGHTS:
                probabilities = (
                    shrink_probabilities(
                        raw_probabilities,
                        priors["recent_prior"],
                        alpha,
                    )
                )

                identifier = candidate_id(
                    method,
                    model_name,
                    alpha,
                )

                record_result(
                    model_name=model_name,
                    identifier=identifier,
                    probabilities=probabilities,
                    alpha=alpha,
                    prior_type="recent_prior",
                    runtime=runtime,
                )

            if retain_models:
                fitted_models[
                    (method, model_name)
                ] = {
                    "pipeline": pipeline,
                    "priors": priors,
                    "training_records": len(
                        train
                    ),
                    "training_cutoff": str(
                        pd.Timestamp(cutoff).date()
                    ),
                }

            print(
                f"  {model_name}: "
                f"{runtime:.2f}s"
            )

    return (
        pd.DataFrame(metric_rows),
        pd.concat(
            prediction_frames,
            ignore_index=True,
        ),
        pd.DataFrame(population_rows),
        fitted_models,
    )


# ============================================================
# 12. CHRONOLOGICAL PERFORMANCE AGGREGATION
# ============================================================

def summarize_cv(cv_metrics):
    rows = []

    for identifier, group in cv_metrics.groupby(
        "candidate"
    ):
        group = group.sort_values("fold")

        check(
            f"{identifier}_five_folds",
            group["fold"].nunique() == 5
            and len(group) == 5,
        )

        weights = group[
            "records"
        ].to_numpy()

        weighted_brier = np.average(
            group["brier_score"],
            weights=weights,
        )

        weighted_reference = np.average(
            group["reference_brier"],
            weights=weights,
        )

        mean_brier = group[
            "brier_score"
        ].mean()

        mean_reference = group[
            "reference_brier"
        ].mean()

        first = group.iloc[0]

        rows.append(
            {
                "candidate": identifier,
                "maturity_method": first[
                    "maturity_method"
                ],
                "model": first["model"],
                "alpha": first["alpha"],
                "prior_type": first[
                    "prior_type"
                ],
                "folds": len(group),
                "total_evaluation_records": int(
                    weights.sum()
                ),
                "mean_training_records": group[
                    "training_records"
                ].mean(),
                "mean_cv_brier": mean_brier,
                "std_cv_brier": group[
                    "brier_score"
                ].std(ddof=1),
                "weighted_cv_brier": (
                    weighted_brier
                ),
                "mean_reference_brier": (
                    mean_reference
                ),
                "weighted_reference_brier": (
                    weighted_reference
                ),
                "mean_cv_brier_skill": (
                    brier_skill(
                        mean_brier,
                        mean_reference,
                    )
                ),
                "weighted_cv_brier_skill": (
                    brier_skill(
                        weighted_brier,
                        weighted_reference,
                    )
                ),
                "mean_fold_skill": group[
                    "brier_skill"
                ].mean(),
                "folds_beating_reference": int(
                    (
                        group["brier_skill"]
                        > 1e-12
                    ).sum()
                ),
                "mean_cv_log_loss": group[
                    "log_loss"
                ].mean(),
                "mean_cv_roc_auc": group[
                    "roc_auc"
                ].mean(),
                "mean_cv_average_precision": group[
                    "average_precision"
                ].mean(),
                "mean_absolute_calibration_bias": (
                    group["calibration_bias"]
                    .abs()
                    .mean()
                ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            [
                "weighted_cv_brier",
                "mean_cv_brier",
                "mean_cv_log_loss",
                "candidate",
            ],
            ascending=True,
        )
        .reset_index(drop=True)
    )


# ============================================================
# 13. CONTROLLED MATURITY COMPARISON
# ============================================================

def compare_maturity(cv_metrics):
    keys = [
        "fold",
        "model",
        "alpha",
        "prior_type",
    ]

    fixed = cv_metrics.loc[
        cv_metrics["maturity_method"]
        == "fixed_gap"
    ].copy()

    planned = cv_metrics.loc[
        cv_metrics["maturity_method"]
        == "planned_departure"
    ].copy()

    paired = fixed.merge(
        planned,
        on=keys,
        suffixes=("_fixed", "_planned"),
        validate="one_to_one",
    )

    check(
        "paired_maturity_comparison_complete",
        len(paired) == len(fixed)
        and len(paired) == len(planned),
    )

    check(
        "paired_evaluation_sizes_equal",
        (
            paired["records_fixed"]
            == paired["records_planned"]
        ).all(),
    )

    paired["additional_training_records"] = (
        paired["training_records_planned"]
        - paired["training_records_fixed"]
    )

    paired["brier_improvement"] = (
        paired["brier_score_fixed"]
        - paired["brier_score_planned"]
    )

    paired["log_loss_improvement"] = (
        paired["log_loss_fixed"]
        - paired["log_loss_planned"]
    )

    paired["roc_auc_improvement"] = (
        paired["roc_auc_planned"]
        - paired["roc_auc_fixed"]
    )

    columns = keys + [
        "records_fixed",
        "training_records_fixed",
        "training_records_planned",
        "additional_training_records",
        "brier_score_fixed",
        "brier_score_planned",
        "brier_improvement",
        "log_loss_improvement",
        "roc_auc_improvement",
    ]

    return paired[columns]


# ============================================================
# 14. PROVISIONAL CANDIDATE SELECTION
# ============================================================

def select_candidates(cv_summary):
    """
    Selection policy:

    1. Rank using sample-weighted chronological Brier.
    2. Break ties using mean chronological Brier.
    3. Then use mean chronological log loss.
    4. Freeze the candidate shortlist before evaluating
       the separate validation population.

    Separate validation is a confirmation experiment,
    not a new hyperparameter search.
    """

    ml_rows = cv_summary.loc[
        cv_summary["model"].isin(
            MODEL_NAMES
        )
    ]

    baseline_rows = cv_summary.loc[
        ~cv_summary["model"].isin(
            MODEL_NAMES
        )
    ]

    best_ml = ml_rows.iloc[0]

    best_baseline = baseline_rows.iloc[0]

    shortlist = []

    for model_name in MODEL_NAMES:
        model_rows = ml_rows.loc[
            ml_rows["model"] == model_name
        ]

        shortlist.append(
            model_rows.iloc[0]["candidate"]
        )

    shortlist.append(
        best_baseline["candidate"]
    )

    shortlist.append(
        baseline_id(
            "fixed_gap",
            "global_prior",
        )
    )

    shortlist = list(
        dict.fromkeys(shortlist)
    )

    return {
        "best_ml": best_ml["candidate"],
        "best_baseline": best_baseline[
            "candidate"
        ],
        "shortlist": shortlist,
        "best_ml_weighted_cv_brier": float(
            best_ml["weighted_cv_brier"]
        ),
        "best_baseline_weighted_cv_brier": float(
            best_baseline["weighted_cv_brier"]
        ),
        "best_ml_weighted_cv_skill": float(
            best_ml["weighted_cv_brier_skill"]
        ),
        "best_ml_folds_won": int(
            best_ml["folds_beating_reference"]
        ),
    }


# ============================================================
# 15. PREDICTION VALIDATION
# ============================================================

def verify_predictions(predictions, metrics):
    rows = []

    grouped = predictions.groupby(
        ["period", "fold", "candidate"]
    )

    for keys, group in grouped:
        period, fold, identifier = keys

        check(
            f"{period}_{fold}_{identifier}_"
            "unique_predictions",
            group["record_id"].is_unique,
        )

        check(
            f"{period}_{fold}_{identifier}_"
            "probability_complement",
            np.allclose(
                group["p_cancel"]
                + group["p_show"],
                1.0,
                atol=1e-12,
            ),
        )

        reported = metrics.loc[
            (metrics["period"] == period)
            & (metrics["fold"] == fold)
            & (
                metrics["candidate"]
                == identifier
            )
        ]

        check(
            f"{period}_{fold}_{identifier}_"
            "metric_row_exists",
            len(reported) == 1,
        )

        reported = reported.iloc[0]

        recalculated = calculate_metrics(
            group["actual_cancelled"],
            group["p_cancel"],
        )

        for metric in [
            "brier_score",
            "log_loss",
            "roc_auc",
            "average_precision",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
        ]:
            difference = abs(
                recalculated[metric]
                - reported[metric]
            )

            passed = difference < 1e-10

            check(
                f"{period}_{fold}_{identifier}_"
                f"{metric}_recalculated",
                passed,
                difference,
            )

            rows.append(
                {
                    "period": period,
                    "fold": fold,
                    "candidate": identifier,
                    "metric": metric,
                    "reported": reported[metric],
                    "recalculated": (
                        recalculated[metric]
                    ),
                    "absolute_difference": (
                        difference
                    ),
                    "status": (
                        "PASS"
                        if passed
                        else "FAIL"
                    ),
                }
            )

    # All candidates must use identical evaluation
    # record IDs and outcomes within each period/fold.

    for keys, group in predictions.groupby(
        ["period", "fold"]
    ):
        period, fold = keys

        reference = None

        for _, candidate_group in group.groupby(
            "candidate"
        ):
            current = (
                candidate_group
                .set_index("record_id")[
                    "actual_cancelled"
                ]
                .sort_index()
            )

            if reference is None:
                reference = current

            else:
                check(
                    f"{period}_{fold}_"
                    "identical_evaluation_population",
                    reference.equals(current),
                )

    return pd.DataFrame(rows)


# ============================================================
# 16. RELIABILITY BIN ANALYSIS
# ============================================================

def reliability_analysis(predictions):
    rows = []

    bins = np.linspace(0, 1, 11)

    for identifier, group in predictions.groupby(
        "candidate"
    ):
        group = group.copy()

        group["probability_bin"] = pd.cut(
            group["p_cancel"],
            bins=bins,
            include_lowest=True,
        )

        for interval, subset in group.groupby(
            "probability_bin",
            observed=True,
        ):
            rows.append(
                {
                    "candidate": identifier,
                    "probability_bin": str(
                        interval
                    ),
                    "records": len(subset),
                    "mean_predicted_probability": (
                        subset["p_cancel"].mean()
                    ),
                    "observed_cancellation_rate": (
                        subset[
                            "actual_cancelled"
                        ].mean()
                    ),
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# 17. GENERATE FIGURES
# ============================================================

def generate_figures(
    populations,
    cv_metrics,
    cv_summary,
    validation_metrics,
    paired,
    reliability,
    selection,
):
    # Figure 01: Training population recovery.

    population_plot = populations.copy()

    population_plot["evaluation_period"] = (
        population_plot.apply(
            lambda row: (
                f"Fold {row['fold']}"
                if row["period"] == "cv"
                else "Separate validation"
            ),
            axis=1,
        )
    )

    pivot = population_plot.pivot(
        index="evaluation_period",
        columns="maturity_method",
        values="training_records",
    )

    pivot.plot(
        kind="bar",
        figsize=(11, 6),
        color=["#4472C4", "#2E8B57"],
    )

    plt.title(
        "Training Population Recovery "
        "by Maturity Approach"
    )
    plt.ylabel("Eligible training reservations")
    plt.xlabel("")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.2)

    save_figure(
        "ml_robust_01_training_population.png"
    )

    # Figure 02: Best chronological candidates.

    top = cv_summary.head(12).sort_values(
        "weighted_cv_brier",
        ascending=False,
    )

    plt.figure(figsize=(12, 8))

    plt.barh(
        top["candidate"],
        top["weighted_cv_brier"],
        color="#287D8E",
    )

    reference = cv_summary[
        "weighted_reference_brier"
    ].iloc[0]

    plt.axvline(
        reference,
        linestyle="--",
        color="black",
        label="Common fixed-gap prior",
    )

    plt.xlabel(
        "Sample-weighted chronological Brier score"
    )
    plt.title(
        "Top Chronological Probability Estimators"
    )
    plt.legend()
    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "ml_robust_02_cv_comparison.png"
    )

    # Figure 03: Fold-specific robustness.

    plt.figure(figsize=(11, 6))

    for identifier in selection["shortlist"]:
        subset = cv_metrics.loc[
            cv_metrics["candidate"]
            == identifier
        ].sort_values("fold")

        plt.plot(
            subset["fold"],
            subset["brier_skill"],
            marker="o",
            label=identifier,
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--",
    )

    plt.xticks(range(1, 6))
    plt.xlabel("Chronological fold")
    plt.ylabel("Brier skill score")
    plt.title(
        "Temporal Robustness of Frozen Shortlist"
    )
    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)

    save_figure(
        "ml_robust_03_temporal_skill.png"
    )

    # Figure 04: Controlled maturity comparison.

    raw_models = paired.loc[
        paired["model"].isin(MODEL_NAMES)
        & np.isclose(
            paired["alpha"],
            1.0,
        )
    ]

    pivot = raw_models.pivot(
        index="fold",
        columns="model",
        values="brier_improvement",
    )

    pivot.plot(
        kind="bar",
        figsize=(11, 6),
    )

    plt.axhline(
        0,
        color="black",
        linestyle="--",
    )

    plt.ylabel(
        "Fixed-gap Brier minus planned-departure Brier"
    )
    plt.xlabel("Chronological fold")
    plt.title(
        "Effect of Training Population Recovery"
    )
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.2)

    save_figure(
        "ml_robust_04_maturity_effect.png"
    )

    # Figure 05: Probability shrinkage sensitivity.

    plt.figure(figsize=(11, 6))

    ml_rows = cv_summary.loc[
        cv_summary["model"].isin(
            MODEL_NAMES
        )
    ]

    for keys, group in ml_rows.groupby(
        ["maturity_method", "model"]
    ):
        method, model = keys

        group = group.sort_values(
            "alpha"
        )

        plt.plot(
            group["alpha"],
            group["weighted_cv_brier"],
            marker="o",
            label=f"{method}: {model}",
        )

    plt.xlabel(
        "ML probability weight (alpha)"
    )
    plt.ylabel(
        "Sample-weighted CV Brier score"
    )
    plt.title(
        "Probability Shrinkage Sensitivity"
    )
    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)

    save_figure(
        "ml_robust_05_shrinkage.png"
    )

    # Figure 06: Separate validation confirmation.

    subset = validation_metrics.loc[
        validation_metrics["candidate"].isin(
            selection["shortlist"]
        )
    ].sort_values(
        "brier_score",
        ascending=False,
    )

    plt.figure(figsize=(12, 6))

    plt.barh(
        subset["candidate"],
        subset["brier_score"],
        color="#4472C4",
    )

    plt.xlabel(
        "Separate validation Brier score"
    )
    plt.title(
        "Validation Confirmation of CV Shortlist"
    )
    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "ml_robust_06_validation_confirmation.png"
    )

    # Figure 07: Reliability of shortlisted estimators.

    plt.figure(figsize=(9, 7))

    for identifier in selection["shortlist"]:
        group = reliability.loc[
            reliability["candidate"]
            == identifier
        ].sort_values(
            "mean_predicted_probability"
        )

        plt.plot(
            group["mean_predicted_probability"],
            group["observed_cancellation_rate"],
            marker="o",
            label=identifier,
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect reliability",
    )

    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.xlabel(
        "Mean predicted cancellation probability"
    )
    plt.ylabel(
        "Observed cancellation rate"
    )
    plt.title(
        "Development Validation Reliability"
    )
    plt.legend(fontsize=7)
    plt.grid(alpha=0.2)

    save_figure(
        "ml_robust_07_reliability.png"
    )


# ============================================================
# 18. SAVE PROVISIONAL MODEL ARTIFACTS
# ============================================================

def save_candidate_artifacts(
    fitted_models,
    cv_summary,
    selection,
):
    artifact_rows = []

    for identifier in selection["shortlist"]:
        row = cv_summary.loc[
            cv_summary["candidate"]
            == identifier
        ].iloc[0]

        method = row["maturity_method"]
        model_name = row["model"]

        if model_name not in MODEL_NAMES:
            continue

        fitted = fitted_models[
            (method, model_name)
        ]

        artifact = {
            "candidate": identifier,
            "model": model_name,
            "maturity_method": method,
            "pipeline": fitted["pipeline"],
            "features": FEATURES,
            "alpha": float(row["alpha"]),
            "historical_prior": fitted[
                "priors"
            ]["recent_prior"],
            "training_records": fitted[
                "training_records"
            ],
            "training_cutoff": fitted[
                "training_cutoff"
            ],
            "model_parameters": (
                MODEL_PARAMETERS[model_name]
            ),
            "random_seed": SEED,
            "status": (
                "development_candidate_uncalibrated"
            ),
        }

        path = (
            MODEL_DIR
            / f"{identifier}.joblib"
        )

        joblib.dump(
            artifact,
            path,
        )

        artifact_rows.append(
            {
                "candidate": identifier,
                "artifact_path": str(
                    path.relative_to(ROOT)
                ),
                "sha256": file_hash(path),
                "training_records": fitted[
                    "training_records"
                ],
                "alpha": float(row["alpha"]),
                "historical_prior": fitted[
                    "priors"
                ]["recent_prior"],
            }
        )

    return pd.DataFrame(artifact_rows)


# ============================================================
# 19. MAIN EXECUTION
# ============================================================

def main():
    prepare_directories()

    start_time = time.perf_counter()

    print("=" * 70)
    print("STAGE 07E - TEMPORAL ROBUSTNESS")
    print("=" * 70)

    input_paths = [
        SOURCE,
        FE_DIR / "metadata_train.csv",
        FE_DIR / "metadata_validation.csv",
        FE_DIR / "X_train.csv",
        FE_DIR / "X_validation.csv",
    ]

    for path in input_paths:
        check(
            f"input_exists_{path.name}",
            path.exists(),
            path,
        )

    hashes_before = {
        path: file_hash(path)
        for path in input_paths
    }

    df = load_development_data()

    original_train, validation = (
        verify_original_partitions(df)
    )

    folds = construct_folds(
        df,
        original_train,
    )

    cv_metric_frames = []
    cv_prediction_frames = []
    population_frames = []

    print("\n" + "=" * 70)
    print("CHRONOLOGICAL ROBUSTNESS EXPERIMENTS")
    print("=" * 70)

    for fold in folds:
        (
            metrics,
            predictions,
            populations,
            _,
        ) = evaluate_experiment(
            df=df,
            evaluation=fold["evaluation"],
            cutoff=fold["start"],
            period="cv",
            fold_number=fold["fold"],
        )

        cv_metric_frames.append(
            metrics
        )

        cv_prediction_frames.append(
            predictions
        )

        population_frames.append(
            populations
        )

    cv_metrics = pd.concat(
        cv_metric_frames,
        ignore_index=True,
    )

    cv_predictions = pd.concat(
        cv_prediction_frames,
        ignore_index=True,
    )

    cv_summary = summarize_cv(
        cv_metrics
    )

    paired = compare_maturity(
        cv_metrics
    )

    selection = select_candidates(
        cv_summary
    )

    # Freeze the CV shortlist before separate
    # validation evaluation.

    selection_path = (
        MODEL_DIR
        / "ml_robust_selection_config.json"
    )

    configuration = {
        "stage": "07E",
        "status": (
            "development_candidates_only"
        ),
        "selection_policy": (
            "weighted_cv_brier_then_mean_cv_brier"
            "_then_mean_cv_log_loss"
        ),
        "selection": selection,
        "features": FEATURES,
        "model_parameters": MODEL_PARAMETERS,
        "random_seed": SEED,
        "max_lead_time": MAX_LEAD,
        "max_stay": MAX_STAY,
        "fixed_maturity_gap": MATURITY_GAP,
        "recent_window_days": (
            RECENT_WINDOW_DAYS
        ),
        "recent_min_records": (
            RECENT_MIN_RECORDS
        ),
        "shrinkage_weights": (
            SHRINKAGE_WEIGHTS
        ),
        "calibration_partition_loaded": False,
        "test_partition_loaded": False,
        "limitations": [
            "Historical booking dates are reconstructed.",
            "Planned departure dates are reconstructed.",
            "Historical feature snapshots may differ "
            "from original booking-time information.",
            "Development folds have previously been "
            "used for model tuning.",
            "Separate validation has previously been "
            "used for development model selection.",
            "Fixed model configurations are not "
            "guaranteed exact reproductions of "
            "Stage 07C tuned configurations.",
            "Probability shrinkage is not equivalent "
            "to formal probability calibration.",
        ],
    }

    with open(
        selection_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            indent=4,
        )

    print("\nFROZEN CHRONOLOGICAL SHORTLIST")

    for identifier in selection["shortlist"]:
        print(" -", identifier)

    print("\n" + "=" * 70)
    print("SEPARATE VALIDATION CONFIRMATION")
    print("=" * 70)

    (
        validation_metrics,
        validation_predictions,
        validation_population,
        fitted_models,
    ) = evaluate_experiment(
        df=df,
        evaluation=validation,
        cutoff=VALIDATION_START,
        period="validation",
        fold_number=0,
        retain_models=True,
    )

    population_frames.append(
        validation_population
    )

    populations = pd.concat(
        population_frames,
        ignore_index=True,
    )

    all_metrics = pd.concat(
        [
            cv_metrics,
            validation_metrics,
        ],
        ignore_index=True,
    )

    all_predictions = pd.concat(
        [
            cv_predictions,
            validation_predictions,
        ],
        ignore_index=True,
    )

    metric_verification = verify_predictions(
        all_predictions,
        all_metrics,
    )

    reliability = reliability_analysis(
        validation_predictions.loc[
            validation_predictions[
                "candidate"
            ].isin(
                selection["shortlist"]
            )
        ]
    )

    comparison = cv_summary.merge(
        validation_metrics[
            [
                "candidate",
                "brier_score",
                "brier_skill",
                "log_loss",
                "roc_auc",
                "average_precision",
                "calibration_bias",
                "accuracy",
                "recall",
                "f1_score",
            ]
        ].rename(
            columns={
                "brier_score": (
                    "validation_brier"
                ),
                "brier_skill": (
                    "validation_brier_skill"
                ),
                "log_loss": (
                    "validation_log_loss"
                ),
                "roc_auc": (
                    "validation_roc_auc"
                ),
                "average_precision": (
                    "validation_average_precision"
                ),
                "calibration_bias": (
                    "validation_calibration_bias"
                ),
                "accuracy": (
                    "validation_accuracy"
                ),
                "recall": (
                    "validation_recall"
                ),
                "f1_score": (
                    "validation_f1"
                ),
            }
        ),
        on="candidate",
        validate="one_to_one",
    )

    comparison["frozen_shortlist"] = (
        comparison["candidate"].isin(
            selection["shortlist"]
        )
    )

    comparison["cv_selected_ml"] = (
        comparison["candidate"]
        == selection["best_ml"]
    )

    comparison["cv_selected_baseline"] = (
        comparison["candidate"]
        == selection["best_baseline"]
    )

    # Compare selected ML candidate against the
    # strongest chronological historical baseline.

    best_ml = comparison.loc[
        comparison["cv_selected_ml"]
    ].iloc[0]

    best_baseline = comparison.loc[
        comparison["cv_selected_baseline"]
    ].iloc[0]

    decision = pd.DataFrame(
        [
            {
                "selected_ml_candidate": (
                    best_ml["candidate"]
                ),
                "selected_historical_baseline": (
                    best_baseline["candidate"]
                ),
                "ml_weighted_cv_brier": (
                    best_ml["weighted_cv_brier"]
                ),
                "baseline_weighted_cv_brier": (
                    best_baseline[
                        "weighted_cv_brier"
                    ]
                ),
                "ml_validation_brier": (
                    best_ml["validation_brier"]
                ),
                "baseline_validation_brier": (
                    best_baseline[
                        "validation_brier"
                    ]
                ),
                "ml_beats_baseline_cv": bool(
                    best_ml["weighted_cv_brier"]
                    < best_baseline[
                        "weighted_cv_brier"
                    ]
                ),
                "ml_beats_baseline_validation": bool(
                    best_ml["validation_brier"]
                    < best_baseline[
                        "validation_brier"
                    ]
                ),
                "ml_folds_beating_fixed_prior": (
                    best_ml[
                        "folds_beating_reference"
                    ]
                ),
                "ml_validation_roc_auc": (
                    best_ml[
                        "validation_roc_auc"
                    ]
                ),
                "final_operational_model": (
                    "Pending Stage 08"
                ),
            }
        ]
    )

    artifacts = save_candidate_artifacts(
        fitted_models,
        cv_summary,
        selection,
    )

    integrity_rows = []

    for path in input_paths:
        after = file_hash(path)

        unchanged = (
            hashes_before[path] == after
        )

        check(
            f"source_integrity_{path.name}",
            unchanged,
        )

        integrity_rows.append(
            {
                "file": str(
                    path.relative_to(ROOT)
                ),
                "sha256_before": (
                    hashes_before[path]
                ),
                "sha256_after": after,
                "unchanged": unchanged,
            }
        )

    print("\n" + "=" * 70)
    print("SAVING EXPERIMENTAL RESULTS")
    print("=" * 70)

    save_table(
        populations,
        "ml_robust_training_population.csv",
    )

    save_table(
        cv_metrics,
        "ml_robust_cv_fold_metrics.csv",
    )

    save_table(
        cv_summary,
        "ml_robust_cv_summary.csv",
    )

    save_table(
        cv_predictions,
        "ml_robust_cv_predictions.csv",
    )

    save_table(
        paired,
        "ml_robust_maturity_comparison.csv",
    )

    save_table(
        validation_metrics,
        "ml_robust_validation_metrics.csv",
    )

    save_table(
        validation_predictions,
        "ml_robust_validation_predictions.csv",
    )

    save_table(
        comparison,
        "ml_robust_candidate_comparison.csv",
    )

    save_table(
        reliability,
        "ml_robust_reliability_bins.csv",
    )

    save_table(
        decision,
        "ml_robust_decision_audit.csv",
    )

    save_table(
        metric_verification,
        "ml_robust_metric_verification.csv",
    )

    save_table(
        artifacts,
        "ml_robust_model_artifacts.csv",
    )

    save_table(
        integrity_rows,
        "ml_robust_input_integrity.csv",
    )

    save_table(
        CHECKS,
        "ml_robust_validation_checks.csv",
    )

    generate_figures(
        populations=populations,
        cv_metrics=cv_metrics,
        cv_summary=cv_summary,
        validation_metrics=validation_metrics,
        paired=paired,
        reliability=reliability,
        selection=selection,
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print("\n" + "=" * 70)
    print("STAGE 07E - FINAL RESULTS")
    print("=" * 70)

    print("\nTRAINING POPULATION COMPARISON")

    print(
        populations[
            [
                "period",
                "fold",
                "maturity_method",
                "training_records",
                "additional_training_records",
                "training_cancellation_rate",
                "recent_records",
            ]
        ].to_string(index=False)
    )

    print("\nTOP 12 CHRONOLOGICAL CANDIDATES")

    print(
        cv_summary[
            [
                "candidate",
                "mean_cv_brier",
                "weighted_cv_brier",
                "weighted_cv_brier_skill",
                "folds_beating_reference",
                "mean_cv_roc_auc",
            ]
        ].head(12).to_string(index=False)
    )

    print("\nFROZEN SHORTLIST VALIDATION RESULTS")

    print(
        comparison.loc[
            comparison["frozen_shortlist"],
            [
                "candidate",
                "weighted_cv_brier",
                "validation_brier",
                "validation_brier_skill",
                "validation_roc_auc",
                "validation_recall",
            ],
        ].to_string(index=False)
    )

    print("\nDECISION AUDIT")

    print(
        decision.T.to_string(
            header=False
        )
    )

    print("\nVALIDATION CHECKS")

    checks_df = pd.DataFrame(CHECKS)

    print(
        checks_df["status"]
        .value_counts()
        .to_string()
    )

    print(
        f"\nRuntime: {elapsed:.2f} seconds"
    )

    print(
        "Calibration partition loaded: NO"
    )

    print(
        "Reserved test partition loaded: NO"
    )

    print(
        "Existing source files unchanged: YES"
    )

    print(
        "Final operational model: "
        "Pending Stage 08"
    )

    print(
        "\nSTAGE 07E COMPLETE"
    )


if __name__ == "__main__":
    main()
