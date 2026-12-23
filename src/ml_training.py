
"""
CM4607 - Computational Intelligence

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Stage 07A:
Initial machine learning model and feature configuration comparison.

Methodological principles:
- Chronological training and validation separation.
- Training-only statistical preprocessing.
- No calibration or testing data access.
- Probability-oriented model comparison.
- Reproducible experimental configurations.
- Preservation of Stage 06 input datasets.
"""

from pathlib import Path
import hashlib
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import sklearn
import xgboost
import lightgbm
import catboost

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "processed" / "feature_engineering"

TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"

MODEL_DIR = ROOT / "models" / "initial_ml"

PREDICTION_DIR = (
    ROOT / "data" / "processed" / "ml_training"
)

RANDOM_STATE = 42
N_JOBS = 4

TARGET = "is_canceled"
CLASSIFICATION_THRESHOLD = 0.50

EXPECTED_COUNTS = {
    "train": 12594,
    "validation": 1823,
}

EXPECTED_POSITIVE_COUNTS = {
    "train": 3254,
    "validation": 527,
}

NUMERICAL_FEATURES = [
    "lead_time",
    "lead_time_log",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "total_nights",
    "adults",
    "children",
    "babies",
    "total_guests",
    "arrival_month_sin",
    "arrival_month_cos",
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

ENGINEERED_FEATURES = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)

REDUNDANT_FEATURES = [
    "lead_time_log",
    "total_nights",
    "total_guests",
]

COMPACT_FEATURES = [
    feature
    for feature in ENGINEERED_FEATURES
    if feature not in REDUNDANT_FEATURES
]

FEATURE_CONFIGURATIONS = {
    "compact": COMPACT_FEATURES,
    "engineered": ENGINEERED_FEATURES,
}

FORBIDDEN_FEATURES = {
    "record_id",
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
    "raw_stay_revenue_proxy",
    "adjusted_stay_revenue_proxy",
    "representative_stay_revenue_proxy",
}

VALIDATION_CHECKS = []


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def prepare_directories():
    for directory in [
        TABLE_DIR,
        FIGURE_DIR,
        MODEL_DIR,
        PREDICTION_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def check(condition, description):
    passed = bool(condition)

    VALIDATION_CHECKS.append({
        "check": description,
        "status": "PASS" if passed else "FAIL",
    })

    print(
        f"[{'PASS' if passed else 'FAIL'}] "
        f"{description}"
    )

    if not passed:
        pd.DataFrame(VALIDATION_CHECKS).to_csv(
            TABLE_DIR / "ml_initial_validation_checks.csv",
            index=False,
        )

        raise ValueError(
            f"Validation failed: {description}"
        )


def save_table(dataframe, filename):
    path = TABLE_DIR / filename

    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"[SAVED TABLE] {filename}")


def save_figure(fig, filename):
    path = FIGURE_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[SAVED FIGURE] {filename}")


# ============================================================
# 3. LOAD TRAINING AND VALIDATION DATA
# ============================================================

def get_input_paths():
    paths = {}

    for partition in ["train", "validation"]:
        for prefix in ["X", "y", "metadata"]:
            key = f"{prefix}_{partition}"

            paths[key] = (
                INPUT_DIR / f"{key}.csv"
            )

    return paths


def load_datasets(paths):
    print_section(
        "LOADING TRAINING AND VALIDATION DATA"
    )

    datasets = {}

    for partition in ["train", "validation"]:
        X = pd.read_csv(
            paths[f"X_{partition}"],
            low_memory=False,
        )

        y_dataframe = pd.read_csv(
            paths[f"y_{partition}"]
        )

        metadata = pd.read_csv(
            paths[f"metadata_{partition}"],
            low_memory=False,
        )

        check(
            list(y_dataframe.columns) == [TARGET],
            f"{partition}: correct target column",
        )

        y = y_dataframe[TARGET]

        datasets[partition] = {
            "X": X,
            "y": y,
            "metadata": metadata,
        }

        print(
            f"{partition}: "
            f"X={X.shape}, "
            f"y={y.shape}, "
            f"metadata={metadata.shape}"
        )

    return datasets


# ============================================================
# 4. INPUT DATA VALIDATION
# ============================================================

def validate_datasets(datasets):
    print_section(
        "VALIDATING STAGE 06 INPUT DATASETS"
    )

    check(
        len(COMPACT_FEATURES) == 15,
        "Compact configuration contains 15 predictors",
    )

    check(
        len(ENGINEERED_FEATURES) == 18,
        "Engineered configuration contains 18 predictors",
    )

    check(
        not (
            set(ENGINEERED_FEATURES)
            & FORBIDDEN_FEATURES
        ),
        "No forbidden attributes in predictor configuration",
    )

    for partition, data in datasets.items():
        X = data["X"]
        y = data["y"]
        metadata = data["metadata"]

        check(
            len(X) == EXPECTED_COUNTS[partition],
            f"{partition}: expected reservation count",
        )

        check(
            len(X) == len(y) == len(metadata),
            f"{partition}: X, y and metadata lengths match",
        )

        check(
            set(X.columns) == set(ENGINEERED_FEATURES),
            f"{partition}: expected predictor schema",
        )

        check(
            not X.columns.duplicated().any(),
            f"{partition}: no duplicate predictor columns",
        )

        check(
            not X.isna().any().any(),
            f"{partition}: no missing predictor values",
        )

        check(
            not y.isna().any(),
            f"{partition}: no missing target values",
        )

        check(
            set(y.unique()) == {0, 1},
            f"{partition}: binary target values",
        )

        check(
            int(y.sum())
            == EXPECTED_POSITIVE_COUNTS[partition],
            f"{partition}: expected cancellation count",
        )

        check(
            metadata["record_id"].notna().all()
            and metadata["record_id"].is_unique,
            f"{partition}: valid unique reservation IDs",
        )

        check(
            np.array_equal(
                y.to_numpy(),
                metadata[TARGET].to_numpy(),
            ),
            f"{partition}: target and metadata alignment",
        )

        check(
            np.array_equal(
                X["reserved_room_type"].to_numpy(),
                metadata["reserved_room_type"].to_numpy(),
            ),
            f"{partition}: room category alignment",
        )

        check(
            np.array_equal(
                X["total_nights"].to_numpy(),
                metadata["total_nights"].to_numpy(),
            ),
            f"{partition}: stay duration alignment",
        )

        check(
            set(X["reserved_room_type"].unique())
            <= {"A", "D", "F"},
            f"{partition}: supported room categories",
        )

        check(
            X["lead_time"].between(0, 60).all(),
            f"{partition}: supported lead time",
        )

        check(
            X["total_nights"].between(1, 14).all(),
            f"{partition}: supported stay duration",
        )

        check(
            np.isfinite(
                X[NUMERICAL_FEATURES].to_numpy(
                    dtype=float
                )
            ).all(),
            f"{partition}: finite numerical predictors",
        )

        for feature in CATEGORICAL_FEATURES:
            X[feature] = X[feature].astype(str)

    train_meta = datasets["train"]["metadata"]
    validation_meta = datasets["validation"]["metadata"]

    train_ids = set(train_meta["record_id"])
    validation_ids = set(validation_meta["record_id"])

    check(
        train_ids.isdisjoint(validation_ids),
        "Training and validation IDs do not overlap",
    )

    train_booking = pd.to_datetime(
        train_meta["estimated_booking_date"],
        errors="raise",
    )

    validation_booking = pd.to_datetime(
        validation_meta["estimated_booking_date"],
        errors="raise",
    )

    train_outcome = pd.to_datetime(
        train_meta["outcome_date"],
        errors="raise",
    )

    check(
        train_booking.max()
        < validation_booking.min(),
        "Training precedes validation chronologically",
    )

    check(
        train_outcome.max()
        < pd.Timestamp("2016-07-01"),
        "Training outcomes available before validation cutoff",
    )

    validation_outcome = pd.to_datetime(
        validation_meta["outcome_date"],
        errors="raise",
    )

    check(
        validation_outcome.max()
        < pd.Timestamp("2016-11-01"),
        "Validation outcomes available before calibration cutoff",
    )


# ============================================================
# 5. DATASET SUMMARY
# ============================================================

def generate_dataset_summary(datasets):
    rows = []

    for partition, data in datasets.items():
        y = data["y"]

        rows.append({
            "partition": partition,
            "records": len(y),
            "cancelled": int(y.sum()),
            "non_cancelled": int((y == 0).sum()),
            "cancellation_rate": float(y.mean()),
            "predictors": data["X"].shape[1],
        })

    summary = pd.DataFrame(rows)

    save_table(
        summary,
        "ml_initial_dataset_summary.csv",
    )

    print(summary.to_string(index=False))


# ============================================================
# 6. LEAKAGE-CONSCIOUS PREPROCESSING
# ============================================================

def create_preprocessor(features, scale_numeric=False):
    numerical = [
        feature
        for feature in features
        if feature in NUMERICAL_FEATURES
    ]

    categorical = [
        feature
        for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        numerical_steps
    )

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ============================================================
# 7. INITIAL MODEL CONFIGURATIONS
# ============================================================

def create_models():
    return {
        "dummy_prior": DummyClassifier(
            strategy="prior"
        ),

        "logistic_regression": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        ),

        "hist_gradient_boosting":
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE,
            ),

        "xgboost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbosity=0,
        ),

        "lightgbm": LGBMClassifier(
            objective="binary",
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=7,
            min_child_samples=20,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
            verbosity=-1,
        ),

        "catboost": CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            random_seed=RANDOM_STATE,
            thread_count=N_JOBS,
            verbose=False,
            allow_writing_files=False,
        ),
    }


# ============================================================
# 8. MODEL CONSTRUCTION
# ============================================================

def create_estimator(model_name, model, features):
    # CatBoost handles categorical predictors natively.
    if model_name == "catboost":
        categorical = [
            feature
            for feature in features
            if feature in CATEGORICAL_FEATURES
        ]

        model.set_params(
            cat_features=categorical
        )

        return model

    # Scaling is applied only to Logistic Regression.
    preprocessor = create_preprocessor(
        features,
        scale_numeric=(
            model_name == "logistic_regression"
        ),
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


# ============================================================
# 9. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):
    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true, predictions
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

        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),

        "average_precision":
            average_precision_score(
                y_true, probabilities
            ),

        "brier_score": brier_score_loss(
            y_true, probabilities
        ),

        "log_loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1],
        ),

        "mean_predicted_probability":
            float(probabilities.mean()),

        "observed_cancellation_rate":
            float(np.mean(y_true)),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


# ============================================================
# 10. TRAIN AND EVALUATE MODELS
# ============================================================

def train_models(datasets):
    print_section(
        "INITIAL MACHINE LEARNING MODEL COMPARISON"
    )

    train = datasets["train"]
    validation = datasets["validation"]

    results = []
    predictions = {}
    training_configurations = []

    for feature_name, features in (
        FEATURE_CONFIGURATIONS.items()
    ):
        X_train = train["X"][features].copy()
        y_train = train["y"].astype(int)

        X_validation = (
            validation["X"][features].copy()
        )

        y_validation = (
            validation["y"].astype(int)
        )

        models = create_models()

        print_section(
            f"FEATURE CONFIGURATION: "
            f"{feature_name.upper()}"
        )

        print("Predictor count:", len(features))

        for model_name, model in models.items():
            experiment_id = (
                f"{model_name}__{feature_name}"
            )

            print("\n" + "-" * 75)
            print("Training:", experiment_id)
            print("-" * 75)

            estimator = create_estimator(
                model_name,
                model,
                features,
            )

            start = time.perf_counter()

            estimator.fit(
                X_train,
                y_train,
            )

            training_seconds = (
                time.perf_counter() - start
            )

            start = time.perf_counter()

            validation_probabilities = (
                estimator.predict_proba(
                    X_validation
                )[:, 1]
            )

            prediction_seconds = (
                time.perf_counter() - start
            )

            train_probabilities = (
                estimator.predict_proba(
                    X_train
                )[:, 1]
            )

            check(
                np.array_equal(
                    estimator.classes_,
                    np.array([0, 1]),
                ),
                f"{experiment_id}: correct class order",
            )

            check(
                len(validation_probabilities)
                == len(y_validation),
                f"{experiment_id}: prediction count",
            )

            check(
                np.isfinite(
                    validation_probabilities
                ).all()
                and np.isfinite(
                    train_probabilities
                ).all(),
                f"{experiment_id}: finite probabilities",
            )

            check(
                np.all(
                    (validation_probabilities >= 0)
                    & (validation_probabilities <= 1)
                )
                and np.all(
                    (train_probabilities >= 0)
                    & (train_probabilities <= 1)
                ),
                f"{experiment_id}: probability range",
            )

            train_metrics = calculate_metrics(
                y_train,
                train_probabilities,
            )

            validation_metrics = calculate_metrics(
                y_validation,
                validation_probabilities,
            )

            model_path = (
                MODEL_DIR
                / f"{experiment_id}.joblib"
            )

            joblib.dump(
                estimator,
                model_path,
                compress=3,
            )

            restored_model = joblib.load(
                model_path
            )

            restored_probabilities = (
                restored_model.predict_proba(
                    X_validation
                )[:, 1]
            )

            check(
                np.allclose(
                    validation_probabilities,
                    restored_probabilities,
                    rtol=1e-10,
                    atol=1e-12,
                ),
                f"{experiment_id}: saved model consistency",
            )

            result = {
                "experiment_id": experiment_id,
                "model": model_name,
                "feature_configuration": feature_name,
                "predictor_count": len(features),
                "training_records": len(y_train),
                "validation_records": len(y_validation),
                "training_seconds": training_seconds,
                "prediction_seconds": prediction_seconds,
                "model_size_bytes":
                    model_path.stat().st_size,
                "model_path":
                    model_path.relative_to(ROOT).as_posix(),
            }

            result.update({
                f"train_{key}": value
                for key, value
                in train_metrics.items()
            })

            result.update({
                f"validation_{key}": value
                for key, value
                in validation_metrics.items()
            })

            result["roc_auc_generalization_gap"] = (
                train_metrics["roc_auc"]
                - validation_metrics["roc_auc"]
            )

            result["brier_generalization_gap"] = (
                validation_metrics["brier_score"]
                - train_metrics["brier_score"]
            )

            results.append(result)

            predictions[experiment_id] = (
                validation_probabilities
            )

            training_configurations.append({
                "experiment_id": experiment_id,
                "model": model_name,
                "feature_configuration": feature_name,
                "features": features,
                "parameters": model.get_params(),
                "random_state": RANDOM_STATE,
            })

            print(
                "Validation accuracy: "
                f"{validation_metrics['accuracy']:.4f}"
            )

            print(
                "Validation ROC-AUC: "
                f"{validation_metrics['roc_auc']:.4f}"
            )

            print(
                "Validation F1: "
                f"{validation_metrics['f1_score']:.4f}"
            )

            print(
                "Validation Brier score: "
                f"{validation_metrics['brier_score']:.6f}"
            )

            print(
                "Validation log loss: "
                f"{validation_metrics['log_loss']:.6f}"
            )

            print(
                f"Training time: "
                f"{training_seconds:.2f} seconds"
            )

            print(
                f"[SAVED MODEL] {model_path.name}"
            )

    results_dataframe = pd.DataFrame(results)

    return (
        results_dataframe,
        predictions,
        training_configurations,
    )


# ============================================================
# 11. INITIAL MODEL RANKING
# ============================================================

def rank_models(results):
    ranked = results.sort_values(
        by=[
            "validation_brier_score",
            "validation_log_loss",
            "validation_roc_auc",
            "experiment_id",
        ],
        ascending=[
            True,
            True,
            False,
            True,
        ],
    ).reset_index(drop=True)

    ranked.insert(
        0,
        "initial_rank",
        np.arange(1, len(ranked) + 1),
    )

    return ranked


# ============================================================
# 12. FEATURE CONFIGURATION COMPARISON
# ============================================================

def compare_feature_configurations(results):
    rows = []

    for model_name in results["model"].unique():
        model_results = results[
            results["model"] == model_name
        ]

        compact = model_results[
            model_results["feature_configuration"]
            == "compact"
        ].iloc[0]

        engineered = model_results[
            model_results["feature_configuration"]
            == "engineered"
        ].iloc[0]

        compact_brier = compact[
            "validation_brier_score"
        ]

        engineered_brier = engineered[
            "validation_brier_score"
        ]

        difference = (
            engineered_brier - compact_brier
        )

        if np.isclose(
            difference,
            0.0,
            atol=1e-10,
            rtol=0.0,
        ):
            preferred = "tie"

        elif difference < 0:
            preferred = "engineered"

        else:
            preferred = "compact"

        rows.append({
            "model": model_name,
            "compact_brier": compact_brier,
            "engineered_brier": engineered_brier,
            "brier_difference_engineered_minus_compact":
                difference,
            "compact_roc_auc":
                compact["validation_roc_auc"],
            "engineered_roc_auc":
                engineered["validation_roc_auc"],
            "compact_log_loss":
                compact["validation_log_loss"],
            "engineered_log_loss":
                engineered["validation_log_loss"],
            "preferred_by_brier": preferred,
        })

    return pd.DataFrame(rows)


# ============================================================
# 13. SAVE VALIDATION PREDICTIONS
# ============================================================

def save_predictions(datasets, predictions):
    validation = datasets["validation"]

    output = pd.DataFrame({
        "record_id":
            validation["metadata"]["record_id"],
        "actual_is_canceled":
            validation["y"].astype(int),
    })

    for experiment_id, probabilities in (
        predictions.items()
    ):
        output[experiment_id] = probabilities

    check(
        len(output) == EXPECTED_COUNTS["validation"],
        "Validation prediction output record count",
    )

    check(
        output.shape[1] == 16,
        "Validation prediction output contains 14 experiments",
    )

    path = (
        PREDICTION_DIR
        / "initial_validation_predictions.csv"
    )

    output.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"[SAVED PREDICTIONS] {path.name}")


# ============================================================
# 14. VISUALIZATIONS
# ============================================================

def generate_visualizations(
    ranked,
    datasets,
    predictions,
):
    print_section(
        "GENERATING INITIAL MODEL VISUALIZATIONS"
    )

    labels = ranked["experiment_id"].str.replace(
        "__",
        " | ",
        regex=False,
    )

    colors = [
        "#2563eb" if feature == "compact"
        else "#0d9488"
        for feature in ranked[
            "feature_configuration"
        ]
    ]

    # Figure 1: Brier score comparison

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    ax.barh(
        labels,
        ranked["validation_brier_score"],
        color=colors,
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Validation Brier score (lower is better)"
    )

    ax.set_title(
        "Initial Model Comparison - Brier Score"
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    save_figure(
        fig,
        "ml_01_initial_brier_comparison.png",
    )

    # Figure 2: ROC-AUC comparison

    auc_ranked = ranked.sort_values(
        "validation_roc_auc",
        ascending=False,
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    ax.barh(
        auc_ranked["experiment_id"],
        auc_ranked["validation_roc_auc"],
        color="#2563eb",
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 1)

    ax.axvline(
        0.5,
        color="gray",
        linestyle="--",
        label="Random discrimination",
    )

    ax.set_xlabel("Validation ROC-AUC")

    ax.set_title(
        "Initial Model Comparison - ROC-AUC"
    )

    ax.legend()

    save_figure(
        fig,
        "ml_02_initial_roc_auc_comparison.png",
    )

    # Figure 3: Log loss comparison

    loss_ranked = ranked.sort_values(
        "validation_log_loss"
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    ax.barh(
        loss_ranked["experiment_id"],
        loss_ranked["validation_log_loss"],
        color="#0d9488",
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Validation log loss (lower is better)"
    )

    ax.set_title(
        "Initial Model Comparison - Log Loss"
    )

    save_figure(
        fig,
        "ml_03_initial_log_loss_comparison.png",
    )

    # Figure 4: Accuracy and F1 comparison

    positions = np.arange(len(ranked))

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    ax.bar(
        positions - 0.2,
        ranked["validation_accuracy"],
        width=0.4,
        label="Accuracy",
    )

    ax.bar(
        positions + 0.2,
        ranked["validation_f1_score"],
        width=0.4,
        label="F1-score",
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        ranked["experiment_id"],
        rotation=60,
        ha="right",
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")

    ax.set_title(
        "Validation Accuracy and F1-score"
    )

    ax.legend()

    save_figure(
        fig,
        "ml_04_initial_classification_comparison.png",
    )

    # Figure 5: ROC curves
    # Best initial feature configuration per model.

    best_per_model = ranked.drop_duplicates(
        subset="model",
        keep="first",
    )

    y_validation = datasets["validation"]["y"]

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for _, row in best_per_model.iterrows():
        experiment_id = row["experiment_id"]

        fpr, tpr, _ = roc_curve(
            y_validation,
            predictions[experiment_id],
        )

        ax.plot(
            fpr,
            tpr,
            label=(
                f"{row['model']} "
                f"({row['validation_roc_auc']:.3f})"
            ),
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
    )

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")

    ax.set_title(
        "Validation ROC Curves"
    )

    ax.legend(fontsize=8)

    save_figure(
        fig,
        "ml_05_initial_roc_curves.png",
    )

    # Figure 6: Precision-recall curves

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for _, row in best_per_model.iterrows():
        experiment_id = row["experiment_id"]

        precision, recall, _ = (
            precision_recall_curve(
                y_validation,
                predictions[experiment_id],
            )
        )

        ax.plot(
            recall,
            precision,
            label=(
                f"{row['model']} "
                f"({row['validation_average_precision']:.3f})"
            ),
        )

    ax.axhline(
        float(y_validation.mean()),
        linestyle="--",
        color="gray",
        label="Cancellation prevalence",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "Validation Precision-Recall Curves"
    )

    ax.legend(fontsize=8)

    save_figure(
        fig,
        "ml_06_initial_precision_recall_curves.png",
    )

    # Figure 7: Training-validation ROC-AUC gap

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    positions = np.arange(len(ranked))

    ax.barh(
        positions - 0.2,
        ranked["train_roc_auc"],
        height=0.4,
        label="Training",
    )

    ax.barh(
        positions + 0.2,
        ranked["validation_roc_auc"],
        height=0.4,
        label="Validation",
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(
        ranked["experiment_id"]
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("ROC-AUC")

    ax.set_title(
        "Training and Validation Discrimination"
    )

    ax.legend()

    save_figure(
        fig,
        "ml_07_initial_generalization_comparison.png",
    )

    # Figure 8: Training runtime

    runtime_ranked = ranked.sort_values(
        "training_seconds"
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    ax.barh(
        runtime_ranked["experiment_id"],
        runtime_ranked["training_seconds"],
        color="#64748b",
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Training time in seconds"
    )

    ax.set_title(
        "Initial Model Training Runtime"
    )

    save_figure(
        fig,
        "ml_08_initial_training_runtime.png",
    )


# ============================================================
# 15. SAVE EXPERIMENT CONFIGURATION
# ============================================================

def save_experiment_configuration(
    ranked,
    configurations,
):
    best = ranked.iloc[0]

    configuration = {
        "stage": "07A",
        "purpose":
            "Initial model and feature comparison",

        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,

        "training_records":
            EXPECTED_COUNTS["train"],

        "validation_records":
            EXPECTED_COUNTS["validation"],

        "calibration_data_used": False,
        "test_data_used": False,

        "classification_threshold":
            CLASSIFICATION_THRESHOLD,

        "primary_selection_metric":
            "validation_brier_score",

        "secondary_selection_metrics": [
            "validation_log_loss",
            "validation_roc_auc",
        ],

        "feature_configurations":
            FEATURE_CONFIGURATIONS,

        "initial_best_experiment":
            best["experiment_id"],

        "initial_best_model":
            best["model"],

        "initial_best_feature_configuration":
            best["feature_configuration"],

        "initial_best_brier_score":
            float(best["validation_brier_score"]),

        "initial_best_roc_auc":
            float(best["validation_roc_auc"]),

        "initial_best_log_loss":
            float(best["validation_log_loss"]),

        "initial_best_model_path":
            best["model_path"],

        "final_model_selected": False,

        "experiments": configurations,

        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "catboost": catboost.__version__,
            "joblib": joblib.__version__,
        },

        "methodological_notes": [
            "All models fitted using training data only.",
            "Validation data used for initial comparison.",
            "Statistical preprocessing fitted on training data.",
            "CatBoost uses native categorical predictors.",
            "No class weighting or resampling applied.",
            "Calibration and test partitions not loaded.",
            "Initial configurations are not final tuned models.",
            "Historical feature availability remains uncertain.",
            "Performance applies to the restricted Stage 06 population.",
        ],
    }

    path = (
        PREDICTION_DIR
        / "initial_ml_configuration.json"
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            configuration,
            file,
            indent=4,
            default=str,
        )

    print(f"[SAVED CONFIGURATION] {path.name}")


# ============================================================
# 16. INPUT INTEGRITY VERIFICATION
# ============================================================

def verify_input_integrity(
    paths,
    original_hashes,
):
    print_section(
        "VERIFYING STAGE 06 INPUT INTEGRITY"
    )

    rows = []

    for name, path in paths.items():
        current_hash = file_hash(path)

        unchanged = (
            current_hash == original_hashes[name]
        )

        rows.append({
            "input_file": name,
            "sha256_before":
                original_hashes[name],
            "sha256_after":
                current_hash,
            "unchanged": unchanged,
        })

        check(
            unchanged,
            f"{name}: input file unchanged",
        )

    save_table(
        pd.DataFrame(rows),
        "ml_initial_input_integrity.csv",
    )


# ============================================================
# 17. MAIN EXECUTION
# ============================================================

def main():
    total_start = time.perf_counter()

    VALIDATION_CHECKS.clear()

    print_section(
        "STAGE 07A - INITIAL MACHINE LEARNING"
    )

    prepare_directories()

    paths = get_input_paths()

    for name, path in paths.items():
        check(
            path.is_file(),
            f"{name}: input file exists",
        )

    original_hashes = {
        name: file_hash(path)
        for name, path in paths.items()
    }

    datasets = load_datasets(paths)

    validate_datasets(datasets)

    generate_dataset_summary(datasets)

    (
        results,
        predictions,
        configurations,
    ) = train_models(datasets)

    check(
        len(results) == 14,
        "All 14 initial experiments completed",
    )

    check(
        results["experiment_id"].is_unique,
        "All experiment identifiers are unique",
    )

    check(
        results["model"].nunique() == 7,
        "All seven candidate models evaluated",
    )

    check(
        results["feature_configuration"].nunique()
        == 2,
        "Both feature configurations evaluated",
    )

    ranked = rank_models(results)

    save_table(
        ranked,
        "ml_initial_model_comparison.csv",
    )

    feature_comparison = (
        compare_feature_configurations(ranked)
    )

    save_table(
        feature_comparison,
        "ml_initial_feature_comparison.csv",
    )

    generalization = ranked[[
        "experiment_id",
        "train_roc_auc",
        "validation_roc_auc",
        "roc_auc_generalization_gap",
        "train_brier_score",
        "validation_brier_score",
        "brier_generalization_gap",
    ]].copy()

    save_table(
        generalization,
        "ml_initial_generalization_summary.csv",
    )

    save_predictions(
        datasets,
        predictions,
    )

    generate_visualizations(
        ranked,
        datasets,
        predictions,
    )

    save_experiment_configuration(
        ranked,
        configurations,
    )

    verify_input_integrity(
        paths,
        original_hashes,
    )

    save_table(
        pd.DataFrame(VALIDATION_CHECKS),
        "ml_initial_validation_checks.csv",
    )

    print_section(
        "FINAL INITIAL MODEL COMPARISON"
    )

    display_columns = [
        "initial_rank",
        "model",
        "feature_configuration",
        "validation_accuracy",
        "validation_f1_score",
        "validation_roc_auc",
        "validation_brier_score",
        "validation_log_loss",
    ]

    print(
        ranked[display_columns]
        .round(5)
        .to_string(index=False)
    )

    best = ranked.iloc[0]

    print_section(
        "INITIAL BEST CONFIGURATION"
    )

    print("Model:", best["model"])

    print(
        "Feature configuration:",
        best["feature_configuration"],
    )

    print(
        "Validation accuracy:",
        f"{best['validation_accuracy']:.4f}",
    )

    print(
        "Validation ROC-AUC:",
        f"{best['validation_roc_auc']:.4f}",
    )

    print(
        "Validation Brier score:",
        f"{best['validation_brier_score']:.6f}",
    )

    print(
        "Validation log loss:",
        f"{best['validation_log_loss']:.6f}",
    )

    elapsed = (
        time.perf_counter() - total_start
    )

    passed = sum(
        row["status"] == "PASS"
        for row in VALIDATION_CHECKS
    )

    print_section(
        "STAGE 07A - INITIAL ML IMPLEMENTATION COMPLETE"
    )

    print("Models evaluated: 7")
    print("Feature configurations: 2")
    print("Experiments completed: 14")

    print(
        "Validation checks passed:",
        passed,
    )

    print(
        "Validation checks failed:",
        len(VALIDATION_CHECKS) - passed,
    )

    print("Calibration data used: No")
    print("Test data used: No")

    print(
        "Stage 06 input files modified: No"
    )

    print(
        f"Total execution time: "
        f"{elapsed:.2f} seconds"
    )

    print("\nTables:", TABLE_DIR)
    print("Figures:", FIGURE_DIR)
    print("Models:", MODEL_DIR)
    print("Predictions:", PREDICTION_DIR)

    print(
        "\nInitial comparison completed."
    )

    print(
        "Final model selection remains pending "
        "controlled hyperparameter tuning."
    )


if __name__ == "__main__":
    main()
