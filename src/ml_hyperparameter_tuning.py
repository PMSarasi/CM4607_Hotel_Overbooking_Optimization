
"""
CM4607 - Computational Intelligence Coursework

Stage 07C:
Controlled Model Improvement and Hyperparameter Tuning

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Objectives:
1. Reduce model overfitting.
2. Investigate alternative feature configurations.
3. Evaluate chronological generalization.
4. Improve cancellation probability predictions.
5. Preserve calibration and test datasets for later stages.
"""

from pathlib import Path
from itertools import product
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "feature_engineering"

TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "models" / "tuned"

SEED = 42
N_JOBS = 2

MATURITY_GAP = 74
TARGET = "is_canceled"

FOLD_MONTHS = [
    "2015-11-01",
    "2015-12-01",
    "2016-01-01",
    "2016-02-01",
    "2016-03-01",
]

CATEGORICAL_FEATURES = [
    "reserved_room_type",
    "meal",
    "market_segment",
    "distribution_channel",
    "customer_type",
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
    "arrival_month_sin",
    "arrival_month_cos",
    "arrival_weekday_sin",
    "arrival_weekday_cos",
]

ENGINEERED_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

REDUNDANT_FEATURES = [
    "lead_time_log",
    "total_nights",
    "total_guests",
]

SEASONAL_FEATURES = [
    "arrival_month_sin",
    "arrival_month_cos",
]

ADDITIONAL_FEATURES = [
    "weekend_night_proportion",
    "is_family_booking",
    "is_solo_booking",
    "is_short_lead",
    "is_long_lead",
]

FEATURE_CONFIGURATIONS = {
    "engineered": ENGINEERED_FEATURES,

    "compact": [
        c for c in ENGINEERED_FEATURES
        if c not in REDUNDANT_FEATURES
    ],

    "engineered_no_month": [
        c for c in ENGINEERED_FEATURES
        if c not in SEASONAL_FEATURES
    ],

    "compact_no_month": [
        c for c in ENGINEERED_FEATURES
        if c not in (
            REDUNDANT_FEATURES + SEASONAL_FEATURES
        )
    ],

    "enhanced_operational": (
        ENGINEERED_FEATURES + ADDITIONAL_FEATURES
    ),
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def create_directories():

    for directory in [
        TABLE_DIR,
        FIGURE_DIR,
        MODEL_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_table(df, name):

    path = TABLE_DIR / name

    df.to_csv(
        path,
        index=False,
    )

    print(f"[SAVED TABLE] {path.name}")


def save_figure(name):

    path = FIGURE_DIR / name

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"[SAVED FIGURE] {path.name}")


def save_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )


# ============================================================
# 3. DEVELOPMENT DATA LOADING
# ============================================================

def locate_metadata(partition):

    candidates = [
        DATA_DIR / f"metadata_{partition}.csv",
        DATA_DIR / f"{partition}_metadata.csv",
        DATA_DIR / f"meta_{partition}.csv",
    ]

    for path in candidates:

        if path.exists():
            return path

    raise FileNotFoundError(
        f"Metadata file not found for {partition}. "
        "Check the Stage 06 output filenames."
    )


def load_partition(partition):

    if partition not in [
        "train",
        "validation",
    ]:
        raise ValueError(
            "Only training and validation are "
            "permitted during Stage 07C."
        )

    paths = {
        "X": DATA_DIR / f"X_{partition}.csv",
        "y": DATA_DIR / f"y_{partition}.csv",
        "metadata": locate_metadata(partition),
    }

    hashes = {
        str(path): file_hash(path)
        for path in paths.values()
    }

    X = pd.read_csv(paths["X"])

    y_frame = pd.read_csv(paths["y"])

    metadata = pd.read_csv(
        paths["metadata"]
    )

    assert TARGET in y_frame.columns

    y = y_frame[TARGET].astype(int)

    assert len(X) == len(y) == len(metadata)

    assert set(y.unique()) == {0, 1}

    assert set(X.columns) == set(
        ENGINEERED_FEATURES
    )

    assert metadata["record_id"].is_unique

    assert np.array_equal(
        y.to_numpy(),
        metadata[TARGET].to_numpy(),
    )

    assert not X.isna().any().any()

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

        assert metadata[column].notna().all()

    assert metadata[
        "estimated_booking_date"
    ].is_monotonic_increasing

    assert (
        metadata["outcome_date"]
        <= metadata["departure_date"]
    ).all()

    assert X["lead_time"].between(
        0, 60
    ).all()

    assert X["total_nights"].between(
        1, 14
    ).all()

    print(
        f"[LOADED] {partition}: "
        f"{len(X):,} reservations | "
        f"Cancellation rate: {y.mean():.4f}"
    )

    return X, y, metadata, hashes


# ============================================================
# 4. ADDITIONAL OPERATIONAL FEATURES
# ============================================================

def enhance_features(X):

    result = X.copy()

    total_nights = (
        result["stays_in_weekend_nights"]
        + result["stays_in_week_nights"]
    )

    total_guests = (
        result["adults"]
        + result["children"]
        + result["babies"]
    )

    result["weekend_night_proportion"] = (
        result["stays_in_weekend_nights"]
        / total_nights.clip(lower=1)
    )

    result["is_family_booking"] = (
        (
            result["children"]
            + result["babies"]
        ) > 0
    ).astype(int)

    result["is_solo_booking"] = (
        total_guests == 1
    ).astype(int)

    result["is_short_lead"] = (
        result["lead_time"] <= 7
    ).astype(int)

    result["is_long_lead"] = (
        result["lead_time"] >= 31
    ).astype(int)

    assert not result.isna().any().any()

    return result


# ============================================================
# 5. CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

def build_chronological_folds(metadata, y):

    dates = metadata[
        "estimated_booking_date"
    ]

    folds = []
    records = []

    for number, month in enumerate(
        FOLD_MONTHS,
        start=1,
    ):

        validation_start = pd.Timestamp(month)

        validation_end = (
            validation_start
            + pd.offsets.MonthBegin(1)
        )

        training_cutoff = (
            validation_start
            - pd.Timedelta(days=MATURITY_GAP)
        )

        train_indices = np.flatnonzero(
            (dates < training_cutoff).to_numpy()
        )

        validation_indices = np.flatnonzero(
            (
                (dates >= validation_start)
                & (dates < validation_end)
            ).to_numpy()
        )

        assert len(train_indices) > 0
        assert len(validation_indices) > 0

        assert len(
            np.intersect1d(
                train_indices,
                validation_indices,
            )
        ) == 0

        assert y.iloc[
            train_indices
        ].nunique() == 2

        assert y.iloc[
            validation_indices
        ].nunique() == 2

        assert (
            metadata.iloc[train_indices][
                "departure_date"
            ] < validation_start
        ).all()

        assert (
            metadata.iloc[train_indices][
                "outcome_date"
            ] < validation_start
        ).all()

        folds.append(
            (
                number,
                train_indices,
                validation_indices,
            )
        )

        records.append({
            "fold": number,
            "training_cutoff_exclusive":
                str(training_cutoff.date()),
            "validation_start":
                str(validation_start.date()),
            "validation_end_exclusive":
                str(validation_end.date()),
            "training_records":
                len(train_indices),
            "validation_records":
                len(validation_indices),
            "training_cancellation_rate":
                float(y.iloc[train_indices].mean()),
            "validation_cancellation_rate":
                float(y.iloc[validation_indices].mean()),
            "maturity_gap_days":
                MATURITY_GAP,
            "status": "PASS",
        })

    fold_table = pd.DataFrame(records)

    save_table(
        fold_table,
        "ml_tuning_fold_summary.csv",
    )

    print("\nCHRONOLOGICAL FOLDS")

    print(
        fold_table.to_string(index=False)
    )

    return folds


# ============================================================
# 6. LEAKAGE-CONSCIOUS PREPROCESSING
# ============================================================

def build_preprocessor(features, scale=False):

    categorical = [
        c for c in features
        if c in CATEGORICAL_FEATURES
    ]

    numerical = [
        c for c in features
        if c not in CATEGORICAL_FEATURES
    ]

    numeric_steps = [
        (
            "imputer",
            SimpleImputer(strategy="median"),
        )
    ]

    if scale:

        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        numeric_steps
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
                "numeric",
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
        sparse_threshold=0,
    )


# ============================================================
# 7. CONTROLLED HYPERPARAMETER SEARCH SPACE
# ============================================================

def parameter_configurations():

    configurations = {

        "dummy_prior": [
            {}
        ],

        "logistic_regression": [
            {"C": c}
            for c in [
                0.001,
                0.01,
                0.1,
                1.0,
                10.0,
            ]
        ],

        "random_forest": [
            {
                "max_depth": depth,
                "min_samples_leaf": leaf,
            }
            for depth, leaf in product(
                [4, 7, 10],
                [20, 50],
            )
        ],

        "hist_gradient_boosting": [
            {
                "max_leaf_nodes": leaves,
                "l2_regularization": reg,
            }
            for leaves, reg in product(
                [7, 15, 31],
                [1.0, 10.0],
            )
        ],

        "xgboost": [
            {
                "max_depth": depth,
                "reg_lambda": reg,
            }
            for depth, reg in product(
                [2, 3, 4],
                [5.0, 15.0],
            )
        ],

        "lightgbm": [
            {
                "num_leaves": leaves,
                "min_child_samples": samples,
            }
            for leaves, samples in product(
                [7, 15, 31],
                [50, 100],
            )
        ],

        "catboost": [
            {
                "depth": depth,
                "l2_leaf_reg": reg,
            }
            for depth, reg in product(
                [3, 5],
                [5.0, 15.0],
            )
        ],
    }

    return configurations


# ============================================================
# 8. MODEL FACTORY
# ============================================================

def build_model(model_name, params, features):

    if model_name == "dummy_prior":

        estimator = DummyClassifier(
            strategy="prior"
        )

    elif model_name == "logistic_regression":

        estimator = LogisticRegression(
            max_iter=3000,
            random_state=SEED,
            **params,
        )

    elif model_name == "random_forest":

        estimator = RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=N_JOBS,
            **params,
        )

    elif model_name == "hist_gradient_boosting":

        estimator = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=150,
            min_samples_leaf=30,
            early_stopping=False,
            random_state=SEED,
            **params,
        )

    elif model_name == "xgboost":

        estimator = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=200,
            learning_rate=0.03,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=SEED,
            n_jobs=N_JOBS,
            verbosity=0,
            **params,
        )

    elif model_name == "lightgbm":

        estimator = LGBMClassifier(
            objective="binary",
            n_estimators=200,
            learning_rate=0.03,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=SEED,
            n_jobs=N_JOBS,
            verbosity=-1,
            **params,
        )

    elif model_name == "catboost":

        estimator = CatBoostClassifier(
            iterations=200,
            learning_rate=0.05,
            loss_function="Logloss",
            random_seed=SEED,
            thread_count=N_JOBS,
            verbose=False,
            allow_writing_files=False,
            **params,
        )

        # Native categorical processing.
        categorical = [
            c for c in features
            if c in CATEGORICAL_FEATURES
        ]

        estimator.set_params(
            cat_features=categorical
        )

        return estimator

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                features,
                scale=(
                    model_name
                    == "logistic_regression"
                ),
            ),
        ),
        ("classifier", estimator),
    ])


# ============================================================
# 9. PROBABILITY AND CLASSIFICATION METRICS
# ============================================================

def predict_probability(model, X):

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    positive_index = classes.index(1)

    p = np.asarray(
        probabilities[:, positive_index],
        dtype=float,
    )

    assert np.isfinite(p).all()

    assert (
        (p >= 0) & (p <= 1)
    ).all()

    return p


def calculate_metrics(y, p, threshold=0.50):

    predicted = (
        p >= threshold
    ).astype(int)

    return {
        "accuracy":
            float(accuracy_score(y, predicted)),

        "precision":
            float(precision_score(
                y,
                predicted,
                zero_division=0,
            )),

        "recall":
            float(recall_score(
                y,
                predicted,
                zero_division=0,
            )),

        "f1_score":
            float(f1_score(
                y,
                predicted,
                zero_division=0,
            )),

        "roc_auc":
            float(roc_auc_score(y, p)),

        "average_precision":
            float(average_precision_score(y, p)),

        "brier_score":
            float(brier_score_loss(y, p)),

        "log_loss":
            float(log_loss(
                y,
                p,
                labels=[0, 1],
            )),

        "mean_predicted_probability":
            float(np.mean(p)),

        "actual_cancellation_rate":
            float(np.mean(y)),
    }


# ============================================================
# 10. CHRONOLOGICAL HYPERPARAMETER TUNING
# ============================================================

def run_tuning(X, y, folds):

    configurations = parameter_configurations()

    experiments = []

    for model_name, parameter_list in (
        configurations.items()
    ):

        feature_sets = (
            ["engineered"]
            if model_name == "dummy_prior"
            else list(FEATURE_CONFIGURATIONS)
        )

        for feature_name in feature_sets:

            for params in parameter_list:

                experiments.append(
                    (
                        model_name,
                        feature_name,
                        params,
                    )
                )

    total = len(experiments)

    print("\nSEARCH CONFIGURATION")
    print("Candidate configurations:", total)
    print("Chronological folds:", len(folds))
    print("Total planned fits:", total * len(folds))

    summaries = []
    fold_results = []
    failures = []

    for number, experiment in enumerate(
        experiments,
        start=1,
    ):

        model_name, feature_name, params = (
            experiment
        )

        features = FEATURE_CONFIGURATIONS[
            feature_name
        ]

        experiment_id = f"TUNE_{number:04d}"

        params_json = json.dumps(
            params,
            sort_keys=True,
            allow_nan=False,
        )

        current_results = []

        start = time.perf_counter()

        print(
            f"\n[{number}/{total}] "
            f"{model_name} | {feature_name} | "
            f"{params}",
            flush=True,
        )

        try:

            for fold_number, tr, va in folds:

                model = build_model(
                    model_name,
                    params,
                    features,
                )

                X_tr = X.iloc[tr][features]
                X_va = X.iloc[va][features]

                y_tr = y.iloc[tr]
                y_va = y.iloc[va]

                model.fit(X_tr, y_tr)

                p = predict_probability(
                    model,
                    X_va,
                )

                metrics = calculate_metrics(
                    y_va,
                    p,
                )

                prior_probability = np.full(
                    len(y_va),
                    y_tr.mean(),
                )

                baseline_brier = brier_score_loss(
                    y_va,
                    prior_probability,
                )

                row = {
                    "experiment_id": experiment_id,
                    "model": model_name,
                    "feature_configuration":
                        feature_name,
                    "parameters": params_json,
                    "fold": fold_number,
                    "training_records": len(tr),
                    "validation_records": len(va),
                    "baseline_brier":
                        float(baseline_brier),
                    "brier_improvement":
                        float(
                            baseline_brier
                            - metrics["brier_score"]
                        ),
                    **metrics,
                }

                current_results.append(row)

                print(
                    f"  Fold {fold_number}: "
                    f"Brier={metrics['brier_score']:.6f} "
                    f"AUC={metrics['roc_auc']:.6f}",
                    flush=True,
                )

            fold_frame = pd.DataFrame(
                current_results
            )

            summary = {
                "experiment_id": experiment_id,
                "model": model_name,
                "feature_configuration":
                    feature_name,
                "feature_count": len(features),
                "parameters": params_json,
                "completed_folds":
                    len(current_results),
                "runtime_seconds":
                    time.perf_counter() - start,
            }

            for metric in [
                "brier_score",
                "log_loss",
                "roc_auc",
                "average_precision",
                "accuracy",
                "f1_score",
                "brier_improvement",
            ]:

                summary[f"mean_{metric}"] = float(
                    fold_frame[metric].mean()
                )

                summary[f"std_{metric}"] = float(
                    fold_frame[metric].std(ddof=0)
                )

            summaries.append(summary)

            fold_results.extend(
                current_results
            )

        except Exception as error:

            failures.append({
                "experiment_id": experiment_id,
                "model": model_name,
                "feature_configuration":
                    feature_name,
                "parameters": params_json,
                "completed_folds":
                    len(current_results),
                "error": repr(error),
            })

            print(
                f"[FAILED] {experiment_id}: "
                f"{error}",
                flush=True,
            )

        # Save checkpoints after every experiment.
        # A failed run does not erase earlier results.

        pd.DataFrame(summaries).to_csv(
            TABLE_DIR
            / "ml_tuning_search_results.csv",
            index=False,
        )

        pd.DataFrame(fold_results).to_csv(
            TABLE_DIR
            / "ml_tuning_fold_results.csv",
            index=False,
        )

        pd.DataFrame(
            failures,
            columns=[
                "experiment_id",
                "model",
                "feature_configuration",
                "parameters",
                "completed_folds",
                "error",
            ],
        ).to_csv(
            TABLE_DIR
            / "ml_tuning_failed_experiments.csv",
            index=False,
        )

    if not summaries:

        raise RuntimeError(
            "No tuning experiments succeeded."
        )

    results = pd.DataFrame(summaries)

    results = results.sort_values(
        [
            "mean_brier_score",
            "mean_log_loss",
            "std_brier_score",
            "mean_roc_auc",
        ],
        ascending=[
            True,
            True,
            True,
            False,
        ],
    ).reset_index(drop=True)

    save_table(
        results,
        "ml_tuning_search_results.csv",
    )

    if failures:

        raise RuntimeError(
            f"{len(failures)} experiments failed. "
            "Review ml_tuning_failed_experiments.csv "
            "before final model comparison."
        )

    assert len(results) == total

    assert len(fold_results) == (
        total * len(folds)
    )

    return results


# ============================================================
# 11. SELECT BEST CONFIGURATION PER MODEL FAMILY
# ============================================================

def select_family_winners(results):

    winners = (
        results
        .drop_duplicates(
            subset=["model"],
            keep="first",
        )
        .reset_index(drop=True)
    )

    save_table(
        winners,
        "ml_tuning_family_winners.csv",
    )

    return winners


# ============================================================
# 12. EXTERNAL DEVELOPMENT VALIDATION
# ============================================================

def evaluate_family_winners(
    winners,
    X_train,
    y_train,
    X_validation,
    y_validation,
    validation_metadata,
):

    results = []
    prediction_frames = []

    for _, winner in winners.iterrows():

        model_name = winner["model"]

        feature_name = winner[
            "feature_configuration"
        ]

        features = FEATURE_CONFIGURATIONS[
            feature_name
        ]

        params = json.loads(
            winner["parameters"]
        )

        model = build_model(
            model_name,
            params,
            features,
        )

        start = time.perf_counter()

        model.fit(
            X_train[features],
            y_train,
        )

        fit_time = (
            time.perf_counter() - start
        )

        p_train = predict_probability(
            model,
            X_train[features],
        )

        p_validation = predict_probability(
            model,
            X_validation[features],
        )

        train_metrics = calculate_metrics(
            y_train,
            p_train,
        )

        validation_metrics = calculate_metrics(
            y_validation,
            p_validation,
        )

        model_id = (
            f"{model_name}__{feature_name}"
        )

        model_path = (
            MODEL_DIR / f"{model_id}.joblib"
        )

        # Save the estimator and its input schema.
        joblib.dump(
            {
                "model": model,
                "model_name": model_name,
                "feature_configuration":
                    feature_name,
                "features": features,
                "parameters": params,
                "random_seed": SEED,
                "positive_class": 1,
                "calibrated": False,
            },
            model_path,
        )

        # Verify model serialization.
        reloaded = joblib.load(model_path)

        p_reloaded = predict_probability(
            reloaded["model"],
            X_validation[features],
        )

        assert np.allclose(
            p_validation,
            p_reloaded,
            atol=1e-12,
            rtol=0,
        )

        row = {
            "model_id": model_id,
            "model": model_name,
            "feature_configuration":
                feature_name,
            "feature_count": len(features),
            "parameters": winner["parameters"],
            "cv_mean_brier_score":
                winner["mean_brier_score"],
            "cv_std_brier_score":
                winner["std_brier_score"],
            "fit_time_seconds": fit_time,
            "model_path":
                str(model_path.relative_to(ROOT)),
            "serialization_check": "PASS",
        }

        for name, value in train_metrics.items():

            row[f"train_{name}"] = value

        for name, value in (
            validation_metrics.items()
        ):

            row[f"validation_{name}"] = value

        row["roc_auc_generalization_gap"] = (
            train_metrics["roc_auc"]
            - validation_metrics["roc_auc"]
        )

        row["brier_generalization_gap"] = (
            validation_metrics["brier_score"]
            - train_metrics["brier_score"]
        )

        results.append(row)

        prediction_frames.append(
            pd.DataFrame({
                "record_id":
                    validation_metadata[
                        "record_id"
                    ].to_numpy(),
                "model_id": model_id,
                "model": model_name,
                "feature_configuration":
                    feature_name,
                "actual":
                    y_validation.to_numpy(),
                "predicted_probability":
                    p_validation,
                "predicted_class_050":
                    (
                        p_validation >= 0.50
                    ).astype(int),
            })
        )

        print(
            f"\n[VALIDATION] {model_id}\n"
            f"Brier: "
            f"{validation_metrics['brier_score']:.6f}\n"
            f"ROC-AUC: "
            f"{validation_metrics['roc_auc']:.6f}\n"
            f"Log loss: "
            f"{validation_metrics['log_loss']:.6f}"
        )

    result_frame = pd.DataFrame(results)

    result_frame = result_frame.sort_values(
        [
            "validation_brier_score",
            "validation_log_loss",
            "validation_roc_auc",
        ],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    prediction_frame = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    save_table(
        result_frame,
        "ml_tuning_validation_comparison.csv",
    )

    save_table(
        prediction_frame,
        "ml_tuning_validation_predictions.csv",
    )

    return result_frame, prediction_frame


# ============================================================
# 13. FEATURE CONFIGURATION ANALYSIS
# ============================================================

def compare_feature_configurations(results):

    predictive = results[
        results["model"] != "dummy_prior"
    ].copy()

    best = (
        predictive
        .sort_values("mean_brier_score")
        .drop_duplicates(
            subset=[
                "model",
                "feature_configuration",
            ]
        )
    )

    save_table(
        best,
        "ml_tuning_feature_comparison.csv",
    )

    return best


# ============================================================
# 14. THRESHOLD SENSITIVITY
# ============================================================

def evaluate_thresholds(predictions):

    rows = []

    for model_id, group in predictions.groupby(
        "model_id"
    ):

        y = group["actual"].to_numpy()

        p = group[
            "predicted_probability"
        ].to_numpy()

        for threshold in np.arange(
            0.05,
            1.00,
            0.05,
        ):

            threshold = round(
                float(threshold),
                2,
            )

            metrics = calculate_metrics(
                y,
                p,
                threshold,
            )

            rows.append({
                "model_id": model_id,
                "threshold": threshold,
                **metrics,
            })

    result = pd.DataFrame(rows)

    save_table(
        result,
        "ml_tuning_threshold_sensitivity.csv",
    )

    return result


# ============================================================
# 15. SUBGROUP PERFORMANCE
# ============================================================

def evaluate_room_subgroups(
    predictions,
    metadata,
):

    rows = []

    merged = predictions.merge(
        metadata[
            [
                "record_id",
                "reserved_room_type",
            ]
        ],
        on="record_id",
        how="left",
        validate="many_to_one",
    )

    assert merged[
        "reserved_room_type"
    ].notna().all()

    for (model_id, room), group in (
        merged.groupby(
            [
                "model_id",
                "reserved_room_type",
            ]
        )
    ):

        y = group["actual"].to_numpy()

        p = group[
            "predicted_probability"
        ].to_numpy()

        if len(np.unique(y)) == 2:

            metrics = calculate_metrics(y, p)

        else:

            metrics = {
                "brier_score":
                    float(brier_score_loss(y, p)),
                "roc_auc": np.nan,
                "average_precision": np.nan,
                "mean_predicted_probability":
                    float(np.mean(p)),
                "actual_cancellation_rate":
                    float(np.mean(y)),
            }

        rows.append({
            "model_id": model_id,
            "room_type": room,
            "records": len(group),
            "cancelled": int(y.sum()),
            **metrics,
        })

    save_table(
        pd.DataFrame(rows),
        "ml_tuning_room_subgroups.csv",
    )


# ============================================================
# 16. VISUALIZATION
# ============================================================

def generate_figures(
    results,
    winners,
    feature_results,
):

    # Figure 1: Chronological CV performance.

    ordered = winners.sort_values(
        "mean_brier_score",
        ascending=False,
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        ordered["model"],
        ordered["mean_brier_score"],
        xerr=ordered["std_brier_score"],
        capsize=4,
        color="teal",
    )

    plt.xlabel(
        "Mean chronological Brier score "
        "(lower is better)"
    )

    plt.title(
        "Tuned Model Cross-Validation Performance\n"
        "Error bars: standard deviation across folds"
    )

    save_figure(
        "ml_tuning_01_cv_brier.png"
    )

    # Figure 2: Development validation Brier.

    ordered = results.sort_values(
        "validation_brier_score",
        ascending=False,
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        ordered["model_id"],
        ordered["validation_brier_score"],
        color="teal",
    )

    plt.xlabel("Validation Brier score")

    plt.title(
        "Tuned Model Validation Comparison"
    )

    save_figure(
        "ml_tuning_02_validation_brier.png"
    )

    # Figure 3: Validation ROC-AUC.

    ordered = results.sort_values(
        "validation_roc_auc"
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        ordered["model_id"],
        ordered["validation_roc_auc"],
        color="royalblue",
    )

    plt.axvline(
        0.5,
        linestyle="--",
        color="gray",
        label="Random discrimination",
    )

    plt.xlim(0, 1)

    plt.xlabel("Validation ROC-AUC")

    plt.title(
        "Tuned Model Discrimination"
    )

    plt.legend()

    save_figure(
        "ml_tuning_03_validation_roc_auc.png"
    )

    # Figure 4: Training-validation gaps.

    ordered = results.sort_values(
        "roc_auc_generalization_gap"
    )

    positions = np.arange(len(ordered))

    plt.figure(figsize=(12, 7))

    plt.barh(
        positions - 0.18,
        ordered["train_roc_auc"],
        height=0.35,
        label="Training",
    )

    plt.barh(
        positions + 0.18,
        ordered["validation_roc_auc"],
        height=0.35,
        label="Validation",
    )

    plt.yticks(
        positions,
        ordered["model_id"],
    )

    plt.xlim(0, 1)

    plt.xlabel("ROC-AUC")

    plt.title(
        "Tuned Model Generalization Analysis"
    )

    plt.legend()

    save_figure(
        "ml_tuning_04_generalization.png"
    )

    # Figure 5: Feature ablation comparison.

    pivot = feature_results.pivot(
        index="model",
        columns="feature_configuration",
        values="mean_brier_score",
    )

    pivot.plot(
        kind="bar",
        figsize=(14, 7),
    )

    plt.ylabel("Mean chronological Brier score")

    plt.title(
        "Controlled Feature Configuration Comparison"
    )

    plt.xticks(rotation=30, ha="right")

    plt.legend(
        title="Feature configuration",
        fontsize=8,
    )

    save_figure(
        "ml_tuning_05_feature_ablation.png"
    )


# ============================================================
# 17. FINAL INTEGRITY VERIFICATION
# ============================================================

def verify_input_integrity(hashes):

    rows = []

    for filename, original_hash in hashes.items():

        current_hash = file_hash(
            Path(filename)
        )

        unchanged = (
            original_hash == current_hash
        )

        rows.append({
            "file": str(
                Path(filename).relative_to(ROOT)
            ),
            "sha256_before": original_hash,
            "sha256_after": current_hash,
            "unchanged": unchanged,
        })

        assert unchanged, (
            f"Input file modified: {filename}"
        )

    save_table(
        pd.DataFrame(rows),
        "ml_tuning_input_integrity.csv",
    )


# ============================================================
# 18. MAIN IMPLEMENTATION
# ============================================================

def main():

    start = time.perf_counter()

    create_directories()

    print("=" * 75)

    print(
        "STAGE 07C - CONTROLLED MODEL IMPROVEMENT "
        "AND HYPERPARAMETER TUNING"
    )

    print("=" * 75)

    X_train, y_train, train_meta, train_hashes = (
        load_partition("train")
    )

    X_validation, y_validation, val_meta, val_hashes = (
        load_partition("validation")
    )

    assert len(X_train) == 12594

    assert len(X_validation) == 1823

    assert set(
        train_meta["record_id"]
    ).isdisjoint(
        set(val_meta["record_id"])
    )

    assert (
        train_meta["outcome_date"].max()
        < val_meta["estimated_booking_date"].min()
    )

    X_train = enhance_features(X_train)

    X_validation = enhance_features(
        X_validation
    )

    print("\nFEATURE CONFIGURATIONS")

    for name, features in (
        FEATURE_CONFIGURATIONS.items()
    ):

        print(
            f"{name}: {len(features)} features"
        )

    folds = build_chronological_folds(
        train_meta,
        y_train,
    )

    search_results = run_tuning(
        X_train,
        y_train,
        folds,
    )

    winners = select_family_winners(
        search_results
    )

    feature_results = (
        compare_feature_configurations(
            search_results
        )
    )

    validation_results, predictions = (
        evaluate_family_winners(
            winners,
            X_train,
            y_train,
            X_validation,
            y_validation,
            val_meta,
        )
    )

    evaluate_thresholds(predictions)

    evaluate_room_subgroups(
        predictions,
        val_meta,
    )

    generate_figures(
        validation_results,
        winners,
        feature_results,
    )

    verify_input_integrity({
        **train_hashes,
        **val_hashes,
    })

    assert len(winners) == 7

    assert len(predictions) == (
        7 * len(X_validation)
    )

    best_predictive = validation_results[
        validation_results["model"]
        != "dummy_prior"
    ].iloc[0]

    baseline = validation_results[
        validation_results["model"]
        == "dummy_prior"
    ].iloc[0]

    brier_skill_score = (
        1
        - best_predictive[
            "validation_brier_score"
        ]
        / baseline[
            "validation_brier_score"
        ]
    )

    summary = {
        "stage": "07C",
        "random_seed": SEED,
        "training_records": len(X_train),
        "validation_records": len(X_validation),
        "chronological_folds": len(folds),
        "maturity_gap_days": MATURITY_GAP,
        "completed_configurations":
            len(search_results),
        "completed_cv_fits":
            len(search_results) * len(folds),
        "selection_metric":
            "mean_chronological_brier_score",
        "feature_configurations":
            FEATURE_CONFIGURATIONS,
        "best_validation_predictive_candidate":
            str(best_predictive["model_id"]),
        "candidate_validation_brier":
            float(
                best_predictive[
                    "validation_brier_score"
                ]
            ),
        "candidate_validation_roc_auc":
            float(
                best_predictive[
                    "validation_roc_auc"
                ]
            ),
        "candidate_validation_log_loss":
            float(
                best_predictive[
                    "validation_log_loss"
                ]
            ),
        "validation_brier_skill_score":
            float(brier_skill_score),
        "calibration_loaded": False,
        "test_loaded": False,
        "input_integrity": "PASS",
        "final_model_selection": "Pending Stage 07D",
        "runtime_seconds":
            time.perf_counter() - start,
    }

    save_json(
        summary,
        MODEL_DIR / "tuning_summary.json",
    )

    print("\n" + "=" * 75)

    print("FINAL DEVELOPMENT VALIDATION RESULTS")

    print("=" * 75)

    columns = [
        "model_id",
        "cv_mean_brier_score",
        "validation_brier_score",
        "validation_roc_auc",
        "validation_average_precision",
        "validation_log_loss",
        "validation_accuracy",
        "validation_f1_score",
        "roc_auc_generalization_gap",
    ]

    print(
        validation_results[
            columns
        ].to_string(index=False)
    )

    print("\nBEST PREDICTIVE CANDIDATE")

    print(best_predictive["model_id"])

    print(
        f"Brier skill score: "
        f"{brier_skill_score:.6f}"
    )

    print("\nCompleted configurations:",
          len(search_results))

    print("Completed CV fits:",
          len(search_results) * len(folds))

    print(
        f"Total runtime: "
        f"{summary['runtime_seconds']:.2f} seconds"
    )

    print("\nCalibration dataset not loaded.")
    print("Test dataset not loaded.")
    print("Development inputs unchanged.")
    print("Model serialization checks passed.")

    print(
        "\nSTAGE 07C IMPLEMENTATION COMPLETE"
    )

    print(
        "Final model selection remains pending."
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
