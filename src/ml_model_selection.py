
"""
CM4607 Computational Intelligence Coursework

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Stage 07D:
Final Development Model Selection

Objectives:
1. Verify Stage 07C experimental outputs.
2. Independently recalculate validation metrics.
3. Assess chronological robustness and generalization.
4. Compare fixed-weight probability ensembles.
5. Select and document the development model.
6. Preserve calibration and test datasets for Stage 08.

The calibration and test datasets are not loaded.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


# ============================================================
# 01. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

TUNED_MODELS = ROOT / "models" / "tuned"
SELECTED_MODELS = ROOT / "models" / "selected"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
SELECTED_MODELS.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

EXPECTED_TRAIN_RECORDS = 12594
EXPECTED_VALIDATION_RECORDS = 1823
EXPECTED_CONFIGURATIONS = 166
EXPECTED_FOLDS = 5
EXPECTED_CV_FITS = 830
EXPECTED_MATURITY_GAP = 74

THRESHOLD = 0.50
METRIC_TOLERANCE = 1e-8

BASELINE_ID = "dummy_prior__engineered"

EXPECTED_FAMILIES = {
    "dummy_prior",
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
}

INPUT_FILES = {
    "summary": TUNED_MODELS / "tuning_summary.json",
    "comparison": TABLES / "ml_tuning_validation_comparison.csv",
    "predictions": TABLES / "ml_tuning_validation_predictions.csv",
    "family_winners": TABLES / "ml_tuning_family_winners.csv",
    "fold_results": TABLES / "ml_tuning_fold_results.csv",
    "fold_summary": TABLES / "ml_tuning_fold_summary.csv",
    "search_results": TABLES / "ml_tuning_search_results.csv",
    "failed_experiments": TABLES / "ml_tuning_failed_experiments.csv",
}

VALIDATION_CHECKS = []


# ============================================================
# 02. GENERAL UTILITIES
# ============================================================

def print_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def check(condition, name, details=""):
    passed = bool(condition)

    VALIDATION_CHECKS.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": str(details),
    })

    if not passed:
        raise AssertionError(
            f"Validation failed: {name}. {details}"
        )


def save_table(dataframe, filename):
    path = TABLES / filename

    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"[SAVED TABLE] {filename}")


def save_figure(filename):
    path = FIGURES / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[SAVED FIGURE] {filename}")


def json_default(value):
    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Unsupported JSON type: {type(value)}"
    )


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            default=json_default,
            allow_nan=False,
        )

    print(f"[SAVED JSON] {path.name}")


# ============================================================
# 03. LOAD STAGE 07C OUTPUTS
# ============================================================

def load_stage07c_outputs():

    print_section("LOADING STAGE 07C OUTPUTS")

    input_hashes = {}

    for name, path in INPUT_FILES.items():

        check(
            path.is_file(),
            f"Input file exists: {name}",
            path,
        )

        input_hashes[name] = sha256_file(path)

    with open(
        INPUT_FILES["summary"],
        "r",
        encoding="utf-8-sig",
    ) as file:

        summary = json.load(file)

    datasets = {}

    for name, path in INPUT_FILES.items():

        if name == "summary":
            continue

        datasets[name] = pd.read_csv(path)

        print(
            f"{name}: "
            f"{datasets[name].shape[0]} rows, "
            f"{datasets[name].shape[1]} columns"
        )

    return summary, datasets, input_hashes


# ============================================================
# 04. VERIFY EXPERIMENTAL DESIGN
# ============================================================

def validate_experimental_design(summary, datasets):

    print_section("VERIFYING EXPERIMENTAL DESIGN")

    comparison = datasets["comparison"]
    predictions = datasets["predictions"]
    winners = datasets["family_winners"]
    folds = datasets["fold_results"]
    fold_summary = datasets["fold_summary"]
    search = datasets["search_results"]
    failures = datasets["failed_experiments"]

    check(
        summary["stage"] == "07C",
        "Correct source stage",
    )

    check(
        summary["random_seed"] == RANDOM_SEED,
        "Random seed consistency",
    )

    check(
        summary["training_records"]
        == EXPECTED_TRAIN_RECORDS,
        "Training record count",
    )

    check(
        summary["validation_records"]
        == EXPECTED_VALIDATION_RECORDS,
        "Validation record count",
    )

    check(
        summary["completed_configurations"]
        == EXPECTED_CONFIGURATIONS,
        "Completed configuration count",
    )

    check(
        summary["completed_cv_fits"]
        == EXPECTED_CV_FITS,
        "Completed CV fit count",
    )

    check(
        summary["chronological_folds"]
        == EXPECTED_FOLDS,
        "Chronological fold count",
    )

    check(
        summary["maturity_gap_days"]
        == EXPECTED_MATURITY_GAP,
        "Maturity gap consistency",
    )

    check(
        summary["calibration_loaded"] is False,
        "Calibration isolation reported by Stage 07C",
    )

    check(
        summary["test_loaded"] is False,
        "Test isolation reported by Stage 07C",
    )

    check(
        summary["input_integrity"] == "PASS",
        "Stage 07C input integrity",
    )

    check(
        len(search) == EXPECTED_CONFIGURATIONS,
        "Search result count",
    )

    check(
        search["experiment_id"].is_unique,
        "Unique experiment identifiers",
    )

    check(
        len(folds) == EXPECTED_CV_FITS,
        "Fold result count",
    )

    check(
        not folds.duplicated(
            ["experiment_id", "fold"]
        ).any(),
        "Unique experiment-fold combinations",
    )

    check(
        set(folds["experiment_id"])
        == set(search["experiment_id"]),
        "Fold and search experiment alignment",
    )

    check(
        folds.groupby("experiment_id")["fold"]
        .nunique()
        .eq(EXPECTED_FOLDS)
        .all(),
        "All experiments contain five folds",
    )

    check(
        set(folds["fold"]) == set(range(1, 6)),
        "Expected fold identifiers",
    )

    check(
        len(fold_summary) == EXPECTED_FOLDS,
        "Fold summary count",
    )

    check(
        fold_summary["status"].eq("PASS").all(),
        "Chronological fold checks",
    )

    check(
        fold_summary["maturity_gap_days"]
        .eq(EXPECTED_MATURITY_GAP)
        .all(),
        "Chronological maturity gaps",
    )

    cutoff = pd.to_datetime(
        fold_summary["training_cutoff_exclusive"]
    )

    validation_start = pd.to_datetime(
        fold_summary["validation_start"]
    )

    check(
        (validation_start - cutoff)
        .dt.days
        .eq(EXPECTED_MATURITY_GAP)
        .all(),
        "Recalculated chronological maturity gaps",
    )

    check(
        failures.empty,
        "No recorded failed experiments",
    )

    check(
        set(comparison["model"]) == EXPECTED_FAMILIES,
        "All expected model families available",
    )

    check(
        set(winners["model"]) == EXPECTED_FAMILIES,
        "All family winners available",
    )

    check(
        comparison["model_id"].is_unique,
        "Unique model identifiers",
    )

    check(
        winners["model"].is_unique,
        "One selected configuration per family",
    )

    check(
        len(comparison) == len(EXPECTED_FAMILIES),
        "Expected model comparison count",
    )

    check(
        set(predictions["model_id"])
        == set(comparison["model_id"]),
        "Prediction and model alignment",
    )

    check(
        comparison["serialization_check"]
        .eq("PASS")
        .all(),
        "Stage 07C serialization checks",
    )

    # Independently recalculate chronological mean Brier scores.

    recalculated = (
        folds.groupby("experiment_id")["brier_score"]
        .mean()
    )

    for row in search.itertuples(index=False):

        expected = recalculated.loc[row.experiment_id]

        check(
            np.isclose(
                row.mean_brier_score,
                expected,
                atol=METRIC_TOLERANCE,
                rtol=0,
            ),
            f"CV Brier consistency: {row.experiment_id}",
        )

    # Verify that each family winner has the minimum
    # mean chronological Brier score in its family.

    for row in winners.itertuples(index=False):

        family_search = search.loc[
            search["model"] == row.model
        ]

        minimum_brier = family_search[
            "mean_brier_score"
        ].min()

        check(
            np.isclose(
                row.mean_brier_score,
                minimum_brier,
                atol=METRIC_TOLERANCE,
                rtol=0,
            ),
            f"Family winner consistency: {row.model}",
        )

    # Verify model configuration and stored model path.

    for row in comparison.itertuples(index=False):

        winner = winners.loc[
            winners["model"] == row.model
        ].iloc[0]

        check(
            row.feature_configuration
            == winner["feature_configuration"],
            f"Feature configuration: {row.model}",
        )

        check(
            json.loads(row.parameters)
            == json.loads(winner["parameters"]),
            f"Hyperparameter consistency: {row.model}",
        )

        check(
            np.isclose(
                row.cv_mean_brier_score,
                winner["mean_brier_score"],
                atol=METRIC_TOLERANCE,
                rtol=0,
            ),
            f"Family CV metric consistency: {row.model}",
        )

        model_path = (
            TUNED_MODELS / f"{row.model_id}.joblib"
        )

        check(
            model_path.is_file(),
            f"Serialized model exists: {row.model_id}",
        )

        expected_features = summary[
            "feature_configurations"
        ][row.feature_configuration]

        check(
            len(expected_features) == row.feature_count,
            f"Feature count: {row.model_id}",
        )

    print("Experimental design checks passed.")


# ============================================================
# 05. VERIFY AND ALIGN VALIDATION PREDICTIONS
# ============================================================

def prepare_validation_predictions(predictions):

    print_section("VERIFYING VALIDATION PREDICTIONS")

    required_columns = {
        "record_id",
        "model_id",
        "actual",
        "predicted_probability",
        "predicted_class_050",
    }

    check(
        required_columns.issubset(predictions.columns),
        "Required prediction columns",
    )

    check(
        not predictions.duplicated(
            ["record_id", "model_id"]
        ).any(),
        "Unique model-record predictions",
    )

    check(
        predictions["record_id"].notna().all(),
        "Valid reservation identifiers",
    )

    check(
        predictions["actual"].isin([0, 1]).all(),
        "Binary actual outcomes",
    )

    probabilities = predictions[
        "predicted_probability"
    ].to_numpy(dtype=float)

    check(
        np.isfinite(probabilities).all(),
        "Finite predicted probabilities",
    )

    check(
        ((probabilities >= 0)
         & (probabilities <= 1)).all(),
        "Probability range",
    )

    expected_classes = (
        probabilities >= THRESHOLD
    ).astype(int)

    check(
        np.array_equal(
            expected_classes,
            predictions[
                "predicted_class_050"
            ].to_numpy(),
        ),
        "Threshold classification consistency",
    )

    check(
        predictions.groupby("record_id")["actual"]
        .nunique()
        .eq(1)
        .all(),
        "Outcome consistency across models",
    )

    check(
        predictions.groupby("model_id")["record_id"]
        .nunique()
        .eq(EXPECTED_VALIDATION_RECORDS)
        .all(),
        "Validation record count per model",
    )

    probability_matrix = predictions.pivot(
        index="record_id",
        columns="model_id",
        values="predicted_probability",
    ).sort_index()

    actual = (
        predictions[
            ["record_id", "actual"]
        ]
        .drop_duplicates()
        .set_index("record_id")
        .reindex(probability_matrix.index)["actual"]
        .astype(int)
    )

    check(
        len(probability_matrix)
        == EXPECTED_VALIDATION_RECORDS,
        "Aligned validation population",
    )

    check(
        not probability_matrix.isna().any().any(),
        "Complete probability matrix",
    )

    check(
        actual.nunique() == 2,
        "Both outcome classes represented",
    )

    print(f"Validation records: {len(actual):,}")
    print(f"Cancelled: {actual.sum():,}")
    print(f"Not cancelled: {(actual == 0).sum():,}")

    print(
        "Cancellation rate: "
        f"{actual.mean():.4%}"
    )

    return actual, probability_matrix


# ============================================================
# 06. PROBABILITY AND CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(actual, probabilities):

    actual = np.asarray(actual, dtype=int)

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predicted = (
        probabilities >= THRESHOLD
    ).astype(int)

    return {
        "brier_score": brier_score_loss(
            actual,
            probabilities,
        ),
        "log_loss": log_loss(
            actual,
            probabilities,
            labels=[0, 1],
        ),
        "roc_auc": roc_auc_score(
            actual,
            probabilities,
        ),
        "average_precision": average_precision_score(
            actual,
            probabilities,
        ),
        "accuracy": accuracy_score(
            actual,
            predicted,
        ),
        "precision": precision_score(
            actual,
            predicted,
            zero_division=0,
        ),
        "recall": recall_score(
            actual,
            predicted,
            zero_division=0,
        ),
        "f1_score": f1_score(
            actual,
            predicted,
            zero_division=0,
        ),
        "mean_predicted_probability": (
            probabilities.mean()
        ),
        "actual_cancellation_rate": actual.mean(),
        "probability_bias": (
            probabilities.mean() - actual.mean()
        ),
    }


# ============================================================
# 07. INDEPENDENT METRIC RECALCULATION
# ============================================================

def verify_validation_metrics(
    comparison,
    actual,
    probability_matrix,
):

    print_section("RECALCULATING VALIDATION METRICS")

    rows = []

    for row in comparison.itertuples(index=False):

        metrics = calculate_metrics(
            actual,
            probability_matrix[row.model_id],
        )

        for metric, calculated_value in metrics.items():

            original_column = f"validation_{metric}"

            if original_column not in comparison.columns:
                continue

            original_value = getattr(
                row,
                original_column,
            )

            difference = abs(
                original_value - calculated_value
            )

            passed = difference <= METRIC_TOLERANCE

            rows.append({
                "model_id": row.model_id,
                "metric": metric,
                "original_value": original_value,
                "recalculated_value": calculated_value,
                "absolute_difference": difference,
                "status": "PASS" if passed else "FAIL",
            })

            check(
                passed,
                f"Metric verification: "
                f"{row.model_id} / {metric}",
                difference,
            )

    verification = pd.DataFrame(rows)

    save_table(
        verification,
        "ml_selection_metric_verification.csv",
    )

    print("All available validation metrics verified.")

    return verification


# ============================================================
# 08. CHRONOLOGICAL ROBUSTNESS ANALYSIS
# ============================================================

def analyse_chronological_robustness(
    winners,
    folds,
):

    print_section("CHRONOLOGICAL ROBUSTNESS ANALYSIS")

    baseline_experiment = winners.loc[
        winners["model"] == "dummy_prior",
        "experiment_id",
    ].iloc[0]

    baseline_folds = (
        folds.loc[
            folds["experiment_id"]
            == baseline_experiment,
            ["fold", "brier_score"],
        ]
        .rename(
            columns={
                "brier_score": "dummy_brier_score"
            }
        )
    )

    fold_rows = []
    summary_rows = []

    for winner in winners.itertuples(index=False):

        model_folds = folds.loc[
            folds["experiment_id"]
            == winner.experiment_id
        ].copy()

        model_folds = model_folds.merge(
            baseline_folds,
            on="fold",
            validate="one_to_one",
        )

        model_folds["brier_difference"] = (
            model_folds["brier_score"]
            - model_folds["dummy_brier_score"]
        )

        model_folds["brier_skill_score"] = (
            1
            - model_folds["brier_score"]
            / model_folds["dummy_brier_score"]
        )

        model_folds["beats_dummy"] = (
            model_folds["brier_difference"] < 0
        )

        model_id = (
            f"{winner.model}__"
            f"{winner.feature_configuration}"
        )

        for row in model_folds.itertuples(index=False):

            fold_rows.append({
                "model_id": model_id,
                "model": winner.model,
                "fold": row.fold,
                "validation_records": (
                    row.validation_records
                ),
                "brier_score": row.brier_score,
                "dummy_brier_score": (
                    row.dummy_brier_score
                ),
                "brier_difference": (
                    row.brier_difference
                ),
                "brier_skill_score": (
                    row.brier_skill_score
                ),
                "roc_auc": row.roc_auc,
                "beats_dummy": row.beats_dummy,
            })

        mean_brier = model_folds[
            "brier_score"
        ].mean()

        mean_dummy = model_folds[
            "dummy_brier_score"
        ].mean()

        weighted_brier = np.average(
            model_folds["brier_score"],
            weights=model_folds["validation_records"],
        )

        weighted_dummy = np.average(
            model_folds["dummy_brier_score"],
            weights=model_folds["validation_records"],
        )

        summary_rows.append({
            "model_id": model_id,
            "model": winner.model,
            "cv_mean_brier_score": mean_brier,
            "cv_dummy_mean_brier_score": mean_dummy,
            "cv_brier_skill_score": (
                1 - mean_brier / mean_dummy
            ),
            "cv_weighted_brier_score": weighted_brier,
            "cv_weighted_dummy_brier": weighted_dummy,
            "cv_weighted_brier_skill_score": (
                1 - weighted_brier / weighted_dummy
            ),
            "cv_mean_roc_auc": (
                model_folds["roc_auc"].mean()
            ),
            "cv_min_roc_auc": (
                model_folds["roc_auc"].min()
            ),
            "cv_max_roc_auc": (
                model_folds["roc_auc"].max()
            ),
            "cv_worst_brier_score": (
                model_folds["brier_score"].max()
            ),
            "folds_beating_dummy": int(
                model_folds["beats_dummy"].sum()
            ),
            "total_folds": len(model_folds),
        })

    fold_analysis = pd.DataFrame(fold_rows)

    robustness = pd.DataFrame(
        summary_rows
    ).sort_values("cv_mean_brier_score")

    save_table(
        fold_analysis,
        "ml_selection_chronological_folds.csv",
    )

    save_table(
        robustness,
        "ml_selection_chronological_robustness.csv",
    )

    print(
        robustness[
            [
                "model",
                "cv_mean_brier_score",
                "cv_brier_skill_score",
                "folds_beating_dummy",
            ]
        ].to_string(index=False)
    )

    return fold_analysis, robustness


# ============================================================
# 09. INDIVIDUAL MODEL COMPARISON
# ============================================================

def compare_individual_models(
    comparison,
    robustness,
    actual,
    probability_matrix,
):

    print_section("INDIVIDUAL MODEL COMPARISON")

    baseline_brier = brier_score_loss(
        actual,
        probability_matrix[BASELINE_ID],
    )

    rows = []

    for row in comparison.itertuples(index=False):

        metrics = calculate_metrics(
            actual,
            probability_matrix[row.model_id],
        )

        robustness_row = robustness.loc[
            robustness["model_id"] == row.model_id
        ].iloc[0]

        skill = (
            1 - metrics["brier_score"] / baseline_brier
        )

        rows.append({
            "model_id": row.model_id,
            "model": row.model,
            "candidate_type": (
                "baseline"
                if row.model == "dummy_prior"
                else "individual"
            ),
            "feature_configuration": (
                row.feature_configuration
            ),
            "feature_count": row.feature_count,
            "validation_brier_score": (
                metrics["brier_score"]
            ),
            "validation_brier_skill_score": skill,
            "validation_log_loss": (
                metrics["log_loss"]
            ),
            "validation_roc_auc": (
                metrics["roc_auc"]
            ),
            "validation_average_precision": (
                metrics["average_precision"]
            ),
            "validation_accuracy": (
                metrics["accuracy"]
            ),
            "validation_precision": (
                metrics["precision"]
            ),
            "validation_recall": metrics["recall"],
            "validation_f1_score": (
                metrics["f1_score"]
            ),
            "validation_probability_bias": (
                metrics["probability_bias"]
            ),
            "cv_mean_brier_score": (
                row.cv_mean_brier_score
            ),
            "cv_brier_skill_score": (
                robustness_row[
                    "cv_brier_skill_score"
                ]
            ),
            "cv_weighted_brier_skill_score": (
                robustness_row[
                    "cv_weighted_brier_skill_score"
                ]
            ),
            "cv_folds_beating_dummy": (
                robustness_row[
                    "folds_beating_dummy"
                ]
            ),
            "roc_auc_generalization_gap": (
                row.roc_auc_generalization_gap
            ),
            "brier_generalization_gap": (
                row.brier_generalization_gap
            ),
            "beats_validation_dummy": (
                metrics["brier_score"] < baseline_brier
            ),
            "beats_chronological_dummy": (
                robustness_row[
                    "cv_brier_skill_score"
                ] > 0
            ),
        })

    results = pd.DataFrame(rows)

    results = results.sort_values(
        [
            "validation_brier_score",
            "validation_log_loss",
            "validation_roc_auc",
        ],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    results["validation_rank"] = (
        np.arange(len(results)) + 1
    )

    save_table(
        results,
        "ml_selection_individual_comparison.csv",
    )

    return results


# ============================================================
# 10. FIXED-WEIGHT PROBABILITY ENSEMBLES
# ============================================================

def evaluate_probability_ensembles(
    actual,
    probability_matrix,
):

    print_section("EXPLORATORY PROBABILITY ENSEMBLES")

    # Ensemble definitions are fixed.
    # No continuous weight optimization is performed.
    #
    # These are exploratory validation experiments.
    # Chronological ensemble performance is unavailable
    # because Stage 07C did not save fold-level
    # individual reservation probabilities.

    family_ids = {
        model_id.split("__", 1)[0]: model_id
        for model_id in probability_matrix.columns
    }

    ensemble_definitions = {
        "ensemble_lr_rf": [
            "logistic_regression",
            "random_forest",
        ],
        "ensemble_hgb_lr": [
            "hist_gradient_boosting",
            "logistic_regression",
        ],
        "ensemble_hgb_rf": [
            "hist_gradient_boosting",
            "random_forest",
        ],
        "ensemble_hgb_xgb": [
            "hist_gradient_boosting",
            "xgboost",
        ],
        "ensemble_hgb_lr_rf": [
            "hist_gradient_boosting",
            "logistic_regression",
            "random_forest",
        ],
        "ensemble_boosting": [
            "hist_gradient_boosting",
            "xgboost",
            "lightgbm",
            "catboost",
        ],
        "ensemble_all_ml": [
            "logistic_regression",
            "random_forest",
            "hist_gradient_boosting",
            "xgboost",
            "lightgbm",
            "catboost",
        ],
    }

    baseline_brier = brier_score_loss(
        actual,
        probability_matrix[BASELINE_ID],
    )

    result_rows = []
    prediction_frames = []
    ensemble_probabilities = {}

    for ensemble_id, families in (
        ensemble_definitions.items()
    ):

        members = [
            family_ids[family]
            for family in families
        ]

        probabilities = (
            probability_matrix[members]
            .mean(axis=1)
        )

        ensemble_probabilities[
            ensemble_id
        ] = probabilities

        metrics = calculate_metrics(
            actual,
            probabilities,
        )

        skill = (
            1 - metrics["brier_score"] / baseline_brier
        )

        result_rows.append({
            "model_id": ensemble_id,
            "candidate_type": "exploratory_ensemble",
            "member_count": len(members),
            "members": json.dumps(members),
            "weights": json.dumps(
                [1 / len(members)] * len(members)
            ),
            "validation_brier_score": (
                metrics["brier_score"]
            ),
            "validation_brier_skill_score": skill,
            "validation_log_loss": (
                metrics["log_loss"]
            ),
            "validation_roc_auc": (
                metrics["roc_auc"]
            ),
            "validation_average_precision": (
                metrics["average_precision"]
            ),
            "validation_accuracy": (
                metrics["accuracy"]
            ),
            "validation_precision": (
                metrics["precision"]
            ),
            "validation_recall": (
                metrics["recall"]
            ),
            "validation_f1_score": (
                metrics["f1_score"]
            ),
            "validation_probability_bias": (
                metrics["probability_bias"]
            ),
            "cv_status": "NOT_AVAILABLE",
            "eligible_for_final_selection": False,
        })

        prediction_frames.append(
            pd.DataFrame({
                "record_id": actual.index,
                "model_id": ensemble_id,
                "actual": actual.to_numpy(),
                "predicted_probability": (
                    probabilities.to_numpy()
                ),
                "predicted_class_050": (
                    probabilities.to_numpy()
                    >= THRESHOLD
                ).astype(int),
            })
        )

        print(
            f"{ensemble_id}: "
            f"Brier={metrics['brier_score']:.6f}, "
            f"AUC={metrics['roc_auc']:.6f}"
        )

    ensemble_results = pd.DataFrame(
        result_rows
    ).sort_values(
        [
            "validation_brier_score",
            "validation_log_loss",
        ]
    ).reset_index(drop=True)

    ensemble_predictions = pd.concat(
        prediction_frames,
        ignore_index=True,
    )

    save_table(
        ensemble_results,
        "ml_selection_ensemble_comparison.csv",
    )

    save_table(
        ensemble_predictions,
        "ml_selection_ensemble_predictions.csv",
    )

    return ensemble_results, ensemble_probabilities


# ============================================================
# 11. MODEL PROBABILITY DIVERSITY
# ============================================================

def analyse_probability_diversity(
    probability_matrix,
):

    print_section("MODEL PROBABILITY DIVERSITY")

    individual = probability_matrix.drop(
        columns=[BASELINE_ID]
    )

    correlation = individual.corr()

    save_table(
        correlation.reset_index(),
        "ml_selection_probability_correlation.csv",
    )

    rows = []

    for first, second in itertools.combinations(
        individual.columns,
        2,
    ):

        first_p = individual[first].to_numpy()
        second_p = individual[second].to_numpy()

        rows.append({
            "model_1": first,
            "model_2": second,
            "probability_correlation": (
                correlation.loc[first, second]
            ),
            "mean_absolute_probability_difference": (
                np.abs(first_p - second_p).mean()
            ),
            "classification_disagreement_rate": (
                (
                    (first_p >= THRESHOLD)
                    != (second_p >= THRESHOLD)
                ).mean()
            ),
        })

    diversity = pd.DataFrame(rows)

    save_table(
        diversity,
        "ml_selection_probability_diversity.csv",
    )

    return correlation


# ============================================================
# 12. FINAL DEVELOPMENT MODEL SELECTION
# ============================================================

def select_development_model(
    individual_results,
    ensemble_results,
    comparison,
    summary,
):

    print_section("FINAL DEVELOPMENT MODEL SELECTION")

    # Selection policy:
    #
    # 1. Individual predictive models must improve
    #    upon the separate validation dummy baseline.
    #
    # 2. Rank eligible models by validation Brier.
    #
    # 3. Use log loss and ROC-AUC as tie-breakers.
    #
    # 4. Retain chronological CV limitations explicitly.
    #
    # 5. Do not automatically select exploratory
    #    ensembles without chronological CV evidence.
    #
    # 6. If no predictive model beats the validation
    #    baseline, retain the dummy model.

    eligible = individual_results.loc[
        (
            individual_results["candidate_type"]
            == "individual"
        )
        & individual_results[
            "beats_validation_dummy"
        ]
    ].copy()

    if eligible.empty:

        selected = individual_results.loc[
            individual_results["model_id"]
            == BASELINE_ID
        ].iloc[0]

        selection_reason = (
            "No individual predictive model improved "
            "upon the validation dummy baseline."
        )

    else:

        eligible = eligible.sort_values(
            [
                "validation_brier_score",
                "validation_log_loss",
                "validation_roc_auc",
            ],
            ascending=[True, True, False],
        )

        selected = eligible.iloc[0]

        selection_reason = (
            "Lowest separate validation Brier score "
            "among eligible individual predictive "
            "models. Log loss and ROC-AUC are "
            "secondary selection criteria."
        )

    selected_id = selected["model_id"]

    selected_original = comparison.loc[
        comparison["model_id"] == selected_id
    ].iloc[0]

    selected_feature_configuration = selected[
        "feature_configuration"
    ]

    model_path = (
        TUNED_MODELS / f"{selected_id}.joblib"
    )

    best_ensemble = ensemble_results.iloc[0]

    chronological_warning = bool(
        selected["cv_brier_skill_score"] <= 0
    )

    if chronological_warning:

        print(
            "\n[WARNING] Selected model did not beat "
            "the dummy baseline on mean chronological "
            "cross-validation Brier score."
        )

        print(
            "[WARNING] Temporal robustness remains "
            "unconfirmed."
        )

    decision_rows = []

    for row in individual_results.itertuples(
        index=False
    ):

        is_selected = row.model_id == selected_id

        if is_selected:
            reason = selection_reason

        elif row.candidate_type == "baseline":
            reason = "Retained as reference baseline."

        elif not row.beats_validation_dummy:
            reason = (
                "Did not outperform validation baseline."
            )

        else:
            reason = (
                "Higher validation Brier score or "
                "weaker secondary selection metrics."
            )

        decision_rows.append({
            "model_id": row.model_id,
            "candidate_type": row.candidate_type,
            "validation_brier_score": (
                row.validation_brier_score
            ),
            "validation_roc_auc": (
                row.validation_roc_auc
            ),
            "cv_mean_brier_score": (
                row.cv_mean_brier_score
            ),
            "selected": is_selected,
            "decision_reason": reason,
        })

    for row in ensemble_results.itertuples(
        index=False
    ):

        decision_rows.append({
            "model_id": row.model_id,
            "candidate_type": (
                "exploratory_ensemble"
            ),
            "validation_brier_score": (
                row.validation_brier_score
            ),
            "validation_roc_auc": (
                row.validation_roc_auc
            ),
            "cv_mean_brier_score": np.nan,
            "selected": False,
            "decision_reason": (
                "Exploratory only: chronological "
                "ensemble CV probabilities unavailable."
            ),
        })

    decisions = pd.DataFrame(decision_rows)

    save_table(
        decisions,
        "ml_selection_decision_audit.csv",
    )

    configuration = {
        "stage": "07D",
        "status": "DEVELOPMENT_MODEL_SELECTED",
        "random_seed": RANDOM_SEED,
        "selected_model_id": selected_id,
        "model_family": selected["model"],
        "model_path": model_path.relative_to(
            ROOT
        ).as_posix(),
        "model_sha256": sha256_file(model_path),
        "feature_configuration": (
            selected_feature_configuration
        ),
        "feature_columns": summary[
            "feature_configurations"
        ][selected_feature_configuration],
        "feature_count": int(
            selected["feature_count"]
        ),
        "hyperparameters": json.loads(
            selected_original["parameters"]
        ),
        "target": "is_canceled",
        "positive_class": 1,
        "probability_meaning": (
            "Estimated cancellation probability "
            "at the simulated booking decision."
        ),
        "classification_threshold": THRESHOLD,
        "selection_metric": (
            "separate_validation_brier_score"
        ),
        "selection_reason": selection_reason,
        "training_records": (
            EXPECTED_TRAIN_RECORDS
        ),
        "validation_records": (
            EXPECTED_VALIDATION_RECORDS
        ),
        "validation_metrics": {
            "brier_score": selected[
                "validation_brier_score"
            ],
            "brier_skill_score": selected[
                "validation_brier_skill_score"
            ],
            "roc_auc": selected[
                "validation_roc_auc"
            ],
            "log_loss": selected[
                "validation_log_loss"
            ],
            "average_precision": selected[
                "validation_average_precision"
            ],
            "accuracy": selected[
                "validation_accuracy"
            ],
            "precision": selected[
                "validation_precision"
            ],
            "recall": selected[
                "validation_recall"
            ],
            "f1_score": selected[
                "validation_f1_score"
            ],
        },
        "chronological_cv": {
            "mean_brier_score": selected[
                "cv_mean_brier_score"
            ],
            "brier_skill_score": selected[
                "cv_brier_skill_score"
            ],
            "weighted_brier_skill_score": selected[
                "cv_weighted_brier_skill_score"
            ],
            "folds_beating_dummy": int(
                selected["cv_folds_beating_dummy"]
            ),
            "total_folds": EXPECTED_FOLDS,
            "maturity_gap_days": (
                EXPECTED_MATURITY_GAP
            ),
            "robustness_warning": (
                chronological_warning
            ),
        },
        "generalization": {
            "roc_auc_gap": selected[
                "roc_auc_generalization_gap"
            ],
            "brier_gap": selected[
                "brier_generalization_gap"
            ],
        },
        "exploratory_ensemble": {
            "best_ensemble_id": best_ensemble[
                "model_id"
            ],
            "validation_brier_score": best_ensemble[
                "validation_brier_score"
            ],
            "validation_roc_auc": best_ensemble[
                "validation_roc_auc"
            ],
            "chronological_cv_available": False,
            "eligible_for_selection": False,
        },
        "calibration_loaded": False,
        "test_loaded": False,
        "probability_calibrated": False,
        "final_test_evaluation_completed": False,
        "ready_for_operational_use": False,
        "next_stage": (
            "08 - Probability calibration and "
            "final test evaluation"
        ),
        "limitations": [
            "Development validation results are "
            "not independent final test results.",

            "The validation dataset has been reused "
            "during development diagnostics and "
            "model selection.",

            "Chronological probability performance "
            "may be weaker than separate validation "
            "performance.",

            "Exploratory ensembles do not have "
            "chronological out-of-fold evaluation.",

            "Cancellation probabilities require "
            "calibration assessment.",

            "Booking dates are reconstructed from "
            "arrival dates and lead times.",

            "Historical feature availability at "
            "booking creation cannot be fully verified.",

            "The operational population is restricted "
            "to City Hotel room types A, D and F, "
            "lead time up to 60 days and stays up "
            "to 14 nights.",

            "Booking-time cancellation probabilities "
            "are not automatically conditional "
            "probabilities for already-active bookings.",
        ],
    }

    save_json(
        configuration,
        SELECTED_MODELS / "selected_model_config.json",
    )

    print(f"\nSelected model: {selected_id}")

    print(
        "Validation Brier: "
        f"{selected['validation_brier_score']:.6f}"
    )

    print(
        "Validation ROC-AUC: "
        f"{selected['validation_roc_auc']:.6f}"
    )

    print(
        "Validation Brier skill: "
        f"{selected['validation_brier_skill_score']:.4%}"
    )

    print(
        "Chronological CV Brier: "
        f"{selected['cv_mean_brier_score']:.6f}"
    )

    return selected, configuration


# ============================================================
# 13. SAVE SELECTED VALIDATION PREDICTIONS
# ============================================================

def save_selected_predictions(
    selected,
    actual,
    probability_matrix,
):

    selected_id = selected["model_id"]

    probabilities = probability_matrix[
        selected_id
    ].to_numpy()

    output = pd.DataFrame({
        "record_id": actual.index,
        "model_id": selected_id,
        "actual": actual.to_numpy(),
        "cancellation_probability": probabilities,
        "show_probability": 1 - probabilities,
        "predicted_class_050": (
            probabilities >= THRESHOLD
        ).astype(int),
    })

    check(
        np.allclose(
            output["cancellation_probability"]
            + output["show_probability"],
            1.0,
        ),
        "Cancellation and show probability consistency",
    )

    save_table(
        output,
        "ml_selection_selected_validation_predictions.csv",
    )


# ============================================================
# 14. VISUALIZATION
# ============================================================

def create_visualizations(
    individual_results,
    ensemble_results,
    fold_analysis,
    correlation,
    selected,
    actual,
    probability_matrix,
):

    print_section("GENERATING SELECTION FIGURES")

    selected_id = selected["model_id"]

    # --------------------------------------------------------
    # Figure 01: Individual validation Brier scores
    # --------------------------------------------------------

    plot_data = individual_results.sort_values(
        "validation_brier_score",
        ascending=False,
    )

    colors = [
        "seagreen" if model_id == selected_id
        else "gray" if model_id == BASELINE_ID
        else "steelblue"
        for model_id in plot_data["model_id"]
    ]

    plt.figure(figsize=(11, 6))

    plt.barh(
        plot_data["model"],
        plot_data["validation_brier_score"],
        color=colors,
    )

    plt.xlabel("Validation Brier score (lower is better)")
    plt.title("Development Model Probability Comparison")
    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "ml_selection_01_individual_brier.png"
    )

    # --------------------------------------------------------
    # Figure 02: Validation versus chronological CV
    # --------------------------------------------------------

    plot_data = individual_results.sort_values(
        "validation_brier_score"
    )

    positions = np.arange(len(plot_data))

    plt.figure(figsize=(12, 7))

    plt.barh(
        positions - 0.18,
        plot_data["validation_brier_score"],
        height=0.36,
        label="Separate validation",
        color="steelblue",
    )

    plt.barh(
        positions + 0.18,
        plot_data["cv_mean_brier_score"],
        height=0.36,
        label="Mean chronological CV",
        color="darkorange",
    )

    plt.yticks(
        positions,
        plot_data["model"],
    )

    plt.xlabel("Brier score (lower is better)")

    plt.title(
        "Separate Validation and Chronological "
        "Performance"
    )

    plt.legend()
    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "ml_selection_02_temporal_comparison.png"
    )

    # --------------------------------------------------------
    # Figure 03: Chronological Brier skill scores
    # --------------------------------------------------------

    plt.figure(figsize=(12, 7))

    for model, group in fold_analysis.groupby("model"):

        if model == "dummy_prior":
            continue

        group = group.sort_values("fold")

        plt.plot(
            group["fold"],
            group["brier_skill_score"],
            marker="o",
            label=model,
        )

    plt.axhline(
        0,
        color="black",
        linestyle="--",
        label="Dummy baseline",
    )

    plt.xticks(range(1, 6))
    plt.xlabel("Chronological fold")
    plt.ylabel("Brier skill score")

    plt.title(
        "Temporal Robustness Relative to "
        "Dummy Baseline"
    )

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)

    save_figure(
        "ml_selection_03_fold_robustness.png"
    )

    # --------------------------------------------------------
    # Figure 04: Exploratory ensemble comparison
    # --------------------------------------------------------

    plot_data = ensemble_results.sort_values(
        "validation_brier_score",
        ascending=False,
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        plot_data["model_id"],
        plot_data["validation_brier_score"],
        color="mediumpurple",
    )

    plt.axvline(
        selected["validation_brier_score"],
        color="seagreen",
        linestyle="--",
        label="Selected individual model",
    )

    plt.xlabel("Validation Brier score")

    plt.title(
        "Exploratory Fixed-Weight Ensemble Comparison"
    )

    plt.legend()
    plt.grid(axis="x", alpha=0.2)

    save_figure(
        "ml_selection_04_ensemble_comparison.png"
    )

    # --------------------------------------------------------
    # Figure 05: Probability correlation
    # --------------------------------------------------------

    labels = [
        name.split("__", 1)[0]
        for name in correlation.columns
    ]

    plt.figure(figsize=(10, 8))

    matrix = correlation.to_numpy()

    image = plt.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
    )

    plt.colorbar(
        image,
        label="Pearson correlation",
    )

    plt.xticks(
        range(len(labels)),
        labels,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        range(len(labels)),
        labels,
    )

    for i in range(len(labels)):
        for j in range(len(labels)):

            value = matrix[i, j]

            plt.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(value) > 0.65
                    else "black"
                ),
            )

    plt.title("Individual Model Probability Correlation")

    save_figure(
        "ml_selection_05_probability_correlation.png"
    )

    # --------------------------------------------------------
    # Figure 06: Selected probability distribution
    # --------------------------------------------------------

    probabilities = probability_matrix[
        selected_id
    ].to_numpy()

    labels = actual.to_numpy()

    bins = np.linspace(0, 1, 21)

    plt.figure(figsize=(10, 6))

    plt.hist(
        probabilities[labels == 0],
        bins=bins,
        alpha=0.6,
        density=True,
        color="steelblue",
        label="Not cancelled",
    )

    plt.hist(
        probabilities[labels == 1],
        bins=bins,
        alpha=0.6,
        density=True,
        color="darkorange",
        label="Cancelled",
    )

    plt.axvline(
        THRESHOLD,
        linestyle="--",
        color="black",
        label="Classification threshold",
    )

    plt.xlabel("Predicted cancellation probability")
    plt.ylabel("Density")

    plt.title(
        "Selected Development Model: "
        "Probability Distribution"
    )

    plt.legend()
    plt.grid(alpha=0.2)

    save_figure(
        "ml_selection_06_selected_distribution.png"
    )


# ============================================================
# 15. INPUT INTEGRITY VERIFICATION
# ============================================================

def verify_input_integrity(input_hashes):

    print_section("VERIFYING INPUT INTEGRITY")

    rows = []

    for name, path in INPUT_FILES.items():

        original_hash = input_hashes[name]
        final_hash = sha256_file(path)

        unchanged = original_hash == final_hash

        rows.append({
            "input": name,
            "path": path.relative_to(ROOT).as_posix(),
            "sha256_before": original_hash,
            "sha256_after": final_hash,
            "status": "PASS" if unchanged else "FAIL",
        })

        check(
            unchanged,
            f"Source file unchanged: {name}",
        )

    save_table(
        pd.DataFrame(rows),
        "ml_selection_input_integrity.csv",
    )


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    VALIDATION_CHECKS.clear()

    print_section(
        "CM4607 - STAGE 07D "
        "FINAL DEVELOPMENT MODEL SELECTION"
    )

    print(f"Project root: {ROOT}")

    print(
        "Only existing development-stage outputs "
        "will be accessed."
    )

    try:

        summary, datasets, input_hashes = (
            load_stage07c_outputs()
        )

        validate_experimental_design(
            summary,
            datasets,
        )

        actual, probability_matrix = (
            prepare_validation_predictions(
                datasets["predictions"]
            )
        )

        verify_validation_metrics(
            datasets["comparison"],
            actual,
            probability_matrix,
        )

        fold_analysis, robustness = (
            analyse_chronological_robustness(
                datasets["family_winners"],
                datasets["fold_results"],
            )
        )

        individual_results = (
            compare_individual_models(
                datasets["comparison"],
                robustness,
                actual,
                probability_matrix,
            )
        )

        ensemble_results, ensemble_probabilities = (
            evaluate_probability_ensembles(
                actual,
                probability_matrix,
            )
        )

        correlation = analyse_probability_diversity(
            probability_matrix
        )

        selected, configuration = (
            select_development_model(
                individual_results,
                ensemble_results,
                datasets["comparison"],
                summary,
            )
        )

        save_selected_predictions(
            selected,
            actual,
            probability_matrix,
        )

        create_visualizations(
            individual_results,
            ensemble_results,
            fold_analysis,
            correlation,
            selected,
            actual,
            probability_matrix,
        )

        verify_input_integrity(input_hashes)

        print_section("FINAL INDIVIDUAL MODEL RESULTS")

        print(
            individual_results[
                [
                    "model",
                    "validation_brier_score",
                    "validation_roc_auc",
                    "validation_brier_skill_score",
                    "cv_mean_brier_score",
                    "cv_brier_skill_score",
                    "roc_auc_generalization_gap",
                ]
            ].to_string(index=False)
        )

        print_section("EXPLORATORY ENSEMBLE RESULTS")

        print(
            ensemble_results[
                [
                    "model_id",
                    "validation_brier_score",
                    "validation_roc_auc",
                    "validation_brier_skill_score",
                ]
            ].to_string(index=False)
        )

        print_section("FINAL SELECTION SUMMARY")

        print(
            "Selected model: "
            f"{configuration['selected_model_id']}"
        )

        print(
            "Feature configuration: "
            f"{configuration['feature_configuration']}"
        )

        print(
            "Feature count: "
            f"{configuration['feature_count']}"
        )

        print(
            "Hyperparameters: "
            f"{configuration['hyperparameters']}"
        )

        print(
            "Chronological robustness warning: "
            f"{configuration['chronological_cv']['robustness_warning']}"
        )

        print(
            "Best exploratory ensemble: "
            f"{ensemble_results.iloc[0]['model_id']}"
        )

        print(
            "Validation checks passed: "
            f"{len(VALIDATION_CHECKS)}"
        )

        print("Calibration dataset not loaded.")
        print("Test dataset not loaded.")
        print("Stage 07C inputs unchanged.")
        print("No model retraining performed.")
        print("No ensemble weights optimized.")
        print("Selected model is not yet calibrated.")

        print_section(
            "STAGE 07D IMPLEMENTATION COMPLETE"
        )

        print(
            "Development model selected. "
            "Proceed to Stage 08 after reviewing results."
        )

    finally:

        save_table(
            pd.DataFrame(VALIDATION_CHECKS),
            "ml_selection_validation_checks.csv",
        )


if __name__ == "__main__":
    main()
