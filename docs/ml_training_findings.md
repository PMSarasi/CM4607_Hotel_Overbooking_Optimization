# Stage 07 — Machine Learning Development and Findings

## 1. Project Information

- **Module:** CM4607 — Computational Intelligence
- **Project:** Risk-Aware Multi-Period Hotel Overbooking Optimization Using Machine Learning and Genetic Algorithms
- **Stage:** 07 — Machine Learning Development
- **Development date:** 23 December 2026
- **Status:** Technical implementation and verification completed

## 2. Purpose

The purpose of this stage was to develop a reliable machine learning component for estimating individual hotel reservation cancellation probabilities.

These probabilities will subsequently support stochastic scenario generation and risk-aware Genetic Algorithm optimization.

The primary objective was not simply to maximize classification accuracy. The model must provide meaningful cancellation probability estimates that can support operational decision-making under uncertainty.

The development process therefore considered predictive discrimination, probability accuracy, temporal generalization, methodological integrity and reproducibility.

## 3. Development Structure

Machine learning development was divided into seven substages.

| Substage | Description | Status |
|---|---|---|
| 07A | Initial machine learning training | Completed |
| 07B | Model diagnostics | Completed |
| 07C | Hyperparameter tuning | Completed |
| 07D | Development model selection | Completed |
| 07E | Temporal robustness and training population recovery | Completed |
| 07F | Final methodological audit | Completed |
| 07G | Final model verification | Completed |

This iterative development structure allowed initial weaknesses to be investigated systematically before selecting the provisional final model.

## 4. Machine Learning Environment

The implementation was developed using Python 3.11.5 within an isolated virtual environment.

| Library | Version |
|---|---|
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| SciPy | 1.17.1 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| LightGBM | 4.7.0 |
| CatBoost | 1.2.10 |
| Joblib | 1.6.0 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| DEAP | 1.4.4 |
| Pytest | 9.2.0 |

All 12 required libraries imported successfully.

The Python dependency verification command reported no broken requirements.

## 5. Prediction Problem

### 5.1 Target Variable

The binary prediction target is `is_canceled`.

- 0 represents a non-cancelled reservation.
- 1 represents a cancelled reservation, including recorded no-shows.

The machine learning component estimates:

- Cancellation probability: P(cancellation)
- Show-up probability: 1 − P(cancellation)

These probabilities will be used to simulate uncertain future room demand.

### 5.2 Operational Population

The primary operational population consists of City Hotel reservations satisfying the following conditions:

- Reserved room type A, D or F.
- Maximum booking lead time of 60 days.
- Positive stay duration.
- Maximum stay duration of 14 nights.
- Valid reservation chronology.
- Valid operational eligibility requirements established during preprocessing.

These restrictions define the experimental operating scope rather than universal hotel industry conditions.

### 5.3 Feature Governance

Predictors were selected using the feature governance established during Stage 06.

Direct cancellation outcomes, reservation status, outcome dates and other identified potentially leakage-prone variables were excluded from the predictive feature matrix.

Historical ADR was retained separately for operational revenue modelling rather than used as a cancellation predictor.

All fitted statistical transformations must be learned exclusively from the appropriate training population.

The final Stage 07E configuration contains 16 input predictors. The exact predictor definitions and transformations are preserved in the implementation and selected model configuration.

## 6. Original Chronological Dataset Partitions

The original Stage 06 fixed-gap partitions were retained as the experimental reference.

| Partition | Reservations | Cancelled | Non-cancelled | Cancellation rate |
|---|---:|---:|---:|---:|
| Training | 12,594 | 3,254 | 9,340 | 25.84% |
| Validation | 1,823 | 527 | 1,296 | 28.91% |
| Calibration | 2,254 | 889 | 1,365 | 39.44% |
| Reserved test | 4,564 | 1,255 | 3,309 | 27.50% |

Chronological partitioning was used instead of random splitting to better represent future prediction conditions.

The calibration and reserved test partitions were not used for Stage 07 model fitting or model selection.

Earlier exploratory dataset analysis means that the reserved test population should not be described as completely unseen throughout the entire project.

## 7. Stage 07A — Initial Machine Learning Training

### 7.1 Objective

The initial training stage established reference performance across alternative machine learning algorithms and feature configurations.

### 7.2 Candidate Algorithms

The initial comparison considered:

- Historical probability baseline
- Logistic Regression
- Random Forest
- Histogram Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

Alternative compact and engineered feature configurations were evaluated.

A total of 14 initial candidate metric sets were subsequently reproduced during diagnostic verification.

### 7.3 Evaluation Criteria

The evaluation considered:

- Brier score
- Log loss
- ROC-AUC
- Precision
- Recall
- F1-score
- Classification accuracy
- Generalization differences
- Training runtime

Probability-oriented metrics were prioritized because the downstream optimization system requires estimated cancellation probabilities rather than only binary classifications.

### 7.4 Initial Findings

The initial experiments demonstrated that more complex machine learning algorithms did not automatically provide better temporal generalization.

The engineered Logistic Regression configuration was identified as the strongest initial model under the initial selection procedure.

However, the initial results revealed weak cancellation recall at the conventional classification threshold of 0.50 and limited predictive discrimination.

These findings motivated further diagnostic investigation.

## 8. Stage 07B — Model Diagnostics

### 8.1 Diagnostic Objectives

The diagnostic stage investigated:

- Metric reproducibility
- Training and validation generalization differences
- Classification threshold sensitivity
- Predicted probability distributions
- Probability reliability
- Numerical feature drift
- Categorical feature drift
- Temporal cancellation variation
- Subgroup performance
- Chronological fold feasibility

All 14 initial validation metric sets were successfully reproduced.

The diagnostic stage generated 13 CSV tables and four figures.

### 8.2 Classification Threshold Sensitivity

The initial engineered Logistic Regression model produced the following validation results.

| Threshold | Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|---:|
| 0.20 | 0.447614 | 0.337618 | 0.946869 | 0.497756 |
| 0.25 | 0.509600 | 0.359387 | 0.889943 | 0.512009 |
| 0.30 | 0.558969 | 0.360524 | 0.679317 | 0.471053 |
| 0.40 | 0.701591 | 0.464435 | 0.210626 | 0.289817 |
| 0.45 | 0.734504 | 0.772152 | 0.115750 | 0.201320 |
| 0.50 | 0.716402 | 0.857143 | 0.022770 | 0.044362 |

At a threshold of 0.50, the model detected only approximately 2.28% of actual cancellations.

A threshold of 0.25 provided a substantially higher F1-score and recall among the examined thresholds, but reduced classification accuracy.

This demonstrates that classification accuracy alone is insufficient for evaluating cancellation prediction.

Threshold sensitivity was retained as diagnostic evidence. The Genetic Algorithm will consume cancellation probabilities rather than threshold-based cancellation labels.

### 8.3 Numerical Feature Drift

Important numerical distribution differences included:

| Feature | Standardized mean difference | KS statistic |
|---|---:|---:|
| Lead time | 0.240368 | 0.126201 |
| Adults | 0.335240 | 0.131399 |
| Total guests | 0.380203 | 0.135592 |
| Arrival month sine | −0.819890 | 0.412657 |
| Arrival month cosine | −1.882348 | 0.699854 |

The arrival-month features demonstrated particularly substantial differences between the training and validation populations.

These differences are consistent with chronological seasonality and population composition changes.

They should not automatically be interpreted as preprocessing errors.

### 8.4 Categorical Feature Drift

| Feature | Total variation distance |
|---|---:|
| Reserved room type | 0.115770 |
| Meal | 0.103426 |
| Market segment | 0.247073 |
| Distribution channel | 0.049808 |
| Customer type | 0.288291 |

Market segment and customer type demonstrated substantial distribution changes.

No unseen validation category records were reported for the examined categorical predictors.

### 8.5 Chronological Fold Feasibility

Five chronological development folds were identified as feasible.

| Fold | Validation start | Training records | Validation records |
|---|---|---:|---:|
| 1 | 2015-11-01 | 1,753 | 919 |
| 2 | 2015-12-01 | 3,576 | 728 |
| 3 | 2016-01-01 | 4,826 | 1,584 |
| 4 | 2016-02-01 | 5,834 | 1,954 |
| 5 | 2016-03-01 | 6,624 | 1,335 |

The folds provided the foundation for chronological hyperparameter evaluation and temporal robustness experiments.

## 9. Stage 07C — Hyperparameter Tuning

### 9.1 Objective

Hyperparameter tuning was conducted to improve probability prediction and temporal generalization without using the calibration or reserved test partitions.

### 9.2 Methodological Approach

The tuning procedure considered alternative model complexity settings and feature configurations.

Chronological development folds were used to evaluate candidate configurations under changing historical conditions.

Model complexity was controlled to reduce unnecessary overfitting.

### 9.3 Findings

The tuning experiments provided evidence that model complexity alone was insufficient to overcome temporal distribution differences.

Probability-based evaluation remained more relevant to the intended optimization application than maximizing classification accuracy.

The resulting candidate configurations were carried forward into development model selection.

Detailed candidate parameters and experimental results are preserved in the Stage 07C implementation and generated result files.

## 10. Stage 07D — Development Model Selection

### 10.1 Objective

The purpose of this stage was to compare promising development configurations and identify suitable probability prediction candidates.

### 10.2 Candidate Selection

The subsequent development process retained three principal machine learning families:

- Logistic Regression
- Random Forest
- Histogram Gradient Boosting

Historical cancellation probability baselines were retained to establish whether machine learning provided useful additional predictive information.

Alternative probability combination and shrinkage configurations were investigated during the development process.

### 10.3 Findings

The results demonstrated the importance of evaluating candidate models across multiple chronological periods rather than selecting a model solely from a single validation result.

The selected development candidates were subsequently evaluated using alternative training maturity rules.

## 11. Stage 07E — Temporal Robustness and Training Population Recovery

### 11.1 Motivation

The original Stage 06 fixed-gap approach was deliberately conservative.

It excluded reservations near chronological partition boundaries to ensure that training outcomes were available before subsequent evaluation periods.

Although methodologically defensible, this approach excluded a substantial number of potentially usable historical reservations.

An alternative planned-departure maturity rule was therefore investigated.

### 11.2 Planned-Departure Maturity Rule

A reservation was considered eligible for the relevant training population when its reconstructed planned departure date occurred before the corresponding evaluation cutoff, subject to the existing operational eligibility and coverage restrictions.

The eligibility rule was based on reconstructed booking and planned stay information rather than the actual cancellation outcome.

Actual outcome dates were used subsequently to verify temporal availability.

The original fixed-gap approach was retained as an experimental comparison.

### 11.3 Training Population Recovery

| Evaluation period | Fixed-gap population | Planned-departure population | Additional records |
|---|---:|---:|---:|
| Fold 1 | 1,753 | 4,639 | 2,886 |
| Fold 2 | 3,576 | 5,423 | 1,847 |
| Fold 3 | 4,826 | 6,314 | 1,488 |
| Fold 4 | 5,834 | 7,330 | 1,496 |
| Fold 5 | 6,624 | 8,829 | 2,205 |
| Separate validation training | 12,594 | 14,803 | 2,209 |

The final development training population increased by 2,209 reservations, representing a 17.54% increase.

### 11.4 Final Training Population Comparison

| Measurement | Fixed-gap | Planned departure |
|---|---:|---:|
| Reservations | 12,594 | 14,803 |
| Cancelled | 3,254 | 3,783 |
| Non-cancelled | 9,340 | 11,020 |
| Cancellation rate | 25.84% | 25.56% |
| Mean lead time | 21.73 days | 20.71 days |
| Median lead time | 17 days | 16 days |
| Mean stay duration | 2.70 nights | 2.62 nights |
| Latest estimated booking | 2016-04-17 | 2016-06-28 |
| Latest recorded outcome | 2016-06-17 | 2016-06-30 |

The separate validation period begins on 1 July 2016.

All included training outcomes were verified as available before this cutoff.

The overall cancellation rate changed by approximately 0.28 percentage points.

Similar overall cancellation rates do not independently prove the absence of selection bias. Population composition and temporal differences must also be considered.

### 11.5 Room-Type Population Recovery

| Room type | Fixed-gap | Planned departure | Additional records |
|---|---:|---:|---:|
| A | 10,508 | 12,118 | 1,610 |
| D | 1,761 | 2,285 | 524 |
| F | 325 | 400 | 75 |
| Total | 12,594 | 14,803 | 2,209 |

All three operational room types benefited from the alternative maturity rule.

Room type F remains relatively underrepresented. Consequently, a shared cancellation prediction model is retained instead of fitting separate room-specific models.

### 11.6 Probability Shrinkage

Alternative probability shrinkage configurations were evaluated using:

p_final = alpha × p_model + (1 − alpha) × p_prior

Where:

- p_model is the machine learning cancellation probability.
- p_prior is the applicable historical cancellation probability.
- alpha controls the contribution of the machine learning prediction.

The examined machine learning weights were:

- 0.25
- 0.50
- 0.75
- 1.00

An alpha value of 1.00 represents the original machine learning probability without historical-prior shrinkage.

### 11.7 Candidate Evaluation Structure

The temporal robustness experiment evaluated 28 candidate configurations.

The evaluation structure consisted of:

- Two alternative training maturity methods.
- Two historical probability baselines per maturity method.
- Three machine learning families.
- Four shrinkage weights per machine learning family.

This produced:

- 140 chronological candidate evaluations.
- 28 separate validation candidate evaluations.
- 168 total candidate evaluation sets.
- 51,044 separate validation prediction records.

### 11.8 Chronological Model Performance

The following table summarizes important sample-weighted chronological Brier scores.

| Candidate | Brier score |
|---|---:|
| Planned-departure Random Forest | 0.190713 |
| Planned-departure Histogram Gradient Boosting | 0.194148 |
| Planned-departure Logistic Regression | 0.199791 |
| Selected historical probability baseline | 0.202660 |
| Original fixed-gap Random Forest, unshrunk | 0.207887 |

Lower Brier scores indicate better probability prediction.

The selected Random Forest achieved approximately 5.89% relative Brier score improvement over the selected historical baseline.

It also achieved approximately 8.26% relative Brier score reduction compared with the unshrunk fixed-gap Random Forest configuration.

The results support the use of the alternative training maturity approach for the selected model.

### 11.9 Separate Validation Performance

| Candidate | Validation Brier score |
|---|---:|
| Histogram Gradient Boosting | 0.189535 |
| Random Forest | 0.191550 |
| Logistic Regression | 0.194973 |
| Historical probability baseline | 0.206457 |

All three shortlisted machine learning candidates achieved lower Brier scores than the historical probability baseline on the separate validation population.

Histogram Gradient Boosting achieved the lowest separate validation Brier score among the shortlisted candidates.

However, Random Forest was retained as the provisional primary model because it performed best under the established chronological selection procedure.

The model selection rule was not changed retrospectively to favor a different candidate based on one evaluation period.

## 12. Temporal Performance Limitations

### 12.1 Monthly Cancellation Variation

The recovered training population demonstrated substantial variation in monthly cancellation rates.

The observed monthly cancellation rates ranged from approximately 13.19% to 37.21%.

This variation may reflect seasonality, customer composition, market conditions and the effect of temporal eligibility restrictions.

Monthly differences cannot be attributed exclusively to changes in customer behaviour.

### 12.2 Fold 4 Underperformance

The selected Random Forest outperformed the historical probability baseline in four of five chronological folds.

Its approximate Brier skill scores were:

| Fold | Brier skill |
|---|---:|
| 1 | 22.68% |
| 2 | 2.70% |
| 3 | 4.07% |
| 4 | −2.49% |
| 5 | 7.46% |

Fold 4 demonstrated a meaningful performance limitation.

| Measurement | Result |
|---|---:|
| Evaluation reservations | 1,954 |
| Observed cancellation rate | 28.40% |
| Mean Random Forest cancellation probability | 19.72% |
| Probability underestimation | Approximately 8.69 percentage points |
| Random Forest Brier score | 0.209770 |
| Historical baseline Brier score | 0.204667 |
| Random Forest ROC-AUC | 0.582082 |

All three shortlisted machine learning candidates performed worse than the historical baseline during this fold.

The verification process did not identify a corresponding implementation inconsistency.

The result is retained as evidence of temporal generalization limitations.

Fold 4 was not removed, and further tuning was not performed specifically to eliminate its underperformance.

## 13. Stage 07F — Final Methodological Audit

### 13.1 Audit Objectives

The final methodological audit examined:

- Training population recovery.
- Feature integrity.
- Training outcome availability.
- Source dataset integrity.
- Monthly cancellation distributions.
- Population composition.
- Model artifact inventory.
- Temporal robustness output inventory.

### 13.2 Audit Results

All 25 implemented audit checks passed.

The audit confirmed the recovered training population of 14,803 reservations.

A minor output inventory issue was identified because the original file discovery condition did not include the actual `ml_robust_` output prefix.

The discovery condition was corrected to include the relevant robustness and model selection prefixes.

The corrected audit identified 29 relevant temporal and model selection output files.

The inventory correction did not require model retraining or changes to predictive results.

## 14. Stage 07G — Final Model Verification

### 14.1 Verification Objectives

The final verification implementation examined:

- Feature reconstruction.
- Unique reservation identifiers.
- Training and validation feature alignment.
- Reconstructed reservation dates.
- Outcome chronology.
- Training population eligibility.
- Temporal maturity subsets.
- Candidate prediction integrity.
- Evaluation metric reproduction.
- Frozen model selection.
- Historical baseline selection.
- Serialized model artifact hashes.
- Saved model metadata.
- Prediction reproduction.
- Input file integrity.

### 14.2 Verification Results

| Measurement | Result |
|---|---:|
| Implemented verification checks | 397 |
| Passed checks | 397 |
| Failed checks | 0 |
| Reconstructed training population configurations | 12 |
| Verified candidate evaluation sets | 168 |
| Replayed shortlisted model artifacts | 3 |
| Generated verification CSV files | 6 |

All implemented verification checks passed.

### 14.3 Saved Model Prediction Reproduction

Each shortlisted model was reloaded and used to reproduce its previously saved validation predictions.

| Model | Maximum absolute prediction difference |
|---|---:|
| Logistic Regression | 0 |
| Random Forest | 2.22 × 10⁻¹⁶ |
| Histogram Gradient Boosting | 0 |

The Random Forest difference represents negligible numerical rounding variation.

All three models reproduced their saved predictions within the established verification tolerance of 10⁻¹⁰.

### 14.4 Input Integrity

The verification confirmed that the examined source datasets, feature files, model artifacts, configurations and experimental result files remained unchanged during verification.

No model fitting, probability calibration or reserved test evaluation was performed.

### 14.5 Pandas Compatibility Correction

A pandas deprecation warning was identified in the weekday feature reconstruction implementation.

The deprecated `Series.dt.dayofweek` property was replaced with `Series.dt.day_of_week`.

The corrected implementation compiled and executed successfully.

The final rerun reported all 397 checks passing without the previously observed warning.

## 15. Provisional Final Machine Learning Configuration

| Configuration | Selected value |
|---|---|
| Model family | Random Forest |
| Training maturity method | Planned departure |
| Training population | 14,803 |
| Input predictors | 16 |
| Number of trees | 300 |
| Maximum depth | 8 |
| Minimum samples per leaf | 20 |
| Maximum features | Square root |
| Random seed | 42 |
| Probability shrinkage alpha | 1.00 |
| Chronological Brier score | 0.190713 |
| Separate validation Brier score | 0.191550 |
| Separate validation ROC-AUC | 0.660504 |
| Separate validation Brier skill | Approximately 7.22% |
| Probability calibration | Pending |
| Reserved test evaluation | Pending |

The selected Random Forest provides useful predictive information relative to the historical probability baseline.

Its predictive discrimination is moderate rather than excellent.

The model is therefore considered a provisional probability prediction component pending Stage 08 calibration and final evaluation.

The serialized model artifact and associated configuration must remain consistent with the verified development implementation.

## 16. Methodological Issues and Corrective Actions

| Identified issue | Corrective action | Status |
|---|---|---|
| Weak cancellation recall at threshold 0.50 | Conducted threshold sensitivity analysis | Investigated |
| Accuracy insufficient for probability evaluation | Prioritized Brier score and probability-oriented metrics | Addressed |
| Temporal feature distribution differences | Conducted chronological diagnostics and robustness evaluation | Investigated |
| Potential model overfitting | Evaluated alternative complexity settings and chronological folds | Addressed through development controls |
| Conservative fixed-gap population exclusion | Investigated planned-departure maturity | Addressed for selected model |
| Outcome-dependent training selection risk | Used planned departure for eligibility and outcome dates for verification | Addressed within reconstructed chronology |
| Incomplete robustness output inventory | Corrected output discovery condition | Resolved |
| Saved model reproducibility uncertainty | Reloaded artifacts and reproduced validation predictions | Resolved |
| Feature reconstruction uncertainty | Verified feature and reservation alignment | Addressed |
| Pandas deprecation warning | Replaced deprecated weekday property | Resolved |
| Fold 4 underperformance | Retained and documented temporal limitation | Ongoing limitation |
| Probability reliability | Deferred to dedicated calibration stage | Pending Stage 08 |

## 17. Remaining Limitations

### 17.1 Historical Feature Availability

The dataset does not provide a complete independently verified booking-entry snapshot for every reservation.

Although potentially leakage-prone variables were excluded, exact historical predictor availability cannot be guaranteed.

### 17.2 Reconstructed Dates

Estimated booking dates and planned departure dates were reconstructed using recorded reservation attributes.

These dates are useful for chronological experiments but may not perfectly reproduce original operational timestamps or subsequent reservation amendments.

### 17.3 Restricted Operational Population

The selected model applies to the defined City Hotel operational population, room types A, D and F, lead times up to 60 days and stays up to 14 nights.

Generalization outside these conditions has not been established.

### 17.4 Temporal Distribution Shift

Cancellation rates and predictor distributions vary across historical periods.

The Fold 4 results demonstrate that machine learning may underperform a simple historical baseline during some periods.

Probability calibration may improve reliability but cannot guarantee robustness to future distribution shifts.

### 17.5 Minority Room-Type Representation

Room type F has relatively limited representation within the recovered training population.

Room-specific performance estimates must therefore be interpreted cautiously.

### 17.6 Moderate Predictive Discrimination

The selected Random Forest achieved a validation ROC-AUC of approximately 0.661.

This indicates useful but limited discrimination.

The model should not be described as providing highly accurate or certain cancellation predictions.

### 17.7 Previous Exploratory Exposure

Earlier exploratory dataset analysis and preliminary experiments were performed before the final chronological development protocol was established.

Consequently, the reserved test population cannot be characterized as completely untouched throughout the project.

### 17.8 Probability Calibration

The selected model has not yet undergone the final probability calibration and evaluation procedure.

Its raw probabilities must not be assumed to be perfectly calibrated.

### 17.9 Operational Probability Timing

Booking-time cancellation probabilities do not automatically represent the remaining cancellation probability of reservations that are already active at a later decision time.

The optimization environment must explicitly address this distinction.

### 17.10 Verification Scope

Passing all implemented verification checks establishes consistency with the defined implementation and audit requirements.

It does not establish perfect predictive performance, eliminate all possible methodological limitations or prove real-world hotel profitability.

## 18. Implementation Files

The following Python modules were developed during Stage 07:

- `src/ml_training.py`
- `src/ml_diagnostics.py`
- `src/ml_hyperparameter_tuning.py`
- `src/ml_model_selection.py`
- `src/ml_temporal_robustness.py`
- `src/ml_final_audit.py`
- `src/ml_final_verification.py`

The modules preserve the development progression from initial training to final model verification.

## 19. Generated Evidence

Experimental evidence is preserved in the following locations:

- `results/tables/`
- `results/figures/`
- `models/temporal_robustness/`

Important result groups include:

- `ml_initial_*`
- `ml_diag_*`
- `ml_selection_*`
- `ml_robust_*`
- `ml_final_audit_*`
- `ml_final_verification_*`

The final verification tables are:

- `ml_final_verification_populations.csv`
- `ml_final_verification_metrics.csv`
- `ml_final_verification_ranking.csv`
- `ml_final_verification_artifact_replay.csv`
- `ml_final_verification_fold4_diagnostics.csv`
- `ml_final_verification_checks.csv`

The selected model configuration is preserved in:

`models/temporal_robustness/ml_robust_selection_config.json`

The shortlisted serialized model artifacts are:

- `planned_departure__logistic_regression__alpha_0.50.joblib`
- `planned_departure__random_forest__alpha_1.00.joblib`
- `planned_departure__hist_gradient_boosting__alpha_0.75.joblib`

Model artifacts and configurations must be retained locally and included or reproducibly regenerated as part of the final software submission.

## 20. Reproducibility

The Stage 07 implementation can be executed from the project root using the following module commands in development order:

```powershell
python -m src.ml_training
python -m src.ml_diagnostics
python -m src.ml_hyperparameter_tuning
python -m src.ml_model_selection
python -m src.ml_temporal_robustness
python -m src.ml_final_audit
python -m src.ml_final_verification
```

The required processed datasets must be generated by the preceding project stages.

The final verification command is:

```powershell
python -m src.ml_final_verification
```

The verification status can be inspected using:

```powershell
Import-Csv results/tables/ml_final_verification_checks.csv |
Group-Object status |
Select-Object Name, Count
```

The final observed result was:

```text
Name Count
---- -----
PASS   397
```

The final model artifacts were successfully reloaded and verified in the local project environment.

## 21. Requirements for Stage 08

The next stage must:

1. Preserve the frozen development model selection.
2. Verify calibration and reserved test feature compatibility.
3. Generate uncalibrated cancellation probabilities.
4. Investigate sigmoid and isotonic calibration.
5. Use an appropriate separated or chronological procedure for calibration method selection.
6. Compare calibrated and uncalibrated probability performance.
7. Evaluate Brier score, log loss and ROC-AUC.
8. Examine reliability diagrams and probability distributions.
9. Investigate temporal and subgroup reliability.
10. Retain historical probability baselines.
11. Evaluate the reserved test partition after calibration decisions are finalized.
12. Preserve the final probability prediction configuration.
13. Export validated cancellation and show-up probabilities for downstream optimization.

Calibration method selection must not be based on reserved test performance.

## 22. Conclusion

Stage 07 successfully developed and verified a machine learning component for hotel reservation cancellation probability prediction.

The development process identified weaknesses in the initial models, investigated temporal distribution differences, evaluated alternative model configurations and improved the eligible training population through a planned-departure maturity approach.

The recovered training population increased from 12,594 to 14,803 reservations.

The selected Random Forest achieved a sample-weighted chronological Brier score of 0.190713, representing approximately 5.89% improvement over the selected historical probability baseline.

The model also achieved a separate validation Brier score of 0.191550 and ROC-AUC of approximately 0.660504.

All 25 final methodological audit checks and all 397 final model verification checks passed.

The saved shortlisted models successfully reproduced their previous validation predictions.

Temporal generalization limitations, historical feature availability uncertainty and moderate predictive discrimination remain explicitly acknowledged.

No further model-training experiments are currently required before probability calibration.

The technical implementation of Stage 07 is complete, subject to documentation closure and version-control preservation.

The next implementation stage is Stage 08 — Probability Calibration and Final Model Evaluation.