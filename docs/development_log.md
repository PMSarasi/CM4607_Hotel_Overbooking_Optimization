
## Stage 01 — Project Setup and Environment Configuration

### Objective

Establish a structured, reproducible and maintainable development environment for the risk-aware multi-period hotel overbooking optimization system.

### Implementation

- Established a modular project directory structure.
- Configured the Python virtual environment and pinned package dependencies.
- Centralized project metadata, directory paths and the default random seed.
- Configured Git exclusions for datasets, serialized models, temporary files and environment-specific artifacts.
- Preserved model configuration files and experimental evidence under version control.
- Documented the source package responsibilities.
- Implemented a preliminary project setup verification entry point.

### Methodological Justification

The modular project structure separates data preparation, machine learning, simulation, optimization and evaluation responsibilities. Relative project paths improve portability, while dependency versioning and explicit random seeds support experimental reproducibility.

### Validation

Project directory availability, raw dataset availability, Python syntax, dependency consistency and Git exclusion rules were verified before finalizing the setup.

### Remaining Integration

The complete application entry point, integrated execution workflow and final deployment verification will be implemented during Stage 12.



## 22 December 2026 — Initial Dataset Audit

- Completed GitHub and VS Code project setup.
- Configured Python 3.11 virtual environment and installed project dependencies.
- Created the initial problem formulation and central configuration.
- Successfully implemented and executed the dataset auditing module.
- Confirmed 119,390 booking records and 32 features.
- Identified 79,330 City Hotel reservations and 40,060 Resort Hotel reservations.
- Identified missing values in four features.
- Identified 31,994 repeated rows beyond their first occurrence.
- Identified numerical anomalies and potential data leakage risks.
- Preserved the original dataset without modification.
- Generated three dataset audit summary tables.

Next step: Comprehensive exploratory data analysis, anomaly investigation and feature availability assessment.




## Stage 03 – Exploratory Data Analysis

**Date:** 22 December 2026

**Status:** Completed successfully; generated outputs reviewed.

### Implementation

- Implemented `src/exploratory_analysis.py`.
- Developed modular functions for booking behaviour, cancellation patterns, ADR, length of stay and data quality analysis.
- Generated 12 report-quality figures at 300 DPI.
- Generated 10 supporting CSV summary tables.
- Preserved the original raw dataset.
- Documented findings in `docs/eda_findings.md`.

### Key Findings

- Overall cancellation rate: 37.04%.
- City Hotel cancellation rate: 41.73%.
- Resort Hotel cancellation rate: 27.76%.
- Confirmed City Hotel as the primary experimental environment, containing 79,330 reservations.
- Cancellation rates increased across the observed lead-time groups.
- Identified differences in cancellation behaviour across market segments, customer types and reserved room categories.
- Identified potential data leakage concerns associated with deposit type, particularly the 99.36% cancellation rate among non-refundable reservations.
- Identified 31,994 exact duplicate rows beyond their first occurrence across the complete dataset.
- Identified missing values, extreme ADR values, zero-night bookings and other unusual booking characteristics.
- Confirmed that City Hotel has an average stay duration of approximately 2.98 nights, supporting multi-period room capacity optimization.
- Established preliminary data cleaning and feature selection considerations without permanently removing any records.

### Validation

- The EDA script executed successfully without reported errors or warnings.
- All 12 generated figures and 10 supporting EDA CSV tables were reviewed alongside the three initial dataset audit tables.
- Reviewed cancellation percentages, booking distributions, categorical summaries and data quality statistics for consistency with the terminal output.
- Confirmed that the generated results support the selected problem formulation.
- Identified the need for further City Hotel-specific analysis before finalizing preprocessing and optimization parameters.

### Limitations

- Most feature-level analyses represent both hotels combined rather than City Hotel alone.
- Actual hotel room capacities and operational costs are not available in the dataset.
- Feature availability at the intended booking decision time requires further investigation.
- Output verification does not constitute an independent reproduction of every calculation from the raw dataset.

### Next Stage

Implement City Hotel-specific optimization data analysis, including room category selection, room-specific revenue analysis, temporal feature availability, daily arrival demand, overlapping reservation intervals and concurrent room-night demand.

Use these findings to establish justified preprocessing rules, prevent potential data leakage and support the subsequent machine learning, Monte Carlo simulation and Genetic Algorithm implementations.



## Stage 04 – Optimization-Specific Data Analysis

**Date:** 22 December 2026

**Status:** Executed successfully; generated outputs reviewed and cross-validated.

### Implementation

- Implemented `src/optimization_data_analysis.py`.
- Conducted City Hotel-specific data quality, room category, revenue, cancellation and temporal analysis.
- Derived arrival dates, estimated booking dates, departure dates and stay durations.
- Investigated daily arrival demand and overlapping room-night requirements.
- Assessed the preliminary availability of all 32 original dataset attributes.
- Generated 12 figures and 19 supporting CSV tables.
- Preserved the original raw dataset.

### Key Findings

- Analyzed 79,330 City Hotel reservations with a cancellation rate of 41.73%.
- Identified room categories A, D and F, representing approximately 96.00% of City Hotel reservations.
- Observed different cancellation risks and revenue characteristics across room categories.
- Identified that 83.20% of positive-duration bookings involved multiple nights.
- Identified substantial variation in concurrent room-night demand.
- Observed that 94.18% of cancelled/no-show reservations had recorded outcomes more than one day before arrival.
- Identified potential data leakage, missing values and extreme ADR observations.

### Validation

Python syntax validation and local execution completed successfully. All 12 figures and 19 CSV tables were generated.

Room-night reconciliation passed for all three candidate room categories. Additional output-level checks confirmed consistency between monthly totals, daily reservation counts, concurrent demand summaries and the illustrative 14-day window.

### Limitations

Historical reservation records do not directly establish physical hotel capacity, unconstrained customer demand or complete booking-time feature availability. Revenue estimates and room-night demand are treated as proxies.

### Next Stage

Finalize the preprocessing methodology, implement reproducible data cleaning and feature preparation, define temporal data partitions and establish leakage-aware machine learning inputs.



## Stage 05 – Data Cleaning and Preprocessing

**Date:** 22 December 2026

**Status:** Implemented, executed, reviewed and successfully revalidated.

### Implementation

- Implemented `src/data_preprocessing.py`.
- Validated the original dataset structure and binary cancellation target.
- Selected City Hotel as the primary study environment.
- Identified and flagged data quality issues without automatically removing identical records.
- Applied justified deterministic missing-category treatments.
- Derived temporal and operational attributes.
- Established separate ML and optimization eligibility rules.
- Documented preliminary feature governance and leakage restrictions.
- Generated three processed datasets and ten supporting audit CSV tables.
- Documented findings in `docs/preprocessing_findings.md`.

### Key Findings

- Original dataset: 119,390 reservations.
- Cleaned City Hotel dataset: 79,330 reservations.
- ML preparation dataset: 79,330 reservations.
- Optimization preparation dataset: 75,770 reservations.
- Optimization population cancellation rate: 42.33%.
- Final optimization room categories: A, D and F.
- No inconsistent cancellation outcomes were identified.

### Validation

All 21 automated dataset validation checks passed.

The initially generated processed datasets and audit tables were reviewed with AI assistance, including record counts, eligibility conditions, missing-value treatments and outcome consistency.

A minor pandas warning was addressed by replacing the in-place index-reset operation with an explicit assignment.

The implementation was rerun successfully without reported warnings or errors. The reported numerical results remained unchanged.

The original dataset SHA-256 integrity check passed.

### Outstanding Methodological Requirements

Training-only revenue treatment, zero-rate booking policies, operational ML population alignment, chronological splitting, conservative feature selection, probability calibration and simulation assumptions remain scheduled for subsequent implementation stages.

These requirements are documented in `docs/preprocessing_findings.md`.

### Next Stage

Implement feature engineering and temporal data partitioning, including operational population alignment, historical outcome availability checks, explicit predictor selection and training-period revenue preparation.



---

## Stage 06 – Feature Engineering and Temporal Dataset Preparation

**Implementation date:** 22 December 2026

**Finalization date:** 23 December 2026

**Status:** Completed within the selected experimental scope.

### Objective

Prepare leakage-conscious machine learning predictors, chronological dataset partitions and operational revenue metadata for cancellation prediction and risk-aware hotel overbooking optimization.

### Implementation activities

- Created src/feature_engineering.py.
- Implemented numerical and categorical feature engineering.
- Implemented logarithmic lead-time transformation.
- Implemented cyclical arrival month and weekday representations.
- Established compact and engineered predictor configurations.
- Created separate predictor, target and operational metadata files.
- Investigated potential outcome-dependent selection bias in the initial temporal partitioning implementation.
- Conducted diagnostic experiments covering lead times, stay durations, maturity rules, population coverage and historical ADR distributions.
- Corrected the pandas weekday accessor compatibility warning.
- Backed up the initial feature engineering implementation.
- Revised chronological partitioning using outcome-independent fixed maturity gaps.
- Established an operational scope of 0–60 days lead time and 1–14 nights stay duration.
- Implemented booking-date coverage restrictions.
- Established separate chronological training, validation, calibration and testing partitions.
- Implemented training-only room-specific ADR thresholds.
- Implemented original, adjusted and representative revenue proxies.
- Preserved zero-rate reservations.
- Generated feature governance, population coverage, revenue and validation audit tables.
- Created and maintained the methodological issue tracker.

### Methodological decisions

The initial outcome-availability filtering approach was revised because it could preferentially retain reservations that resolved earlier, introducing outcome-dependent selection.

The revised implementation uses a fixed 74-day maturity gap derived from the maximum supported lead time and stay duration.

Actual outcome dates are used for validation rather than individual record selection.

The selected operational restrictions provide a consistent experimental scope but substantially reduce population coverage.

A broader planned-departure maturity approach is retained as a descriptive sensitivity audit.

### Final dataset results

| Partition | Records | Cancellation rate |
|---|---:|---:|
| Training | 12,594 | 25.84% |
| Validation | 1,823 | 28.91% |
| Calibration | 2,254 | 39.44% |
| Testing | 4,564 | 27.50% |
| Total | 21,235 | 27.90% |

### Population reconciliation

- Original operational population: 75,770.
- Retained experimental population: 21,235.
- Outside operational scope: 42,661.
- Maturity gap exclusions: 10,744.
- Outside booking-date coverage: 1,130.
- Retained population percentage: 28.03%.

### Validation results

- Python syntax check: passed.
- Local implementation execution: successful.
- Internal validation checks: 58 passed.
- Processed CSV outputs: 14.
- Configuration JSON outputs: 1.
- Audit CSV outputs: 14.
- Total generated outputs: 29.
- Development outcome availability: validated.
- Input dataset integrity: unchanged.

### Files created or updated

- src/feature_engineering.py
- docs/feature_engineering_findings.md
- docs/methodological_issue_tracker.md
- docs/development_log.md
- docs/ai_usage_log.md
- data/processed/feature_engineering/
- results/tables/fe_*.csv

### Remaining considerations

- Compare compact and engineered predictor configurations.
- Fit statistical preprocessing transformations using training data only.
- Evaluate temporal cancellation distribution differences.
- Evaluate calibrated and uncalibrated cancellation probabilities.
- Restrict optimization candidates to the supported operational population.
- Investigate alternative revenue representations during sensitivity analysis.
- Document historical dataset limitations.

### Next stage

Stage 07 – Machine Learning Implementation.

Implement and compare suitable cancellation prediction models using the finalized chronological datasets and feature configurations.



## 23 December 2026 — Stage 07: Machine Learning Development

### Objective

Develop and verify a machine learning component for estimating reservation cancellation probabilities to support risk-aware hotel overbooking optimization.

### Development Activities

- Verified Python 3.11.5 and all 12 required library imports.
- Confirmed that the Python environment contained no broken requirements.
- Implemented initial machine learning training and feature configuration comparisons.
- Evaluated classification and probability-oriented performance metrics.
- Reproduced all 14 initial validation metric sets.
- Investigated threshold sensitivity, probability reliability and temporal feature drift.
- Established five feasible chronological development folds.
- Conducted hyperparameter tuning and development model selection.
- Evaluated alternative probability shrinkage configurations.
- Investigated planned-departure maturity as an alternative to the original fixed-gap training rule.
- Retained the original fixed-gap approach for experimental comparison.
- Conducted final methodological auditing and saved model verification.

### Main Experimental Findings

The initial model diagnostics revealed weak cancellation recall at the conventional classification threshold and substantial temporal differences in selected predictors.

The planned-departure maturity approach increased the final development training population from 12,594 to 14,803 reservations, representing a 17.54% increase.

The temporal robustness experiment evaluated 28 candidate configurations across five chronological folds and a separate validation population.

Random Forest was retained as the provisional primary model under the chronological selection procedure.

### Selected Model Results

- Model: Random Forest
- Training maturity: Planned departure
- Training reservations: 14,803
- Input predictors: 16
- Number of trees: 300
- Maximum depth: 8
- Minimum samples per leaf: 20
- Maximum features: Square root
- Random seed: 42
- Shrinkage alpha: 1.00
- Chronological Brier score: 0.190713
- Separate validation Brier score: 0.191550
- Separate validation ROC-AUC: 0.660504
- Relative chronological Brier improvement over selected historical baseline: Approximately 5.89%

### Issues Identified and Actions Taken

1. Initial cancellation recall was weak at a threshold of 0.50. Threshold sensitivity was investigated, and probability-oriented evaluation was prioritized.
2. Temporal predictor distribution differences were identified. Chronological robustness experiments were conducted.
3. The conservative fixed-gap maturity rule excluded potentially usable training observations. A planned-departure alternative was implemented and verified.
4. Fold 4 demonstrated probability underestimation and weaker performance than the historical baseline. This limitation was retained and documented.
5. The final audit output inventory omitted robustness files. The discovery condition was corrected.
6. Saved model reproducibility was verified through artifact loading and validation prediction reproduction.
7. A pandas weekday property deprecation warning was corrected using `Series.dt.day_of_week`.

### Final Verification

- Final methodological audit: 25 of 25 checks passed.
- Final model verification: 397 of 397 checks passed.
- Failed verification checks: 0.
- Shortlisted model artifacts successfully replayed: 3.
- Maximum Random Forest prediction replay difference: 2.22 × 10⁻¹⁶.
- Examined input files remained unchanged.
- No calibration or reserved test evaluation was performed during final verification.

### Implementation Files

- `src/ml_training.py`
- `src/ml_diagnostics.py`
- `src/ml_hyperparameter_tuning.py`
- `src/ml_model_selection.py`
- `src/ml_temporal_robustness.py`
- `src/ml_final_audit.py`
- `src/ml_final_verification.py`

### Documentation

Detailed experimental findings, methodological decisions, verification evidence and remaining limitations are documented in `docs/ml_training_findings.md`.

### Stage Status

Technical implementation and verification completed.

The selected development model is frozen for the next stage.

Probability reliability, final evaluation and operational probability integration remain pending.

### Next Stage

Stage 08 — Probability Calibration and Final Model Evaluation.



---

## Stage 08 — Probability Calibration, Evaluation and Optimizer Export

**Date:** 23 December 2026
**Status:** Completed

### Development activities

- Verified frozen Random Forest artifacts and calibration inputs.
- Implemented and compared raw, sigmoid and isotonic probability approaches.
- Selected sigmoid calibration using the separate calibration population.
- Preserved the frozen method before reserved test evaluation.
- Evaluated probability accuracy, discrimination, classification performance and temporal bias.
- Conducted paired reservation-level and calendar block bootstrap analyses.
- Investigated reliability, subgroup performance, threshold sensitivity and calibration extrapolation.
- Corrected diagnostic visualizations and documented undefined precision handling.
- Reproduced frozen model and calibrator predictions.
- Exported outcome-free operational reservation inputs for optimization.

### Implemented modules

- `src/probability_calibration.py`
- `src/calibration_robustness.py`
- `src/probability_export.py`

### Key results

| Measure | Result |
|---|---:|
| Selected model | Random Forest + Sigmoid |
| Selected predictors | 16 |
| Reserved test reservations | 4,564 |
| Brier score | 0.181754 |
| Log loss | 0.541552 |
| ROC-AUC | 0.692982 |
| Average precision | 0.418053 |
| Brier improvement over historical prior | 8.96% |
| Mean cancellation probability | 28.0196% |
| Mean show probability | 71.9804% |
| Calibration extrapolation records | 3 |
| Robustness validation checks passed | 62/62 |
| Final export validation checks passed | 111/111 |
| Final export protected inputs unchanged | 13/13 |

### Methodological decisions

The frozen sigmoid method was retained despite the raw model achieving marginally lower reserved test probability loss.

Continuous probabilities will be used instead of binary classification decisions.

Fixed training-derived room rates were selected for primary simulated revenue calculations.

Actual cancellation outcomes and reservation-specific historical ADR values were excluded from optimizer inputs.

### Remaining considerations

Temporal probability drift, correlated cancellations, unknown hotel capacities and costs, sparse subgroup observations, unconditional probability interpretation and historical snapshot limitations will be addressed through subsequent simulation, sensitivity analysis and critical evaluation.

### Completion outcome

The machine learning component is frozen. The optimizer-ready dataset contains 4,564 reservations and 18 operational columns.

Detailed findings are documented in `docs/probability_calibration_findings.md`.

**Next stage:** Stage 09 — Hotel Environment and Monte Carlo Simulation.


## 2026-12-23 — Stage 09: Hotel Environment and Monte Carlo Simulation

### Implementation completed

- Stage 09A: Implemented simulated hotel capacities, economic parameters, occupancy matrices and reservation probability interfaces.
- Stage 09B: Selected 100 reservation candidates across a 14-night planning horizon and constructed low, moderate and high capacity-pressure instances.
- Stage 09C: Generated independent, correlated, adverse, correlated-adverse, raw ML and historical Monte Carlo scenario configurations.
- Stage 09D: Independently validated artifact integrity, candidate alignment, capacity accounting, scenario reproducibility and simulation statistics.

### Key results

- Candidate reservations: 100.
- Requested room-nights: 240.
- Chromosome length: 100.
- Theoretical search space: 2^100.
- Optimization scenarios: 200 per configuration.
- Evaluation scenarios: 2,000 per configuration.
- Scenario matrices reproduced: 12/12.
- Capacity diagnostics reproduced: 18/18.
- Protected input artifacts unchanged: 5/5.
- Cumulative validation checks: 423 passed, 0 failed.

### Methodological decisions

- Used a hypothetical static reservation batch.
- Preserved frozen machine learning probabilities.
- Excluded actual cancellation outcomes from candidate selection and simulation.
- Used separate optimization and evaluation random streams.
- Treated capacities, economic costs and stress parameters as simulation assumptions.
- Distinguished capacity overload from actual reservation relocation.

### Status

Stage 09 implementation and local integrated validation completed successfully.

Next stage: full-stay accommodation, fitness function and Genetic Algorithm implementation.



## Stage 10 — Genetic Algorithm Implementation

**Date:** 24 December 2026

**Status:** Completed

### Development Activities

- Implemented the risk-aware multi-period reservation acceptance problem.
- Developed and validated the full-stay allocation mechanism.
- Implemented financial objective calculations and feasibility-first lexicographic fitness.
- Developed a DEAP-based binary Genetic Algorithm using tournament selection, two-point crossover, bit-flip mutation and elitism.
- Implemented fitness caching to reduce redundant scenario evaluations.
- Conducted nine experiments across three capacity-pressure environments and three random seeds.
- Analysed financial performance, relocation risk, operational performance, convergence and computational efficiency.
- Selected the best feasible chromosome for each capacity environment.
- Completed integrated solution replay and deterministic reproducibility testing.
- Exported and verified three consolidated optimization artifacts.

### Key Results

- All nine final solutions satisfied the empirical 5% relocation risk constraint on the optimization scenarios.
- Moderate-pressure contribution improved by 9.45% relative to the conservative reference.
- High-pressure contribution improved by 5.71% relative to the conservative reference.
- Low-pressure accept-all remained optimal under the specified assumptions.
- All 621 recorded validation checks passed.
- All ten deterministic reproducibility checks passed.
- All six protected Stage 09 artifacts remained unchanged.
- Reserved evaluation scenarios were not used for optimization or solution selection.

### Main Implementation

`notebooks/stage10_genetic_algorithm.ipynb`

### Generated Artifacts

- `results/optimization/ga_run_summary.csv`
- `results/optimization/ga_convergence.csv`
- `results/optimization/ga_selected_solutions.json`

### Documentation

`docs/genetic_algorithm_findings.md`

### Identified Limitations

Declining population diversity, limited random seeds, finite optimization scenario sampling, simulated operational assumptions and the absence of independent evaluation remain important limitations.

### Next Stage

Stage 11 — Independent System Evaluation, Baseline Comparison and Robustness Analysis.