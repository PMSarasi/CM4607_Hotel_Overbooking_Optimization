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