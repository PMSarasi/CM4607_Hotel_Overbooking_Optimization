# Data Cleaning and Preprocessing Findings

**Project:** Risk-Aware Multi-Period Hotel Overbooking Optimization Using Machine Learning and Genetic Algorithms

**Module:** CM4607 – Computational Intelligence

**Date:** 22 December 2026

## 1. Objective

The preprocessing stage prepares reproducible and validated historical reservation datasets for cancellation probability prediction and multi-period hotel overbooking optimization.

Preprocessing decisions were informed by the general and optimization-specific exploratory data analyses.

## 2. Dataset Selection

The original dataset contains 119,390 reservations and 32 attributes.

City Hotel was selected as the primary study environment, resulting in 79,330 reservations, including 33,102 cancelled/no-show reservations and 46,228 non-cancelled reservations.

The original City Hotel cancellation rate is 41.73%.

## 3. Data Quality Assessment

The preprocessing implementation identified:

- 25,902 identical records beyond their first occurrence.
- 31,748 records belonging to identical groups.
- 331 zero-night reservations.
- 167 zero-guest reservations.
- 1,208 zero-ADR reservations.
- Four missing children values.
- 24 missing country values.
- 8,131 missing agent values.
- 75,641 missing company values.

No invalid arrival dates, invalid outcome dates, negative ADR values or inconsistent cancellation outcomes were identified in the City Hotel population.

Identical records were retained because genuine reservation identifiers are unavailable and identical attributes do not necessarily establish duplicate reservations.

## 4. Missing-Value Treatment

Missing country values were represented using an explicit Unknown category.

Missing agent and company values were represented using explicit missing/no-agent and missing/no-company categories. These attributes were treated as categorical identifiers rather than continuous numerical measurements.

The four missing children values were preserved for subsequent training-only imputation where required.

No full-dataset statistical imputation, scaling or fitted categorical encoding was performed.

## 5. Operational Attribute Derivation

The following attributes were derived to support temporal analysis and operational optimization:

- Technical record identifiers.
- Arrival dates.
- Estimated booking dates.
- Departure dates.
- Recorded outcome dates.
- Total stay duration.
- Total guest counts.
- Guest-count lower bounds.
- Unadjusted stay revenue proxies.
- Data quality and eligibility indicators.

Estimated booking dates were calculated using recorded arrival dates and lead times.

Departure dates were calculated using arrival dates and total stay durations.

These derived dates support multi-period occupancy modelling and chronological data preparation. However, estimated booking dates do not establish complete historical booking-time snapshots.

## 6. Cancellation Outcome Validation

The recorded reservation outcomes were:

| Outcome | Target | Records |
|---|---:|---:|
| Canceled | 1 | 32,186 |
| No-Show | 1 | 916 |
| Check-Out | 0 | 46,228 |

No inconsistencies were identified between the binary cancellation target and recorded reservation status.

The prediction target therefore represents cancellation or no-show probability.

## 7. Separate Dataset Eligibility

Separate eligibility rules were established for predictive preparation and operational optimization.

All 79,330 City Hotel reservations satisfied the basic ML preparation validity rules.

The optimization preparation dataset was restricted to room categories A, D and F, positive-duration stays, positive known guest counts, valid departure dates and finite non-negative ADR values.

### Sequential Optimization Filtering

| Filtering stage | Excluded | Remaining |
|---|---:|---:|
| Initial City Hotel population | 0 | 79,330 |
| Other room categories | 3,176 | 76,154 |
| Zero-night stays | 305 | 75,849 |
| Remaining zero-guest reservations | 79 | 75,770 |
| Invalid departure dates | 0 | 75,770 |
| Invalid or negative ADR | 0 | 75,770 |

The final optimization preparation dataset contains 75,770 reservations, representing approximately 95.51% of City Hotel records.

## 8. Final Processed Datasets

| Dataset | Records | Attributes | Cancellation rate |
|---|---:|---:|---:|
| Cleaned City Hotel | 79,330 | 66 | 41.73% |
| ML preparation | 79,330 | 66 | 41.73% |
| Optimization preparation | 75,770 | 66 | 42.33% |

The optimization preparation dataset contains 32,077 cancelled/no-show reservations and 43,693 non-cancelled reservations.

### Room Category Distribution

| Room category | Reservations | Cancellation rate | Median ADR |
|---|---:|---:|---:|
| A | 62,268 | 43.73% | 94.50 |
| D | 11,719 | 35.37% | 132.30 |
| F | 1,783 | 39.26% | 189.75 |

These differences support investigating room-specific cancellation probabilities, revenue characteristics and capacity constraints.

## 9. Feature Governance and Leakage Prevention

Preliminary feature roles were documented to distinguish candidate predictors, prediction targets, outcome information, operational attributes and audit metadata.

Reservation status, reservation status date and derived outcome dates must not be included as predictive inputs.

Potentially post-booking attributes require conservative exclusion or further availability assessment.

Technical record identifiers and outcome-dependent audit flags must not be used as model predictors.

The generated intermediate datasets are not final ML-ready feature matrices.

Chronological partitioning, explicit predictor selection and training-only fitted transformations will be implemented in subsequent stages.

## 10. Validation and Reproducibility

The implementation generated three processed datasets and ten supporting preprocessing audit tables.

All 21 automated dataset validation checks passed.

The SHA-256 integrity check confirmed that the original dataset remained unchanged during preprocessing.

A minor pandas warning was addressed by replacing the in-place index-reset operation with an explicit assignment. The implementation was subsequently rerun without reported warnings or errors.

The reported dataset sizes, cancellation distributions and eligibility counts remained unchanged.

## 11. Outstanding Methodological Requirements

The following requirements must be addressed in subsequent implementation stages:

| Requirement | Planned resolution | Stage |
|---|---|---|
| Extreme ADR of 5,400 | Investigate robust room-specific revenue treatment using training-period information | 06 |
| Zero-ADR reservations | Establish an explicit zero-rate booking and operating-cost policy | 06 and 09 |
| ML population alignment | Use an operationally aligned primary modelling population | 06 |
| Temporal leakage | Establish chronological partitions and historical outcome availability checks | 06 |
| Feature leakage | Define a conservative predictor whitelist | 06 |
| Statistical transformations | Fit preprocessing transformations using training data only | 07 |
| Probability reliability | Evaluate probability calibration and Brier score | 08 |
| Unknown hotel capacity | Define justified and configurable simulated capacities | 09 |
| Operational robustness | Conduct independent evaluation and sensitivity analysis | 11 |

These requirements are not unresolved execution errors in the current preprocessing implementation. They are methodological considerations required for the subsequent predictive and evolutionary optimization components.

## 12. Limitations

The dataset does not establish complete historical booking-time feature availability, actual hotel room capacities, unconstrained customer demand or verified operating and relocation costs.

Historical ADR is treated as a potential revenue proxy rather than verified realized revenue.

Identical records cannot be definitively classified as duplicate reservations.

The preprocessing stage establishes basic data validity but does not independently guarantee the absence of predictive leakage.

## 13. Next Stage

Implement leakage-aware feature engineering, operational population alignment, chronological data partitioning and training-period revenue preparation for cancellation probability prediction.