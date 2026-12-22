# Stage 06 – Feature Engineering and Temporal Dataset Preparation

**Module:** CM4607 – Computational Intelligence

**Project:** Risk-Aware Multi-Period Hotel Overbooking Optimization Using Machine Learning and Genetic Algorithms

**Implementation date:** 22 December 2026

**Finalization date:** 23 December 2026

**Status:** Implementation completed and validated within the selected experimental scope.

## 1. Objective

The objective of this stage is to prepare leakage-conscious machine learning datasets and operational metadata for cancellation probability estimation and subsequent risk-aware hotel overbooking optimization.

The implementation uses the validated City Hotel optimization preparation dataset generated during Stage 05, containing 75,770 operationally eligible reservations.

The main objectives are:

- Construct relevant numerical and categorical predictors.
- Minimize potential temporal and outcome-related data leakage.
- Establish chronological training, validation, calibration and testing partitions.
- Ensure development outcomes are available before subsequent development stages.
- Prepare alternative operational revenue representations.
- Preserve reservation-level traceability.
- Establish reproducible feature configurations and validation procedures.

## 2. Initial Methodological Issue

The initial temporal partitioning implementation selected development reservations based on whether their actual outcomes were available before subsequent partition boundaries.

This introduced potential outcome-dependent selection bias because cancelled reservations could become resolved earlier than successfully completed reservations.

The initial implementation retained disproportionately high cancellation rates in certain development partitions, particularly the calibration partition.

Although the initial approach satisfied outcome-availability requirements, it could distort the underlying cancellation distributions.

A methodological diagnostic experiment was therefore conducted before proceeding with machine learning implementation.

## 3. Diagnostic Investigation

The diagnostic experiment investigated:

- Lead-time distributions.
- Stay-duration distributions.
- Operational population coverage.
- Actual outcome availability relative to derived departure dates.
- Planned-departure maturity rules.
- Fixed chronological maturity gaps.
- Beginning and end-date coverage restrictions.
- Room-specific historical ADR distributions.

All 75,770 operationally eligible reservations had recorded outcomes on or before their derived departure dates.

The revised implementation therefore establishes outcome-independent cohort eligibility rules and uses actual outcome dates only to validate outcome availability.

## 4. Final Primary Experimental Configuration

| Parameter | Selected configuration |
|---|---|
| Hotel | City Hotel |
| Room categories | A, D and F |
| Minimum lead time | 0 days |
| Maximum lead time | 60 days |
| Minimum stay duration | 1 night |
| Maximum stay duration | 14 nights |
| Fixed maturity gap | 74 days |
| Additional maturity buffer | 0 days |
| Booking coverage start | 1 July 2015 |
| Booking coverage end | 2 July 2017 |
| Partitioning attribute | Estimated booking date |
| Prediction target | is_canceled |
| Positive target definition | Cancellation or no-show |

The fixed maturity gap is derived from the maximum supported lead time and maximum supported stay duration:

Maturity gap = 60 + 14 = 74 days.

The selected operational limits are experimental design assumptions rather than verified operational restrictions of the original hotel.

This configuration provides consistent eligibility rules across all four partitions while reducing outcome-dependent selection.

The resulting predictive and optimization findings must be interpreted within the selected operational scope.

## 5. Chronological Dataset Partitioning

Four chronological partitions were established.

| Partition | Records | Cancelled | Non-cancelled | Cancellation rate |
|---|---:|---:|---:|---:|
| Training | 12,594 | 3,254 | 9,340 | 25.84% |
| Validation | 1,823 | 527 | 1,296 | 28.91% |
| Calibration | 2,254 | 889 | 1,365 | 39.44% |
| Testing | 4,564 | 1,255 | 3,309 | 27.50% |
| Total | 21,235 | 5,925 | 15,310 | 27.90% |

### 5.1. Partition responsibilities

**Training partition:** Model fitting and fitting statistical preprocessing transformations.

**Validation partition:** Model comparison, feature configuration selection and hyperparameter selection.

**Calibration partition:** Probability calibration after model selection.

**Testing partition:** Final chronological predictive evaluation and subsequent held-out optimization experiments.

The test partition must not be used for model selection, feature selection or hyperparameter tuning.

### 5.2. Booking-date ranges

| Partition | Earliest booking | Latest booking |
|---|---|---|
| Training | 2 July 2015 | 17 April 2016 |
| Validation | 1 July 2016 | 18 August 2016 |
| Calibration | 1 November 2016 | 16 December 2016 |
| Testing | 1 March 2017 | 2 July 2017 |

### 5.3. Outcome availability

| Partition | Latest recorded outcome | Subsequent cutoff |
|---|---|---|
| Training | 17 June 2016 | 1 July 2016 |
| Validation | 21 October 2016 | 1 November 2016 |
| Calibration | 16 February 2017 | 1 March 2017 |

All development partitions satisfy their respective outcome-availability requirements.

Actual outcome dates are used for validation rather than individual record selection.

Reservation identifiers are maintained to support partition traceability and disjointness verification.

## 6. Population Reconciliation

| Population category | Records |
|---|---:|
| Retained primary experimental reservations | 21,235 |
| Outside operational scope | 42,661 |
| Maturity gap exclusions | 10,744 |
| Outside booking-date coverage | 1,130 |
| Total original operational population | 75,770 |

Approximately 28.03% of the original operational population is retained.

Approximately 71.97% is excluded from the primary experimental population.

The excluded reservations are not deleted from the source dataset. Their partition assignments and exclusion reasons remain available for traceability.

The substantial reduction in population coverage represents an important methodological trade-off between operational scope, temporal maturity and experimental consistency.

## 7. Feature Engineering

Two feature configurations were established to support empirical comparison during machine learning development.

### 7.1. Engineered feature configuration

The engineered configuration contains 18 predictors.

#### Numerical predictors

| Feature | Description |
|---|---|
| lead_time | Days between estimated booking and arrival |
| lead_time_log | Logarithmic transformation of lead time |
| stays_in_weekend_nights | Number of weekend nights |
| stays_in_week_nights | Number of weekday nights |
| total_nights | Total reservation stay duration |
| adults | Number of adult guests |
| children | Number of child guests |
| babies | Number of infant guests |
| total_guests | Total number of guests |
| arrival_month_sin | Cyclical arrival month sine representation |
| arrival_month_cos | Cyclical arrival month cosine representation |
| arrival_weekday_sin | Cyclical arrival weekday sine representation |
| arrival_weekday_cos | Cyclical arrival weekday cosine representation |

#### Categorical predictors

| Feature | Description |
|---|---|
| reserved_room_type | Requested room category |
| meal | Recorded meal arrangement |
| market_segment | Booking market segment |
| distribution_channel | Booking distribution channel |
| customer_type | Recorded customer category |

### 7.2. Compact feature configuration

The compact configuration contains 15 predictors.

The following mathematically related or derived predictors are excluded:

- lead_time_log
- total_nights
- total_guests

This configuration supports investigation of whether additional engineered predictors improve predictive performance or introduce unnecessary redundancy.

Both configurations will be evaluated using validation data rather than test performance.

### 7.3. Cyclical feature representation

Arrival month and weekday are represented using sine and cosine transformations.

These transformations preserve the cyclical relationships between calendar values, avoiding artificial discontinuities between December and January or Sunday and Monday.

### 7.4. Statistical preprocessing

No fitted encoding or scaling transformations are performed during Stage 06.

Categorical encoding, numerical scaling and other fitted transformations will be implemented using training-fitted machine learning pipelines during Stage 07.

## 8. Feature Governance and Leakage Prevention

Direct outcome information and potentially leakage-prone attributes are excluded from the primary predictor configurations.

Excluded information includes:

- Cancellation target as a predictor.
- Reservation status.
- Reservation status date.
- Actual outcome date.
- Assigned room category.
- Booking changes.
- Waiting-list information.
- Deposit type.
- Historical ADR.
- Record identifiers.
- Data quality and outcome-related flags.

Operational metadata and prediction targets are maintained separately from the predictor matrices.

Although obvious leakage-prone attributes are excluded, the historical dataset does not independently establish the exact booking-time availability of every retained predictor.

Consequently, the implementation reduces identifiable leakage risks but cannot guarantee complete absence of historical temporal leakage.

## 9. Operational Revenue Representations

Three alternative revenue representations are prepared for subsequent optimization experiments.

### 9.1. Original revenue proxy

Original stay revenue = Original ADR × Total nights.

This representation preserves the historical recorded ADR without clipping.

### 9.2. Adjusted revenue proxy

Adjusted ADR is calculated using room-specific upper thresholds derived exclusively from positive-rate training reservations.

Adjusted stay revenue = Adjusted ADR × Total nights.

This representation reduces the influence of extreme historical ADR values.

### 9.3. Representative revenue proxy

Representative room rates are derived from room-specific positive-rate training medians.

Representative stay revenue = Representative ADR × Total nights.

This representation provides a simplified operational tariff assumption for sensitivity analysis.

### 9.4. Training-derived room rates

| Room | Positive-rate training records | Median ADR | 99th-percentile threshold |
|---|---:|---:|---:|
| A | 10,244 | 88.50 | 177.3300 |
| D | 1,725 | 114.30 | 186.9208 |
| F | 317 | 171.00 | 253.0828 |

All fitted revenue thresholds and representative rates are derived from the training partition.

Validation, calibration and test information is not used to estimate these values.

### 9.5. Zero-rate preservation

Reservations with an original ADR of zero preserve zero revenue under all three revenue representations.

These reservations must still consume room capacity and incur applicable operating costs when accommodated during simulation.

### 9.6. Revenue interpretation

Historical ADR is an imperfect proxy for the price available at the original booking decision.

Clipped ADR values are not necessarily incorrect observations, as some may reflect genuine seasonal or demand-related price increases.

Alternative revenue representations will therefore support optimization sensitivity analysis during subsequent stages.

## 10. Broader Maturity Sensitivity Audit

A broader planned-departure maturity approach was investigated as an alternative to the restricted fixed-gap design.

This approach retains additional development reservations while requiring their planned departure dates to satisfy chronological maturity conditions.

The generated fe_broad_maturity_sensitivity.csv records the corresponding population sizes, lead-time characteristics, cancellation distributions and outcome availability.

The broader alternative exhibits differences in lead-time distributions across development partitions.

It is retained as a descriptive methodological sensitivity audit rather than a completed alternative predictive experiment.

The primary machine learning experiments will use the restricted fixed-gap configuration.

## 11. Generated Outputs

### 11.1. Processed datasets

Location: data/processed/feature_engineering/

- X_train.csv
- X_validation.csv
- X_calibration.csv
- X_test.csv
- y_train.csv
- y_validation.csv
- y_calibration.csv
- y_test.csv
- metadata_train.csv
- metadata_validation.csv
- metadata_calibration.csv
- metadata_test.csv
- partition_assignments.csv
- deferred_records.csv
- feature_configuration.json

### 11.2. Audit tables

Location: results/tables/

- fe_broad_maturity_sensitivity.csv
- fe_feature_governance.csv
- fe_feature_manifest.csv
- fe_input_integrity.csv
- fe_outcome_availability.csv
- fe_outcome_availability_bias.csv
- fe_partition_missing_values.csv
- fe_partition_room_distribution.csv
- fe_partition_summary.csv
- fe_population_coverage.csv
- fe_predictor_profile_overlap.csv
- fe_revenue_adjustment_summary.csv
- fe_training_adr_thresholds.csv
- fe_validation_results.csv

A total of 29 output files are generated.

## 12. Validation Results

The revised implementation completed 58 internal validation checks successfully during local execution.

The validation process addresses:

- Operational population eligibility.
- Feature configuration consistency.
- Missing predictor values.
- Temporal partition ordering.
- Outcome availability.
- Reservation identifier consistency.
- Population reconciliation.
- Revenue representation consistency.
- Training-only revenue estimation.
- Input dataset integrity.

The input dataset integrity check reported that the source dataset remained unchanged.

The generated output files and terminal results were also submitted for AI-assisted review.

No blocking implementation defect was identified in the reported validation results.

## 13. Remaining Methodological Limitations

The following limitations remain relevant to subsequent development:

1. The primary experiment retains only 28.03% of the original operational population.
2. Predictive findings are restricted to reservations with lead times of 0–60 days and stays of 1–14 nights.
3. Cancellation distributions differ across chronological partitions.
4. Room category F has comparatively limited observations.
5. Estimated booking dates are reconstructed historical proxies.
6. Exact historical booking-time predictor availability cannot be independently verified.
7. Historical ADR does not necessarily represent the original offered booking price.
8. The historical test population has been previously explored and cannot be described as completely untouched.
9. Actual hotel capacities, rejected booking requests and verified operational costs are unavailable.
10. Booking-time cancellation probabilities may not represent remaining cancellation probabilities for active reservations.

These limitations will be documented and addressed where possible through subsequent model evaluation, probability calibration, simulation design and sensitivity analysis.

## 14. Subsequent Development Requirements

Stage 07 will compare appropriate machine learning models and feature configurations using training and validation data.

Stage 08 will investigate probability reliability and calibration using the dedicated calibration partition and chronological test evaluation.

Subsequent optimization experiments will enforce the supported operational scope and evaluate alternative revenue assumptions, simulated hotel capacities, cancellation uncertainty and operational costs.

## 15. Conclusion

Stage 06 establishes a reproducible and leakage-conscious feature engineering and chronological dataset preparation pipeline.

The revised design addresses the identified direct outcome-dependent selection problem and provides separate datasets for model fitting, validation, calibration and final evaluation.

The generated operational metadata supports subsequent risk-aware multi-period hotel overbooking optimization.

The implementation is considered suitable for progression within its explicitly documented experimental scope.