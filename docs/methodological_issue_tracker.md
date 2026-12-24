# Methodological Issue Resolution Tracker

**Module:** CM4607 – Computational Intelligence

**Project:** Risk-Aware Multi-Period Hotel Overbooking Optimization Using Machine Learning and Genetic Algorithms

**Created:** 22 December 2026

**Last updated:** 23 December 2026

**Current development stage:** Stage 06 completed; Stage 07 pending.

## 1. Purpose

This document tracks methodological, implementation and experimental issues identified during development.

An issue is considered resolved only after the relevant implementation has been verified. Issues that represent inherent dataset limitations or require subsequent experimental evaluation remain active until appropriately addressed or documented.

## 2. Methodological Issue Tracker

| ID | Issue | Required action | Stage | Status |
|---|---|---|---|---|
| MI-01 | Pandas weekday deprecation | Replace deprecated weekday property and verify execution | 06 | Resolved – revised implementation executed without the previous warning |
| MI-02 | Outcome-dependent selection bias | Establish outcome-independent maturity rules | 06 | Addressed within the primary experimental scope – fixed 74-day maturity gaps implemented and validated |
| MI-03 | Calibration population bias | Establish suitable chronological calibration cohorts | 06, 08 | Partially addressed – outcome-dependent selection corrected; temporal cancellation distribution differences require Stage 08 evaluation |
| MI-04 | Dataset boundary coverage | Audit booking and arrival coverage and justify evaluation windows | 06 | Addressed within the primary experimental scope – booking coverage restrictions implemented; historical coverage limitations documented |
| MI-05 | Extreme ADR | Recalculate room-specific training-only thresholds | 06 | Resolved at implementation level – room-specific training-only 99th-percentile thresholds established |
| MI-06 | Excessive revenue clipping | Preserve original, clipped and representative revenue proxies | 06, 11 | Partially addressed – three revenue representations implemented; optimization sensitivity evaluation pending Stage 11 |
| MI-07 | Redundant predictors | Compare compact and engineered feature configurations | 07 | Partially addressed – 15-feature compact and 18-feature engineered configurations prepared; empirical comparison pending Stage 07 |
| MI-08 | Statistical preprocessing leakage | Fit encoders, imputers and scalers using appropriate training data only | 07 | Open – training-fitted preprocessing pipelines required during Stage 07 |
| MI-09 | Probability reliability | Evaluate discrimination and probability calibration | 08 | Open – probability reliability and calibration evaluation pending Stage 08 |
| MI-10 | Zero-rate reservations | Preserve zero revenue and account for capacity and operating costs | 09 | Partially addressed – zero revenue preserved across all revenue representations; capacity consumption and operating costs pending Stage 09 |
| MI-11 | Unknown physical hotel capacities | Define justified configurable simulation assumptions | 09 | Open – configurable room-category capacities required during Stage 09 |
| MI-12 | Unknown operating and relocation costs | Define transparent cost assumptions and sensitivity ranges | 09, 11 | Open – operational cost assumptions and sensitivity experiments pending |
| MI-13 | Future outcome leakage into optimization | Separate decision inputs from retrospective evaluation outcomes | 09, 10 | Open – decision-input isolation required during simulation and optimization implementation |
| MI-14 | Cancellation dependence | Evaluate independent scenarios and correlated-arrival stress conditions | 09, 11 | Open – scenario generation and correlated-arrival sensitivity evaluation pending |
| MI-15 | Multi-night capacity constraints | Enforce room-category and complete-stay accommodation constraints | 10 | Open – physical capacity and complete-stay constraints required during optimization implementation |
| MI-16 | Optimization robustness | Use independent evaluation scenarios, repeated seeds and baseline comparisons | 11 | Open – robustness evaluation and baseline comparisons pending Stage 11 |
| MI-17 | Historical ADR availability | Treat recorded ADR as an imperfect revenue proxy | 09, 11, 13 | Ongoing limitation – alternative revenue representations prepared; operational assumptions and sensitivity evaluation pending |
| MI-18 | Unknown booking-time feature snapshots | Maintain conservative predictors and disclose availability uncertainty | 06–13 | Ongoing limitation – conservative predictor configurations established; exact historical booking-time availability cannot be independently verified |
| MI-19 | Historical demand representation | Disclose absence of rejected requests and actual counterfactual outcomes | 09–13 | Ongoing limitation – optimization experiments must be interpreted as simulated decisions using historical reservation data |
| MI-20 | Earlier exploratory exposure | Disclose prior examination of historical data when interpreting test results | 13 | Ongoing limitation – chronological test population previously explored; strict test isolation required during subsequent model development |
| MI-21 | End-to-end reproducibility | Verify integrated execution, tests, dependencies and submission files | 12, 13 | Partially addressed – Stage 06 local execution and internal validation completed; integrated system verification pending |
| MI-22 | Restricted experimental population | Justify operational restrictions, enforce the supported population and avoid unsupported generalization | 06–13 | Ongoing limitation – primary experimental population retains 28.03% of operationally eligible reservations |
| MI-23 | Estimated booking dates | Treat reconstructed booking dates as historical proxies and disclose timestamp uncertainty | 06–13 | Ongoing limitation – estimated booking dates used consistently for chronological partitioning |
| MI-24 | Cancellation probabilities for active reservations | Distinguish booking-time cancellation probabilities from remaining cancellation probabilities for existing active reservations | 09, 10 | Open – decision timing and appropriate probability interpretation must be established during simulation design |

## 3. Stage 06 Resolution Review

**Review date:** 23 December 2026

### 3.1. Pandas Compatibility

The deprecated pandas weekday accessor was replaced.

The revised implementation executed successfully without the previously observed deprecation warning.

**Related issue:** MI-01.

**Resolution:** Resolved.

### 3.2. Outcome-Dependent Selection Bias

The initial implementation selected development reservations based on actual outcome availability before subsequent partition boundaries.

This could preferentially retain reservations that resolved earlier, introducing outcome-dependent selection bias.

The revised implementation establishes outcome-independent cohort eligibility rules using fixed chronological maturity gaps.

The maturity gap is calculated as:

Maturity gap = Maximum lead time + Maximum stay duration

Maturity gap = 60 + 14 = 74 days.

Actual outcome dates are used for validation rather than individual reservation selection.

All development partitions satisfy their respective outcome-availability requirements.

**Related issues:** MI-02 and MI-03.

**Resolution:** Direct outcome-dependent selection addressed within the primary experimental scope. Temporal distribution differences remain subject to Stage 08 evaluation.

### 3.3. Dataset Boundary Coverage

Booking-date coverage restrictions were introduced to reduce historical boundary-related population distortion.

The primary experimental booking-date coverage extends from 1 July 2015 to 2 July 2017.

The implementation uses estimated booking dates derived from recorded arrival dates and lead times.

These restrictions improve consistency within the selected operational scope but cannot eliminate all limitations of the original historical data collection process.

**Related issues:** MI-04 and MI-23.

**Resolution:** Coverage restrictions implemented. Historical timestamp and population coverage limitations remain documented.

### 3.4. Extreme ADR and Revenue Clipping

Room-specific ADR thresholds were recalculated using positive-rate training reservations only.

Three operational revenue representations were established:

- Original historical revenue proxy.
- Training-threshold-adjusted revenue proxy.
- Training-median representative revenue proxy.

The training-derived rates are:

| Room category | Median ADR | 99th-percentile threshold |
|---|---:|---:|
| A | 88.50 | 177.3300 |
| D | 114.30 | 186.9208 |
| F | 171.00 | 253.0828 |

Original ADR values remain preserved.

Clipped values are not automatically considered erroneous because some may represent genuine seasonal or demand-related price increases.

**Related issues:** MI-05, MI-06 and MI-17.

**Resolution:** Revenue adjustment implementation completed. The influence of alternative revenue assumptions on optimization outcomes remains subject to Stage 11 sensitivity analysis.

### 3.5. Feature Redundancy

Two predictor configurations were established:

- Compact configuration: 15 predictors.
- Engineered configuration: 18 predictors.

The compact configuration excludes lead_time_log, total_nights and total_guests.

Both configurations will be compared empirically during machine learning development.

**Related issue:** MI-07.

**Resolution:** Feature configurations prepared. Comparative evaluation remains pending Stage 07.

### 3.6. Zero-Rate Reservations

Reservations with zero historical ADR preserve zero revenue across the alternative revenue representations.

Zero-rate reservations must still consume physical room capacity and incur applicable operating costs when accommodated.

**Related issue:** MI-10.

**Resolution:** Revenue preservation implemented. Operational treatment remains pending Stage 09.

### 3.7. Historical Feature Availability

Conservative numerical and categorical predictor configurations were established.

Direct outcome information and potentially leakage-prone attributes were excluded from the model predictors.

However, the historical dataset does not independently verify that every retained predictor reflects its value at the original booking decision time.

**Related issue:** MI-18.

**Resolution:** Identifiable leakage risks reduced. Historical booking-time availability uncertainty remains an inherent dataset limitation.

## 4. Final Stage 06 Experimental Configuration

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
| Compact predictor configuration | 15 predictors |
| Engineered predictor configuration | 18 predictors |
| ADR upper threshold | Room-specific training-only 99th percentile |
| Representative room rate | Room-specific positive-rate training median |

The selected operational restrictions represent experimental design assumptions rather than verified restrictions of the original hotel.

All subsequent predictive and optimization experiments must respect the supported operational population unless a separately justified and validated alternative configuration is established.

## 5. Final Population Reconciliation

| Population category | Records |
|---|---:|
| Retained primary experimental reservations | 21,235 |
| Outside operational scope | 42,661 |
| Maturity gap exclusions | 10,744 |
| Outside booking-date coverage | 1,130 |
| Total original operational population | 75,770 |

The primary experimental population retains approximately 28.03% of the original operational population.

Approximately 71.97% of reservations are excluded from the primary experiment.

Excluded reservations remain traceable through the generated partition assignment and exclusion files.

The original dataset has not been modified.

The substantial reduction in population coverage is an important methodological limitation and must be acknowledged when interpreting predictive and optimization findings.

## 6. Final Chronological Partitions

| Partition | Records | Cancelled | Non-cancelled | Cancellation rate |
|---|---:|---:|---:|---:|
| Training | 12,594 | 3,254 | 9,340 | 25.84% |
| Validation | 1,823 | 527 | 1,296 | 28.91% |
| Calibration | 2,254 | 889 | 1,365 | 39.44% |
| Testing | 4,564 | 1,255 | 3,309 | 27.50% |
| Total | 21,235 | 5,925 | 15,310 | 27.90% |

### Outcome Availability

| Partition | Latest recorded outcome | Subsequent cutoff | Status |
|---|---|---|---|
| Training | 17 June 2016 | 1 July 2016 | Passed |
| Validation | 21 October 2016 | 1 November 2016 | Passed |
| Calibration | 16 February 2017 | 1 March 2017 | Passed |

All development outcomes are available before their respective subsequent development cutoffs.

Temporal cancellation distribution differences remain, particularly between the calibration and testing partitions.

These differences will be investigated during probability calibration and predictive evaluation.

## 7. Stage 06 Validation Evidence

The revised implementation completed the following local validation activities:

- Python syntax check passed.
- Revised implementation executed successfully.
- All 58 internal validation checks passed.
- Four chronological dataset partitions generated.
- Population reconciliation completed.
- Development outcome availability validated.
- Training-only revenue thresholds generated.
- Compact and engineered feature configurations established.
- Original, adjusted and representative revenue representations generated.
- Input dataset integrity check reported that the source remained unchanged.

The implementation generated:

- 14 processed CSV files.
- One JSON configuration file.
- 14 audit CSV files.
- 29 total output files.

### Supporting Evidence

The following files provide evidence for the Stage 06 implementation and methodological decisions:

- src/feature_engineering.py
- docs/feature_engineering_findings.md
- data/processed/feature_engineering/feature_configuration.json
- data/processed/feature_engineering/partition_assignments.csv
- data/processed/feature_engineering/deferred_records.csv
- results/tables/fe_validation_results.csv
- results/tables/fe_input_integrity.csv
- results/tables/fe_partition_summary.csv
- results/tables/fe_population_coverage.csv
- results/tables/fe_outcome_availability.csv
- results/tables/fe_outcome_availability_bias.csv
- results/tables/fe_feature_manifest.csv
- results/tables/fe_feature_governance.csv
- results/tables/fe_training_adr_thresholds.csv
- results/tables/fe_revenue_adjustment_summary.csv
- results/tables/fe_broad_maturity_sensitivity.csv
- results/tables/fe_predictor_profile_overlap.csv
- results/tables/fe_partition_missing_values.csv
- results/tables/fe_partition_room_distribution.csv

Successful internal validation supports implementation consistency but does not establish the correctness of every methodological assumption or eliminate inherent historical dataset limitations.

## 8. Remaining Requirements by Development Stage

### Stage 07 – Machine Learning Implementation

- Compare compact and engineered predictor configurations.
- Implement appropriate training-fitted preprocessing pipelines.
- Prevent statistical preprocessing leakage.
- Compare suitable cancellation prediction models.
- Use validation data for model and hyperparameter selection.
- Preserve the calibration partition for probability calibration.
- Prevent test performance from influencing model selection.
- Use a global prediction model incorporating room category.
- Consider limited room category F observations when interpreting subgroup performance.

**Related issues:** MI-07, MI-08, MI-09, MI-18, MI-20 and MI-22.

### Stage 08 – Probability Calibration and Predictive Evaluation

- Compare calibrated and uncalibrated probability estimates.
- Investigate temporal cancellation distribution differences.
- Evaluate classification discrimination and probability reliability.
- Evaluate Brier score, log loss and reliability diagrams.
- Select calibration procedures without using test performance.
- Conduct final chronological predictive evaluation after freezing model and calibration choices.
- Interpret room-category-specific results with appropriate sample-size caution.

**Related issues:** MI-03, MI-09, MI-20 and MI-22.

### Stage 09 – Hotel Environment and Monte Carlo Simulation

- Define configurable room-category capacities.
- Establish transparent operating and relocation cost assumptions.
- Define the booking decision timing.
- Distinguish booking-time cancellation probabilities from remaining cancellation probabilities for active reservations.
- Restrict simulation candidates to the supported operational population.
- Preserve zero-rate reservation capacity consumption and applicable operating costs.
- Generate cancellation uncertainty scenarios.
- Establish independent cancellation scenarios and correlated-arrival stress conditions.
- Separate operational decision inputs from retrospective outcome information.
- Clearly distinguish simulated demand from actual hotel demand.

**Related issues:** MI-10, MI-11, MI-12, MI-13, MI-14, MI-17, MI-19, MI-22 and MI-24.

### Stage 10 – Genetic Algorithm and Fitness Function

- Define chromosome representation and booking acceptance decisions.
- Implement appropriate evolutionary operators.
- Establish the risk-aware fitness function.
- Enforce room-category capacity constraints.
- Enforce complete-stay accommodation requirements.
- Prevent future outcome information from influencing optimization decisions.
- Maintain consistency with the supported operational population.
- Establish reproducible optimization configurations.

**Related issues:** MI-13, MI-15, MI-16, MI-22 and MI-24.

### Stage 11 – Baseline Comparisons and System Evaluation

- Compare the proposed optimization approach against appropriate baselines.
- Evaluate optimization performance using independent evaluation scenarios.
- Conduct repeated experiments using controlled random seeds.
- Evaluate sensitivity to simulated room capacities.
- Evaluate operating and relocation cost sensitivity.
- Compare original, adjusted and representative revenue assumptions.
- Investigate correlated cancellation and arrival conditions.
- Evaluate expected profit, occupancy, relocation risk and computational performance.
- Interpret findings within the supported operational population.

**Related issues:** MI-06, MI-12, MI-14, MI-16, MI-17, MI-19 and MI-22.

### Stage 12 – System Integration and Testing

- Integrate data preparation, machine learning, probability calibration, simulation and optimization components.
- Verify consistent module interfaces.
- Conduct unit and integration tests.
- Verify end-to-end execution.
- Verify dependencies and configuration files.
- Confirm reproducibility of generated results.
- Verify that future outcome information is excluded from decision-making components.

**Related issues:** MI-13 and MI-21.

### Stage 13 – Report and Final Submission

- Document experimental design assumptions and methodological decisions.
- Explain the selected operational scope and population exclusions.
- Disclose historical booking-time feature availability uncertainty.
- Disclose estimated booking-date limitations.
- Disclose historical ADR limitations.
- Explain the absence of actual hotel capacities, rejected requests and verified operational costs.
- Disclose previous exploratory examination of the historical test population.
- Distinguish simulated optimization performance from actual hotel profitability.
- Report remaining unresolved issues and experimental limitations.
- Verify final software, documentation, dependencies and submission files.

**Related issues:** MI-17, MI-18, MI-19, MI-20, MI-21, MI-22 and MI-23.

## 9. Resolution Policy

- Preserve original data and previously validated preprocessing outputs.
- Do not introduce future outcome information into predictive or optimization decisions.
- Select experimental configurations using justified operational and methodological criteria.
- Record the evidence supporting each correction.
- Do not mark issues as resolved solely because the implementation executes successfully.
- Distinguish correctable implementation problems from inherent dataset limitations.
- Maintain strict separation between model fitting, validation, calibration and testing.
- Do not use test performance to select models, features, hyperparameters or calibration methods.
- Ensure optimization candidates remain within the supported prediction population.
- Document any changes to experimental assumptions and configurations.
- Reopen previously addressed issues if subsequent evidence identifies a defect.
- Do not claim actual hotel profitability or real-world deployment performance from simulated experiments.
- Maintain the methodological issue tracker throughout all remaining development stages.

## 10. Current Priority

Stage 06 feature engineering and temporal dataset preparation has been completed within the selected experimental scope.

No blocking implementation defect has been identified in the reported local validation results.

The immediate priority is to complete Stage 06 documentation and repository finalization before beginning Stage 07 – Machine Learning Implementation.

Stage 07 must focus on developing reliable cancellation prediction models, comparing the prepared feature configurations and preventing statistical preprocessing leakage.

Remaining methodological issues must be addressed during their assigned implementation stages.

## 11. Stage 06 Closure Decision

The revised Stage 06 implementation addresses the principal identified outcome-dependent temporal selection problem and establishes a consistent primary experimental population.

The implementation provides separate chronological datasets, alternative predictor configurations, operational revenue metadata and supporting validation evidence.

The selected design is considered suitable for progression to machine learning implementation.

However, population coverage restrictions, temporal distribution differences, historical predictor availability, estimated booking dates and other inherent dataset limitations remain relevant.

Stage 06 closure does not imply that all methodological issues across the complete project have been resolved.

The methodological issue tracker remains active until final system evaluation and coursework submission.



## Stage 07 — Methodological Resolution Review

**Review date:** 23 December 2026

### Existing Issue Status Review

| Issue ID | Updated status | Stage 07 evidence or remaining action |
|---|---|---|
| MI-01 | Resolved | Pandas weekday compatibility corrections completed, including the final verification implementation. |
| MI-02 | Addressed for selected development model | Planned-departure maturity investigated and training outcome availability verified. Original fixed-gap approach retained for comparison. |
| MI-03 | Partially addressed | Outcome-dependent eligibility avoided within the selected maturity procedure. Temporal probability differences remain relevant to Stage 08. |
| MI-04 | Addressed within defined scope | Existing booking coverage restrictions retained during population recovery. Historical boundary limitations remain. |
| MI-05 | Resolved at preprocessing implementation level | Existing training-derived ADR adjustment procedure retained. |
| MI-06 | Partially addressed | Alternative revenue proxies retained for later operational sensitivity experiments. |
| MI-07 | Addressed for Stage 07 | Alternative feature configurations evaluated and selected feature configuration preserved. |
| MI-08 | Addressed for Stage 07 | Training and evaluation separation implemented, with selected feature and model consistency verified. |
| MI-09 | Open — Stage 08 | Probability reliability remains to be investigated through calibration and final evaluation. |
| MI-10 | Partially addressed | Zero-rate reservation treatment retained. Operational cost and capacity implications remain pending. |
| MI-11 | Open — Stage 09 | Simulated hotel capacity assumptions must be established. |
| MI-12 | Open — Stages 09 and 11 | Operational cost assumptions and sensitivity experiments remain pending. |
| MI-13 | Open — Stages 09 and 10 | Future outcomes must remain isolated from optimization decisions. |
| MI-14 | Open — Stages 09 and 11 | Cancellation dependence and correlated scenario sensitivity remain pending. |
| MI-15 | Open — Stage 10 | Full-stay accommodation and multi-night capacity feasibility must be implemented. |
| MI-16 | Open — Stage 11 | Optimization robustness and sensitivity evaluation remain pending. |
| MI-17 | Ongoing limitation | Historical ADR is not guaranteed to represent the original offered booking price. |
| MI-18 | Ongoing limitation | Exact booking-entry feature snapshots cannot be independently established. |
| MI-19 | Ongoing limitation | Historical recorded reservations do not represent all potential booking requests. |
| MI-20 | Ongoing limitation | Previous exploratory exposure must be acknowledged during final evaluation and reporting. |
| MI-21 | Partially addressed | Stage 07 audit and model reproduction checks passed. Full system reproducibility remains pending. |
| MI-22 | Ongoing scope limitation | The selected model remains restricted to the defined operational population. |
| MI-23 | Ongoing limitation | Estimated booking and planned departure dates remain reconstructed historical attributes. |
| MI-24 | Open — Stages 09 and 10 | Booking-time cancellation probabilities must not automatically be treated as remaining cancellation probabilities for active reservations. |

### Additional Stage 07 Methodological Issues

| Issue ID | Issue | Required action | Status |
|---|---|---|---|
| MI-25 | Weak cancellation recall at the conventional classification threshold | Investigate threshold sensitivity and prioritize probability-oriented evaluation for optimization. | Investigated |
| MI-26 | Temporal predictor distribution shift | Evaluate chronological robustness and document distribution differences. | Investigated; ongoing limitation |
| MI-27 | Fold 4 probability underestimation | Preserve the fold, document performance limitations and investigate calibration reliability. | Ongoing limitation |
| MI-28 | Excessive conservative training population exclusion | Investigate planned-departure maturity without selecting records using actual cancellation outcomes. | Addressed for selected development model |
| MI-29 | Saved model reproducibility uncertainty | Reload shortlisted artifacts and reproduce saved validation predictions. | Resolved |
| MI-30 | Incomplete temporal robustness output inventory | Correct file discovery conditions and rerun the audit. | Resolved |
| MI-31 | Moderate predictive discrimination | Avoid overstating model performance and evaluate downstream optimization sensitivity. | Ongoing limitation |
| MI-32 | Calibration population cancellation-rate differences | Use an appropriate calibration selection procedure and avoid reserved test-driven decisions. | Open — Stage 08 |

### Stage 07 Verification Evidence

- Original development training population: 12,594.
- Recovered development training population: 14,803.
- Additional reservations: 2,209.
- Relative training population increase: 17.54%.
- Final methodological audit: 25 passing checks.
- Final model verification: 397 passing checks.
- Failed final verification checks: 0.
- Saved model artifacts successfully replayed: 3.
- Maximum Random Forest prediction reproduction difference: 2.22 × 10⁻¹⁶.
- No calibration or reserved test evaluation performed during final verification.

### Remaining Priority Requirements

#### Stage 08 — Probability Calibration

- Investigate probability reliability.
- Compare uncalibrated, sigmoid-calibrated and isotonic-calibrated probabilities.
- Preserve chronological evaluation integrity.
- Finalize calibration decisions before reserved test evaluation.
- Document temporal and subgroup performance limitations.

#### Stage 09 — Hotel Environment and Scenario Simulation

- Establish transparent capacity and operational cost assumptions.
- Define the timing and interpretation of cancellation probabilities.
- Prevent future outcomes from entering operational decisions.
- Generate reproducible uncertain demand scenarios.
- Investigate cancellation dependence assumptions.

#### Stage 10 — Genetic Algorithm

- Implement chromosome representation.
- Define risk-aware fitness.
- Enforce multi-period accommodation feasibility.
- Protect existing confirmed reservations.
- Verify operational constraints.

#### Stage 11 — Optimization Evaluation

- Compare against appropriate baseline strategies.
- Evaluate uncertainty and cost sensitivity.
- Investigate model probability error effects.
- Evaluate optimization robustness across independent scenarios and random seeds.

#### Stages 12 and 13 — Integration and Reporting

- Complete end-to-end reproducibility testing.
- Preserve required configurations and model artifacts.
- Document all unresolved dataset and methodological limitations.
- Avoid unsupported claims of real-world profitability or universal model generalization.

### Stage 07 Closure Decision

No blocking implementation inconsistency was identified by the completed Stage 07 verification procedure.

The provisional Random Forest development configuration is retained for Stage 08.

Further model training is not currently required.

Remaining probability reliability and operational modelling issues will be addressed during their designated implementation stages.



---

## Stage 08 — Methodological Issue Review

**Review date:** 23 December 2026

### Existing issue updates

| Issue ID | Updated status | Stage 08 outcome / remaining action |
|---|---|---|
| MI03 | Partially addressed | Temporal probability differences investigated. Operational probability stress testing remains necessary. |
| MI06 | Partially addressed | Fixed positive training ADR medians selected for primary simulated revenue. Economic sensitivity remains necessary. |
| MI08 | Resolved for selected ML component | Frozen model pipeline and feature configuration successfully loaded and replayed. |
| MI09 | Addressed for implementation | Probability calibration, evaluation and export completed. Operational uncertainty remains relevant. |
| MI10 | Partially addressed | Fixed simulated room rates avoid reservation-specific historical price dependence. Complimentary booking economics remain a limitation. |
| MI13 | Addressed for export | Explicit operational allowlist excludes actual cancellation outcomes. Subsequent simulation and GA modules must preserve outcome isolation. |
| MI17 | Partially addressed | Historical reservation-specific ADR excluded from primary optimizer inputs. Simulated revenue assumptions require sensitivity analysis. |
| MI18 | Ongoing limitation | Historical feature snapshots may differ from original booking-time information. |
| MI20 | Ongoing limitation | Earlier exploratory exposure to test-related information remains acknowledged. |
| MI21 | Partially addressed | Stage 08D.1 passed 62 checks and Stage 08E passed 111 checks. End-to-end integration testing remains necessary. |
| MI24 | Open | Unconditional booking-time probabilities must not be treated as conditional cancellation probabilities for active bookings. |
| MI25 | Addressed for decision interface | Continuous probabilities exported instead of binary classification predictions. Probability prediction limitations remain. |
| MI26 | Partially addressed | Temporal probability drift investigated. Stress testing required in Stages 09 and 11. |
| MI29 | Resolved for Stage 08 | Frozen model and calibrator predictions reproduced within numerical tolerance. |
| MI31 | Ongoing limitation | Moderate discrimination acknowledged. Operational usefulness must be established through optimization experiments. |
| MI32 | Partially addressed | Calibration population drift documented. Frozen method retained and probability sensitivity planned. |

### Stage 08-specific diagnostic issues

| Reference | Issue | Status | Action |
|---|---|---|---|
| CR01 | Misleading precision-recall baseline | Corrected | Horizontal prevalence reference introduced. |
| CR02 | Overlapping ranking curves | Addressed | Plot styles and metric legends refined. |
| CR03 | Partial July observations | Addressed | Monthly counts and partial-month interpretation documented. |
| CR04 | Undefined precision | Addressed | NaN and zero-division conventions documented. |
| CR05 | Low recall at threshold 0.5 | Addressed for optimizer interface | Continuous probabilities exported. |
| CR06 | Sigmoid marginally worse than raw RF on test | Addressed methodologically | Frozen selection preserved. Raw probabilities retained for sensitivity analysis. |
| CR07 | Calibration extrapolation | Addressed for export | Three extrapolation records flagged without retrospective adjustment. |
| CR08 | Direct outcome leakage | Addressed for export | Explicit outcome-free column allowlist verified. |
| CR09 | Short-lead cancellation overestimation | Open | Evaluate adverse show-up scenarios in Stages 09 and 11. |
| CR10 | Temporal probability drift | Open for operational evaluation | Evaluate alternative probability scenarios. |
| CR11 | Sparse reliability and stay-length groups | Ongoing limitation | Avoid strong subgroup conclusions and evaluate uncertainty. |
| CR12 | Small room F population | Open for operational evaluation | Investigate room-specific risk and sensitivity. |
| CR13 | Multi-night capacity and economic sensitivity | Open | Address during Stages 10 and 11. |
| CR14 | Limited calendar bootstrap blocks | Documented limitation | Avoid overstating statistical conclusions. |
| CR15 | Historical feature snapshot limitations | Ongoing limitation | Preserve transparent interpretation in the final report. |

### Stage 09 priorities

- Establish transparent simulated room capacities.
- Define booking decision timing and candidate selection rules.
- Prevent misuse of unconditional probabilities for already-active bookings.
- Define operating and relocation cost assumptions.
- Implement independent and correlated cancellation scenarios.
- Preserve outcome-free operational inputs.
- Establish reproducible scenario generation for fair optimization comparisons.

**Review conclusion:** No additional Stage 08 model training or calibration experiments are required. Remaining operational issues will be addressed in subsequent stages.



## Stage 09 — Simulation Methodological Issues

| ID | Issue | Resolution or mitigation | Status |
|---|---|---|---|
| SIM01 | Actual hotel room capacities unavailable | Use explicitly documented simulated capacities | Acknowledged |
| SIM02 | Actual operating and relocation costs unavailable | Apply configurable cost ratios and conduct later sensitivity analysis | Acknowledged |
| SIM03 | Historical booking decisions cannot be reconstructed reliably | Define a hypothetical static reservation batch | Mitigated |
| SIM04 | Existing committed occupancy unavailable | Construct synthetic deterministic commitments | Acknowledged |
| SIM05 | Candidate selection could introduce outcome leakage | Select candidates without actual cancellation outcomes | Validated |
| SIM06 | Multi-night reservations may be represented incorrectly | Reconstruct complete arrival-inclusive and departure-exclusive occupancy | Validated |
| SIM07 | Candidate ordering may become inconsistent across artifacts | Preserve identifiers and verify chromosome ordering | Validated |
| SIM08 | Reservation outcomes may be dependent | Include Gaussian copula correlated scenarios | Mitigated |
| SIM09 | Historical dependence parameter unavailable | Treat latent correlation of 0.25 as an assumed stress parameter | Acknowledged |
| SIM10 | Predicted cancellation probabilities may drift | Include an adverse five-percentage-point show-up probability shift | Mitigated |
| SIM11 | Optimization may overfit simulated outcomes | Maintain separate optimization and evaluation scenario partitions | Control established |
| SIM12 | Random simulation may not be reproducible | Use fixed seeds, separate random streams and exact replay validation | Validated |
| SIM13 | Capacity overload may be confused with relocated reservations | Separate overload diagnostics from full-stay relocation allocation | Stage 10 pending |
| SIM14 | Finite scenario samples introduce uncertainty | Use independent evaluation scenarios and report uncertainty in final experiments | Stage 11 pending |
| SIM15 | Physical capacity may clip intended pressure ratios | Report achieved pressure ratios and verify instance feasibility | Validated |
| SIM16 | A single candidate window limits generalizability | Acknowledge the restricted experimental scope | Acknowledged |
| SIM17 | Simulation artifacts may be modified unintentionally | Apply SHA-256 integrity checks and protected input verification | Validated |
| SIM18 | Simulated risk threshold does not guarantee real-world service quality | Treat the 5% relocation threshold as an experimental policy | Acknowledged |





## Stage 10 — Genetic Algorithm Methodological Issues

| ID | Issue | Resolution or required action | Status |
|---|---|---|---|
| GA01 | Large combinatorial acceptance search space | Implemented a binary chromosome representing 100 reservation decisions. | Resolved |
| GA02 | Multi-night capacity violations | Implemented full-stay allocation with physical capacity validation. | Resolved |
| GA03 | Protection of existing commitments | Restricted candidate allocation to residual capacity. | Resolved |
| GA04 | Financial and operational trade-offs | Implemented revenue, operating cost and relocation cost calculations. | Resolved |
| GA05 | Risk constraint handling | Implemented feasibility-first lexicographic fitness with a 5% empirical risk threshold. | Resolved |
| GA06 | Loss of best solutions during evolution | Implemented elitism and validated non-decreasing best feasible contribution. | Resolved |
| GA07 | Redundant scenario-based evaluations | Implemented per-run chromosome fitness caching. | Resolved |
| GA08 | Sensitivity to evolutionary randomness | Conducted three random-seed experiments per capacity environment. | Partially addressed |
| GA09 | Reproducibility of evolutionary search | Reproduced the moderate-pressure seed-42 experiment with identical optimization outputs. | Resolved for tested configuration |
| GA10 | Declining population diversity | Identified potential premature convergence; investigate search-budget sensitivity. | Open |
| GA11 | Generation budget limitation | Moderate-pressure seed 44 improved at generation 59; investigate additional search effort. | Open |
| GA12 | Finite scenario risk estimation | Evaluate frozen solutions using 2,000 reserved scenarios and uncertainty intervals. | Open |
| GA13 | High-pressure solution at risk boundary | Selected solution has 5% empirical optimization risk; assess independent performance without retrospective reselection. | Open |
| GA14 | Global optimality not established | Avoid unsupported optimality claims; consider exact comparison on a reduced problem. | Open |
| GA15 | Limited baseline comparisons | Introduce stronger heuristic and optimization baselines during Stage 11. | Open |
| GA16 | Individual ML contribution not isolated | Compare ML-supported optimization against historical probability and deterministic alternatives. | Open |
| GA17 | Artifact and candidate ordering consistency | Verified selected chromosomes, reservation IDs, exported contents and protected input hashes. | Resolved |
| GA18 | Limited operational generalizability | Acknowledge the hypothetical static reservation batch and simulated economic assumptions; investigate sensitivity. | Open |
| GA19 | Optimization and evaluation separation | Preserved the 2,000 reserved evaluation scenarios without using them for Stage 10 solution selection. | Resolved for Stage 10 |
| GA20 | Runtime variability | Excluded runtime from exact deterministic equality comparisons and acknowledged hardware and workload effects. | Documented |

Open issues are retained for Stage 11 evaluation and final report discussion. They do not represent unresolved execution failures in the Stage 10 implementation.