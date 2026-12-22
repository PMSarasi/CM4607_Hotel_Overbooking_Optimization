# Optimization-Specific Data Analysis Findings

**Project:** Risk-Aware Multi-Period Hotel Overbooking Optimization Using Machine Learning and Genetic Algorithms

**Module:** CM4607 – Computational Intelligence

**Date:** 22 December 2026

## 1. Objective

The optimization-specific analysis investigates City Hotel booking characteristics, room-specific cancellation risks, revenue proxies, temporal outcomes and overlapping room-night demand. The findings support the design of the proposed machine learning and evolutionary optimization system.

## 2. Hotel and Room Category Selection

City Hotel contains 79,330 reservations, including 33,102 cancelled/no-show reservations, corresponding to a cancellation rate of 41.73%.

Room categories A, D and F contain 62,595, 11,768 and 1,791 reservations respectively. Together, they represent approximately 96.00% of City Hotel bookings.

These categories provide a practical scope for investigating heterogeneous cancellation risks, revenue characteristics and room capacity constraints.

## 3. Cancellation Risk

Cancellation rates for room categories A, D and F are 43.53%, 35.24% and 39.08% respectively.

The observed cancellation rate increases from 12.20% for lead times of seven days or fewer to 71.12% for lead times exceeding 365 days.

The findings support investigating individual booking cancellation probabilities rather than applying a uniform cancellation assumption to every reservation.

## 4. Revenue Characteristics

For positive-duration reservations with non-negative ADR, the median ADR values for categories A, D and F are 94.35, 132.27 and 189.46 respectively.

The corresponding median stay revenue proxies are 240.30, 405.40 and 554.10.

The maximum recorded ADR is 5,400, requiring robust treatment before revenue optimization. Historical ADR multiplied by stay duration is treated as a potential revenue proxy rather than verified realized revenue.

## 5. Multi-Period Room Requirements

Of the 78,999 positive-duration City Hotel reservations, approximately 83.20% involve stays longer than one night.

This supports modelling room availability across consecutive dates and accounting for overlapping reservations.

Room-night reconciliation confirmed 99,634, 25,485 and 3,130 non-cancelled room-nights for categories A, D and F respectively.

The historical concurrent demand proxy demonstrates variation across dates and room categories. These observations do not establish actual physical hotel capacity.

## 6. Temporal Outcome Analysis

The dataset contains 32,186 cancelled reservations, 916 no-show reservations and 46,228 checked-out reservations.

Approximately 94.18% of cancelled/no-show reservations have recorded outcomes more than one day before arrival.

This finding highlights the importance of defining the prediction and optimization decision time, ensuring historical outcomes are available before model training and preventing future information from entering predictive features.

Estimated booking dates are derived from recorded arrival dates and lead times and do not constitute complete historical booking snapshots.

## 7. Data Quality and Feature Availability

The analysis identified 25,902 identical rows beyond their first occurrence, 331 zero-night bookings, 167 records with zero recorded guests and 1,208 zero-ADR records.

Missing values were identified in the company, agent, country and children attributes.

Identical records will not be automatically removed because unique reservation identifiers are unavailable.

The reservation status and status date contain outcome-related information and must not be used as predictive inputs. Other potentially post-booking attributes require exclusion or further availability assessment.

The Non Refund deposit category has a cancellation rate of 99.81%. This unusually strong association requires investigation but does not independently establish data leakage.

## 8. Implications for the Proposed System

The findings support the following system design:

- City Hotel-specific cancellation probability prediction.
- Optimization of room categories A, D and F.
- Probabilistic simulation of future booking outcomes.
- Revenue-aware reservation acceptance decisions.
- Multi-period room capacity constraints.
- Risk-aware evolutionary optimization.
- Comparison against conventional booking acceptance strategies.

## 9. Validation and Reproducibility

The analysis generated 12 figures and 19 CSV tables without permanently modifying the raw dataset.

Room-night reconciliation passed for all three candidate room categories. Additional output-level checks confirmed consistency between detailed and summarized reservation and demand records.

## 10. Limitations

The dataset contains historical recorded reservations rather than complete unconstrained booking demand. Actual hotel capacity, operating costs and relocation costs are unavailable and must be explicitly modelled.

The recorded features may reflect booking amendments, and complete booking-time snapshots are unavailable.

The illustrative 14-day demand window was selected retrospectively for descriptive analysis and does not constitute an independent optimization evaluation.

Full-dataset descriptive statistics will not be used to tune predictive models or determine final operational parameters using future evaluation information.

## 11. Next Stage

Implement justified data preprocessing, feature engineering, temporal data partitioning and leakage-aware preparation for cancellation probability prediction.