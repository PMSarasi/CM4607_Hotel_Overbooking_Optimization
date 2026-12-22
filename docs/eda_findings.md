# Exploratory Data Analysis Findings

**Project:** Risk-Aware Multi-Period Hotel Overbooking Optimization Using Machine Learning and Genetic Algorithms  
**Module:** CM4607 – Computational Intelligence  
**Date:** 22 December 2026

## 1. Objective

Exploratory data analysis was conducted to investigate historical booking behaviour, cancellation risk, revenue-related characteristics and data quality. The findings support the design of the machine learning, uncertainty simulation and evolutionary optimization components.

## 2. Dataset Overview

The dataset contains 119,390 booking records and 32 attributes. Of these, 44,224 bookings (37.04%) were classified as cancelled, while 75,166 bookings (62.96%) were not cancelled.

The cancellation target includes cancellations and no-show outcomes.

## 3. Hotel-Specific Cancellation Behaviour

City Hotel contains 79,330 reservations and recorded a cancellation rate of 41.73%, compared with 27.76% for Resort Hotel, which contains 40,060 reservations.

City Hotel was selected as the primary experimental environment because of its larger number of historical reservations and higher observed cancellation rate.

These differences support investigating hotel-specific overbooking policies rather than applying a uniform booking limit.

## 4. Lead Time and Cancellation Risk

The observed cancellation rate increased from 9.63% for bookings made within seven days to 67.66% for bookings made more than 365 days in advance.

This association supports investigating lead time as an input feature for cancellation probability prediction. However, the observed relationship does not establish causation.

## 5. Temporal and Categorical Booking Patterns

Cancellation rates varied across arrival months, market segments, customer types, reserved room categories and previous cancellation history.

These findings support investigating reservation-specific cancellation probabilities rather than assigning a uniform cancellation probability to all reservations.

The predictive suitability of these features will be assessed during subsequent data preparation and model development.

## 6. Potential Data Leakage

The analysis identified an unusually high cancellation rate among non-refundable reservations.

Although a strong association does not establish data leakage, the availability and reliability of deposit type at the intended booking decision time require further investigation.

Outcome-related variables, including reservation status and reservation status date, must not be used as cancellation prediction inputs.

Other potentially post-booking variables will be assessed before finalizing the machine learning feature set.

## 7. Revenue-Related Characteristics

ADR ranged from -6.38 to 5,400, with a 99th percentile of 252. The complete dataset contained one negative ADR record and 1,959 zero ADR records.

These observations require investigation before ADR is incorporated into the operational revenue model.

The ADR visualization was restricted to non-negative values up to the 99th percentile for readability. This restriction did not modify the original dataset.

Historical ADR will be considered a revenue proxy rather than a verified booking-time price.

## 8. Length of Stay

The average length of stay was approximately 2.98 nights for City Hotel and 4.32 nights for Resort Hotel.

These differences support considering multi-day occupancy when modelling room capacity constraints.

Reservations may occupy rooms across multiple consecutive nights. Therefore, the proposed optimization approach must account for overlapping reservation intervals and room availability throughout each stay.

The length-of-stay visualization was restricted to the 99th percentile for readability without modifying the original dataset.

## 9. Data Quality

The analysis identified:

- 31,994 exact duplicate rows beyond their first occurrence.
- 715 zero-night bookings.
- 180 records with zero recorded guests when missing children values were treated as zero.
- 1,959 zero ADR records.
- One negative ADR record.
- Missing values in the children, country, agent and company attributes.

Identical records will not be automatically removed because the dataset does not provide unique booking identifiers to establish whether they represent duplicate reservations.

Data cleaning decisions will be finalized following City Hotel-specific analysis and consideration of the requirements of the machine learning and optimization components.

## 10. Implications for the Proposed System

The findings support investigating:

- Individual booking cancellation probability prediction.
- Hotel-specific overbooking policies.
- Future cancellation and arrival scenarios under uncertainty.
- Revenue-aware optimization.
- Room category-specific capacity constraints.
- Multi-day room occupancy and overlapping reservations.
- Risk-aware reservation acceptance decisions.

## 11. Reproducibility and Limitations

The EDA module generated 12 figures at 300 DPI and 10 supporting CSV tables without modifying the original dataset.

The generated outputs were reviewed alongside the initial dataset audit and terminal execution results.

The analysis is descriptive and does not establish causal relationships. Most feature-level analyses represent both hotels combined rather than City Hotel alone.

Full-dataset descriptive summaries will not be used to fit preprocessing transformations or tune predictive models. The prior exploratory inspection of the dataset will be acknowledged when defining the subsequent evaluation methodology.

Historical booking records do not directly establish physical hotel capacity, operational costs or unconstrained customer demand. These operational parameters must be explicitly defined and justified during simulation design.

The availability of historical reservation features at the intended booking decision time also requires further investigation.

## 12. Next Stage

Conduct City Hotel-specific optimization data analysis to investigate room category distributions, room-specific revenue characteristics, reservation intervals, temporal feature availability, daily arrival demand and concurrent room-night demand.

The resulting findings will support justified preprocessing decisions and the development of the machine learning, Monte Carlo simulation and Genetic Algorithm components.