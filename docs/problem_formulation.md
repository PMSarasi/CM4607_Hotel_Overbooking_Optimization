# Problem Formulation

## Project Title

Risk-Aware Multi-Period Hotel Overbooking Optimization Using Machine Learning and Genetic Algorithms

## Industry

Hospitality and Hotel Revenue Management.

## Problem Definition

Hotels experience revenue losses when customers cancel reservations and rooms remain unoccupied. Overbooking can reduce these losses, but excessive overbooking may result in insufficient room availability, guest relocation costs and customer dissatisfaction.

The problem becomes more complex when reservations have different cancellation probabilities, arrival dates, stay durations, room categories and expected revenues.

## Proposed Solution

An intelligent decision-support system integrating Machine Learning, Monte Carlo simulation and a Genetic Algorithm to optimize hotel reservation acceptance decisions under uncertainty.

## Main Objective

Maximize expected hotel profit while controlling overbooking risk and respecting operational constraints.

## Specific Objectives

1. Investigate historical hotel booking and cancellation patterns.
2. Develop and compare Machine Learning models for cancellation probability prediction.
3. Evaluate and calibrate predicted cancellation probabilities.
4. Simulate uncertain future booking outcomes using Monte Carlo simulation.
5. Develop a multi-period hotel environment.
6. Design and implement a Genetic Algorithm for reservation acceptance optimization.
7. Compare the proposed approach against conventional booking strategies.
8. Evaluate profitability, occupancy, overbooking risk and algorithm performance.

## Dataset

Hotel Booking Demand dataset obtained from Kaggle.

## Decision Variables

Binary reservation acceptance decisions:

- 1: Accept the reservation.
- 0: Reject the reservation.

## Optimization Considerations

- Expected accommodation revenue.
- Reservation cancellation uncertainty.
- Daily room availability.
- Reservation stay duration.
- Operational costs.
- Guest relocation costs.
- Overbooking risk.

## Evaluation

### Machine Learning

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Brier score
- Probability calibration

### Optimization

- Expected profit
- Occupancy rate
- Overbooking probability
- Expected guest relocations
- Algorithm convergence
- Computational execution time

## Proposed Baselines

- No-overbooking strategy.
- Fixed-percentage overbooking strategy.
- Probability-based greedy strategy.
- Random search optimization.

## Assumptions and Limitations

Actual hotel capacity, operating costs, relocation costs and rejected booking requests may not be available in the historical dataset. These must be represented through explicitly documented simulation assumptions where necessary.

Historical reservations will be used to construct experimental booking scenarios rather than treated as a complete record of market demand.

All assumptions and parameter values will be justified and evaluated through sensitivity analysis.