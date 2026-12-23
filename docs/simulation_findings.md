# Stage 09 — Hotel Environment and Monte Carlo Simulation Findings

## 1. Objective

Stage 09 establishes a reproducible simulation environment for risk-aware, multi-period hotel overbooking optimization. It integrates machine learning cancellation probabilities, reservation-level stay requirements, simulated hotel capacities, economic assumptions and stochastic show-up scenarios.

## 2. Hotel Environment Configuration

The simulated City Hotel contains three anonymized room categories: A, D and F.

| Parameter | Value |
|---|---:|
| Room A capacity | 150 |
| Room D capacity | 40 |
| Room F capacity | 5 |
| Total physical capacity | 195 |
| Room A nightly rate | EUR 88.50 |
| Room D nightly rate | EUR 114.30 |
| Room F nightly rate | EUR 171.00 |
| Operating cost ratio | 25% |
| Relocation cost ratio | 200% |
| Planning horizon | 14 nights |
| Candidate reservations | 100 |
| Maximum relocation probability | 5% |
| Random seed | 42 |

Room capacities and economic parameters represent experimental assumptions rather than verified hotel operating conditions. Nightly rates are derived from positive training-period ADR medians.

## 3. Reservation Candidate Selection

The candidate population was selected from the outcome-free optimizer reservation dataset using a predefined service-window selection procedure and reproducible room-stratified sampling.

The selected planning window covers 1–14 April 2017, with 15 April as the exclusive departure boundary.

- Eligible source reservations: 228
- Selected reservations: 100
- Room A reservations: 81
- Room D reservations: 12
- Room F reservations: 7
- Total requested room-nights: 240
- Mean predicted cancellation probability: 22.6268%
- Mean predicted show-up probability: 77.3732%

Each reservation represents one binary acceptance decision. The resulting chromosome contains 100 binary genes, producing a theoretical search space of 2^100, approximately 1.267651 × 10^30 possible solutions.

Candidate selection does not use actual cancellation outcomes or historical realized prices.

The decision environment represents a hypothetical static reservation batch rather than a reconstruction of historical online booking decisions.

## 4. Capacity Pressure Instances

Three capacity pressure instances were constructed using identical reservation candidates and physical hotel capacities. Existing committed occupancy was varied to create different levels of remaining capacity.

| Parameter | Low | Moderate | High |
|---|---:|---:|---:|
| Available A rooms | 24 | 17 | 13 |
| Available D rooms | 5 | 3 | 3 |
| Available F rooms | 5 | 4 | 3 |
| Total available rooms | 34 | 24 | 19 |
| All-show excess room-nights | 0 | 17 | 45 |
| Conservative feasible accepted reservations | 100 | 91 | 80 |

The moderate-pressure instance is designated as the primary optimization environment.

The low-pressure instance provides a feasible control condition, while moderate and high pressure introduce increasingly challenging capacity constraints.

## 5. Monte Carlo Scenario Generation

Two separate scenario partitions were generated using distinct NumPy SeedSequence random streams:

- Optimization: 200 scenarios per configuration.
- Evaluation: 2,000 scenarios per configuration.

Six scenario configurations were implemented:

1. Independent calibrated show-up probabilities.
2. Correlated calibrated show-up probabilities.
3. Adverse show-up probability adjustment.
4. Combined correlated and adverse conditions.
5. Raw machine learning probabilities.
6. Historical cancellation-rate probabilities.

Independent outcomes were generated using Bernoulli threshold sampling. Correlated outcomes were generated using a one-factor Gaussian copula with an assumed latent correlation of 0.25.

Adverse conditions increase individual show-up probabilities by five percentage points, clipped to the valid probability range.

Common random numbers support controlled comparisons between probability configurations and optimization methods.

Each simulated outcome applies to the reservation's complete stay.

## 6. Simulation Results

| Configuration | Expected show count | Optimization mean | Evaluation mean |
|---|---:|---:|---:|
| Independent | 77.373 | 77.670 | 77.396 |
| Correlated | 77.373 | 77.885 | 76.943 |
| Adverse | 82.373 | 82.955 | 82.429 |
| Correlated adverse | 82.373 | 83.070 | 81.959 |
| Raw ML | 77.812 | 78.185 | 77.856 |
| Historical | 74.162 | 74.875 | 74.118 |

The independent evaluation scenarios produced a standard deviation of approximately 4.073 showing reservations, compared with 15.126 under correlated conditions.

This demonstrates that similar marginal show-up probabilities can produce substantially different aggregate uncertainty.

## 7. Accept-All Capacity Risk

The following overload probabilities were calculated using the optimization scenario partition.

| Configuration | Low | Moderate | High |
|---|---:|---:|---:|
| Independent | 0% | 65% | 100% |
| Correlated | 0% | 60% | 89.5% |
| Adverse | 0% | 81% | 100% |
| Correlated adverse | 0% | 73.5% | 95% |
| Raw ML | 0% | 66% | 100% |
| Historical | 0% | 67.5% | 100% |

Under moderate pressure, introducing correlation increases mean excess room-nights from 1.160 to 3.485 despite reducing the observed overload probability from 65% to 60%.

Therefore, overload frequency and overload severity must be considered separately.

These findings motivate the development of a risk-aware Genetic Algorithm rather than unconditional reservation acceptance.

Capacity overload and excess room-nights must not be interpreted as actual relocated reservation counts.

## 8. Implementation and Validation

| Substage | Implementation | Passed | Failed |
|---|---|---:|---:|
| 09A | hotel_environment.py | 66 | 0 |
| 09B | reservation_selection.py | 64 | 0 |
| 09C | scenario_simulation.py | 171 | 0 |
| 09D | simulation_validation.py | 122 | 0 |
| Total | Cumulative checks | 423 | 0 |

The integrated validation independently reproduced all 12 scenario matrices and all 18 optimization capacity diagnostics.

All five protected input artifacts remained unchanged.

The cumulative validation count includes overlapping checks across substages and does not represent 423 distinct independent tests.

## 9. Generated Artifacts

All Stage 09 outputs are stored in results/optimization/:

- hotel_environment_config.json
- optimization_candidates.csv
- optimization_instances.json
- monte_carlo_scenarios.npz
- scenario_simulation_config.json
- simulation_validation_summary.json

## 10. Methodological Limitations

- Hotel capacities, economic costs and the relocation risk threshold are experimental assumptions.
- Existing committed occupancy is synthetic and deterministic.
- The simulation represents a hypothetical static reservation batch.
- The selected candidate window does not represent all possible hotel demand conditions.
- Independent simulation assumes conditional independence between reservations.
- Gaussian copula correlation is an assumed sensitivity parameter rather than an empirically estimated dependence structure.
- Latent Gaussian correlation differs from observed binary show-up correlation.
- The adverse probability shift is an experimental stress assumption.
- Finite Monte Carlo samples introduce sampling uncertainty.
- Simulated outcomes do not establish real-world hotel profitability.
- Evaluation scenarios must remain excluded from Genetic Algorithm tuning and solution selection.

## 11. Conclusion

Stage 09 successfully establishes a validated and reproducible stochastic hotel overbooking environment.

The resulting optimization problem contains a large combinatorial search space, multi-period capacity constraints, reservation-level uncertainty and alternative demand-pressure conditions.

The environment is ready for Stage 10, which will implement full-stay accommodation, relocation allocation, the mathematical fitness function and the Genetic Algorithm.