# Stage 10 — Genetic Algorithm Implementation Findings

## 1. Objective

Stage 10 implements a risk-aware Genetic Algorithm for multi-period hotel reservation acceptance optimization.

The objective is to maximize expected incremental financial contribution while controlling the probability of reservation relocation under uncertain customer cancellations.

The implementation integrates calibrated machine learning probabilities, Monte Carlo scenarios and evolutionary optimization.

## 2. Implementation

The complete implementation is contained in:

`notebooks/stage10_genetic_algorithm.ipynb`

The notebook includes mathematical formulation, full-stay allocation, financial evaluation, evolutionary search, experimental comparisons, integrated validation and reproducibility testing.

## 3. Optimization Configuration

| Parameter | Value |
|---|---:|
| Candidate reservations | 100 |
| Planning horizon | 14 nights |
| Room types | A, D, F |
| Chromosome representation | Binary |
| Chromosome length | 100 |
| Search space | 2^100 |
| Optimization scenarios | 200 |
| Reserved evaluation scenarios | 2,000 |
| Maximum empirical relocation probability | 5% |
| Population size | 60 |
| Generations | 60 |
| Tournament size | 3 |
| Crossover probability | 0.80 |
| Individual mutation probability | 0.30 |
| Gene mutation probability | 0.01 |
| Elite size | 2 |
| Random seeds | 42, 43, 44 |

The algorithm uses tournament selection, two-point crossover, bit-flip mutation, elitism and fitness caching through the DEAP framework.

## 4. Mathematical and Operational Design

Each binary chromosome represents the acceptance or rejection of 100 candidate reservations.

The full-stay allocation mechanism ensures that accommodated reservations have sufficient capacity throughout their complete stay.

Existing committed occupancy is protected, and physical room capacity cannot be exceeded.

The financial objective is defined as accommodated reservation revenue minus operating costs and relocation costs.

The lexicographic fitness function prioritizes feasibility, minimizes risk constraint violations and maximizes expected financial contribution.

## 5. Experimental Results

Nine experiments were conducted across three capacity-pressure environments and three random seeds.

| Pressure | Seed | Accepted | Expected contribution (EUR) | Improvement (%) | Relocation risk (%) |
|---|---:|---:|---:|---:|---:|
| Low | 42 | 100 | 13,379.80 | 0.00 | 0.00 |
| Low | 43 | 100 | 13,379.80 | 0.00 | 0.00 |
| Low | 44 | 100 | 13,379.80 | 0.00 | 0.00 |
| Moderate | 42 | 92 | 12,676.94 | 9.45 | 3.50 |
| Moderate | 43 | 93 | 12,248.12 | 5.74 | 4.00 |
| Moderate | 44 | 94 | 12,271.24 | 5.94 | 4.00 |
| High | 42 | 82 | 10,729.04 | 5.71 | 5.00 |
| High | 43 | 82 | 10,699.76 | 5.42 | 2.50 |
| High | 44 | 82 | 10,628.63 | 4.72 | 3.00 |

All nine final solutions satisfy the empirical 5% relocation risk constraint on the optimization scenarios.

Financial improvement is measured relative to the conservative reference within each capacity environment.

## 6. Selected Solution Comparison

| Pressure | Conservative contribution (EUR) | Accept-all contribution (EUR) | GA contribution (EUR) | GA risk (%) |
|---|---:|---:|---:|---:|
| Low | 13,379.80 | 13,379.80 | 13,379.80 | 0.00 |
| Moderate | 11,582.93 | 12,341.15 | 12,676.94 | 3.50 |
| High | 10,149.74 | 7,542.16 | 10,729.04 | 5.00 |

The selected solutions correspond to random seed 42 in all three environments.

Under low pressure, accepting all reservations is already optimal under the specified simulation assumptions.

Under moderate pressure, the selected GA improves contribution by approximately EUR 1,094.01 relative to the conservative reference.

Under high pressure, the selected GA improves contribution by approximately EUR 579.31 relative to the conservative reference.

Compared with uncontrolled acceptance, empirical relocation risk decreases from 65% to 3.5% under moderate pressure and from 100% to 5% under high pressure.

## 7. Cross-Seed Consistency

| Pressure | Mean improvement (%) | Contribution CV (%) | Feasible runs |
|---|---:|---:|---:|
| Low | 0.00 | 0.00 | 3/3 |
| Moderate | 7.04 | 1.95 | 3/3 |
| High | 5.28 | 0.48 | 3/3 |

All moderate- and high-pressure experiments improve upon their conservative references.

These results provide preliminary evidence of consistency across random seeds, although three seeds are insufficient to establish comprehensive stochastic robustness.

## 8. Convergence and Computational Efficiency

The combined runtime of the nine experiments is approximately 45.35 seconds.

Mean fitness cache hit rates range from 76.80% to 82.04%, demonstrating reduced redundant scenario-based evaluations.

The moderate-pressure seed-42 experiment achieves its final observed contribution at generation 23.

The moderate-pressure seed-44 experiment achieves its final observed contribution at generation 59, indicating that additional search effort may be beneficial.

Population diversity decreases substantially during evolution, suggesting potential premature convergence.

Observed convergence does not establish global optimality under moderate or high pressure.

## 9. Validation and Reproducibility

| Validation section | Passed | Failed |
|---|---:|---:|
| Full-stay allocation | 52 | 0 |
| Financial and fitness | 79 | 0 |
| GA components | 39 | 0 |
| Preliminary GA | 16 | 0 |
| Final integrated validation | 382 | 0 |
| Deterministic reproducibility | 10 | 0 |
| Export verification | 43 | 0 |
| Total | 621 | 0 |

All nine final chromosomes were re-evaluated outside the fitness cache using the original optimization scenarios.

The maximum recorded solution replay difference was zero.

The moderate-pressure seed-42 experiment reproduced the same chromosome, fitness, operational metrics, cache statistics and generation history.

All six protected Stage 09 artifacts remained unchanged.

The validation count represents recorded implementation checks, including overlapping and repeated checks, rather than independent statistical experiments.

## 10. Generated Artifacts

The following consolidated artifacts were exported to `results/optimization/`:

| Artifact | Content |
|---|---|
| ga_run_summary.csv | Nine experimental result records |
| ga_convergence.csv | 549 generation history records |
| ga_selected_solutions.json | Three selected chromosomes, configuration, hashes and validation metadata |

All three artifacts were successfully reloaded and verified.

The JSON records 578 pre-export validation checks. The additional 43 post-export verification checks are documented in the notebook.

## 11. Limitations

- The empirical risk constraint is evaluated using only 200 optimization scenarios.
- The selected high-pressure solution reaches the 5% empirical risk boundary.
- Declining population diversity introduces potential premature convergence.
- Only three evolutionary random seeds are examined per environment.
- Global optimality is not established under moderate and high pressure.
- The experiment represents one hypothetical static reservation batch.
- Hotel capacities, prices, operating costs, relocation costs and existing commitments are simulated assumptions.
- Optimization performance depends on cancellation probability quality and scenario assumptions.
- The current reference comparisons do not isolate the individual contribution of machine learning and evolutionary optimization.
- The results do not establish actual hotel profitability or real-world generalizability.

## 12. Transition to Stage 11

The selected chromosomes are preserved for evaluation using 2,000 reserved Monte Carlo scenarios.

Stage 11 will investigate stronger baseline comparisons, machine learning ablation, independent scenario performance, uncertainty and sensitivity to operational assumptions.

No reserved evaluation scenarios were used for Stage 10 optimization or solution selection.

**Stage 10 Status: Technical implementation, experimental analysis, validation and artifact export completed.**