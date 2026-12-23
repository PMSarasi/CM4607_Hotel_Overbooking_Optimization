
"""
CM4607 Computational Intelligence Coursework

Stage 09C - Monte Carlo Scenario Simulation

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Responsibilities:
    1. Load verified optimization candidates and instances.
    2. Simulate independent reservation show-up outcomes.
    3. Simulate correlated show-up outcomes.
    4. Construct adverse probability stress scenarios.
    5. Support raw and historical probability sensitivity.
    6. Separate optimization and evaluation random samples.
    7. Preserve common random numbers for fair comparisons.
    8. Validate scenario integrity and statistical behaviour.

Important:
    One binary show-up outcome is generated per reservation
    per scenario. The outcome applies to the complete stay.

    Actual historical cancellation outcomes are not used.
"""

import json

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.special import ndtr

from src.hotel_environment import (
    HotelConfig,
    ROOM_TYPES,
    EXPECTED_COLUMNS,
    FORBIDDEN_COLUMNS,
    file_hash,
    require
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "results/optimization"

ENVIRONMENT_CONFIG_PATH = (
    OUTPUT_DIR / "hotel_environment_config.json"
)

CANDIDATE_PATH = (
    OUTPUT_DIR / "optimization_candidates.csv"
)

INSTANCE_CONFIG_PATH = (
    OUTPUT_DIR / "optimization_instances.json"
)

SCENARIO_PATH = (
    OUTPUT_DIR / "monte_carlo_scenarios.npz"
)

SCENARIO_CONFIG_PATH = (
    OUTPUT_DIR / "scenario_simulation_config.json"
)


# ============================================================
# 2. SIMULATION CONFIGURATION
# ============================================================

PRIMARY_SCENARIO = "independent"

LATENT_CORRELATION = 0.25

ADVERSE_SHOW_SHIFT = 0.05

TOLERANCE = 1e-10

SCENARIO_NAMES = (
    "independent",
    "correlated",
    "adverse",
    "correlated_adverse",
    "raw",
    "historical"
)

PARTITIONS = (
    "optimization",
    "evaluation"
)


# ============================================================
# 3. VALIDATION UTILITIES
# ============================================================

class ValidationTracker:

    def __init__(self):

        self.checks = []

    def check(self, name, condition):

        passed = bool(condition)

        self.checks.append({
            "check": name,
            "status": "PASS" if passed else "FAIL"
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

        require(passed, name)

    @property
    def passed(self):

        return sum(
            item["status"] == "PASS"
            for item in self.checks
        )

    @property
    def failed(self):

        return sum(
            item["status"] == "FAIL"
            for item in self.checks
        )


def load_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


# ============================================================
# 4. LOAD VERIFIED STAGE 09 INPUTS
# ============================================================

def load_inputs(tracker):

    required_paths = [
        ENVIRONMENT_CONFIG_PATH,
        CANDIDATE_PATH,
        INSTANCE_CONFIG_PATH
    ]

    for path in required_paths:

        tracker.check(
            f"Required input exists: {path.name}",
            path.is_file()
        )

    environment = load_json(
        ENVIRONMENT_CONFIG_PATH
    )

    instances = load_json(
        INSTANCE_CONFIG_PATH
    )

    tracker.check(
        "Stage 09A completed successfully",
        environment["status"]
        == "hotel_environment_initialized"
    )

    tracker.check(
        "Stage 09B completed successfully",
        instances["status"]
        == "optimization_instances_initialized"
    )

    tracker.check(
        "Stage 09A contains no failed checks",
        environment["validation_checks_failed"] == 0
    )

    tracker.check(
        "Stage 09B contains no failed checks",
        instances["validation_checks_failed"] == 0
    )

    tracker.check(
        "Environment configuration integrity preserved",
        file_hash(ENVIRONMENT_CONFIG_PATH)
        == instances["environment_config_sha256"]
    )

    tracker.check(
        "Candidate dataset integrity preserved",
        file_hash(CANDIDATE_PATH)
        == instances["candidate_sha256"]
    )

    config = HotelConfig(
        **environment["configuration"]
    )

    candidates = pd.read_csv(
        CANDIDATE_PATH,
        parse_dates=[
            "estimated_booking_date",
            "arrival_date",
            "departure_date"
        ]
    )

    return config, candidates, instances


# ============================================================
# 5. VALIDATE CANDIDATES AND OPERATIONAL MATRICES
# ============================================================

def validate_inputs(
    config,
    candidates,
    instances,
    tracker
):

    n = len(candidates)

    tracker.check(
        "Expected candidate population",
        n == config.target_candidate_count
        == instances["candidate_count"]
    )

    tracker.check(
        "Exact outcome-free candidate schema",
        candidates.columns.tolist()
        == list(EXPECTED_COLUMNS)
    )

    tracker.check(
        "No forbidden outcome or historical price columns",
        not set(FORBIDDEN_COLUMNS).intersection(
            candidates.columns
        )
    )

    tracker.check(
        "Unique candidate identifiers",
        candidates["record_id"].is_unique
    )

    tracker.check(
        "Candidate chromosome ordering preserved",
        candidates["record_id"].tolist()
        == instances["candidate_record_order"]
    )

    tracker.check(
        "No missing candidate information",
        candidates.notna().all().all()
    )

    tracker.check(
        "Correct probability timing interpretation",
        set(candidates["probability_basis"])
        == {"estimated_booking_time_unconditional"}
    )

    tracker.check(
        "No actual outcomes used in instance construction",
        instances["decision_model"][
            "actual_outcomes_used"
        ] is False
    )

    tracker.check(
        "Room category ordering preserved",
        instances["room_type_order"]
        == list(ROOM_TYPES)
    )

    probability_pairs = [
        ("p_cancel", "p_show"),
        ("p_cancel_raw", "p_show_raw"),
        (
            "p_cancel_historical",
            "p_show_historical"
        )
    ]

    for cancel_col, show_col in probability_pairs:

        cancel = candidates[
            cancel_col
        ].to_numpy(dtype=float)

        show = candidates[
            show_col
        ].to_numpy(dtype=float)

        tracker.check(
            f"Valid probabilities: {show_col}",
            np.isfinite(cancel).all()
            and np.isfinite(show).all()
            and np.all((cancel >= 0) & (cancel <= 1))
            and np.all((show >= 0) & (show <= 1))
        )

        tracker.check(
            f"Complementary probabilities: {show_col}",
            np.allclose(
                cancel + show,
                1.0,
                atol=TOLERANCE,
                rtol=0
            )
        )

    occupancy = np.asarray(
        instances["candidate_occupancy_matrix"],
        dtype=np.int64
    )

    room_indices = np.asarray(
        instances["candidate_room_indices"],
        dtype=np.int64
    )

    dates = pd.DatetimeIndex(
        pd.to_datetime(
            instances["planning_nights"]
        )
    )

    tracker.check(
        "Planning horizon dimensions preserved",
        occupancy.shape
        == (n, config.planning_horizon_days)
        and len(dates)
        == config.planning_horizon_days
    )

    tracker.check(
        "Planning nights consecutive",
        dates.equals(
            pd.date_range(
                start=dates[0],
                periods=config.planning_horizon_days,
                freq="D"
            )
        )
    )

    tracker.check(
        "Occupancy matrix contains binary values",
        np.isin(occupancy, [0, 1]).all()
    )

    reconstructed_occupancy = (
        (
            dates.to_numpy()[None, :]
            >= candidates[
                "arrival_date"
            ].to_numpy()[:, None]
        )
        &
        (
            dates.to_numpy()[None, :]
            < candidates[
                "departure_date"
            ].to_numpy()[:, None]
        )
    ).astype(np.int64)

    tracker.check(
        "Occupancy independently reconstructed",
        np.array_equal(
            occupancy,
            reconstructed_occupancy
        )
    )

    tracker.check(
        "Every complete stay preserved",
        np.array_equal(
            occupancy.sum(axis=1),
            candidates["total_nights"].to_numpy()
        )
    )

    tracker.check(
        "Room index dimensions correct",
        room_indices.shape == (n,)
    )

    expected_room_indices = (
        candidates["reserved_room_type"]
        .map({
            room: i
            for i, room in enumerate(ROOM_TYPES)
        })
        .to_numpy()
    )

    tracker.check(
        "Room indices independently reconstructed",
        np.array_equal(
            room_indices,
            expected_room_indices
        )
    )

    demand = np.stack([
        occupancy[room_indices == i].sum(axis=0)
        for i in range(len(ROOM_TYPES))
    ])

    for name, instance in instances[
        "instances"
    ].items():

        tracker.check(
            f"{name}: requested demand preserved",
            np.array_equal(
                demand,
                np.asarray(
                    instance["requested_demand_matrix"]
                )
            )
        )

        physical = np.asarray(
            instance["physical_capacity_matrix"]
        )

        committed = np.asarray(
            instance["committed_occupancy_matrix"]
        )

        available = np.asarray(
            instance["available_capacity_matrix"]
        )

        tracker.check(
            f"{name}: capacity accounting preserved",
            physical.shape
            == committed.shape
            == available.shape
            == demand.shape
            and np.array_equal(
                physical,
                committed + available
            )
            and np.all(committed >= 0)
            and np.all(available > 0)
        )

    tracker.check(
        "Valid latent correlation assumption",
        0 <= LATENT_CORRELATION < 1
    )

    tracker.check(
        "Valid adverse probability shift",
        0 < ADVERSE_SHOW_SHIFT < 1
    )

    tracker.check(
        "Separate scenario sample sizes valid",
        config.optimization_scenarios > 0
        and config.evaluation_scenarios
        > config.optimization_scenarios
    )

    return occupancy, room_indices


# ============================================================
# 6. PROBABILITY CONFIGURATIONS
# ============================================================

def build_probability_configurations(
    candidates,
    tracker
):

    calibrated = candidates[
        "p_show"
    ].to_numpy(dtype=float)

    raw = candidates[
        "p_show_raw"
    ].to_numpy(dtype=float)

    historical = candidates[
        "p_show_historical"
    ].to_numpy(dtype=float)

    adverse = np.clip(
        calibrated + ADVERSE_SHOW_SHIFT,
        0.0,
        1.0
    )

    probabilities = {
        "independent": calibrated.copy(),
        "correlated": calibrated.copy(),
        "adverse": adverse.copy(),
        "correlated_adverse": adverse.copy(),
        "raw": raw.copy(),
        "historical": historical.copy()
    }

    for name, values in probabilities.items():

        tracker.check(
            f"{name}: valid probability configuration",
            values.shape == (len(candidates),)
            and np.isfinite(values).all()
            and np.all(
                (values >= 0) & (values <= 1)
            )
        )

    tracker.check(
        "Correlated scenario preserves marginal probabilities",
        np.array_equal(
            probabilities["independent"],
            probabilities["correlated"]
        )
    )

    tracker.check(
        "Adverse probabilities never decrease show-up risk",
        np.all(adverse >= calibrated)
    )

    tracker.check(
        "Adverse shift applied correctly",
        np.allclose(
            adverse,
            np.minimum(
                calibrated + ADVERSE_SHOW_SHIFT,
                1.0
            ),
            atol=TOLERANCE,
            rtol=0
        )
    )

    tracker.check(
        "Historical probability baseline constant",
        np.allclose(
            historical,
            historical[0],
            atol=TOLERANCE,
            rtol=0
        )
    )

    return probabilities


# ============================================================
# 7. INDEPENDENT RANDOM STREAMS
# ============================================================

def build_random_streams(
    config,
    candidate_count
):
    """
    SeedSequence creates separate reproducible streams
    for optimization and evaluation.

    Common random numbers are reused within each
    partition for fair configuration comparisons.
    """

    root_seed = np.random.SeedSequence(
        config.random_seed
    )

    optimization_seed, evaluation_seed = (
        root_seed.spawn(2)
    )

    seed_sequences = {
        "optimization": optimization_seed,
        "evaluation": evaluation_seed
    }

    scenario_counts = {
        "optimization":
            config.optimization_scenarios,

        "evaluation":
            config.evaluation_scenarios
    }

    streams = {}

    for partition in PARTITIONS:

        rng = np.random.default_rng(
            seed_sequences[partition]
        )

        n_scenarios = scenario_counts[
            partition
        ]

        individual_normal = rng.standard_normal(
            (n_scenarios, candidate_count)
        )

        common_normal = rng.standard_normal(
            (n_scenarios, 1)
        )

        # Standard normal CDF transforms independent
        # normal variables into uniform variables.

        independent_uniform = ndtr(
            individual_normal
        )

        # One-factor Gaussian copula.
        # The common factor creates positive dependence.

        correlated_normal = (
            np.sqrt(LATENT_CORRELATION)
            * common_normal
            +
            np.sqrt(1.0 - LATENT_CORRELATION)
            * individual_normal
        )

        correlated_uniform = ndtr(
            correlated_normal
        )

        streams[partition] = {
            "independent_uniform":
                independent_uniform,

            "correlated_uniform":
                correlated_uniform,

            "spawn_key":
                list(
                    seed_sequences[
                        partition
                    ].spawn_key
                )
        }

    return streams


# ============================================================
# 8. MONTE CARLO SHOW-UP GENERATION
# ============================================================

def generate_scenarios(
    streams,
    probabilities
):
    """
    X[s, i] = 1 if reservation i shows up in scenario s.

    X[s, i] = 0 if reservation i cancels or does not show.

    A single reservation-level outcome applies to
    every night of that reservation's complete stay.
    """

    scenarios = {}

    for partition in PARTITIONS:

        for name in SCENARIO_NAMES:

            correlated = name in (
                "correlated",
                "correlated_adverse"
            )

            uniform_key = (
                "correlated_uniform"
                if correlated
                else "independent_uniform"
            )

            uniforms = streams[
                partition
            ][uniform_key]

            p_show = probabilities[name]

            outcomes = (
                uniforms < p_show[None, :]
            ).astype(np.uint8)

            key = f"{partition}__{name}"

            scenarios[key] = outcomes

    return scenarios


# ============================================================
# 9. SCENARIO STRUCTURAL VALIDATION
# ============================================================

def validate_scenarios(
    config,
    candidates,
    streams,
    probabilities,
    scenarios,
    tracker
):

    expected_counts = {
        "optimization":
            config.optimization_scenarios,

        "evaluation":
            config.evaluation_scenarios
    }

    tracker.check(
        "Expected number of scenario matrices",
        len(scenarios)
        == len(PARTITIONS) * len(SCENARIO_NAMES)
    )

    tracker.check(
        "Optimization and evaluation seed streams distinct",
        streams["optimization"]["spawn_key"]
        != streams["evaluation"]["spawn_key"]
    )

    for partition in PARTITIONS:

        for uniform_key in (
            "independent_uniform",
            "correlated_uniform"
        ):

            uniforms = streams[
                partition
            ][uniform_key]

            tracker.check(
                f"{partition}: valid {uniform_key}",
                np.isfinite(uniforms).all()
                and np.all(
                    (uniforms >= 0)
                    & (uniforms <= 1)
                )
            )

        for name in SCENARIO_NAMES:

            key = f"{partition}__{name}"

            outcomes = scenarios[key]

            tracker.check(
                f"{key}: correct scenario dimensions",
                outcomes.shape
                == (
                    expected_counts[partition],
                    len(candidates)
                )
            )

            tracker.check(
                f"{key}: binary reservation outcomes",
                outcomes.dtype == np.uint8
                and np.isin(
                    outcomes,
                    [0, 1]
                ).all()
            )

        independent = scenarios[
            f"{partition}__independent"
        ]

        adverse = scenarios[
            f"{partition}__adverse"
        ]

        correlated = scenarios[
            f"{partition}__correlated"
        ]

        correlated_adverse = scenarios[
            f"{partition}__correlated_adverse"
        ]

        tracker.check(
            f"{partition}: adverse common-random-number ordering",
            np.all(adverse >= independent)
        )

        tracker.check(
            f"{partition}: correlated adverse ordering",
            np.all(
                correlated_adverse >= correlated
            )
        )

    n_optimization = (
        config.optimization_scenarios
    )

    for name in SCENARIO_NAMES:

        tracker.check(
            f"{name}: evaluation sample not copied from optimization",
            not np.array_equal(
                scenarios[
                    f"optimization__{name}"
                ],
                scenarios[
                    f"evaluation__{name}"
                ][:n_optimization]
            )
        )

    # Replay the complete simulation using the same seed.

    replay_streams = build_random_streams(
        config,
        len(candidates)
    )

    replay_scenarios = generate_scenarios(
        replay_streams,
        probabilities
    )

    tracker.check(
        "All scenario matrices exactly reproducible",
        all(
            np.array_equal(
                scenarios[key],
                replay_scenarios[key]
            )
            for key in scenarios
        )
    )


# ============================================================
# 10. STATISTICAL SCENARIO DIAGNOSTICS
# ============================================================

def mean_pairwise_correlation(outcomes):

    values = outcomes.astype(float)

    standard_deviations = values.std(
        axis=0
    )

    valid = standard_deviations > 0

    if valid.sum() < 2:

        return None

    correlation = np.corrcoef(
        values[:, valid],
        rowvar=False
    )

    upper = correlation[
        np.triu_indices(
            correlation.shape[0],
            k=1
        )
    ]

    return float(upper.mean())


def summarize_scenarios(
    scenarios,
    probabilities,
    tracker
):

    summaries = {}

    for partition in PARTITIONS:

        for name in SCENARIO_NAMES:

            key = f"{partition}__{name}"

            outcomes = scenarios[key]

            p_show = probabilities[name]

            scenario_count = outcomes.shape[0]

            empirical_probabilities = (
                outcomes.mean(axis=0)
            )

            marginal_errors = (
                empirical_probabilities - p_show
            )

            total_show = outcomes.sum(
                axis=1,
                dtype=np.int64
            )

            expected_total = float(
                p_show.sum()
            )

            observed_total = float(
                total_show.mean()
            )

            observed_sd = float(
                total_show.std(ddof=1)
            )

            independent_theoretical_sd = float(
                np.sqrt(
                    np.sum(
                        p_show * (1.0 - p_show)
                    )
                )
            )

            # Monte Carlo standard error of the
            # estimated mean number of showing customers.
            # Uses scenario-level variation, allowing
            # dependence between reservations.

            mean_standard_error = (
                observed_sd
                / np.sqrt(scenario_count)
            )

            mean_error = (
                observed_total - expected_total
            )

            if mean_standard_error > 0:

                mean_z_score = (
                    mean_error
                    / mean_standard_error
                )

            else:

                mean_z_score = None

            marginal_standard_errors = np.sqrt(
                p_show
                * (1.0 - p_show)
                / scenario_count
            )

            nonzero_se = (
                marginal_standard_errors > 0
            )

            standardized_errors = np.zeros_like(
                p_show
            )

            standardized_errors[
                nonzero_se
            ] = (
                marginal_errors[nonzero_se]
                /
                marginal_standard_errors[
                    nonzero_se
                ]
            )

            deterministic_error_count = int(
                np.sum(
                    (~nonzero_se)
                    &
                    (
                        np.abs(marginal_errors)
                        > TOLERANCE
                    )
                )
            )

            tracker.check(
                f"{key}: deterministic marginals respected",
                deterministic_error_count == 0
            )

            tracker.check(
                f"{key}: total showing customers valid",
                np.all(total_show >= 0)
                and np.all(
                    total_show <= outcomes.shape[1]
                )
            )

            summary = {
                "partition": partition,

                "configuration": name,

                "scenario_count":
                    int(scenario_count),

                "candidate_count":
                    int(outcomes.shape[1]),

                "target_mean_show_probability":
                    float(p_show.mean()),

                "empirical_mean_show_probability":
                    float(outcomes.mean()),

                "expected_showing_reservations":
                    expected_total,

                "simulated_mean_showing_reservations":
                    observed_total,

                "mean_showing_reservation_error":
                    float(mean_error),

                "showing_reservations_sd":
                    observed_sd,

                "independent_theoretical_sd":
                    independent_theoretical_sd,

                "mean_standard_error":
                    float(mean_standard_error),

                "mean_z_score":
                    (
                        float(mean_z_score)
                        if mean_z_score is not None
                        else None
                    ),

                "marginal_probability_mae":
                    float(
                        np.abs(
                            marginal_errors
                        ).mean()
                    ),

                "maximum_marginal_probability_error":
                    float(
                        np.abs(
                            marginal_errors
                        ).max()
                    ),

                "marginals_outside_four_standard_errors":
                    int(
                        np.sum(
                            np.abs(
                                standardized_errors
                            ) > 4
                        )
                    ),

                "mean_pairwise_binary_correlation":
                    mean_pairwise_correlation(
                        outcomes
                    ),

                "showing_reservations_min":
                    int(total_show.min()),

                "showing_reservations_p05":
                    float(
                        np.quantile(
                            total_show,
                            0.05
                        )
                    ),

                "showing_reservations_median":
                    float(
                        np.median(total_show)
                    ),

                "showing_reservations_p95":
                    float(
                        np.quantile(
                            total_show,
                            0.95
                        )
                    ),

                "showing_reservations_max":
                    int(total_show.max())
            }

            summaries[key] = summary

    return summaries


# ============================================================
# 11. STATISTICAL WARNING REPORT
# ============================================================

def collect_statistical_warnings(
    summaries
):
    """
    Statistical deviations are reported rather than
    repeatedly changing seeds to obtain favourable results.

    Structural failures stop execution. Sampling variation
    is treated as a diagnostic requiring interpretation.
    """

    warnings = []

    for key, summary in summaries.items():

        z = summary["mean_z_score"]

        if z is not None and abs(z) > 4:

            warnings.append(
                f"{key}: simulated mean differs from "
                "its theoretical expectation by more "
                "than four Monte Carlo standard errors."
            )

        outside = summary[
            "marginals_outside_four_standard_errors"
        ]

        if outside > 0:

            warnings.append(
                f"{key}: {outside} reservation "
                "marginal estimates lie outside "
                "four binomial standard errors."
            )

    for partition in PARTITIONS:

        independent = summaries[
            f"{partition}__independent"
        ]

        correlated = summaries[
            f"{partition}__correlated"
        ]

        if (
            correlated["showing_reservations_sd"]
            <= independent["showing_reservations_sd"]
        ):

            warnings.append(
                f"{partition}: correlated total-show "
                "variability is not greater than "
                "independent variability in this sample."
            )

        independent_corr = independent[
            "mean_pairwise_binary_correlation"
        ]

        correlated_corr = correlated[
            "mean_pairwise_binary_correlation"
        ]

        if (
            independent_corr is not None
            and correlated_corr is not None
            and correlated_corr <= independent_corr
        ):

            warnings.append(
                f"{partition}: empirical correlated "
                "binary dependence is not greater "
                "than independent dependence."
            )

    return warnings


# ============================================================
# 12. CONVERT SHOW-UPS TO MULTI-NIGHT ROOM DEMAND
# ============================================================

def calculate_room_night_demand(
    outcomes,
    occupancy,
    room_indices,
    chromosome=None
):
    """
    Convert reservation-level show-up outcomes into
    room-category/night demand.

    Parameters
    ----------
    outcomes:
        Scenario x reservation binary show-up matrix.

    occupancy:
        Reservation x planning-night binary matrix.

    room_indices:
        Room category index for every reservation.

    chromosome:
        Optional binary acceptance decision.
        If omitted, all candidates are accepted.

    Returns
    -------
    demand:
        Scenario x room category x planning night.

    Important:
        This is requested showing demand, not actual
        accommodated occupancy after relocation.
    """

    outcomes = np.asarray(outcomes)

    occupancy = np.asarray(occupancy)

    room_indices = np.asarray(room_indices)

    require(
        outcomes.ndim == 2
        and occupancy.ndim == 2
        and outcomes.shape[1] == occupancy.shape[0],
        "Scenario and occupancy dimensions incompatible."
    )

    require(
        room_indices.shape
        == (occupancy.shape[0],),
        "Invalid room index dimensions."
    )

    require(
        np.isin(
            room_indices,
            np.arange(len(ROOM_TYPES))
        ).all(),
        "Invalid room category index."
    )

    require(
        np.isin(outcomes, [0, 1]).all()
        and np.isin(occupancy, [0, 1]).all(),
        "Scenario and occupancy matrices must be binary."
    )

    if chromosome is None:

        chromosome = np.ones(
            occupancy.shape[0],
            dtype=np.int64
        )

    else:

        chromosome = np.asarray(
            chromosome
        )

    require(
        chromosome.shape
        == (occupancy.shape[0],),
        "Invalid chromosome dimensions."
    )

    require(
        np.isin(chromosome, [0, 1]).all(),
        "Chromosome must contain binary decisions."
    )

    active = (
        outcomes.astype(np.int64)
        * chromosome.astype(np.int64)[None, :]
    )

    demand = np.zeros(
        (
            outcomes.shape[0],
            len(ROOM_TYPES),
            occupancy.shape[1]
        ),
        dtype=np.int64
    )

    for index in range(len(ROOM_TYPES)):

        mask = room_indices == index

        demand[:, index, :] = (
            active[:, mask]
            @ occupancy[mask].astype(np.int64)
        )

    return demand


# ============================================================
# 13. OPERATIONAL DEMAND VALIDATION
# ============================================================

def validate_demand_conversion(
    candidates,
    instances,
    occupancy,
    room_indices,
    scenarios,
    tracker
):

    n = len(candidates)

    # Synthetic test: one three-night reservation.
    # If it shows up, all three nights must be occupied.

    synthetic_outcomes = np.array([
        [1],
        [0]
    ])

    synthetic_occupancy = np.array([
        [1, 1, 1, 0]
    ])

    synthetic_rooms = np.array([0])

    synthetic_demand = calculate_room_night_demand(
        synthetic_outcomes,
        synthetic_occupancy,
        synthetic_rooms
    )

    tracker.check(
        "Synthetic showing reservation occupies complete stay",
        np.array_equal(
            synthetic_demand[0, 0],
            np.array([1, 1, 1, 0])
        )
    )

    tracker.check(
        "Synthetic cancellation consumes no room-nights",
        synthetic_demand[1].sum() == 0
    )

    all_show = np.ones(
        (1, n),
        dtype=np.uint8
    )

    no_show = np.zeros(
        (1, n),
        dtype=np.uint8
    )

    accept_all_demand = calculate_room_night_demand(
        all_show,
        occupancy,
        room_indices
    )

    expected_demand = np.asarray(
        instances["instances"]["moderate"][
            "requested_demand_matrix"
        ]
    )

    tracker.check(
        "All-show demand matches Stage 09B",
        np.array_equal(
            accept_all_demand[0],
            expected_demand
        )
    )

    zero_show_demand = calculate_room_night_demand(
        no_show,
        occupancy,
        room_indices
    )

    tracker.check(
        "All cancellations produce zero candidate demand",
        np.all(zero_show_demand == 0)
    )

    reject_all_demand = calculate_room_night_demand(
        all_show,
        occupancy,
        room_indices,
        chromosome=np.zeros(
            n,
            dtype=np.uint8
        )
    )

    tracker.check(
        "Reject-all chromosome produces zero demand",
        np.all(reject_all_demand == 0)
    )

    stay_lengths = candidates[
        "total_nights"
    ].to_numpy(dtype=np.int64)

    for key, outcomes in scenarios.items():

        demand = calculate_room_night_demand(
            outcomes,
            occupancy,
            room_indices
        )

        expected_room_nights = (
            outcomes.astype(np.int64)
            @ stay_lengths
        )

        tracker.check(
            f"{key}: complete-stay room-night reconciliation",
            np.array_equal(
                demand.sum(axis=(1, 2)),
                expected_room_nights
            )
        )

        tracker.check(
            f"{key}: showing demand bounded by requested demand",
            np.all(demand >= 0)
            and np.all(
                demand <= expected_demand[None, :, :]
            )
        )

    # Conservative Stage 09B references must remain
    # feasible under every simulated showing outcome.

    for name, instance in instances[
        "instances"
    ].items():

        chromosome = np.asarray(
            instance["feasible_reference"][
                "chromosome"
            ],
            dtype=np.uint8
        )

        available = np.asarray(
            instance["available_capacity_matrix"]
        )

        reference_demand = calculate_room_night_demand(
            all_show,
            occupancy,
            room_indices,
            chromosome
        )

        tracker.check(
            f"{name}: conservative reference remains feasible",
            np.all(
                reference_demand
                <= available[None, :, :]
            )
        )


# ============================================================
# 14. ACCEPT-ALL CAPACITY PRESSURE DIAGNOSTICS
# ============================================================

def summarize_capacity_pressure(
    instances,
    occupancy,
    room_indices,
    scenarios
):
    """
    Diagnostic accept-all experiment.

    Reports the probability that showing demand exceeds
    available capacity in at least one room-night slot.

    Excess room-nights are NOT relocated reservations.

    The actual relocation allocation and economic
    objective will be implemented in Stage 10.
    """

    results = []

    # Only optimization scenarios are used for the
    # capacity-pressure diagnostic at this stage.

    for scenario_name in SCENARIO_NAMES:

        outcomes = scenarios[
            f"optimization__{scenario_name}"
        ]

        demand = calculate_room_night_demand(
            outcomes,
            occupancy,
            room_indices
        )

        for instance_name, instance in instances[
            "instances"
        ].items():

            available = np.asarray(
                instance["available_capacity_matrix"]
            )

            excess = np.maximum(
                demand - available[None, :, :],
                0
            )

            overload_event = (
                excess > 0
            ).any(axis=(1, 2))

            total_excess = excess.sum(
                axis=(1, 2)
            )

            results.append({
                "partition":
                    "optimization",

                "scenario_configuration":
                    scenario_name,

                "instance":
                    instance_name,

                "scenario_count":
                    int(outcomes.shape[0]),

                "accept_all_overload_probability":
                    float(overload_event.mean()),

                "mean_excess_room_nights":
                    float(total_excess.mean()),

                "maximum_excess_room_nights":
                    int(total_excess.max())
            })

    return results


# ============================================================
# 15. VALIDATE PRESSURE DIAGNOSTICS
# ============================================================

def validate_pressure_diagnostics(
    diagnostics,
    instances,
    tracker
):

    for name in SCENARIO_NAMES:

        rows = {
            item["instance"]: item

            for item in diagnostics

            if item["scenario_configuration"]
            == name
        }

        low = rows["low"]

        moderate = rows["moderate"]

        high = rows["high"]

        tracker.check(
            f"{name}: overload probability increases with pressure",
            low["accept_all_overload_probability"]
            <= moderate["accept_all_overload_probability"]
            <= high["accept_all_overload_probability"]
        )

        tracker.check(
            f"{name}: expected excess increases with pressure",
            low["mean_excess_room_nights"]
            <= moderate["mean_excess_room_nights"]
            <= high["mean_excess_room_nights"]
        )

        if instances["instances"]["low"][
            "all_show_accept_all_feasible"
        ]:

            tracker.check(
                f"{name}: feasible low-pressure control has zero overload",
                low["accept_all_overload_probability"] == 0
                and low["mean_excess_room_nights"] == 0
            )


# ============================================================
# 16. SAVE SCENARIO ARCHIVE
# ============================================================

def save_scenario_archive(
    candidates,
    probabilities,
    scenarios,
    tracker
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    payload = {
        "candidate_record_ids":
            candidates["record_id"].to_numpy(
                dtype=str
            )
    }

    for name, values in probabilities.items():

        payload[
            f"probability__{name}"
        ] = values

    payload.update(scenarios)

    np.savez_compressed(
        SCENARIO_PATH,
        **payload
    )

    with np.load(
        SCENARIO_PATH,
        allow_pickle=False
    ) as saved:

        tracker.check(
            "Saved scenario archive contains expected arrays",
            set(saved.files)
            == set(payload)
        )

        tracker.check(
            "Saved candidate chromosome ordering preserved",
            np.array_equal(
                saved["candidate_record_ids"],
                payload["candidate_record_ids"]
            )
        )

        tracker.check(
            "All saved scenario and probability arrays preserved",
            all(
                np.array_equal(
                    saved[key],
                    values
                )
                for key, values in payload.items()
            )
        )


# ============================================================
# 17. SAVE SIMULATION CONFIGURATION
# ============================================================

def save_configuration(
    config,
    candidates,
    streams,
    scenarios,
    summaries,
    warnings,
    diagnostics,
    tracker
):

    output = {
        "stage": "09C",

        "status":
            "monte_carlo_simulation_complete",

        "primary_scenario_configuration":
            PRIMARY_SCENARIO,

        "candidate_count":
            int(len(candidates)),

        "candidate_record_order":
            candidates["record_id"].tolist(),

        "optimization_scenarios":
            config.optimization_scenarios,

        "evaluation_scenarios":
            config.evaluation_scenarios,

        "scenario_configurations":
            list(SCENARIO_NAMES),

        "random_seed":
            config.random_seed,

        "random_generator":
            "NumPy default_rng with SeedSequence",

        "random_streams": {
            partition: {
                "spawn_key":
                    streams[partition]["spawn_key"]
            }

            for partition in PARTITIONS
        },

        "latent_gaussian_correlation":
            LATENT_CORRELATION,

        "adverse_show_probability_shift":
            ADVERSE_SHOW_SHIFT,

        "probability_sources": {
            "independent":
                "p_show",

            "correlated":
                "p_show",

            "adverse":
                "clip(p_show + 0.05, 0, 1)",

            "correlated_adverse":
                "clip(p_show + 0.05, 0, 1)",

            "raw":
                "p_show_raw",

            "historical":
                "p_show_historical"
        },

        "scenario_generation": {
            "independent_method":
                "Bernoulli threshold sampling",

            "correlated_method":
                "One-factor Gaussian copula",

            "show_up_value": 1,

            "cancellation_or_no_show_value": 0,

            "outcome_granularity":
                "One outcome per reservation per scenario",

            "full_stay_outcome": True,

            "common_random_numbers": True,

            "independent_partition_streams": True,

            "actual_outcomes_used": False,

            "evaluation_used_for_optimization": False,

            "evaluation_used_for_capacity_diagnostics":
                False,

            "existing_commitments_stochastic":
                False
        },

        "archive_path":
            SCENARIO_PATH.relative_to(
                ROOT
            ).as_posix(),

        "archive_sha256":
            file_hash(SCENARIO_PATH),

        "candidate_sha256":
            file_hash(CANDIDATE_PATH),

        "instance_config_sha256":
            file_hash(INSTANCE_CONFIG_PATH),

        "environment_config_sha256":
            file_hash(ENVIRONMENT_CONFIG_PATH),

        "scenario_array_shapes": {
            key: list(values.shape)

            for key, values in scenarios.items()
        },

        "total_scenario_matrices":
            len(scenarios),

        "statistical_summaries":
            summaries,

        "statistical_warnings":
            warnings,

        "accept_all_capacity_diagnostics":
            diagnostics,

        "validation_checks_passed":
            tracker.passed,

        "validation_checks_failed":
            tracker.failed,

        "validation_checks":
            tracker.checks,

        "limitations": [
            "Monte Carlo outcomes are simulated, not "
            "observed future cancellation outcomes.",

            "Independent Bernoulli simulation assumes "
            "conditional independence between reservations.",

            "The Gaussian copula latent correlation "
            "parameter is an assumed stress condition "
            "rather than an estimated historical value.",

            "Latent Gaussian correlation is not identical "
            "to binary show-up correlation.",

            "The adverse five-percentage-point increase "
            "in show-up probability is a sensitivity "
            "assumption rather than a fitted correction.",

            "Finite Monte Carlo samples introduce "
            "sampling uncertainty.",

            "Evaluation scenarios must not be used "
            "to tune or select GA decisions.",

            "The simulation represents a hypothetical "
            "static reservation batch.",

            "Existing committed occupancy is deterministic.",

            "Capacity overload and excess room-nights "
            "are not counts of relocated reservations.",

            "Full-stay allocation, relocation costs "
            "and fitness evaluation are deferred "
            "to Stage 10."
        ]
    }

    SCENARIO_CONFIG_PATH.write_text(
        json.dumps(
            output,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    return output


# ============================================================
# 18. REUSABLE SCENARIO LOADER FOR STAGE 10
# ============================================================

def load_scenario_matrix(
    partition="optimization",
    configuration="independent"
):
    """
    Load one verified scenario matrix.

    Optimization is the default partition to reduce
    accidental use of evaluation scenarios.
    """

    require(
        partition in PARTITIONS,
        f"Unknown scenario partition: {partition}"
    )

    require(
        configuration in SCENARIO_NAMES,
        f"Unknown scenario configuration: {configuration}"
    )

    metadata = load_json(
        SCENARIO_CONFIG_PATH
    )

    require(
        metadata["status"]
        == "monte_carlo_simulation_complete",
        "Stage 09C is not complete."
    )

    require(
        metadata["validation_checks_failed"] == 0,
        "Stage 09C contains failed checks."
    )

    require(
        file_hash(SCENARIO_PATH)
        == metadata["archive_sha256"],
        "Scenario archive integrity check failed."
    )

    require(
        file_hash(CANDIDATE_PATH)
        == metadata["candidate_sha256"],
        "Candidate dataset integrity check failed."
    )

    require(
        file_hash(INSTANCE_CONFIG_PATH)
        == metadata["instance_config_sha256"],
        "Optimization instance integrity check failed."
    )

    require(
        file_hash(ENVIRONMENT_CONFIG_PATH)
        == metadata["environment_config_sha256"],
        "Hotel environment integrity check failed."
    )

    key = f"{partition}__{configuration}"

    with np.load(
        SCENARIO_PATH,
        allow_pickle=False
    ) as archive:

        require(
            archive["candidate_record_ids"].tolist()
            == metadata["candidate_record_order"],
            "Scenario candidate ordering mismatch."
        )

        matrix = archive[key].copy()

    require(
        list(matrix.shape)
        == metadata["scenario_array_shapes"][key],
        "Scenario matrix dimensions mismatch."
    )

    require(
        np.isin(matrix, [0, 1]).all(),
        "Scenario matrix contains invalid outcomes."
    )

    return matrix


# ============================================================
# 19. DISPLAY FINAL SUMMARY
# ============================================================

def print_summary(output):

    print("\n" + "=" * 70)
    print("STAGE 09C - MONTE CARLO SIMULATION SUMMARY")
    print("=" * 70)

    print(
        "Candidate reservations:",
        output["candidate_count"]
    )

    print(
        "Optimization scenarios per configuration:",
        output["optimization_scenarios"]
    )

    print(
        "Evaluation scenarios per configuration:",
        output["evaluation_scenarios"]
    )

    print(
        "Primary scenario configuration:",
        output["primary_scenario_configuration"]
    )

    print(
        "Scenario configurations:",
        len(output["scenario_configurations"])
    )

    print(
        "Total scenario matrices:",
        output["total_scenario_matrices"]
    )

    print(
        "Latent Gaussian correlation:",
        output["latent_gaussian_correlation"]
    )

    print(
        "Adverse show probability shift:",
        f"{output['adverse_show_probability_shift']:.2%}"
    )

    print("\nStatistical simulation summary:")

    rows = []

    for item in output[
        "statistical_summaries"
    ].values():

        rows.append({
            "partition":
                item["partition"],

            "configuration":
                item["configuration"],

            "scenarios":
                item["scenario_count"],

            "expected_show":
                item[
                    "expected_showing_reservations"
                ],

            "simulated_show":
                item[
                    "simulated_mean_showing_reservations"
                ],

            "show_sd":
                item[
                    "showing_reservations_sd"
                ],

            "marginal_mae":
                item[
                    "marginal_probability_mae"
                ],

            "binary_corr":
                item[
                    "mean_pairwise_binary_correlation"
                ]
        })

    print(
        pd.DataFrame(rows)
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nAccept-all capacity pressure diagnostics "
        "(optimization scenarios only):"
    )

    pressure_rows = []

    for item in output[
        "accept_all_capacity_diagnostics"
    ]:

        pressure_rows.append({
            "configuration":
                item["scenario_configuration"],

            "instance":
                item["instance"],

            "overload_pct":
                100 * item[
                    "accept_all_overload_probability"
                ],

            "mean_excess_nights":
                item["mean_excess_room_nights"],

            "max_excess_nights":
                item["maximum_excess_room_nights"]
        })

    print(
        pd.DataFrame(pressure_rows)
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nStatistical warnings:",
        len(output["statistical_warnings"])
    )

    for warning in output[
        "statistical_warnings"
    ]:

        print(" -", warning)

    print(
        "\nValidation checks passed:",
        output["validation_checks_passed"]
    )

    print(
        "Validation checks failed:",
        output["validation_checks_failed"]
    )

    print("\nGenerated files:")

    print(
        " -",
        SCENARIO_PATH.relative_to(
            ROOT
        ).as_posix()
    )

    print(
        " -",
        SCENARIO_CONFIG_PATH.relative_to(
            ROOT
        ).as_posix()
    )

    print("\nActual outcomes used: No")

    print(
        "Evaluation scenarios used for optimization: No"
    )

    print(
        "Full-stay reservation outcomes preserved: Yes"
    )

    print(
        "\nStage 09C completed successfully."
    )

    print(
        "Ready for Stage 09D - Integrated Validation."
    )


# ============================================================
# 20. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print(
        "STAGE 09C - MONTE CARLO SCENARIO SIMULATION"
    )

    print("=" * 70)

    tracker = ValidationTracker()

    protected_paths = [
        ENVIRONMENT_CONFIG_PATH,
        CANDIDATE_PATH,
        INSTANCE_CONFIG_PATH
    ]

    for path in protected_paths:

        require(
            path.is_file(),
            f"Required input missing: {path}"
        )

    original_hashes = {
        path: file_hash(path)
        for path in protected_paths
    }

    config, candidates, instances = load_inputs(
        tracker
    )

    occupancy, room_indices = validate_inputs(
        config,
        candidates,
        instances,
        tracker
    )

    probabilities = build_probability_configurations(
        candidates,
        tracker
    )

    streams = build_random_streams(
        config,
        len(candidates)
    )

    scenarios = generate_scenarios(
        streams,
        probabilities
    )

    validate_scenarios(
        config,
        candidates,
        streams,
        probabilities,
        scenarios,
        tracker
    )

    summaries = summarize_scenarios(
        scenarios,
        probabilities,
        tracker
    )

    warnings = collect_statistical_warnings(
        summaries
    )

    validate_demand_conversion(
        candidates,
        instances,
        occupancy,
        room_indices,
        scenarios,
        tracker
    )

    diagnostics = summarize_capacity_pressure(
        instances,
        occupancy,
        room_indices,
        scenarios
    )

    validate_pressure_diagnostics(
        diagnostics,
        instances,
        tracker
    )

    save_scenario_archive(
        candidates,
        probabilities,
        scenarios,
        tracker
    )

    for path, original_hash in (
        original_hashes.items()
    ):

        tracker.check(
            f"Protected input unchanged: {path.name}",
            file_hash(path) == original_hash
        )

    output = save_configuration(
        config,
        candidates,
        streams,
        scenarios,
        summaries,
        warnings,
        diagnostics,
        tracker
    )

    print_summary(output)


if __name__ == "__main__":

    main()
