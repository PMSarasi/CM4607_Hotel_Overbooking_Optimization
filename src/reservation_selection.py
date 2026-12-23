
"""
CM4607 Computational Intelligence Coursework

Stage 09B - Reservation Candidate Selection and Decision Timing

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Responsibilities:
    1. Construct reproducible reservation candidate populations.
    2. Establish hypothetical batch booking decision semantics.
    3. Preserve outcome-free reservation information.
    4. Construct full-stay occupancy matrices.
    5. Define synthetic committed room occupancy.
    6. Generate low, moderate and high demand-pressure instances.
    7. Verify optimization instance integrity.

Important:
    These are controlled simulation experiments, not historical
    reconstructions of actual hotel booking decisions.
"""

import json
import math

from pathlib import Path

import numpy as np
import pandas as pd

from src.hotel_environment import (
    HotelEnvironment,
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

RESERVATION_PATH = (
    ROOT / "data/processed/optimizer_reservations.csv"
)

EXPORT_CONFIG_PATH = (
    ROOT / "models/calibration/probability_export_config.json"
)


# ============================================================
# 2. EXPERIMENTAL CONFIGURATION
# ============================================================

PRESSURE_LEVELS = {
    "low": 0.90,
    "moderate": 1.25,
    "high": 1.60
}

PRIMARY_INSTANCE = "moderate"

# Predeclared anchor dates provide chronological diversity.
# Candidate selection uses operational characteristics only.

ANCHOR_DATES = [
    "2017-04-01",
    "2017-05-01",
    "2017-06-01",
    "2017-07-01"
]

# Require representation of every room category.

MINIMUM_ROOM_CANDIDATES = {
    "A": 20,
    "D": 10,
    "F": 3
}

TOLERANCE = 1e-10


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
# 4. LOAD VERIFIED HOTEL ENVIRONMENT
# ============================================================

def load_environment(tracker):

    tracker.check(
        "Stage 09A environment configuration exists",
        ENVIRONMENT_CONFIG_PATH.is_file()
    )

    saved_config = load_json(
        ENVIRONMENT_CONFIG_PATH
    )

    tracker.check(
        "Stage 09A completed successfully",
        saved_config["status"]
        == "hotel_environment_initialized"
    )

    tracker.check(
        "Stage 09A contains no failed checks",
        saved_config["validation_checks_failed"] == 0
    )

    config = HotelConfig(
        **saved_config["configuration"]
    )

    environment = HotelEnvironment(
        config=config
    )

    tracker.check(
        "Stage 08E source export hash preserved",
        file_hash(RESERVATION_PATH)
        == saved_config["source_export_sha256"]
    )

    tracker.check(
        "Stage 08E configuration hash preserved",
        file_hash(EXPORT_CONFIG_PATH)
        == saved_config[
            "source_export_config_sha256"
        ]
    )

    return environment


# ============================================================
# 5. CANDIDATE WINDOW CONSTRUCTION
# ============================================================

def eligible_candidates(
    reservations,
    start_date,
    horizon_days
):
    """
    Select reservations whose complete stays fit inside
    the specified service horizon.

    The selection uses no actual cancellation outcomes.

    Historical booking dates are retained for provenance.
    They are not interpreted as a reconstructed simultaneous
    historical booking decision.
    """

    start = pd.Timestamp(start_date).normalize()

    end = start + pd.Timedelta(
        days=horizon_days
    )

    mask = (
        (reservations["arrival_date"] >= start)
        &
        (reservations["departure_date"] <= end)
        &
        (
            reservations["estimated_booking_date"]
            <= reservations["arrival_date"]
        )
    )

    return reservations.loc[
        mask,
        EXPECTED_COLUMNS
    ].copy()


def window_summary(
    environment,
    start_date
):

    pool = eligible_candidates(
        environment.reservations,
        start_date,
        environment.config.planning_horizon_days
    )

    counts = (
        pool["reserved_room_type"]
        .value_counts()
        .reindex(ROOM_TYPES, fill_value=0)
    )

    enough_total = (
        len(pool)
        >= environment.config.target_candidate_count
    )

    enough_rooms = all(
        int(counts[room])
        >= MINIMUM_ROOM_CANDIDATES[room]
        for room in ROOM_TYPES
    )

    return {
        "start_date": str(
            pd.Timestamp(start_date).date()
        ),
        "eligible_records": int(len(pool)),
        "room_counts": {
            room: int(counts[room])
            for room in ROOM_TYPES
        },
        "eligible_for_selection":
            bool(enough_total and enough_rooms)
    }


def choose_candidate_window(
    environment,
    tracker
):
    """
    Primary rule:
        Use the first eligible predeclared anchor date.

    Fallback:
        Search subsequent daily service windows in
        chronological order if no anchor is eligible.

    No model performance, actual outcomes or GA results
    are used to choose the window.
    """

    summaries = [
        window_summary(environment, date)
        for date in ANCHOR_DATES
    ]

    valid = [
        item for item in summaries
        if item["eligible_for_selection"]
    ]

    selection_rule = (
        "first_eligible_predeclared_anchor"
    )

    if not valid:

        selection_rule = (
            "first_eligible_chronological_daily_window"
        )

        dates = pd.date_range(
            start="2017-04-01",
            end="2017-07-01",
            freq="D"
        )

        for date in dates:

            item = window_summary(
                environment,
                date
            )

            summaries.append(item)

            if item["eligible_for_selection"]:

                valid.append(item)

                break

    tracker.check(
        "At least one eligible candidate window exists",
        len(valid) > 0
    )

    selected = valid[0]

    return (
        pd.Timestamp(selected["start_date"]),
        selected,
        summaries,
        selection_rule
    )


# ============================================================
# 6. REPRODUCIBLE STRATIFIED CANDIDATE SAMPLING
# ============================================================

def allocate_room_quotas(
    pool,
    target_count
):
    """
    Allocate candidate counts approximately in proportion
    to the eligible population while preserving minimum
    representation of each room category.

    No cancellation probabilities or economic outcomes
    are used for sampling.
    """

    counts = (
        pool["reserved_room_type"]
        .value_counts()
        .reindex(ROOM_TYPES, fill_value=0)
    )

    require(
        target_count <= len(pool),
        "Candidate target exceeds eligible population."
    )

    quotas = {
        room: MINIMUM_ROOM_CANDIDATES[room]
        for room in ROOM_TYPES
    }

    require(
        sum(quotas.values()) <= target_count,
        "Minimum room quotas exceed candidate target."
    )

    require(
        all(
            quotas[room] <= int(counts[room])
            for room in ROOM_TYPES
        ),
        "Insufficient candidates for minimum room quotas."
    )

    ideal = {
        room:
            target_count
            * int(counts[room])
            / len(pool)
        for room in ROOM_TYPES
    }

    while sum(quotas.values()) < target_count:

        available = [
            room for room in ROOM_TYPES
            if quotas[room] < int(counts[room])
        ]

        require(
            len(available) > 0,
            "Unable to allocate candidate quotas."
        )

        chosen = max(
            available,
            key=lambda room: (
                ideal[room] - quotas[room],
                -ROOM_TYPES.index(room)
            )
        )

        quotas[chosen] += 1

    return quotas


def sample_candidates(
    pool,
    target_count,
    seed
):

    quotas = allocate_room_quotas(
        pool,
        target_count
    )

    rng = np.random.default_rng(seed)

    selected = []

    for room in ROOM_TYPES:

        room_pool = (
            pool.loc[
                pool["reserved_room_type"] == room
            ]
            .sort_values("record_id")
            .reset_index(drop=True)
        )

        indices = rng.choice(
            len(room_pool),
            size=quotas[room],
            replace=False
        )

        selected.append(
            room_pool.iloc[indices].copy()
        )

    candidates = pd.concat(
        selected,
        ignore_index=True
    )

    # This ordering is a stable chromosome representation.
    # It is not an assertion about historical booking priority.

    candidates = candidates.sort_values(
        ["arrival_date", "record_id"]
    ).reset_index(drop=True)

    return candidates, quotas


# ============================================================
# 7. OCCUPANCY AND PEAK DEMAND
# ============================================================

def calculate_requested_demand(
    environment,
    candidates,
    start_date
):

    occupancy, dates = (
        environment.build_occupancy_matrix(
            candidates,
            start_date=start_date,
            days=environment.config.planning_horizon_days,
            require_full_stay=True
        )
    )

    indices = environment.room_indices(
        candidates
    )

    demand = np.zeros(
        (len(ROOM_TYPES), len(dates)),
        dtype=np.int64
    )

    for index in range(len(ROOM_TYPES)):

        mask = indices == index

        demand[index] = occupancy[
            mask
        ].sum(axis=0)

    return occupancy, dates, indices, demand


# ============================================================
# 8. SYNTHETIC COMMITTED OCCUPANCY
# ============================================================

def build_pressure_instance(
    environment,
    candidates,
    occupancy,
    dates,
    room_indices,
    demand,
    name,
    target_pressure,
    tracker
):
    """
    Construct a controlled demand-pressure experiment.

    Physical capacity remains unchanged.

    Synthetic committed occupancy is represented as a
    deterministic room-night block. It is not sampled using
    unconditional booking-time cancellation probabilities.

    Existing committed occupancy is protected and cannot
    be rejected by the Genetic Algorithm.
    """

    physical_capacity = (
        environment.build_capacity_matrix(
            days=len(dates)
        )
    )

    available_capacity = np.zeros_like(
        physical_capacity
    )

    committed_occupancy = np.zeros_like(
        physical_capacity
    )

    room_summary = {}

    for index, room in enumerate(ROOM_TYPES):

        peak = int(demand[index].max())

        physical = int(
            physical_capacity[index, 0]
        )

        require(
            peak > 0,
            f"No candidate demand for room {room}."
        )

        # Low pressure uses ceiling to avoid creating
        # artificial overload through rounding.
        # Other scenarios use nearest integer capacity.

        if target_pressure <= 1.0:

            desired_available = math.ceil(
                peak / target_pressure
            )

        else:

            desired_available = int(
                math.floor(
                    peak / target_pressure + 0.5
                )
            )

        available = max(
            1,
            min(physical, desired_available)
        )

        committed = physical - available

        available_capacity[index, :] = available

        committed_occupancy[index, :] = committed

        expected_demand = (
            occupancy[
                room_indices == index
            ].astype(float).T
            @
            candidates.loc[
                room_indices == index,
                "p_show"
            ].to_numpy(dtype=float)
        )

        room_summary[room] = {
            "physical_capacity": physical,

            "committed_occupancy_per_night":
                committed,

            "available_capacity_per_night":
                available,

            "peak_requested_candidate_demand":
                peak,

            "peak_expected_show_demand":
                float(expected_demand.max()),

            "target_pressure_ratio":
                float(target_pressure),

            "achieved_pressure_ratio":
                float(peak / available),

            "capacity_target_clipped":
                bool(
                    desired_available < 1
                    or desired_available > physical
                ),

            "candidate_room_nights":
                int(demand[index].sum()),

            "overloaded_nights_if_all_show":
                int(
                    (
                        demand[index] > available
                    ).sum()
                )
        }

    tracker.check(
        f"{name}: physical capacity preserved",
        np.array_equal(
            physical_capacity,
            available_capacity
            + committed_occupancy
        )
    )

    tracker.check(
        f"{name}: committed occupancy non-negative",
        np.all(committed_occupancy >= 0)
    )

    tracker.check(
        f"{name}: available capacity positive",
        np.all(available_capacity > 0)
    )

    tracker.check(
        f"{name}: committed occupancy feasible",
        np.all(
            committed_occupancy
            <= physical_capacity
        )
    )

    tracker.check(
        f"{name}: consistent capacity matrix dimensions",
        physical_capacity.shape
        == available_capacity.shape
        == committed_occupancy.shape
        == demand.shape
    )

    overload = np.maximum(
        demand - available_capacity,
        0
    )

    result = {
        "instance_id": name,

        "target_pressure_ratio":
            float(target_pressure),

        "candidate_count":
            int(len(candidates)),

        "chromosome_length":
            int(len(candidates)),

        "search_space_exact":
            str(2 ** len(candidates)),

        "search_space_scientific":
            f"{2 ** len(candidates):.6e}",

        "physical_capacity_matrix":
            physical_capacity.tolist(),

        "committed_occupancy_matrix":
            committed_occupancy.tolist(),

        "available_capacity_matrix":
            available_capacity.tolist(),

        "requested_demand_matrix":
            demand.tolist(),

        "all_show_excess_room_nights":
            int(overload.sum()),

        "all_show_overloaded_room_night_slots":
            int((overload > 0).sum()),

        "all_show_accept_all_feasible":
            bool(np.all(overload == 0)),

        "room_summary":
            room_summary
    }

    return result


# ============================================================
# 9. CROSS-INSTANCE VALIDATION
# ============================================================

def validate_instances(
    instances,
    tracker
):

    low = instances["low"]

    moderate = instances["moderate"]

    high = instances["high"]

    low_capacity = np.array(
        low["available_capacity_matrix"]
    )

    moderate_capacity = np.array(
        moderate["available_capacity_matrix"]
    )

    high_capacity = np.array(
        high["available_capacity_matrix"]
    )

    tracker.check(
        "Demand pressure ordering is consistent",
        np.all(low_capacity >= moderate_capacity)
        and np.all(
            moderate_capacity >= high_capacity
        )
    )

    tracker.check(
        "Moderate instance contains capacity pressure",
        moderate[
            "all_show_overloaded_room_night_slots"
        ] > 0
    )

    tracker.check(
        "High instance contains capacity pressure",
        high[
            "all_show_overloaded_room_night_slots"
        ] > 0
    )

    tracker.check(
        "High pressure is strictly more constrained",
        np.any(
            high_capacity < moderate_capacity
        )
    )

    tracker.check(
        "Moderate pressure differs from low pressure",
        np.any(
            moderate_capacity < low_capacity
        )
    )

    tracker.check(
        "All instances share identical candidate demand",
        all(
            instance["requested_demand_matrix"]
            == low["requested_demand_matrix"]
            for instance in instances.values()
        )
    )

    tracker.check(
        "All instances share identical physical capacity",
        all(
            instance["physical_capacity_matrix"]
            == low["physical_capacity_matrix"]
            for instance in instances.values()
        )
    )

    tracker.check(
        "Overload increases monotonically with pressure",
        low["all_show_excess_room_nights"]
        <= moderate["all_show_excess_room_nights"]
        <= high["all_show_excess_room_nights"]
    )


# ============================================================
# 10. DETERMINISTIC FEASIBILITY BASELINE
# ============================================================

def build_feasible_reference(
    environment,
    candidates,
    occupancy,
    room_indices,
    instance
):
    """
    Construct a conservative feasible reference solution.

    Every accepted reservation must fit its complete stay
    even if all accepted candidates show up.

    This is an initial feasibility witness, not the final
    baseline comparison or GA solution.
    """

    remaining = np.array(
        instance["available_capacity_matrix"],
        dtype=np.int64
    )

    accepted = np.zeros(
        len(candidates),
        dtype=np.int8
    )

    economics = environment.economic_arrays(
        candidates
    )

    contribution = economics[
        "accommodated_contribution"
    ]

    # Rank by contribution per occupied room-night.
    # Ties are resolved by stable chromosome order.

    score = (
        contribution
        / candidates["total_nights"].to_numpy()
    )

    order = np.argsort(
        -score,
        kind="stable"
    )

    for i in order:

        room = room_indices[i]

        occupied = occupancy[i].astype(bool)

        if np.all(
            remaining[room, occupied] >= 1
        ):

            accepted[i] = 1

            remaining[room, occupied] -= 1

    require(
        np.all(remaining >= 0),
        "Reference solution exceeds available capacity."
    )

    return {
        "accepted_count":
            int(accepted.sum()),

        "rejected_count":
            int(len(accepted) - accepted.sum()),

        "chromosome":
            accepted.tolist(),

        "all_show_feasible":
            True
    }


# ============================================================
# 11. CANDIDATE VALIDATION
# ============================================================

def validate_candidates(
    environment,
    candidates,
    pool,
    quotas,
    occupancy,
    dates,
    demand,
    tracker
):

    tracker.check(
        "Target candidate count achieved",
        len(candidates)
        == environment.config.target_candidate_count
    )

    tracker.check(
        "Candidate identifiers unique",
        candidates["record_id"].is_unique
    )

    tracker.check(
        "All candidates belong to eligible population",
        set(candidates["record_id"])
        .issubset(set(pool["record_id"]))
    )

    tracker.check(
        "Exact outcome-free candidate schema",
        candidates.columns.tolist()
        == EXPECTED_COLUMNS
    )

    tracker.check(
        "No actual outcome or historical ADR columns",
        not FORBIDDEN_COLUMNS.intersection(
            candidates.columns
        )
    )

    tracker.check(
        "No missing candidate information",
        candidates.notna().all().all()
    )

    actual_counts = {
        room: int(
            (
                candidates["reserved_room_type"]
                == room
            ).sum()
        )
        for room in ROOM_TYPES
    }

    tracker.check(
        "Candidate room quotas preserved",
        actual_counts == quotas
    )

    tracker.check(
        "Minimum room representation achieved",
        all(
            actual_counts[room]
            >= MINIMUM_ROOM_CANDIDATES[room]
            for room in ROOM_TYPES
        )
    )

    tracker.check(
        "Planning horizon preserved",
        len(dates)
        == environment.config.planning_horizon_days
    )

    tracker.check(
        "Occupancy matrix dimensions correct",
        occupancy.shape
        == (len(candidates), len(dates))
    )

    tracker.check(
        "Occupancy matrix is binary",
        np.isin(occupancy, [0, 1]).all()
    )

    tracker.check(
        "Every candidate complete stay represented",
        np.array_equal(
            occupancy.sum(axis=1),
            candidates["total_nights"].to_numpy()
        )
    )

    tracker.check(
        "Total room-night demand reconciles",
        int(demand.sum())
        == int(candidates["total_nights"].sum())
    )

    tracker.check(
        "Candidate arrivals inside service horizon",
        (
            candidates["arrival_date"]
            >= dates[0]
        ).all()
    )

    tracker.check(
        "Candidate departures inside service horizon",
        (
            candidates["departure_date"]
            <= dates[-1] + pd.Timedelta(days=1)
        ).all()
    )

    tracker.check(
        "Original probability timing labels preserved",
        set(candidates["probability_basis"])
        == {
            "estimated_booking_time_unconditional"
        }
    )

    source = environment.reservations.set_index(
        "record_id"
    )

    candidate_ids = candidates[
        "record_id"
    ].tolist()

    expected = source.loc[
        candidate_ids
    ].reset_index()

    expected = expected[
        EXPECTED_COLUMNS
    ].reset_index(drop=True)

    tracker.check(
        "Candidate values exactly match source records",
        candidates.reset_index(drop=True).equals(
            expected
        )
    )

    replay, replay_quotas = sample_candidates(
        pool,
        environment.config.target_candidate_count,
        environment.config.random_seed
    )

    tracker.check(
        "Candidate sampling reproducible",
        replay.equals(candidates)
        and replay_quotas == quotas
    )


# ============================================================
# 12. OUTPUT GENERATION
# ============================================================

def save_outputs(
    environment,
    candidates,
    start_date,
    dates,
    occupancy,
    room_indices,
    quotas,
    selected_window,
    window_summaries,
    selection_rule,
    instances,
    tracker
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    candidates.to_csv(
        CANDIDATE_PATH,
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.15g"
    )

    reloaded = pd.read_csv(
        CANDIDATE_PATH
    )

    tracker.check(
        "Saved candidate schema preserved",
        reloaded.columns.tolist()
        == EXPECTED_COLUMNS
    )

    tracker.check(
        "Saved candidate ordering preserved",
        reloaded["record_id"].tolist()
        == candidates["record_id"].tolist()
    )

    numeric_columns = candidates.select_dtypes(
        include="number"
    ).columns.tolist()

    tracker.check(
        "Saved numerical values preserved",
        np.allclose(
            reloaded[numeric_columns].to_numpy(),
            candidates[numeric_columns].to_numpy(),
            atol=TOLERANCE,
            rtol=0
        )
    )

    for column in [
        "estimated_booking_date",
        "arrival_date",
        "departure_date"
    ]:

        tracker.check(
            f"Saved dates preserved: {column}",
            pd.to_datetime(
                reloaded[column]
            ).equals(
                candidates[column]
            )
        )

    for column in [
        "reserved_room_type",
        "probability_basis"
    ]:

        tracker.check(
            f"Saved categorical values preserved: {column}",
            reloaded[column].equals(
                candidates[column]
            )
        )

    config = {
        "stage": "09B",

        "status":
            "optimization_instances_initialized",

        "primary_instance":
            PRIMARY_INSTANCE,

        "candidate_count":
            int(len(candidates)),

        "candidate_path":
            CANDIDATE_PATH.relative_to(
                ROOT
            ).as_posix(),

        "candidate_sha256":
            file_hash(CANDIDATE_PATH),

        "candidate_columns":
            EXPECTED_COLUMNS,

        "source_export_sha256":
            file_hash(RESERVATION_PATH),

        "environment_config_sha256":
            file_hash(ENVIRONMENT_CONFIG_PATH),

        "room_type_order":
            list(ROOM_TYPES),

        "room_quotas":
            quotas,

        "random_seed":
            environment.config.random_seed,

        "selection_rule":
            selection_rule,

        "selected_window":
            selected_window,

        "evaluated_windows":
            window_summaries,

        "planning_start_date":
            str(start_date.date()),

        "planning_end_date_exclusive":
            str(
                (
                    dates[-1]
                    + pd.Timedelta(days=1)
                ).date()
            ),

        "planning_nights":
            [
                str(date.date())
                for date in dates
            ],

        "planning_horizon_days":
            int(len(dates)),

        "candidate_record_order":
            candidates["record_id"].tolist(),

        "candidate_room_indices":
            room_indices.tolist(),

        "candidate_occupancy_matrix":
            occupancy.tolist(),

        "candidate_total_room_nights":
            int(occupancy.sum()),

        "mean_candidate_cancellation_probability":
            float(candidates["p_cancel"].mean()),

        "mean_candidate_show_probability":
            float(candidates["p_show"].mean()),

        "calibration_extrapolation_records":
            int(
                candidates[
                    "calibration_extrapolation_flag"
                ].sum()
            ),

        "decision_model": {
            "type":
                "hypothetical_static_batch_acceptance",

            "historical_online_reconstruction":
                False,

            "decision_variable":
                "1 = accept, 0 = reject",

            "candidate_availability":
                "All selected candidates are assumed "
                "available together in a hypothetical "
                "booking decision batch.",

            "historical_booking_dates":
                "Retained for provenance and feature "
                "interpretation, not simultaneous "
                "historical information availability.",

            "candidate_probability_basis":
                "Unconditional estimated booking-time "
                "show-up probabilities.",

            "existing_commitments":
                "Synthetic deterministic room-night "
                "occupancy protected in all scenarios.",

            "existing_commitment_revenue":
                "Excluded from incremental objective "
                "because it is fixed across decisions.",

            "existing_commitment_cancellations":
                "Not simulated.",

            "full_stay_required":
                True,

            "room_type_substitution":
                False,

            "actual_outcomes_used":
                False
        },

        "pressure_levels":
            PRESSURE_LEVELS,

        "instances":
            instances,

        "validation_checks_passed":
            tracker.passed,

        "validation_checks_failed":
            tracker.failed,

        "validation_checks":
            tracker.checks,

        "limitations": [
            "The experiment represents a hypothetical "
            "static booking batch rather than historical "
            "online booking decisions.",

            "Historical candidates are recorded bookings "
            "and do not represent complete market demand.",

            "Candidates are selected from one service "
            "window for controlled pressure comparisons.",

            "Minimum room quotas can alter natural "
            "room-category proportions.",

            "Committed occupancy is synthetic and "
            "deterministic rather than observed.",

            "Demand-pressure scenarios are deliberately "
            "constructed experimental conditions.",

            "Integer capacities and physical capacity "
            "limits may prevent exact pressure targets.",

            "The optimization population does not "
            "represent the complete physical hotel demand.",

            "Actual capacities and economic costs "
            "remain unavailable.",

            "Unconditional probabilities are used only "
            "for hypothetical new candidate requests.",

            "No actual cancellation outcomes are "
            "used to construct optimization instances.",

            "Generalization across additional service "
            "windows requires later evaluation."
        ]
    }

    INSTANCE_CONFIG_PATH.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8"
    )

    return config


# ============================================================
# 13. DISPLAY SUMMARY
# ============================================================

def print_summary(
    candidates,
    config
):

    print("\n" + "=" * 70)
    print("STAGE 09B - OPTIMIZATION INSTANCE SUMMARY")
    print("=" * 70)

    print(
        "Selected service window:",
        config["planning_start_date"],
        "to",
        config["planning_end_date_exclusive"],
        "(departure exclusive)"
    )

    print(
        "Candidate selection rule:",
        config["selection_rule"]
    )

    print(
        "Eligible source reservations:",
        config["selected_window"][
            "eligible_records"
        ]
    )

    print(
        "Selected candidate reservations:",
        len(candidates)
    )

    print(
        "Room quotas:",
        config["room_quotas"]
    )

    print(
        "Planning horizon:",
        config["planning_horizon_days"],
        "nights"
    )

    print(
        "Total requested candidate room-nights:",
        config["candidate_total_room_nights"]
    )

    print(
        "Mean cancellation probability:",
        f"{candidates['p_cancel'].mean():.4%}"
    )

    print(
        "Mean show probability:",
        f"{candidates['p_show'].mean():.4%}"
    )

    print(
        "Decision model:",
        config["decision_model"]["type"]
    )

    print(
        "Primary optimization instance:",
        config["primary_instance"]
    )

    print(
        "Binary chromosome length:",
        len(candidates)
    )

    print(
        "Search space:",
        f"{2 ** len(candidates):.6e}"
    )

    print("\nDemand-pressure configurations:")

    rows = []

    for name, instance in config[
        "instances"
    ].items():

        for room, values in instance[
            "room_summary"
        ].items():

            rows.append({
                "instance": name,

                "room": room,

                "physical":
                    values["physical_capacity"],

                "committed":
                    values[
                        "committed_occupancy_per_night"
                    ],

                "available":
                    values[
                        "available_capacity_per_night"
                    ],

                "peak_requested":
                    values[
                        "peak_requested_candidate_demand"
                    ],

                "peak_expected":
                    values[
                        "peak_expected_show_demand"
                    ],

                "pressure":
                    values[
                        "achieved_pressure_ratio"
                    ],

                "overloaded_nights":
                    values[
                        "overloaded_nights_if_all_show"
                    ]
            })

    print(
        pd.DataFrame(rows)
        .round(4)
        .to_string(index=False)
    )

    print("\nInstance feasibility summary:")

    for name, instance in config[
        "instances"
    ].items():

        print(
            f"\n{name.upper()} PRESSURE"
        )

        print(
            "  Accept-all feasible if all show:",
            instance[
                "all_show_accept_all_feasible"
            ]
        )

        print(
            "  Excess room-nights if all show:",
            instance[
                "all_show_excess_room_nights"
            ]
        )

        print(
            "  Conservative feasible accepted count:",
            instance[
                "feasible_reference"
            ]["accepted_count"]
        )

        print(
            "  Conservative feasible rejected count:",
            instance[
                "feasible_reference"
            ]["rejected_count"]
        )

    print(
        "\nValidation checks passed:",
        config["validation_checks_passed"]
    )

    print(
        "Validation checks failed:",
        config["validation_checks_failed"]
    )

    print("\nGenerated files:")

    print(
        " -",
        CANDIDATE_PATH.relative_to(
            ROOT
        ).as_posix()
    )

    print(
        " -",
        INSTANCE_CONFIG_PATH.relative_to(
            ROOT
        ).as_posix()
    )

    print("\nActual outcomes used: No")

    print(
        "Historical online decision reconstruction: No"
    )

    print(
        "Existing commitments simulated: Yes"
    )

    print(
        "\nStage 09B completed successfully."
    )

    print(
        "Ready for Stage 09C - Monte Carlo Simulation."
    )


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("STAGE 09B - RESERVATION CANDIDATE SELECTION")
    print("=" * 70)

    tracker = ValidationTracker()

    protected_paths = [
        RESERVATION_PATH,
        EXPORT_CONFIG_PATH,
        ENVIRONMENT_CONFIG_PATH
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

    environment = load_environment(
        tracker
    )

    (
        start_date,
        selected_window,
        window_summaries,
        selection_rule
    ) = choose_candidate_window(
        environment,
        tracker
    )

    pool = eligible_candidates(
        environment.reservations,
        start_date,
        environment.config.planning_horizon_days
    )

    candidates, quotas = sample_candidates(
        pool,
        environment.config.target_candidate_count,
        environment.config.random_seed
    )

    (
        occupancy,
        dates,
        room_indices,
        demand
    ) = calculate_requested_demand(
        environment,
        candidates,
        start_date
    )

    validate_candidates(
        environment,
        candidates,
        pool,
        quotas,
        occupancy,
        dates,
        demand,
        tracker
    )

    instances = {}

    for name, target_pressure in (
        PRESSURE_LEVELS.items()
    ):

        instance = build_pressure_instance(
            environment,
            candidates,
            occupancy,
            dates,
            room_indices,
            demand,
            name,
            target_pressure,
            tracker
        )

        reference = build_feasible_reference(
            environment,
            candidates,
            occupancy,
            room_indices,
            instance
        )

        chromosome = np.array(
            reference["chromosome"],
            dtype=np.int8
        )

        accepted_demand = np.zeros_like(
            demand
        )

        for index in range(len(ROOM_TYPES)):

            mask = (
                (room_indices == index)
                &
                (chromosome == 1)
            )

            accepted_demand[index] = (
                occupancy[mask].sum(axis=0)
            )

        available = np.array(
            instance[
                "available_capacity_matrix"
            ]
        )

        tracker.check(
            f"{name}: conservative reference feasible",
            np.all(
                accepted_demand <= available
            )
        )

        tracker.check(
            f"{name}: nonempty feasible solution exists",
            reference["accepted_count"] > 0
        )

        instance[
            "feasible_reference"
        ] = reference

        instances[name] = instance

    validate_instances(
        instances,
        tracker
    )

    for path, original_hash in (
        original_hashes.items()
    ):

        tracker.check(
            f"Protected input unchanged: {path.name}",
            file_hash(path) == original_hash
        )

    config = save_outputs(
        environment,
        candidates,
        start_date,
        dates,
        occupancy,
        room_indices,
        quotas,
        selected_window,
        window_summaries,
        selection_rule,
        instances,
        tracker
    )

    print_summary(
        candidates,
        config
    )


if __name__ == "__main__":
    main()
