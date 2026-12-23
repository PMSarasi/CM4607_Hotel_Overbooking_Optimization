
"""
CM4607 Computational Intelligence Coursework

Stage 09A - Hotel Environment and Operational Configuration

Project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms

Responsibilities:
    1. Define configurable hotel operating assumptions.
    2. Load outcome-free reservation candidates.
    3. Verify Stage 08E export integrity.
    4. Validate reservation and probability information.
    5. Represent multi-night room occupancy.
    6. Establish economic and risk parameters.
    7. Provide reusable interfaces for subsequent stages.

Actual hotel capacities and operating costs are unavailable.
All operational parameters are explicit simulation assumptions.
"""

import hashlib
import json

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESERVATION_PATH = (
    ROOT / "data/processed/optimizer_reservations.csv"
)

EXPORT_CONFIG_PATH = (
    ROOT / "models/calibration/probability_export_config.json"
)

OUTPUT_DIR = ROOT / "results/optimization"

ENVIRONMENT_CONFIG_PATH = (
    OUTPUT_DIR / "hotel_environment_config.json"
)

ROOM_TYPES = ("A", "D", "F")

TOLERANCE = 1e-10


# ============================================================
# 2. OPERATIONAL CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class HotelConfig:
    """
    Configurable operational assumptions.

    Reference capacities are not verified physical capacities.
    Instance-specific capacities may be established in Stage 09B.
    """

    hotel_name: str = "Simulated City Hotel"

    currency: str = "EUR"

    capacity_a: int = 150
    capacity_d: int = 40
    capacity_f: int = 5

    nightly_rate_a: float = 88.50
    nightly_rate_d: float = 114.30
    nightly_rate_f: float = 171.00

    operating_cost_ratio: float = 0.25

    relocation_cost_ratio: float = 2.0

    planning_horizon_days: int = 14

    target_candidate_count: int = 100

    optimization_scenarios: int = 200

    evaluation_scenarios: int = 2000

    maximum_relocation_probability: float = 0.05

    random_seed: int = 42

    @property
    def capacities(self) -> Dict[str, int]:

        return {
            "A": self.capacity_a,
            "D": self.capacity_d,
            "F": self.capacity_f
        }

    @property
    def nightly_rates(self) -> Dict[str, float]:

        return {
            "A": self.nightly_rate_a,
            "D": self.nightly_rate_d,
            "F": self.nightly_rate_f
        }

    @property
    def operating_costs(self) -> Dict[str, float]:

        return {
            room: rate * self.operating_cost_ratio
            for room, rate in self.nightly_rates.items()
        }

    @property
    def relocation_costs(self) -> Dict[str, float]:

        return {
            room: rate * self.relocation_cost_ratio
            for room, rate in self.nightly_rates.items()
        }

    @property
    def total_capacity(self) -> int:

        return sum(self.capacities.values())


# ============================================================
# 3. EXPECTED OPTIMIZER INPUT SCHEMA
# ============================================================

EXPECTED_COLUMNS = [
    "record_id",
    "estimated_booking_date",
    "arrival_date",
    "departure_date",
    "reserved_room_type",
    "lead_time",
    "total_nights",
    "total_guests",
    "simulated_nightly_rate",
    "simulated_stay_revenue",
    "p_cancel",
    "p_show",
    "p_cancel_raw",
    "p_show_raw",
    "p_cancel_historical",
    "p_show_historical",
    "calibration_extrapolation_flag",
    "probability_basis"
]

DATE_COLUMNS = [
    "estimated_booking_date",
    "arrival_date",
    "departure_date"
]

PROBABILITY_PAIRS = [
    ("p_cancel", "p_show"),
    ("p_cancel_raw", "p_show_raw"),
    ("p_cancel_historical", "p_show_historical")
]

FORBIDDEN_COLUMNS = {
    "is_canceled",
    "actual_cancelled",
    "predicted_cancelled",
    "outcome_date",
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "adr",
    "adjusted_adr",
    "representative_adr"
}


# ============================================================
# 4. GENERAL UTILITIES
# ============================================================

def file_hash(path: Path) -> str:
    """Calculate SHA-256 without modifying the source."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(65536), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_json(path: Path) -> dict:

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def require(condition, message: str):
    """Raise an explicit exception when validation fails."""

    if not bool(condition):
        raise ValueError(message)


# ============================================================
# 5. HOTEL ENVIRONMENT
# ============================================================

class HotelEnvironment:
    """
    Reusable hotel environment.

    This class represents room capacity, economic assumptions
    and outcome-free reservation information.

    It does not perform optimization or sample cancellations.
    """

    def __init__(
        self,
        config=None,
        reservation_path=RESERVATION_PATH,
        export_config_path=EXPORT_CONFIG_PATH
    ):

        self.config = (
            config if config is not None
            else HotelConfig()
        )

        self.reservation_path = Path(reservation_path)

        self.export_config_path = Path(export_config_path)

        self.checks = []

        self.validate_config()

        self.export_config = self.load_export_config()

        self.reservations = self.load_reservations()

        self.validate_reservations()

    # --------------------------------------------------------
    # Validation recording
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Operational configuration validation
    # --------------------------------------------------------

    def validate_config(self):

        config = self.config

        self.check(
            "Supported room capacity configuration",
            set(config.capacities) == set(ROOM_TYPES)
        )

        self.check(
            "Positive integer room capacities",
            all(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value > 0
                for value in config.capacities.values()
            )
        )

        self.check(
            "Positive finite nightly rates",
            all(
                np.isfinite(value) and value > 0
                for value in config.nightly_rates.values()
            )
        )

        self.check(
            "Valid operating cost ratio",
            np.isfinite(config.operating_cost_ratio)
            and 0 <= config.operating_cost_ratio < 1
        )

        self.check(
            "Valid relocation cost ratio",
            np.isfinite(config.relocation_cost_ratio)
            and config.relocation_cost_ratio > 0
        )

        self.check(
            "Positive planning horizon",
            isinstance(config.planning_horizon_days, int)
            and config.planning_horizon_days > 0
        )

        self.check(
            "Valid candidate population target",
            isinstance(config.target_candidate_count, int)
            and config.target_candidate_count > 0
        )

        self.check(
            "Valid Monte Carlo scenario counts",
            isinstance(config.optimization_scenarios, int)
            and isinstance(config.evaluation_scenarios, int)
            and config.optimization_scenarios > 0
            and config.evaluation_scenarios
            > config.optimization_scenarios
        )

        self.check(
            "Valid relocation risk threshold",
            0 < config.maximum_relocation_probability < 1
        )

        self.check(
            "Valid random seed",
            isinstance(config.random_seed, int)
            and config.random_seed >= 0
        )

    # --------------------------------------------------------
    # Stage 08E configuration
    # --------------------------------------------------------

    def load_export_config(self):

        self.check(
            "Stage 08E configuration exists",
            self.export_config_path.is_file()
        )

        config = load_json(self.export_config_path)

        self.check(
            "Stage 08E export completed",
            config["status"]
            == "optimizer_probability_export_complete"
        )

        self.check(
            "Frozen sigmoid calibration preserved",
            config["selected_calibration_method"] == "sigmoid"
        )

        self.check(
            "Export excludes actual outcomes",
            config["actual_outcomes_exported"] is False
        )

        self.check(
            "No base model or calibrator refitting",
            config["base_model_refitted"] is False
            and config["calibrator_refitted"] is False
        )

        self.check(
            "No test-driven model selection",
            config["test_used_for_model_selection"] is False
        )

        self.check(
            "Expected operational export schema",
            config["export_columns"] == EXPECTED_COLUMNS
        )

        return config

    # --------------------------------------------------------
    # Reservation loading
    # --------------------------------------------------------

    def load_reservations(self):

        self.check(
            "Optimizer reservation dataset exists",
            self.reservation_path.is_file()
        )

        self.check(
            "Optimizer dataset SHA-256 integrity",
            file_hash(self.reservation_path)
            == self.export_config["export_sha256"]
        )

        reservations = pd.read_csv(
            self.reservation_path
        )

        self.check(
            "Exact operational column allowlist",
            reservations.columns.tolist()
            == EXPECTED_COLUMNS
        )

        for column in DATE_COLUMNS:

            reservations[column] = pd.to_datetime(
                reservations[column],
                errors="raise"
            )

        return reservations

    # --------------------------------------------------------
    # Reservation validation
    # --------------------------------------------------------

    def validate_reservations(self):

        df = self.reservations

        self.check(
            "Expected reservation population",
            len(df) == self.export_config["records"]
        )

        self.check(
            "Unique reservation identifiers",
            df["record_id"].notna().all()
            and df["record_id"].is_unique
        )

        self.check(
            "No missing reservation information",
            df.notna().all().all()
        )

        self.check(
            "No forbidden outcome or realized price columns",
            not FORBIDDEN_COLUMNS.intersection(df.columns)
        )

        self.check(
            "Supported reservation room types",
            set(df["reserved_room_type"]) == set(ROOM_TYPES)
        )

        actual_room_counts = {
            str(room): int(count)
            for room, count in df[
                "reserved_room_type"
            ].value_counts().items()
        }

        self.check(
            "Room counts match Stage 08E configuration",
            actual_room_counts
            == self.export_config["room_counts"]
        )

        self.check(
            "Finite numerical reservation values",
            np.isfinite(
                df.select_dtypes(
                    include="number"
                ).to_numpy()
            ).all()
        )

        self.check(
            "Valid reservation chronology",
            (
                df["estimated_booking_date"]
                <= df["arrival_date"]
            ).all()
            and (
                df["arrival_date"]
                < df["departure_date"]
            ).all()
        )

        calculated_stays = (
            df["departure_date"]
            - df["arrival_date"]
        ).dt.days

        calculated_leads = (
            df["arrival_date"]
            - df["estimated_booking_date"]
        ).dt.days

        self.check(
            "Stay duration matches reservation dates",
            np.array_equal(
                calculated_stays.to_numpy(),
                df["total_nights"].to_numpy()
            )
        )

        self.check(
            "Lead time matches reservation dates",
            np.array_equal(
                calculated_leads.to_numpy(),
                df["lead_time"].to_numpy()
            )
        )

        self.check(
            "Supported stay duration scope",
            df["total_nights"].between(1, 14).all()
        )

        self.check(
            "Supported lead-time scope",
            df["lead_time"].between(0, 60).all()
        )

        self.check(
            "Positive integer guest counts",
            (df["total_guests"] > 0).all()
            and (
                df["total_guests"] % 1 == 0
            ).all()
        )

        for cancel, show in PROBABILITY_PAIRS:

            self.check(
                f"Valid probability bounds: {cancel}",
                df[cancel].between(0, 1).all()
                and df[show].between(0, 1).all()
            )

            self.check(
                f"Complementary probabilities: {cancel}",
                np.allclose(
                    df[cancel] + df[show],
                    1.0,
                    atol=TOLERANCE,
                    rtol=0
                )
            )

        self.check(
            "Primary probability mean preserved",
            np.isclose(
                df["p_cancel"].mean(),
                self.export_config[
                    "mean_predicted_cancellation"
                ],
                atol=TOLERANCE,
                rtol=0
            )
        )

        self.check(
            "Historical probability baseline preserved",
            np.allclose(
                df["p_cancel_historical"],
                self.export_config["historical_prior"],
                atol=TOLERANCE,
                rtol=0
            )
        )

        self.check(
            "Correct probability timing interpretation",
            set(df["probability_basis"])
            == {"estimated_booking_time_unconditional"}
        )

        self.check(
            "Valid calibration extrapolation flags",
            set(
                df["calibration_extrapolation_flag"]
            ).issubset({0, 1})
        )

        self.check(
            "Calibration extrapolation count preserved",
            int(
                df["calibration_extrapolation_flag"].sum()
            )
            == self.export_config["extrapolation_records"]
        )

        expected_rates = df[
            "reserved_room_type"
        ].map(
            self.export_config["simulated_nightly_rates"]
        )

        self.check(
            "Exported nightly rates preserved",
            np.allclose(
                df["simulated_nightly_rate"],
                expected_rates,
                atol=TOLERANCE,
                rtol=0
            )
        )

        self.check(
            "Exported full-stay revenue preserved",
            np.allclose(
                df["simulated_stay_revenue"],
                df["simulated_nightly_rate"]
                * df["total_nights"],
                atol=TOLERANCE,
                rtol=0
            )
        )

        self.check(
            "Default economic configuration matches export",
            all(
                np.isclose(
                    self.config.nightly_rates[room],
                    self.export_config[
                        "simulated_nightly_rates"
                    ][room],
                    atol=TOLERANCE,
                    rtol=0
                )
                for room in ROOM_TYPES
            )
        )

    # --------------------------------------------------------
    # Planning horizon
    # --------------------------------------------------------

    def planning_dates(self, start_date, days=None):
        """
        Return consecutive hotel nights.

        A 14-day horizon represents 14 occupied-night slots.
        """

        start = pd.Timestamp(start_date).normalize()

        require(
            not pd.isna(start),
            "Planning start date is missing."
        )

        days = (
            self.config.planning_horizon_days
            if days is None else days
        )

        require(
            isinstance(days, int)
            and not isinstance(days, bool)
            and days > 0,
            "Planning horizon must be a positive integer."
        )

        return pd.date_range(
            start=start,
            periods=days,
            freq="D"
        )

    # --------------------------------------------------------
    # Multi-night occupancy representation
    # --------------------------------------------------------

    def build_occupancy_matrix(
        self,
        reservations,
        start_date,
        days=None,
        require_full_stay=True
    ):
        """
        Construct reservation-by-night occupancy matrix.

        Arrival is inclusive.
        Departure is exclusive.

        Each reservation consumes one room of its requested
        category for every occupied night.

        Full-stay coverage is required by default to prevent
        revenue and capacity accounting inconsistencies.
        """

        dates = self.planning_dates(
            start_date,
            days
        )

        arrival = pd.to_datetime(
            reservations["arrival_date"]
        ).to_numpy(dtype="datetime64[ns]")

        departure = pd.to_datetime(
            reservations["departure_date"]
        ).to_numpy(dtype="datetime64[ns]")

        require(
            not np.isnat(arrival).any()
            and not np.isnat(departure).any(),
            "Missing arrival or departure date."
        )

        require(
            np.all(arrival < departure),
            "Invalid reservation stay."
        )

        night_dates = dates.to_numpy(
            dtype="datetime64[ns]"
        )

        matrix = (
            (arrival[:, None] <= night_dates[None, :])
            &
            (departure[:, None] > night_dates[None, :])
        ).astype(np.int8)

        if require_full_stay:

            expected_nights = reservations[
                "total_nights"
            ].to_numpy()

            require(
                np.array_equal(
                    matrix.sum(axis=1),
                    expected_nights
                ),
                "Planning horizon does not cover every "
                "reservation's complete stay."
            )

        return matrix, dates

    # --------------------------------------------------------
    # Capacity matrix
    # --------------------------------------------------------

    def build_capacity_matrix(
        self,
        days=None,
        capacities=None
    ):
        """
        Return room-category-by-night capacity matrix.

        Row order:
            A, D, F
        """

        days = (
            self.config.planning_horizon_days
            if days is None else days
        )

        capacities = (
            self.config.capacities
            if capacities is None else capacities
        )

        require(
            isinstance(days, int)
            and not isinstance(days, bool)
            and days > 0,
            "Invalid capacity horizon."
        )

        require(
            set(capacities) == set(ROOM_TYPES),
            "Capacity categories must be A, D and F."
        )

        require(
            all(
                isinstance(value, (int, np.integer))
                and not isinstance(value, bool)
                and value > 0
                for value in capacities.values()
            ),
            "Room capacities must be positive integers."
        )

        values = np.array(
            [capacities[room] for room in ROOM_TYPES],
            dtype=np.int64
        )

        return np.repeat(
            values[:, None],
            days,
            axis=1
        )

    # --------------------------------------------------------
    # Room category indices
    # --------------------------------------------------------

    def room_indices(self, reservations):

        mapping = {
            room: index
            for index, room in enumerate(ROOM_TYPES)
        }

        indices = reservations[
            "reserved_room_type"
        ].map(mapping)

        require(
            indices.notna().all(),
            "Unsupported room category."
        )

        return indices.to_numpy(dtype=np.int64)

    # --------------------------------------------------------
    # Economic arrays
    # --------------------------------------------------------

    def economic_arrays(
        self,
        reservations,
        rate_multiplier=1.0,
        operating_cost_ratio=None,
        relocation_cost_ratio=None
    ):
        """
        Calculate full-stay economic quantities.

        Revenue is earned only when a reservation is
        accommodated.

        Operating costs apply to accommodated stays.

        Relocation cost applies to the entire displaced stay.

        Cancellation fees are not assumed.
        """

        operating_ratio = (
            self.config.operating_cost_ratio
            if operating_cost_ratio is None
            else operating_cost_ratio
        )

        relocation_ratio = (
            self.config.relocation_cost_ratio
            if relocation_cost_ratio is None
            else relocation_cost_ratio
        )

        require(
            np.isfinite(rate_multiplier)
            and rate_multiplier > 0,
            "Invalid rate multiplier."
        )

        require(
            np.isfinite(operating_ratio)
            and 0 <= operating_ratio < 1,
            "Invalid operating cost ratio."
        )

        require(
            np.isfinite(relocation_ratio)
            and relocation_ratio > 0,
            "Invalid relocation cost ratio."
        )

        rates = reservations[
            "reserved_room_type"
        ].map(
            self.config.nightly_rates
        ).to_numpy(dtype=float)

        nights = reservations[
            "total_nights"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(rates).all()
            and (rates > 0).all(),
            "Invalid room rates."
        )

        require(
            np.isfinite(nights).all()
            and (nights > 0).all()
            and np.all(nights % 1 == 0),
            "Invalid stay durations."
        )

        rates = rates * rate_multiplier

        revenue = rates * nights

        operating_cost = revenue * operating_ratio

        relocation_cost = revenue * relocation_ratio

        return {
            "nightly_rate": rates,
            "stay_revenue": revenue,
            "stay_operating_cost": operating_cost,
            "stay_relocation_cost": relocation_cost,
            "accommodated_contribution":
                revenue - operating_cost
        }

    # --------------------------------------------------------
    # Probability arrays
    # --------------------------------------------------------

    def probability_array(
        self,
        reservations,
        method="sigmoid"
    ):
        """
        Return unconditional show-up probabilities.

        These probabilities must not be interpreted as
        conditional risks for already-active reservations.
        """

        columns = {
            "sigmoid": "p_show",
            "raw": "p_show_raw",
            "historical_prior": "p_show_historical"
        }

        require(
            method in columns,
            f"Unsupported probability method: {method}"
        )

        values = reservations[
            columns[method]
        ].to_numpy(dtype=float)

        require(
            np.isfinite(values).all()
            and np.all(values >= 0)
            and np.all(values <= 1),
            "Invalid show-up probabilities."
        )

        return values

    # --------------------------------------------------------
    # Reservation population summary
    # --------------------------------------------------------

    def population_summary(self):

        return self.reservations.groupby(
            "reserved_room_type"
        ).agg(
            reservations=("record_id", "count"),
            mean_lead_time=("lead_time", "mean"),
            mean_stay=("total_nights", "mean"),
            mean_p_cancel=("p_cancel", "mean"),
            mean_p_show=("p_show", "mean"),
            nightly_rate=(
                "simulated_nightly_rate", "first"
            )
        )


# ============================================================
# 6. OPERATIONAL INTERFACE SELF-TESTS
# ============================================================

def run_environment_tests(environment):

    print("\n" + "=" * 68)
    print("HOTEL ENVIRONMENT SELF-TESTS")
    print("=" * 68)

    # Synthetic reservations with known expected occupancy.

    sample = pd.DataFrame({
        "record_id": [
            "TEST_A",
            "TEST_D",
            "TEST_F"
        ],
        "reserved_room_type": ["A", "D", "F"],
        "arrival_date": pd.to_datetime([
            "2017-05-01",
            "2017-05-02",
            "2017-05-04"
        ]),
        "departure_date": pd.to_datetime([
            "2017-05-04",
            "2017-05-04",
            "2017-05-05"
        ]),
        "total_nights": [3, 2, 1]
    })

    occupancy, dates = (
        environment.build_occupancy_matrix(
            sample,
            start_date="2017-05-01",
            days=5
        )
    )

    expected = np.array([
        [1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0]
    ], dtype=np.int8)

    environment.check(
        "Synthetic multi-night occupancy correct",
        np.array_equal(occupancy, expected)
    )

    environment.check(
        "Departure night excluded",
        occupancy[0, 3] == 0
        and occupancy[1, 3] == 0
        and occupancy[2, 4] == 0
    )

    environment.check(
        "Full-stay room-night counts correct",
        np.array_equal(
            occupancy.sum(axis=1),
            np.array([3, 2, 1])
        )
    )

    environment.check(
        "Planning horizon length correct",
        len(dates) == 5
    )

    # A truncated horizon must fail.

    rejected_truncated_horizon = False

    try:

        environment.build_occupancy_matrix(
            sample,
            start_date="2017-05-01",
            days=2
        )

    except ValueError:

        rejected_truncated_horizon = True

    environment.check(
        "Incomplete stay horizon correctly rejected",
        rejected_truncated_horizon
    )

    capacity = environment.build_capacity_matrix(
        days=5
    )

    environment.check(
        "Capacity matrix dimensions correct",
        capacity.shape == (3, 5)
    )

    environment.check(
        "Capacity matrix values correct",
        np.array_equal(
            capacity[:, 0],
            np.array([150, 40, 5])
        )
    )

    environment.check(
        "Room category indexing correct",
        np.array_equal(
            environment.room_indices(sample),
            np.array([0, 1, 2])
        )
    )

    economics = environment.economic_arrays(sample)

    expected_revenue = np.array([
        265.50,
        228.60,
        171.00
    ])

    environment.check(
        "Full-stay revenue calculations correct",
        np.allclose(
            economics["stay_revenue"],
            expected_revenue,
            atol=TOLERANCE,
            rtol=0
        )
    )

    environment.check(
        "Operating cost calculations correct",
        np.allclose(
            economics["stay_operating_cost"],
            expected_revenue * 0.25
        )
    )

    environment.check(
        "Full-stay relocation cost correct",
        np.allclose(
            economics["stay_relocation_cost"],
            expected_revenue * 2.0
        )
    )

    environment.check(
        "Accommodated contribution correct",
        np.allclose(
            economics["accommodated_contribution"],
            expected_revenue * 0.75
        )
    )

    sensitivity = environment.economic_arrays(
        sample,
        rate_multiplier=1.2
    )

    environment.check(
        "Revenue sensitivity interface correct",
        np.allclose(
            sensitivity["stay_revenue"],
            expected_revenue * 1.2
        )
    )

    for method in [
        "sigmoid",
        "raw",
        "historical_prior"
    ]:

        probabilities = environment.probability_array(
            environment.reservations,
            method=method
        )

        environment.check(
            f"Probability interface correct: {method}",
            len(probabilities)
            == len(environment.reservations)
            and np.isfinite(probabilities).all()
            and np.all(probabilities >= 0)
            and np.all(probabilities <= 1)
        )

    # Confirm real reservations can be represented without
    # truncating their complete stays.

    first = environment.reservations.iloc[
        [0]
    ].copy()

    real_matrix, _ = (
        environment.build_occupancy_matrix(
            first,
            start_date=first[
                "arrival_date"
            ].iloc[0],
            days=int(
                first["total_nights"].iloc[0]
            )
        )
    )

    environment.check(
        "Real reservation full-stay occupancy correct",
        int(real_matrix.sum())
        == int(first["total_nights"].iloc[0])
    )


# ============================================================
# 7. SAVE CONSOLIDATED CONFIGURATION
# ============================================================

def save_environment_config(environment):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    config = environment.config

    df = environment.reservations

    result = {
        "stage": "09A",
        "status": "hotel_environment_initialized",

        "configuration": asdict(config),

        "room_type_order": list(ROOM_TYPES),

        "reference_room_capacities":
            config.capacities,

        "total_reference_capacity":
            config.total_capacity,

        "nightly_rates":
            config.nightly_rates,

        "nightly_operating_costs":
            config.operating_costs,

        "nightly_relocation_costs":
            config.relocation_costs,

        "reservation_records":
            int(len(df)),

        "reservation_room_counts": {
            str(room): int(count)
            for room, count in df[
                "reserved_room_type"
            ].value_counts().items()
        },

        "mean_cancellation_probability":
            float(df["p_cancel"].mean()),

        "mean_show_probability":
            float(df["p_show"].mean()),

        "calibration_extrapolation_records":
            int(
                df[
                    "calibration_extrapolation_flag"
                ].sum()
            ),

        "source_export_sha256":
            file_hash(environment.reservation_path),

        "source_export_config_sha256":
            file_hash(environment.export_config_path),

        "capacity_reference": {
            "historical_mean_daily_non_cancelled_demand": {
                "A": 126.95,
                "D": 32.24,
                "F": 3.97
            },
            "source":
                "Stage 04 descriptive historical analysis",
            "interpretation":
                "Illustrative reference capacities, "
                "not verified physical hotel capacities."
        },

        "operational_rules": {
            "room_consumption":
                "One room per reservation per occupied night",

            "arrival_inclusive": True,

            "departure_exclusive": True,

            "full_stay_coverage_required": True,

            "room_type_substitution": False,

            "partial_stay_accommodation": False,

            "cancellation_fee_assumed": False,

            "actual_outcomes_used": False,

            "probability_basis":
                "estimated_booking_time_unconditional",

            "relocation_risk_definition":
                "Probability of at least one reservation "
                "requiring relocation in an optimization "
                "instance.",

            "relocation_cost_basis":
                "Full-stay simulated revenue multiplied "
                "by relocation cost ratio.",

            "existing_confirmed_reservations":
                "To be defined explicitly in Stage 09B.",

            "instance_capacity_policy":
                "To be finalized in Stage 09B using "
                "outcome-free demand information."
        },

        "validation_checks_passed":
            sum(
                item["status"] == "PASS"
                for item in environment.checks
            ),

        "validation_checks_failed":
            sum(
                item["status"] == "FAIL"
                for item in environment.checks
            ),

        "validation_checks":
            environment.checks,

        "limitations": [
            "Actual physical hotel capacities are unavailable.",

            "Reference capacities are illustrative assumptions "
            "informed by historical demand analysis.",

            "Operating and relocation costs are simulated "
            "economic assumptions.",

            "Historical recorded reservations are not the "
            "complete market demand population.",

            "Historical feature snapshots may differ from "
            "original booking-time information.",

            "Booking-time probabilities are unconditional.",

            "Decision timing and confirmed reservations "
            "must be established in Stage 09B.",

            "The 5 percent relocation risk threshold is "
            "an experimental policy assumption.",

            "The primary model assumes one room per "
            "reservation and no room-type substitution.",

            "Capacity pressure and optimization feasibility "
            "must be verified before GA implementation.",

            "Probability stress scenarios and dependence "
            "will be implemented in Stage 09C."
        ]
    }

    ENVIRONMENT_CONFIG_PATH.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    return result


# ============================================================
# 8. DISPLAY SUMMARY
# ============================================================

def print_summary(environment, result):

    config = environment.config

    print("\n" + "=" * 68)
    print("STAGE 09A - HOTEL ENVIRONMENT SUMMARY")
    print("=" * 68)

    print("Hotel:", config.hotel_name)

    print(
        "Reservation population:",
        len(environment.reservations)
    )

    print("Currency:", config.currency)

    print(
        "Total reference capacity:",
        config.total_capacity
    )

    print(
        "Planning horizon:",
        config.planning_horizon_days,
        "nights"
    )

    print(
        "Target candidate population:",
        config.target_candidate_count
    )

    print(
        "Optimization scenarios:",
        config.optimization_scenarios
    )

    print(
        "Independent evaluation scenarios:",
        config.evaluation_scenarios
    )

    print(
        "Maximum relocation probability:",
        f"{config.maximum_relocation_probability:.2%}"
    )

    print("\nRoom configuration:")

    room_summary = pd.DataFrame({
        "room": list(ROOM_TYPES),
        "reference_capacity": [
            config.capacities[room]
            for room in ROOM_TYPES
        ],
        "nightly_rate": [
            config.nightly_rates[room]
            for room in ROOM_TYPES
        ],
        "operating_cost": [
            config.operating_costs[room]
            for room in ROOM_TYPES
        ],
        "relocation_cost": [
            config.relocation_costs[room]
            for room in ROOM_TYPES
        ]
    })

    print(
        room_summary.round(4).to_string(index=False)
    )

    print("\nReservation population summary:")

    print(
        environment.population_summary()
        .round(4)
        .to_string()
    )

    print(
        "\nValidation checks passed:",
        result["validation_checks_passed"]
    )

    print(
        "Validation checks failed:",
        result["validation_checks_failed"]
    )

    print("\nGenerated file:")

    print(
        " -",
        ENVIRONMENT_CONFIG_PATH.relative_to(
            ROOT
        ).as_posix()
    )

    print(
        "\nActual outcomes used: No"
    )

    print(
        "Reference capacities are simulated: Yes"
    )

    print(
        "Economic assumptions are simulated: Yes"
    )

    print(
        "Optimization instances finalized: No"
    )

    print(
        "\nStage 09A completed successfully."
    )

    print(
        "Ready for Stage 09B - "
        "Reservation Candidate Selection."
    )


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 68)
    print("STAGE 09A - HOTEL ENVIRONMENT INITIALIZATION")
    print("=" * 68)

    require(
        RESERVATION_PATH.is_file(),
        "Stage 08E reservation export is missing."
    )

    require(
        EXPORT_CONFIG_PATH.is_file(),
        "Stage 08E export configuration is missing."
    )

    protected_paths = [
        RESERVATION_PATH,
        EXPORT_CONFIG_PATH
    ]

    original_hashes = {
        path: file_hash(path)
        for path in protected_paths
    }

    environment = HotelEnvironment()

    run_environment_tests(environment)

    for path, original_hash in original_hashes.items():

        environment.check(
            f"Protected input unchanged: {path.name}",
            file_hash(path) == original_hash
        )

    result = save_environment_config(environment)

    print_summary(environment, result)


if __name__ == "__main__":
    main()
