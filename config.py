
"""
Central configuration for the hotel overbooking optimization project.
"""

from pathlib import Path

# Project information
PROJECT_NAME = "Risk-Aware Hotel Overbooking Optimization"
RANDOM_SEED = 42

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
OPTIMIZATION_DIR = RESULTS_DIR / "optimization"

DOCS_DIR = BASE_DIR / "docs"

# Dataset configuration
RAW_DATA_PATH = RAW_DATA_DIR / "hotel_bookings.csv"

TARGET_COLUMN = "is_canceled"
HOTEL_COLUMN = "hotel"

# Proposed primary hotel for optimization
PRIMARY_HOTEL = "City Hotel"

# Ensure required directories exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    OPTIMIZATION_DIR,
    DOCS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
