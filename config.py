"""
CM4607 - Computational Intelligence Coursework

Central configuration for the project:
Risk-Aware Multi-Period Hotel Overbooking Optimization
Using Machine Learning and Genetic Algorithms.

This module defines project metadata, directory paths,
dataset configuration and the default reproducibility seed.
"""

from pathlib import Path


# ============================================================
# 1. PROJECT INFORMATION
# ============================================================

PROJECT_NAME = (
    "Risk-Aware Multi-Period Hotel Overbooking Optimization "
    "Using Machine Learning and Genetic Algorithms"
)

MODULE_CODE = "CM4607"
MODULE_NAME = "Computational Intelligence"

RANDOM_SEED = 42


# ============================================================
# 2. PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SRC_DIR = BASE_DIR / "src"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
TESTS_DIR = BASE_DIR / "tests"

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
OPTIMIZATION_DIR = RESULTS_DIR / "optimization"

DOCS_DIR = BASE_DIR / "docs"
DIAGRAMS_DIR = DOCS_DIR / "diagrams"


# ============================================================
# 3. DATASET CONFIGURATION
# ============================================================

RAW_DATA_PATH = RAW_DATA_DIR / "hotel_bookings.csv"

TARGET_COLUMN = "is_canceled"
HOTEL_COLUMN = "hotel"

PRIMARY_HOTEL = "City Hotel"


# ============================================================
# 4. REQUIRED PROJECT DIRECTORIES
# ============================================================

REQUIRED_DIRECTORIES = (
    SRC_DIR,
    NOTEBOOKS_DIR,
    TESTS_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    OPTIMIZATION_DIR,
    DOCS_DIR,
    DIAGRAMS_DIR,
)


def create_project_directories():
    """Create required directories without modifying existing files."""

    for directory in REQUIRED_DIRECTORIES:
        directory.mkdir(parents=True, exist_ok=True)


# Preserve the original directory initialization behaviour.
create_project_directories()