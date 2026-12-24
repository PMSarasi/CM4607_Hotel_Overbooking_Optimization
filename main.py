"""
CM4607 - Computational Intelligence Coursework

Project entry point.

Currently provides project environment and directory
verification. End-to-end system execution will be
integrated during Stage 12.
"""

import platform
import sys

from config import (
    PROJECT_NAME,
    MODULE_CODE,
    MODULE_NAME,
    BASE_DIR,
    RANDOM_SEED,
    RAW_DATA_PATH,
    REQUIRED_DIRECTORIES,
    create_project_directories,
)


def verify_project_setup():
    """Verify the basic project environment."""

    create_project_directories()

    print("=" * 75)
    print("PROJECT SETUP VERIFICATION")
    print("=" * 75)

    print(f"Project: {PROJECT_NAME}")
    print(f"Module: {MODULE_CODE} - {MODULE_NAME}")
    print(f"Python version: {platform.python_version()}")
    print(f"Python executable: {sys.executable}")
    print(f"Operating system: {platform.system()}")
    print(f"Project directory: {BASE_DIR}")
    print(f"Default random seed: {RANDOM_SEED}")

    print("\nDIRECTORY VERIFICATION")
    print("-" * 75)

    checks = []

    for directory in REQUIRED_DIRECTORIES:

        passed = directory.is_dir()

        checks.append(passed)

        status = "PASS" if passed else "FAIL"

        print(
            f"[{status}] "
            f"{directory.relative_to(BASE_DIR)}"
        )

    print("\nDATASET VERIFICATION")
    print("-" * 75)

    dataset_exists = RAW_DATA_PATH.is_file()

    checks.append(dataset_exists)

    if dataset_exists:

        size_mb = RAW_DATA_PATH.stat().st_size / (1024 ** 2)

        print("[PASS] Original dataset available")
        print(f"Dataset: {RAW_DATA_PATH.name}")
        print(f"File size: {size_mb:.2f} MB")

    else:

        print("[FAIL] Original dataset not found")
        print(f"Expected path: {RAW_DATA_PATH}")

    passed_count = sum(checks)
    failed_count = len(checks) - passed_count

    print("\n" + "=" * 75)
    print("PROJECT SETUP SUMMARY")
    print("=" * 75)

    print(f"Total checks: {len(checks)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    if all(checks):

        print("\nPROJECT SETUP VERIFIED SUCCESSFULLY")

        return 0

    print("\nPROJECT SETUP REQUIRES ATTENTION")

    return 1


def main():
    """Execute the project setup verification."""

    return verify_project_setup()


if __name__ == "__main__":

    raise SystemExit(main())