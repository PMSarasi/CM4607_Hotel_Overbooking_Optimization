## 22 December 2026 — Initial Dataset Audit

- Completed GitHub and VS Code project setup.
- Configured Python 3.11 virtual environment and installed project dependencies.
- Created the initial problem formulation and central configuration.
- Successfully implemented and executed the dataset auditing module.
- Confirmed 119,390 booking records and 32 features.
- Identified 79,330 City Hotel reservations and 40,060 Resort Hotel reservations.
- Identified missing values in four features.
- Identified 31,994 repeated rows beyond their first occurrence.
- Identified numerical anomalies and potential data leakage risks.
- Preserved the original dataset without modification.
- Generated three dataset audit summary tables.

Next step: Comprehensive exploratory data analysis, anomaly investigation and feature availability assessment.




## Stage 03 – Exploratory Data Analysis

**Date:** 22 December 2026

**Status:** Completed successfully; generated outputs reviewed.

### Implementation

- Implemented `src/exploratory_analysis.py`.
- Developed modular functions for booking behaviour, cancellation patterns, ADR, length of stay and data quality analysis.
- Generated 12 report-quality figures at 300 DPI.
- Generated 10 supporting CSV summary tables.
- Preserved the original raw dataset.
- Documented findings in `docs/eda_findings.md`.

### Key Findings

- Overall cancellation rate: 37.04%.
- City Hotel cancellation rate: 41.73%.
- Resort Hotel cancellation rate: 27.76%.
- Confirmed City Hotel as the primary experimental environment, containing 79,330 reservations.
- Cancellation rates increased across the observed lead-time groups.
- Identified differences in cancellation behaviour across market segments, customer types and reserved room categories.
- Identified potential data leakage concerns associated with deposit type, particularly the 99.36% cancellation rate among non-refundable reservations.
- Identified 31,994 exact duplicate rows beyond their first occurrence across the complete dataset.
- Identified missing values, extreme ADR values, zero-night bookings and other unusual booking characteristics.
- Confirmed that City Hotel has an average stay duration of approximately 2.98 nights, supporting multi-period room capacity optimization.
- Established preliminary data cleaning and feature selection considerations without permanently removing any records.

### Validation

- The EDA script executed successfully without reported errors or warnings.
- All 12 generated figures and 10 supporting EDA CSV tables were reviewed alongside the three initial dataset audit tables.
- Reviewed cancellation percentages, booking distributions, categorical summaries and data quality statistics for consistency with the terminal output.
- Confirmed that the generated results support the selected problem formulation.
- Identified the need for further City Hotel-specific analysis before finalizing preprocessing and optimization parameters.

### Limitations

- Most feature-level analyses represent both hotels combined rather than City Hotel alone.
- Actual hotel room capacities and operational costs are not available in the dataset.
- Feature availability at the intended booking decision time requires further investigation.
- Output verification does not constitute an independent reproduction of every calculation from the raw dataset.

### Next Stage

Implement City Hotel-specific optimization data analysis, including room category selection, room-specific revenue analysis, temporal feature availability, daily arrival demand, overlapping reservation intervals and concurrent room-night demand.

Use these findings to establish justified preprocessing rules, prevent potential data leakage and support the subsequent machine learning, Monte Carlo simulation and Genetic Algorithm implementations.