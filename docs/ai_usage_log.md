## Stage 03 – Exploratory Data Analysis

**Date:** 22 December 2026

**AI tool:** ChatGPT (https://chatgpt.com/)

**Purpose of AI assistance:**

- Planning the exploratory data analysis.
- Generating and refining the Python implementation.
- Reviewing the implemented Python source code.
- Interpreting actual execution results.
- Reviewing generated figures and CSV summary tables.
- Identifying potential data quality and data leakage concerns.
- Identifying preliminary preprocessing strategies.
- Drafting and refining development documentation and EDA findings.

**Verification:**

The generated Python script was executed locally within the configured project environment. The terminal output confirmed successful execution and the creation of all 12 figures and 10 CSV summary tables.

The generated figures, CSV summaries and terminal output were supplied to ChatGPT for review alongside the implemented Python source code. The reported numerical findings were based on the actual generated outputs rather than hypothetical results.

The review identified methodological considerations relating to feature availability, identical records, revenue anomalies and the distinction between historical booking demand and actual hotel capacity.

The AI-assisted review was based on the supplied implementation and generated outputs rather than an independent execution of the complete analysis against the original dataset.

**Use in coursework:**

The implementation and findings support the data preparation, machine learning, uncertainty simulation and evolutionary optimization methodology.

AI-generated recommendations are treated as proposed methodological decisions and remain subject to further investigation, experimental validation and justification.

The next stage will investigate City Hotel-specific characteristics before finalizing data preprocessing and optimization parameters.




## Stage 04 – Optimization-Specific Data Analysis

**Date:** 22 December 2026

**AI tool:** ChatGPT (https://chatgpt.com/)

### Purpose of AI Assistance

- Planning the optimization-specific exploratory analysis.
- Generating the initial Python implementation.
- Investigating room category selection and multi-period room-night requirements.
- Identifying potential temporal and feature-related data leakage.
- Reviewing generated figures, terminal output and CSV tables.
- Proposing preprocessing strategies and drafting development documentation.

### Verification

The Python implementation was syntax-checked and executed locally. The terminal output confirmed the generation of 12 figures and 19 CSV tables.

The generated outputs were subsequently reviewed with AI assistance. Additional numerical cross-checks were performed using the uploaded CSV files, including reservation totals, cancellation totals, room-night reconciliation and consistency of the illustrative demand window.

### Use in Coursework

The analysis supports the design of the cancellation prediction model, simulated hotel environment and evolutionary optimization methodology.

Proposed feature treatments, revenue assumptions and capacity configurations remain subject to further validation. Output-level verification does not replace source-level testing or independent evaluation of the final system.



## Stage 05 – Data Cleaning and Preprocessing

**Date:** 22 December 2026

**AI tool:** ChatGPT (https://chatgpt.com/)

### Purpose of AI Assistance

- Planning justified preprocessing procedures based on exploratory analysis findings.
- Generating the initial Python preprocessing implementation.
- Designing separate predictive and operational eligibility rules.
- Developing data quality checks and preprocessing audit reports.
- Identifying potential temporal and feature-related leakage.
- Reviewing generated datasets, audit CSV files and terminal output.
- Suggesting a minor pandas warning correction.
- Identifying outstanding methodological requirements.
- Drafting preprocessing findings and development documentation.

### Verification

The generated Python implementation was syntax-checked and executed locally.

The initial processed datasets and audit tables were reviewed with AI assistance.

Following the warning correction, the preprocessing implementation was rerun successfully. The terminal output reported all 21 validation checks passing, three processed datasets generated and ten audit tables generated.

The reported dataset sizes, cancellation distributions and eligibility counts remained unchanged.

The raw dataset SHA-256 integrity check passed.

The final rerun was verified using its terminal output rather than an additional independent record-level comparison of the regenerated CSV files.

### Use in Coursework

The preprocessing implementation supports reproducible data preparation, cancellation probability prediction and multi-period evolutionary optimization.

AI assistance was also used to identify limitations requiring further investigation, including booking-time feature availability, extreme ADR values, zero-rate reservations and operational simulation assumptions.

These recommendations remain subject to implementation, experimental validation and critical evaluation during subsequent coursework stages.