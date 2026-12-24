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


---

## Stage 06 – Feature Engineering and Temporal Dataset Preparation

**Date:** 22–23 December 2026

**AI tool:** OpenAI ChatGPT

### Purpose of AI usage

AI assistance was used to support feature engineering implementation, methodological investigation, debugging, experimental design, validation and technical documentation.

### AI assistance received

- Assisted with the design and implementation of numerical and categorical feature engineering.
- Suggested logarithmic and cyclical feature transformations.
- Assisted with defining compact and engineered predictor configurations.
- Assisted with identifying potentially leakage-prone attributes.
- Identified potential outcome-dependent selection bias in the initial temporal partitioning approach.
- Suggested alternative outcome-independent maturity-based partitioning approaches.
- Generated diagnostic experiment code for investigating lead times, stay durations, outcome maturity, population coverage and ADR distributions.
- Assisted with interpreting diagnostic experiment results.
- Assisted with correcting a pandas compatibility warning.
- Recommended the restricted primary experimental scope of 0–60 days lead time and 1–14 nights stay duration.
- Assisted with implementing the revised fixed maturity-gap approach.
- Assisted with training-only ADR threshold estimation and alternative revenue representations.
- Assisted with designing internal validation checks and audit outputs.
- Reviewed local execution results and generated output files.
- Assisted with identifying remaining methodological limitations.
- Assisted with preparing the methodological issue tracker and Stage 06 documentation.

### Student activities

- Created and maintained the project files using VS Code.
- Executed the initial feature engineering implementation.
- Reviewed the generated results and identified areas requiring further investigation with AI assistance.
- Executed the diagnostic experiments using the project dataset.
- Corrected the pandas compatibility issue.
- Created the methodological issue tracker.
- Backed up the initial implementation.
- Applied the revised feature engineering implementation.
- Executed Python syntax and implementation checks locally.
- Examined the generated dataset partitions and audit outputs.
- Submitted generated files for additional AI-assisted review.
- Reviewed the proposed methodological decisions and limitations.
- Maintained the project repository and development documentation.

### Verification

The revised implementation completed 58 internal validation checks successfully during local execution.

The implementation generated 29 output files, comprising 14 processed CSV files, one JSON configuration file and 14 audit CSV files.

The source dataset integrity check reported that the input remained unchanged.

AI-assisted reviews were used as supplementary verification and do not replace the student's responsibility for understanding, validating and defending the implementation.

### Methodological limitations and responsibility

The restricted operational population, temporal distribution differences, historical predictor availability and revenue proxy limitations remain documented.

The student is responsible for understanding the implemented methods, evaluating the generated results, justifying experimental assumptions and explaining the implementation during the coursework demonstration.

AI assistance does not independently establish the validity of the original historical dataset or guarantee the correctness of every methodological assumption.



## 23 December 2026 — Stage 07: Machine Learning Development

### AI Tool Used

ChatGPT.

### Purpose of AI Assistance

AI assistance was used to support machine learning implementation, experimental design, diagnostic analysis, methodological improvement, debugging, verification and technical documentation.

### Areas of Assistance

- Designing the machine learning development workflow.
- Selecting candidate machine learning algorithms and evaluation metrics.
- Generating and refining Python implementation code.
- Designing chronological model evaluation procedures.
- Investigating classification threshold sensitivity.
- Interpreting probability prediction performance.
- Investigating temporal numerical and categorical feature drift.
- Supporting hyperparameter tuning and model selection.
- Designing probability shrinkage experiments.
- Investigating alternative training maturity rules.
- Designing planned-departure training population recovery.
- Reviewing experimental CSV files, figures and terminal outputs.
- Supporting final methodological audit implementation.
- Designing model artifact verification and prediction reproduction checks.
- Identifying and correcting the temporal output inventory condition.
- Identifying and correcting the pandas weekday deprecation warning.
- Supporting the preparation of technical documentation.

### Student Activities

The student executed the generated and revised implementations within the local project environment, inspected the generated outputs, supplied experimental evidence for review and applied identified corrections.

The student maintained the project repository, processed datasets, model artifacts, experimental outputs and development documentation.

### Verification Evidence

The local implementation reported:

- Successful environment verification.
- Reproduction of all 14 initial validation metric sets.
- Recovery of 2,209 additional development training reservations.
- Successful final methodological audit with 25 passing checks.
- Successful final model verification with 397 passing checks.
- Successful reproduction of validation predictions from three saved model artifacts.

The actual execution of the serialized model artifacts was performed within the student's local environment.

### Methodological Decisions

Probability-oriented performance was prioritized over classification accuracy because the downstream Genetic Algorithm requires estimated cancellation probabilities.

The planned-departure maturity approach was investigated as an alternative to the original fixed-gap approach.

Random Forest was retained under the established chronological selection procedure rather than changing the selection rule retrospectively based on a single validation period.

Fold 4 underperformance was retained as a documented limitation rather than removed from the evaluation.

### Limitations of AI Assistance

AI-generated implementations and interpretations require verification against actual execution results and coursework requirements.

Passing the implemented verification checks does not establish the absence of all possible methodological issues.

Historical feature availability, reconstructed reservation dates, temporal distribution shifts and probability calibration limitations remain relevant.

### Outcome

AI assistance supported the iterative development and verification of the provisional cancellation prediction component.

The selected model is retained for Stage 08 probability calibration and final evaluation.

The student remains responsible for understanding, validating and explaining the submitted implementation and its methodological decisions.


---

## AI Assistance — Stage 08

**Date:** 23 December 2026
**AI tool:** OpenAI ChatGPT
**Development stage:** Probability calibration, evaluation and optimizer export

### Purpose of AI assistance

AI assistance was used to support the design, implementation, debugging, interpretation and documentation of the probability calibration and evaluation component.

### Activities supported

- Designing chronological calibration fitting and method-selection procedures.
- Generating and refining Python implementation code.
- Supporting sigmoid and isotonic calibration comparisons.
- Identifying potential test-driven selection and outcome leakage risks.
- Designing probability evaluation metrics and reliability analysis.
- Implementing paired and calendar block bootstrap diagnostics.
- Interpreting temporal and subgroup probability differences.
- Identifying and correcting misleading precision-recall visualization.
- Supporting artifact integrity and prediction replay verification.
- Designing an explicit optimizer input column allowlist.
- Recommending training-derived simulated room rates.
- Preparing development documentation and methodological limitation summaries.

### Student execution and verification

The implementation was executed locally within the project Python environment. Generated terminal outputs, validation tables, figures and configuration files were inspected during development.

Identified implementation issues were corrected and the affected scripts were rerun.

The final robustness analysis reported 62 successful validation checks, while the final optimizer export reported 111 successful validation checks.

### Academic and methodological considerations

AI-generated suggestions and code require student review, understanding and verification. AI assistance does not replace empirical execution or critical interpretation of the results.

The selected calibration method was preserved after test evaluation to avoid test-driven selection.

Simulation assumptions, probability interpretation and remaining methodological limitations were documented explicitly.

The student remains responsible for the submitted implementation, interpretation of results and explanation of technical decisions during the coursework demonstration and viva.


## 2026-12-23 — Stage 09: Hotel Environment and Monte Carlo Simulation

### AI assistance

ChatGPT was used to assist with:

- Designing the simulated hotel environment.
- Defining room capacity and economic assumptions.
- Developing reproducible reservation candidate selection.
- Constructing capacity-pressure instances.
- Implementing independent and correlated Monte Carlo simulation.
- Designing adverse probability sensitivity experiments.
- Resolving Python package import and VS Code configuration issues.
- Developing integrated validation code.
- Reviewing simulation outputs and methodological limitations.
- Preparing technical documentation.

### Student verification

The student executed the implementation in the local Python virtual environment, reviewed terminal outputs and generated artifacts, and completed integrated validation.

The final integrated validation recorded 122 passed checks and zero failures.

### Limitations

AI-generated implementation and documentation require student understanding, verification and justification. Simulation assumptions must not be presented as verified real-world hotel operating conditions.



## Stage 10 — Genetic Algorithm Implementation

**Date:** 24 December 2026

**AI tool:** ChatGPT

### Purpose of AI Assistance

AI assistance was used to support:

- Mathematical formulation of the reservation acceptance optimization problem.
- Full-stay allocation implementation and validation.
- Financial objective and risk-aware fitness design.
- DEAP-based Genetic Algorithm implementation.
- Evolutionary operators, population initialization, elitism and fitness caching.
- Multi-instance experimental design and result analysis.
- Convergence and comparative performance visualizations.
- Integrated validation and deterministic reproducibility testing.
- Artifact export and verification.
- Notebook explanations, documentation and critical evaluation.

### Student Implementation and Verification

The student executed the notebook within the local project environment, reviewed the generated outputs and supplied the executed notebook for iterative review.

The implementation was refined through successive validation checkpoints.

All 621 recorded implementation checks passed, and the deterministic reproducibility experiment produced identical optimization results.

AI-assisted explanations and interpretations were reviewed against the recorded experimental outputs.

### Responsible Use and Limitations

The reported findings are based on executed experimental outputs rather than assumed improvements.

Optimization-stage results are distinguished from independent evaluation results.

AI assistance does not establish global optimality, real-world profitability or a guaranteed assessment grade.

The student remains responsible for understanding, verifying and explaining the submitted implementation and methodological decisions.
## Stage 01 - Project Setup Finalization

AI assistance was used to review and refine the central
configuration, preliminary entry point, Git exclusion
rules and package documentation.

AI assistance also supported the preparation of dependency
verification commands and project setup validation.

The generated changes were reviewed and executed in the
local development environment.

All 12 project setup checks and 16 dependency checks
passed. No dependency conflicts were reported.

Existing experimental datasets, trained models and
optimization configurations were not intentionally changed.

