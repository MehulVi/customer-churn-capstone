# Objectives checklist: where each requirement is delivered

This table maps every requirement of the Task 6 objectives to the files that deliver it.

| # | Requirement of the task | Delivered in |
|---|---|---|
| **1** | **Define the Capstone Problem** | |
| 1.1 | Select a real-world business, analytical or research problem | Customer churn at a telecom provider: [`docs/01_problem_definition.md`](01_problem_definition.md), report Section 1.2 |
| 1.2 | Problem statement | [`docs/01_problem_definition.md`](01_problem_definition.md), report Section 1.3, notebook Section 1 |
| 1.3 | Objectives | Five SMART objectives with targets and results: [`docs/01_problem_definition.md`](01_problem_definition.md), report Sections 1.4 and 4.6 |
| 1.4 | Scope | In-scope and out-of-scope lists: [`docs/01_problem_definition.md`](01_problem_definition.md), report Section 1.8 |
| 1.5 | Requirements | Data, technical, business, ethical and time requirements: [`docs/01_problem_definition.md`](01_problem_definition.md), `requirements.txt` |
| 1.6 | Expected outcomes | [`docs/01_problem_definition.md`](01_problem_definition.md), report Section 1.9 |
| **2** | **Collect & Prepare Data** | |
| 2.1 | Gather relevant data from reliable sources | `data/raw/novatel_customers_raw.csv`, `src/capstone_data_generation.py`; source comparison and reliability checklist in report Section 2.1 |
| 2.2 | Data cleaning | Nine checks: notebook Section 2.2, `src/common.py` (`clean`), [`docs/02_data_dictionary.md`](02_data_dictionary.md), `outputs/tables/01_cleaning_log.csv` |
| 2.3 | Preprocessing | Imputation, scaling, one-hot encoding, stratified split: notebook Section 2.5, `src/common.py` (`preprocessor`) |
| 2.4 | Feature engineering | Seven features: notebook Section 2.3, `src/common.py` (`add_features`) |
| 2.5 | Exploratory data analysis | Notebook Section 2.4, report Section 2.6, `figures/fig04` to `fig06` |
| 2.6 | The prepared dataset | `data/processed/novatel_customers_clean.csv` (with train/test split column) |
| **3** | **Apply Data Science Techniques** | |
| 3.1 | Statistical methods | Nine hypothesis tests, odds ratios: notebook Section 3.1, `outputs/tables/02_statistical_tests.csv`, `03_logistic_odds_ratios.csv` |
| 3.2 | Data analysis techniques | Kaplan-Meier survival and K-means segmentation: notebook Section 3.2, `outputs/tables/04_survival_by_contract.csv`, `05_customer_segments.csv` |
| 3.3 | Machine learning algorithms | Logistic regression, decision tree, random forest, gradient boosting: notebook Section 4, `src/stage_b.py` |
| 3.4 | Choice of technique explained | Report Section 3.1 and `figures/fig07_technique_flow.png` |
| **4** | **Build & Evaluate the Solution** | |
| 4.1 | Develop the solution | Tuned logistic regression pipeline: `models/churn_logistic_regression.joblib`, notebook Section 4 |
| 4.2 | Evaluate with appropriate metrics | ROC-AUC, PR-AUC, precision, recall, F1, lift, net value: `outputs/tables/06` to `09`, notebook Sections 4.1 to 4.4 |
| 4.3 | Baseline and comparison | `outputs/tables/06_model_comparison_cv.csv`, `07_tuning_results.csv` |
| 4.4 | Reusable model and scoring script | `models/MODEL_CARD.md`, `src/predict.py`, `outputs/sample_scored_customers.csv` |
| **5** | **Analyze results, errors, limitations and opportunities for improvement** | |
| 5.1 | Results | Report Sections 4.5 and 4.6; `outputs/tables/08_test_set_metrics.csv` |
| 5.2 | Errors | Error analysis by group and profile of missed churners: notebook Section 5.1, `outputs/tables/10_error_analysis_by_group.csv` |
| 5.3 | Drivers, overfitting, stability, fairness | Notebook Sections 5.2 and 5.3, `outputs/tables/11_permutation_importance.csv`, `12_fairness_check.csv` |
| 5.4 | Limitations | [`docs/04_limitations_and_future_scope.md`](04_limitations_and_future_scope.md), report Section 5.5 |
| 5.5 | Opportunities for improvement | [`docs/04_limitations_and_future_scope.md`](04_limitations_and_future_scope.md), report Section 5.6 |
| **6** | **Generate Insights & Recommendations** | |
| 6.1 | Meaningful visualisations | `figures/` (21 charts and diagrams), dashboard `figures/fig18_dashboard.png` |
| 6.2 | Key insights | Six insights: [`docs/03_insights_and_recommendations.md`](03_insights_and_recommendations.md), report Section 6.2 |
| 6.3 | Data-driven recommendations | Six recommendations with owners, dates, targets: [`docs/03_insights_and_recommendations.md`](03_insights_and_recommendations.md), `outputs/tables/15_recommendations.csv` |
| 6.4 | Business impact | `outputs/tables/13_campaign_options.csv`, `14_campaign_sensitivity.csv`, notebook Section 6.1 |
| **7** | **Document & Present the Capstone** | |
| 7.1 | Complete project report | `report/Capstone_Report_Customer_Churn.pdf` and `.docx` (58 pages) |
| 7.2 | Presentation | `presentation/Capstone_Presentation.pptx` (12 slides, with speaker notes) and `.pdf` |
| 7.3 | Problem statement, methodology, data preparation | Report Sections 1 to 3 |
| 7.4 | Analysis or model, results | Report Sections 3 to 5 |
| 7.5 | Visualisations, insights, recommendations | Report Section 6 |
| 7.6 | Limitations and future scope | [`docs/04_limitations_and_future_scope.md`](04_limitations_and_future_scope.md), report Section 7.4 |
| 7.7 | Reproducibility | `README.md`, `requirements.txt`, `src/capstone_analysis.py`, notebook, report Appendix B |
