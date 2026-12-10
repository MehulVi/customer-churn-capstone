# 2. Data dictionary (Objective 2)

The data is **simulated** (`src/capstone_data_generation.py`, seed 2026). Raw file: `data/raw/novatel_customers_raw.csv` (5,040 rows, 22 columns). Clean file: `data/processed/novatel_customers_clean.csv` (5,000 rows, with the added columns and a `split` column marking train or test rows).

## Raw columns
| Column | Type | Meaning | Model input |
|---|---|---|---|
| customer_id | Text | Unique customer code | No (identifier) |
| gender | Category | Male or Female | No (fairness check only) |
| age | Number | Age in years, 18 to 100 after cleaning | No (fairness check only) |
| city | Category | Mumbai, Delhi, Bengaluru, Hyderabad, Pune, Chennai | Yes |
| tenure_months | Number | Months as a customer, 0 to 72 | Yes |
| contract | Category | Month-to-month, One year, Two year | Yes |
| phone_service | Category | Yes or No | Yes |
| internet_service | Category | Fiber optic, DSL, No (mobile only) | Yes |
| online_security, tech_support, device_protection, streaming_tv | Category | Yes, No, or No internet service | Yes |
| payment_method | Category | UPI, Credit card auto-pay, Bank auto-debit, Cash or cheque | Yes |
| paperless_billing | Category | Yes or No | Yes |
| monthly_charges | Number (Rs) | Current monthly bill | Yes |
| total_charges | Number (Rs) | Total billed since joining (blank for tenure 0 in the raw file) | Yes |
| support_calls_90d | Count | Support calls in the last 90 days | Yes |
| late_payments_6m | Count | Late payments in the last six months | Yes |
| data_usage_gb | Number | Average monthly data use in GB | Yes |
| satisfaction_score | Number | Rating 1 to 5; about 7.5% empty | Yes (filled in the pipeline) |
| churn_reason | Category | Reason given by churners; empty for others | **No: data leakage** |
| churn | Target | Yes if the customer cancelled during the window | Target |

## Columns added during preparation
| Column | Meaning |
|---|---|
| senior_citizen | 1 if age >= 60 (fairness check only) |
| satisfaction_missing | 1 if the satisfaction score was empty |
| churn_flag | Churn as 1 or 0 (target) |
| tenure_group | 0-12, 13-24, 25-48 or 49-72 months |
| num_addons | Add-ons taken, 0 to 4 |
| avg_monthly_spend | Total charges divided by months of tenure (at least 1) |
| price_rise | 1 if current charges are more than 3% above the long-run average |
| auto_pay | 1 if the payment method is card or bank auto-debit |
| high_support | 1 if three or more support calls in 90 days |
| protection_bundle | 1 if both online security and tech support |
| segment | Customer segment found by K-means (4 groups) |
| split | `train` (4,000 customers) or `test` (1,000 locked customers) |

## Cleaning log (nine checks)
| Check | Found | Action |
|---|---|---|
| Repeated rows | 40 exact copies | Removed |
| City labels | 25 spellings for 6 cities | Trimmed, title-cased, Bangalore mapped to Bengaluru |
| Contract labels | 6 spellings for 3 plans | Standardised |
| Blank total charges | 12, all tenure 0 | Set to 0 (not yet billed) |
| Missing monthly charges | 18 | Median of same internet service and contract |
| Data-usage unit error | 6 values above 5,000 GB | Divided by 1,000 (5 genuine heavy users kept) |
| Impossible ages | 5 (0, 144, 150, 175, 199) | Replaced with the median |
| Empty satisfaction scores | 377 (7.5%) | Flag column; median filled inside the pipeline on training rows |
| Leakage and ID columns | churn_reason, customer_id | Excluded from model inputs |

Full numbers: [`../outputs/tables/01_cleaning_log.csv`](../outputs/tables/01_cleaning_log.csv).
