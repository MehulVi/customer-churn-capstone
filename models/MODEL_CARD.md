# Model card: NovaTel churn model

**Model:** Logistic regression (regularisation C = 0.1, balanced class weights) inside a scikit-learn Pipeline that imputes, scales and one-hot encodes the inputs.
**Files:** `churn_logistic_regression.joblib` (model), `model_info.json` (threshold, input lists, metrics, library versions).
**Use it with:** `python src/predict.py --input <customers.csv> --output <scored.csv>`

## Intended use
Rank NovaTel customers by risk of cancelling in the next six-month window so that a retention team can contact the highest-risk customers first. Not for any decision about service levels, pricing or eligibility.

## Training data
4,000 customers (the `train` rows of `data/processed/novatel_customers_clean.csv`). The data is **simulated**; results describe the simulation and must be re-checked on real data before use.

## Inputs
25 columns: 14 numeric (tenure, charges, support calls, late payments, data usage, satisfaction, engineered features) and 11 categorical (contract, internet service, add-ons, payment method, city, tenure group, and others). **Not used:** customer_id, churn_reason (data leakage), gender, age, senior_citizen (protected attributes).

## Performance (1,000 locked test customers)
| Measure | Value |
|---|---|
| ROC-AUC | 0.844 (95% interval 0.816 to 0.871) |
| Decision threshold | 0.57 (chosen on out-of-fold training scores to maximise net campaign value) |
| Recall / precision | 73.4% / 57.1% |
| Accuracy | 78.5% (always predicting "stays" gives 73.7%) |
| Top 20% of scores | reach 51.7% of all churners (lift 2.6x) |

Stability over five other random splits: ROC-AUC 0.846 +/- 0.012.

## Fairness check
Performance is close for men and women (ROC-AUC 0.84 and 0.85, recall 72.9% and 73.9%). Senior citizens are a small group in the test set (57 customers), so differences of a few points cannot be told from chance. Monitor on larger samples.

## Limitations
- Weak on annual-contract and long-tenure customers (recall 10% and 14%); these "quiet leavers" show no warning signs in the data.
- Scores are not calibrated probabilities because of class weights.
- Learns association, not cause: a high score does not mean a change in plan will prevent churn.
- A simple rule (month-to-month fiber) earns almost as much on the test sample; the difference is within chance.

## Ethical considerations
Protected attributes are excluded, but other inputs can act as stand-ins. Audit contact rates and recall by group each month, and keep a control group.
