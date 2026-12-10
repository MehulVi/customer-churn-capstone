# 1. Problem definition (Objective 1)

## Problem selected
Customer churn at **NovaTel**, a fictional Indian telecom provider selling mobile, DSL and fiber plans. Chosen because it passes five tests: real-world relevance, data availability, measurable outcome, right difficulty and actionable result.

## Problem statement
NovaTel loses about 26% of its customers in six months. Each lost customer takes away monthly revenue, and winning a replacement costs more than keeping the customer. The retention team has no reliable way to decide whom to contact.

**Analytical question:** Which customers are likely to leave, what is driving them to leave, and what should NovaTel do about it?

**Data science task:** binary classification of churn (yes or no) with a probability score, supported by statistical tests, survival analysis and customer segmentation.

## Objectives (SMART, fixed before any model was trained)
| No. | Objective | Target | Result |
|---|---|---|---|
| O1 | Rank customers by churn risk on unseen data | ROC-AUC >= 0.80 | **0.844** (met) |
| O2 | Find most churners without contacting too many loyal customers | Recall >= 70% and precision >= 40% | **73.4% / 57.1%** (met) |
| O3 | Identify main drivers using tests and model importance | At least 5 drivers confirmed by two methods | **7 drivers** (met) |
| O4 | Show a model-guided campaign earns more than contacting everyone | Positive net value, better than contacting everyone | **Rs 114,217 vs -Rs 26,603 per 1,000 customers** (met) |
| O5 | Deliver report and presentation plan within four weeks | Submitted by 7 December 2026 | Delivered |

## Key questions
1. How big is the churn problem, and who churns?
2. Which factors are linked to churn, and are the links real or chance?
3. When do customers leave, and are there distinct customer groups?
4. Which model predicts churn best, and how good is it on unseen customers?
5. Where does the model fail, and how can it be improved?
6. How much can a retention campaign earn, and what should NovaTel do?
7. Can other people understand, check and repeat the work?

## Scope
| In scope | Out of scope |
|---|---|
| Customer records, plans, billing, support calls, satisfaction | Real-time scoring |
| Churn prediction, drivers, segments, campaign value, recommendations | Network quality and competitor price data |
| Logistic regression, decision tree, random forest, gradient boosting | Deep learning |
| Offline evaluation on a locked test set | Live A/B test, production application |

## Requirements
- **Data:** at least 5,000 labelled customers with demographics, services, billing and a Churn column; no names or phone numbers.
- **Technical:** Python 3.10+, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn.
- **Business:** the model must be explainable to retention managers; false alarms must stay affordable.
- **Ethical and legal:** gender, age and senior-citizen status are not model inputs and are used only to check fairness.
- **Assumptions:** a contact costs Rs 300; a reached churner is saved with probability 0.30; a saved customer is worth 12 months of 30% margin on the monthly bill.

## Expected outcomes
Clean dataset and dictionary; analysis results; a tuned and evaluated model; error and limitation review; insights and recommendations; report and presentation. See [`OBJECTIVES_CHECKLIST.md`](OBJECTIVES_CHECKLIST.md) for where each one is delivered.
