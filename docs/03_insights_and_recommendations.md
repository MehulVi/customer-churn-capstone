# 6. Insights and recommendations (Objective 6)

All numbers come from the locked test set (1,000 customers) or the full cleaned file (5,000 customers) and are reproduced by the code in `src/` and the notebook. Charts: `figures/`. Tables: `outputs/tables/`.

## Six key insights
| # | Insight | Evidence |
|---|---|---|
| 1 | **Contract type is the biggest lever.** Month-to-month churn is 42.0%, one-year 11.8%, two-year 4.8%. Month-to-month customers are 53.3% of the base but 85.0% of churners. | Fig 4, chi-square test, odds ratio 3.39, Fig 9 |
| 2 | **Month-to-month fiber customers are the hot spot.** 1,245 customers (24.9%) churn at 59.5% and hold 56.3% of all churners. Fiber customers on one-year plans churn at only 19.0%. | Fig 5, `05_customer_segments.csv` |
| 3 | **The first year is the riskiest.** 41.7% churn in months 0-12; those customers hold 51.9% of churners. Only 74% of month-to-month customers remain after 12 months. | Fig 4, Fig 9 |
| 4 | **Warning signs appear before customers leave.** 506 customers (10.1%) with 3+ support calls or satisfaction <= 2 churn at 49.0% against 23.7% for the rest. | Fig 5, tests T8 and T9 |
| 5 | **Payment behaviour is a signal and a lever.** Auto-pay customers churn at 21.8% against 29.5%; cash or cheque payers churn most (32.5%). | Fig 5, odds ratios |
| 6 | **The model works, but a simple rule is nearly as good.** Model nets Rs 114,217 per 1,000 customers; the month-to-month fiber rule nets Rs 109,360. The gap is within chance (95% interval -Rs 4,089 to +Rs 14,701). | Fig 14, Fig 19, `13_campaign_options.csv` |

## Value of a retention campaign (1,000 test customers)
Assumptions: Rs 300 per contact; 30% of reached churners are saved; a saved customer is worth 12 months of 30% margin.

| Option | Contacted | Net value (Rs) |
|---|---|---|
| Contact everyone | 1,000 | -26,603 |
| Contact all month-to-month | 547 | 75,633 |
| Contact month-to-month fiber | 245 | 109,360 |
| **Model: score >= 0.57** | **338** | **114,217** |
| Perfect foresight (upper limit) | 263 | 194,497 |

The model strategy stays positive in 17 of 20 combinations of save rate (15%-50%) and contact cost (Rs 200-500). Break-even save rate is about 14% for the model and about 33% for contacting everyone.

## Six recommendations
| ID | Recommendation | Owner | Start | Target |
|---|---|---|---|---|
| R1 | Run a model-guided retention campaign with a 10% control group (top 20% of scores first) | Head of retention + data team | 4 Jan 2027 | Save rate >= 30%; net >= Rs 100,000 per 1,000 |
| R2 | Move month-to-month fiber customers to one-year plans | Marketing manager | 5 Feb 2027 | Conversion >= 10%; group churn < 50% |
| R3 | Call customers with early warning signs within 48 hours | Customer-care manager | 1 Feb 2027 | Calls in 48 h >= 90%; flagged churn < 40% |
| R4 | Build a first-year onboarding programme | Customer care + marketing | 1 Mar 2027 | First-year churn < 38% |
| R5 | Encourage auto-pay and digital payment | Finance + marketing | 1 Apr 2027 | Auto-pay share 41.4% -> 45% |
| R6 | Monitor, test and improve the model every month | Data team | Jan 2027 | Top-decile hit rate >= 60%; ROC-AUC >= 0.80 |

Impacts overlap and must not be added together. Details, risks and the action plan are in the report (Section 6). Machine-readable version: [`../outputs/tables/15_recommendations.csv`](../outputs/tables/15_recommendations.csv).
