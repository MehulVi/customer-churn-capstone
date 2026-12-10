# 5 and 7. Limitations and future scope (Objectives 5 and 7)

## Limitations
| Area | Limitation | How it was handled |
|---|---|---|
| Simulated data | Records come from a script, not real customers | Disclosed everywhere; the pipeline can be re-run on real data |
| Single window | Six months from one period | Listed as future scope |
| Business assumptions | Save rate 30%, Rs 300 per contact, 12 months of 30% margin | Sensitivity tests; control group recommended (R1) |
| Association, not cause | Long-contract customers may simply be the loyal type | Impact estimates halved; A/B test recommended |
| Uncalibrated scores | Class weights push scores upward | Threshold chosen empirically on out-of-fold scores |
| Small groups | 263 churners and 57 senior citizens in the test set | Intervals shown; fairness to be monitored |
| Missing information | No network quality, competitor prices, call content or time trends | Quiet leavers (26.6% of churners missed) cannot be found |
| Many tests | Nine tests and many charts | Bonferroni limit shown; weak results (price rise, p = 0.039) not relied on |
| Whole-file fill | Medians for 18 monthly charges taken from the whole file | Disclosed; tiny (0.4% of rows) |

## Where the model fails
It finds 83% of churners on month-to-month plans but almost none on annual contracts (2 of 21 on one-year, 0 of 13 on two-year plans). Missed churners are "quiet leavers": longer tenure, cheaper plans, fewer support calls and higher satisfaction. See `outputs/tables/10_error_analysis_by_group.csv`.

## Future scope
1. **Repeat on real data**: run the delivered pipeline on a real customer extract.
2. **A/B test of the campaign**: hold out 10% of flagged customers to measure the true save rate.
3. **Uplift modelling**: model who is persuaded by an offer, not only who will leave.
4. **Richer inputs**: network quality, usage trends, call-centre notes.
5. **Time-to-churn model**: Cox or discrete-time survival model.
6. **Calibration and monitoring**: calibrate scores, track monthly, retrain quarterly, audit fairness.
7. **Production use**: schedule scoring, build the call list, connect to the CRM (`src/predict.py` is the starting point).
