import json, pickle, numpy as np, pandas as pd
from common import *
d = pickle.load(open('clean.pkl', 'rb')); A = pickle.load(open('arrays.pkl', 'rb')); C = json.load(open('results_C.json'))
te = A['te']; p = A['p_te']; y = A['y_te']; n = len(y)
COST, SUCC, MARGIN, MONTHS = 300, .30, .30, 12
val = MONTHS * MARGIN * te.monthly_charges.values
def net(c, cost=COST, s=SUCC): c = np.asarray(c, bool); return (c * (y * s * val - cost)).sum()
mod = p >= C['t_val']; rule = ((te.contract == 'Month-to-month') & (te.internet_service == 'Fiber optic')).values
top20 = np.zeros(n, bool); top20[np.argsort(-p)[:n // 5]] = True
rng = np.random.default_rng(RS); diff = []; diff_all = []; nets = []; diff20 = []
for _ in range(1000):
    b = rng.choice(n, n)
    def nb(c): c = c[b]; return (c * (y[b] * SUCC * val[b] - COST)).sum()
    nets.append(nb(mod)); diff.append(nb(mod) - nb(rule)); diff_all.append(nb(mod) - nb(np.ones(n, bool))); diff20.append(nb(mod)-nb(top20))
X = {'net_ci': [float(np.percentile(nets, 2.5)), float(np.percentile(nets, 97.5))],
     'diff_rule': [float(np.mean(diff)), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
     'diff_all': [float(np.mean(diff_all)), float(np.percentile(diff_all, 2.5)), float(np.percentile(diff_all, 97.5))],
     'p_model_beats_rule': float((np.array(diff) > 0).mean())}
# structure of the base
m2m = d.contract == 'Month-to-month'; fib = d.internet_service == 'Fiber optic'; ch = d.churn_flag == 1
X['m2m_share'] = float(m2m.mean() * 100); X['m2m_churner_share'] = float((m2m & ch).sum() / ch.sum() * 100)
X['fm_n'] = int((m2m & fib).sum()); X['fm_share'] = float((m2m & fib).mean() * 100); X['fm_churn'] = float(ch[m2m & fib].mean() * 100); X['fm_churner_share'] = float((m2m & fib & ch).sum() / ch.sum() * 100)
X['fiber_oneyear_churn'] = float(ch[fib & (d.contract == 'One year')].mean() * 100); X['fiber_oneyear_n'] = int((fib & (d.contract == 'One year')).sum())
X['fiber_twoyear_churn'] = float(ch[fib & (d.contract == 'Two year')].mean() * 100)
X['first_year_n'] = int((d.tenure_months <= 12).sum()); X['first_year_churners'] = int(ch[d.tenure_months <= 12].sum()); X['first_year_share_churners'] = float(ch[d.tenure_months <= 12].sum() / ch.sum() * 100)
X['first_year_share_cust'] = float((d.tenure_months <= 12).mean() * 100)
hs = (d.support_calls_90d >= 3) | (d.satisfaction_score <= 2)
X['warn_n'] = int(hs.sum()); X['warn_churn'] = float(ch[hs].mean() * 100); X['warn_churners'] = int(ch[hs].sum()); X['warn_share_churners'] = float(ch[hs].sum() / ch.sum() * 100)
X['warn_avg_value'] = float((MONTHS * MARGIN * d.monthly_charges[hs & ch]).mean())
X['warn_net'] = float(SUCC * (MONTHS * MARGIN * d.monthly_charges[hs & ch]).sum() - COST * hs.sum())
X['nowarn_churn'] = float(ch[~hs].mean() * 100)
# what-ifs on whole base (5,000 customers)
avg_val_all = float((MONTHS * MARGIN * d.monthly_charges[ch]).mean()); X['avg_val_churner_all'] = avg_val_all
conv = 0.10; fm = m2m & fib
gap = X['fm_churn'] - X['fiber_oneyear_churn']
saved_a = X['fm_n'] * conv * gap / 100 * 0.5
X['whatif_annual'] = {'conv': conv, 'customers': X['fm_n'] * conv, 'gap': gap, 'haircut': 0.5, 'saved': saved_a, 'value': saved_a * float((MONTHS * MARGIN * d.monthly_charges[fm & ch]).mean()),
                      'avgval': float((MONTHS * MARGIN * d.monthly_charges[fm & ch]).mean())}
manual = d.auto_pay == 0; gap_ap = float(ch[manual].mean() * 100 - ch[~manual].mean() * 100)
saved_p = manual.sum() * 0.10 * gap_ap / 100 * 0.5
X['whatif_autopay'] = {'manual_n': int(manual.sum()), 'gap': gap_ap, 'conv': 0.10, 'saved': float(saved_p), 'value': float(saved_p * avg_val_all)}
fy = d.tenure_months <= 12; saved_f = ch[fy].sum() * 0.10; cost_f = 100 * fy.sum()
X['whatif_onboard'] = {'n': int(fy.sum()), 'cost_each': 100, 'rel': 0.10, 'saved': float(saved_f), 'value': float(saved_f * avg_val_all), 'cost': float(cost_f), 'net': float(saved_f * avg_val_all - cost_f)}
# service quality hint from reasons + calls
X['calls_by_internet'] = d.groupby('internet_service').support_calls_90d.mean().round(2).to_dict()
X['sat_by_internet'] = d.groupby('internet_service').satisfaction_score.mean().round(2).to_dict()
X['avg_monthly_by_internet'] = d.groupby('internet_service').monthly_charges.mean().round(0).to_dict()
X['tech_by_fiber'] = float((d[fib].tech_support == 'Yes').mean() * 100)
X['tech_churn'] = {k: float(ch[d.tech_support == k].mean() * 100) for k in ['Yes', 'No']}
X['fiber_m2m_tech'] = {k: float(ch[fm & (d.tech_support == k)].mean() * 100) for k in ['Yes', 'No']}
X['fiber_m2m_tech_n'] = {k: int((fm & (d.tech_support == k)).sum()) for k in ['Yes', 'No']}
X['segments_named'] = {}
seg = pd.DataFrame(json.load(open('results_A.json'))['segments']); print(seg.round(1).to_string())
json.dump(X, open('results_D.json', 'w'), indent=1, default=py)
print(json.dumps(X, indent=0, default=py)[:3500])
