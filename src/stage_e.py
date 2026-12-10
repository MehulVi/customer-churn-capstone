import json, pickle, numpy as np, pandas as pd
from common import *
d = pickle.load(open('clean.pkl', 'rb')); final = pickle.load(open('final_model.pkl', 'rb')); A = pickle.load(open('arrays.pkl', 'rb'))
C = json.load(open('results_C.json')); te = A['te']
pre = final.named_steps['pre']; lr = final.named_steps['m']
names = pre.get_feature_names_out()
cand = te[(te.y == 1) & (te.pred == 1) & (te.p > 0.65) & (te.p < 0.80) & (te.contract == 'Month-to-month')]
row = cand.iloc[0]; idx = cand.index[0]
X1 = te.loc[[idx], NUM + CAT]; z = pre.transform(X1)[0]
contrib = z * lr.coef_[0]; order = np.argsort(contrib)
nm = lambda s: s.replace('num__', '').replace('cat__', '')
out = {'id': d.loc[idx, 'customer_id'], 'p': float(row.p), 'threshold': C['t_val'], 'intercept': float(lr.intercept_[0]),
       'raw': {c: (float(d.loc[idx, c]) if isinstance(d.loc[idx, c], (int, float, np.integer, np.floating)) else str(d.loc[idx, c])) for c in
               ['tenure_months', 'contract', 'internet_service', 'tech_support', 'payment_method', 'monthly_charges', 'support_calls_90d', 'late_payments_6m', 'satisfaction_score', 'churn']},
       'scaled': {c: float(z[list(names).index('num__' + c)]) for c in ['tenure_months', 'monthly_charges', 'support_calls_90d', 'satisfaction_score']},
       'onehot': {c: float(z[list(names).index(c)]) for c in ['cat__contract_Month-to-month', 'cat__contract_One year', 'cat__contract_Two year', 'cat__internet_service_Fiber optic']},
       'up': [(nm(names[i]), float(contrib[i])) for i in order[::-1][:5]], 'down': [(nm(names[i]), float(contrib[i])) for i in order[:3]],
       'logit': float(contrib.sum() + lr.intercept_[0])}
scal = pre.named_transformers_['num'].named_steps['sc']; cols = NUM
out['scaler'] = {c: [float(scal.mean_[NUM.index(c)]), float(scal.scale_[NUM.index(c)])] for c in ['tenure_months', 'monthly_charges', 'support_calls_90d', 'satisfaction_score']}
out['coef_top'] = [(nm(names[i]), float(lr.coef_[0][i])) for i in np.argsort(-np.abs(lr.coef_[0]))[:8]]
json.dump(out, open('results_E.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
