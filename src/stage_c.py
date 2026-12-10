import json, pickle, warnings, time
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, learning_curve
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, precision_recall_curve, brier_score_loss)
from sklearn.inspection import permutation_importance, partial_dependence
from common import *
warnings.filterwarnings('ignore')
t0 = time.time()
d = pickle.load(open('clean.pkl', 'rb'))
Xtr, Xte, ytr, yte = split(d)
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
tuned = {k: pickle.load(open(f'tuned_{k}.pkl', 'rb')) for k in ['lr', 'rf', 'hgb']}
R = {'n_train': len(Xtr), 'n_test': len(Xte), 'train_churn': float(ytr.mean() * 100), 'test_churn': float(yte.mean() * 100),
     'test_churners': int(yte.sum()), 'train_churners': int(ytr.sum())}
R['tuned'] = {k: v[0] for k, v in tuned.items()}
# selection rule: simplest model within 0.01 ROC-AUC of the best tuned CV score
cvauc = {k: v[0]['best_cv_auc'] for k, v in tuned.items()}
best = max(cvauc, key=cvauc.get)
final_key = 'lr' if cvauc['lr'] >= cvauc[best] - 0.01 else best
R['final_key'] = final_key; R['cvauc'] = cvauc
final = tuned[final_key][1]
# ---- test metrics for all tuned models + baseline
def metrics(y, p, t=0.5):
    pred = (p >= t).astype(int)
    return {'roc_auc': roc_auc_score(y, p), 'pr_auc': average_precision_score(y, p), 'accuracy': accuracy_score(y, pred),
            'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred), 'f1': f1_score(y, pred)}
R['test_all'] = {}
for k, (res, est) in tuned.items():
    R['test_all'][k] = metrics(yte, est.predict_proba(Xte)[:, 1])
p_te = final.predict_proba(Xte)[:, 1]
R['test_base_acc'] = float(1 - yte.mean())
# ---- business assumptions
COST, SUCC, MARGIN, MONTHS = 300, 0.30, 0.30, 12
R['assump'] = {'cost': COST, 'success': SUCC, 'margin': MARGIN, 'months': MONTHS}
val_tr = MONTHS * MARGIN * d.loc[Xtr.index, 'monthly_charges'].values
val_te = MONTHS * MARGIN * d.loc[Xte.index, 'monthly_charges'].values
R['avg_value_te'] = float(val_te.mean()); R['avg_value_churner_te'] = float(val_te[yte.values == 1].mean())
R['breakeven_precision'] = float(COST / (SUCC * val_te[yte.values == 1].mean()))
def net_value(contact, y, val, cost=COST, s=SUCC):
    contact = np.asarray(contact).astype(bool); y = np.asarray(y)
    return float((contact * (y * s * val - cost)).sum())
# ---- thresholds from out-of-fold predictions on the training set
oof = cross_val_predict(clone(final), Xtr, ytr, cv=cv, method='predict_proba')[:, 1]
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
rows = []
for t in grid:
    pr = (oof >= t).astype(int)
    rows.append({'t': float(t), 'net': net_value(pr, ytr, val_tr), 'f1': f1_score(ytr, pr), 'recall': recall_score(ytr, pr),
                 'precision': precision_score(ytr, pr, zero_division=0), 'contact': float(pr.mean())})
thr = pd.DataFrame(rows)
t_val = float(thr.loc[thr.net.idxmax(), 't']); t_f1 = float(thr.loc[thr.f1.idxmax(), 't'])
R['t_val'], R['t_f1'] = t_val, t_f1
R['oof_auc'] = float(roc_auc_score(ytr, oof))
thr.to_pickle('thr.pkl')
# ---- test results at three thresholds
R['test_thr'] = {}
for name, t in [('default', 0.5), ('f1', t_f1), ('value', t_val)]:
    m = metrics(yte, p_te, t); pred = (p_te >= t).astype(int); tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    m.update({'t': t, 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp), 'contact': int(pred.sum()),
              'specificity': float(tn / (tn + fp)), 'net': net_value(pred, yte, val_te)})
    R['test_thr'][name] = m
rng = np.random.default_rng(RS); idx = np.arange(len(yte)); boots = []
for _ in range(1000):
    b = rng.choice(idx, len(idx)); boots.append(roc_auc_score(yte.values[b], p_te[b]))
R['auc_ci'] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
R['brier'] = float(brier_score_loss(yte, p_te))
fpr, tpr, _ = roc_curve(yte, p_te); R_roc = {'lr': (fpr, tpr)}
for k in ['rf', 'hgb']:
    f_, t_, _ = roc_curve(yte, tuned[k][1].predict_proba(Xte)[:, 1]); R_roc[k] = (f_, t_)
pr_, rc_, _ = precision_recall_curve(yte, p_te)
# ---- deciles / lift
order = np.argsort(-p_te); ys = yte.values[order]; n = len(ys); dec = []
cum = 0
for i in range(10):
    s = ys[i * n // 10:(i + 1) * n // 10]; cum += s.sum()
    dec.append({'decile': i + 1, 'n': int(len(s)), 'churners': int(s.sum()), 'rate': float(s.mean() * 100),
                'cum_capture': float(cum / ys.sum() * 100), 'lift': float(s.mean() / ys.mean())})
R['deciles'] = dec
R['top20_lift'] = float(ys[:n // 5].mean() / ys.mean()); R['top20_capture'] = float(ys[:n // 5].sum() / ys.sum() * 100)
# ---- strategies on the test set
te = d.loc[Xte.index]
m2m = (te.contract == 'Month-to-month').values; fib = (te.internet_service == 'Fiber optic').values
top20 = np.zeros(n, bool); top20[np.argsort(-p_te)[:n // 5]] = True
mod = p_te >= t_val
strategies = {'Do nothing': np.zeros(n, bool), 'Contact everyone': np.ones(n, bool), 'Contact all month-to-month': m2m,
              'Contact month-to-month fiber': m2m & fib, 'Model: top 20% of scores': top20, 'Model: score above threshold': mod,
              'Perfect foresight (upper limit)': yte.values == 1}
R['strategies'] = []
for name, c in strategies.items():
    c = np.asarray(c, bool); tp = int((c & (yte.values == 1)).sum()); k_ = int(c.sum())
    saved = SUCC * tp; value = float(SUCC * (val_te * c * (yte.values == 1)).sum()); cost_t = float(COST * k_)
    R['strategies'].append({'name': name, 'contacted': k_, 'churners': tp, 'precision': float(tp / k_ * 100) if k_ else 0.0,
                            'recall': float(tp / yte.sum() * 100), 'cost': cost_t, 'saved': float(saved), 'value': value, 'net': value - cost_t})
R['sens'] = {'success': [0.15, 0.20, 0.30, 0.40, 0.50], 'cost': [200, 300, 400, 500], 'model': [], 'all': []}
for c_ in R['sens']['cost']:
    R['sens']['model'].append([net_value(mod, yte, val_te, c_, s_) for s_ in R['sens']['success']])
    R['sens']['all'].append([net_value(np.ones(n), yte, val_te, c_, s_) for s_ in R['sens']['success']])
# ---- error analysis at t_val
te = te.assign(p=p_te, pred=mod.astype(int), y=yte.values)
def seg(col):
    out = []
    for k, g in te.groupby(col):
        tp = int(((g.pred == 1) & (g.y == 1)).sum()); fn = int(((g.pred == 0) & (g.y == 1)).sum()); fp = int(((g.pred == 1) & (g.y == 0)).sum())
        out.append({'seg': str(k), 'n': int(len(g)), 'churners': int(g.y.sum()), 'rate': float(g.y.mean() * 100), 'tp': tp, 'fn': fn, 'fp': fp,
                    'recall': float(tp / (tp + fn) * 100) if tp + fn else None, 'precision': float(tp / (tp + fp) * 100) if tp + fp else None})
    return out
R['err'] = {c: seg(c) for c in ['contract', 'tenure_group', 'internet_service', 'payment_method']}
prof = {}
for lab, g in [('TP', te[(te.pred == 1) & (te.y == 1)]), ('FN', te[(te.pred == 0) & (te.y == 1)]), ('FP', te[(te.pred == 1) & (te.y == 0)]), ('TN', te[(te.pred == 0) & (te.y == 0)])]:
    prof[lab] = {'n': int(len(g)), 'tenure': float(g.tenure_months.mean()), 'monthly': float(g.monthly_charges.mean()), 'calls': float(g.support_calls_90d.mean()),
                 'sat': float(g.satisfaction_score.mean()), 'm2m': float((g.contract == 'Month-to-month').mean() * 100), 'fiber': float((g.internet_service == 'Fiber optic').mean() * 100),
                 'p': float(g.p.mean())}
R['prof'] = prof
fn_val = float(val_te[(te.pred.values == 0) & (te.y.values == 1)].sum() * SUCC)
R['fn_lost_value'] = fn_val
# ---- fairness
fair = []
for col, lab in [('gender', 'Gender'), ('senior_citizen', 'Senior citizen')]:
    for k, g in te.groupby(col):
        fair.append({'group': lab, 'value': str(k), 'n': int(len(g)), 'rate': float(g.y.mean() * 100), 'auc': float(roc_auc_score(g.y, g.p)),
                     'recall': float(recall_score(g.y, g.pred) * 100), 'precision': float(precision_score(g.y, g.pred, zero_division=0) * 100), 'contact': float(g.pred.mean() * 100)})
R['fair'] = fair
# ---- robustness over five other splits
rob = []
for sd in [1, 2, 3, 4, 5]:
    a, b, c_, e = split(d, sd); m = clone(final).fit(a, c_); p = m.predict_proba(b)[:, 1]; pr = (p >= t_val).astype(int)
    rob.append({'seed': sd, 'auc': float(roc_auc_score(e, p)), 'recall': float(recall_score(e, pr) * 100), 'precision': float(precision_score(e, pr) * 100)})
R['robust'] = rob
R['robust_summary'] = {k: [float(np.mean([r[k] for r in rob])), float(np.std([r[k] for r in rob]))] for k in ['auc', 'recall', 'precision']}
# ---- learning curve
sizes, trs, vas = learning_curve(clone(final), Xtr, ytr, train_sizes=np.linspace(0.1, 1.0, 6), cv=cv, scoring='roc_auc', random_state=RS)
R['lc'] = {'sizes': sizes.tolist(), 'train': trs.mean(1).tolist(), 'val': vas.mean(1).tolist(), 'val_sd': vas.std(1).tolist()}
# ---- importance and partial dependence
pi = permutation_importance(final, Xte, yte, scoring='roc_auc', n_repeats=10, random_state=RS)
imp = pd.DataFrame({'feature': Xte.columns, 'mean': pi.importances_mean, 'sd': pi.importances_std}).sort_values('mean', ascending=False)
R['perm'] = imp.head(12).to_dict(orient='records')
pdp = {}
for f in ['tenure_months', 'monthly_charges', 'support_calls_90d']:
    Xf = Xtr.copy(); Xf[f] = Xf[f].astype(float)
    r_ = partial_dependence(final, Xf, [f], kind='average', grid_resolution=25)
    pdp[f] = (r_['grid_values'][0].tolist(), r_['average'][0].tolist())
# store arrays
pickle.dump({'roc': R_roc, 'pr': (pr_, rc_), 'p_te': p_te, 'y_te': yte.values, 'pdp': pdp, 'te': te, 'oof': oof, 'ytr': ytr.values}, open('arrays.pkl', 'wb'))
pickle.dump(final, open('final_model.pkl', 'wb'))
json.dump(R, open('results_C.json', 'w'), indent=1, default=py)
print('secs', round(time.time() - t0, 1), 'final', final_key, cvauc)
print('thresholds', t_val, t_f1, 'oof auc', R['oof_auc'])
for k, v in R['test_all'].items(): print(k, {a: round(b, 3) for a, b in v.items()})
for k, v in R['test_thr'].items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
print('auc ci', R['auc_ci'], 'brier', R['brier'], 'breakeven prec', R['breakeven_precision'], 'avg value', R['avg_value_te'], R['avg_value_churner_te'])
print(pd.DataFrame(R['deciles']).round(1).to_string())
print(pd.DataFrame(R['strategies']).round(1).to_string())
print(np.round(R['sens']['model']), np.round(R['sens']['all']))
for c in R['err']: print(pd.DataFrame(R['err'][c]).round(1).to_string())
print(pd.DataFrame(R['prof']).round(2).to_string()); print('fn lost', fn_val)
print(pd.DataFrame(R['fair']).round(2).to_string())
print(R['robust_summary'], R['lc'])
print(imp.head(12).round(4).to_string())
