import json, pickle, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from common import *
warnings.filterwarnings('ignore')
R = {}
raw = pd.read_csv('novatel_customers_raw.csv')
df, log = clean(raw)
R['log'] = log
R['raw_churn_blank_reason_check'] = {'reason_filled_among_churn': float((df.loc[df.churn_flag==1,'churn_reason']!='').mean()) if df.churn_reason.dtype==object else None}
df['churn_reason'] = df['churn_reason'].fillna('')
R['leak'] = {'filled_churn': float((df.loc[df.churn_flag==1,'churn_reason']!='').mean()),
             'filled_stay': float((df.loc[df.churn_flag==0,'churn_reason']!='').mean())}
R['reasons'] = (df.loc[df.churn_flag==1,'churn_reason'].value_counts(normalize=True)*100).round(1).to_dict()
d = add_features(df)
y = d['churn_flag']
R['n'] = len(d); R['n_churn'] = int(y.sum()); R['churn_rate'] = float(y.mean()*100)
R['n_customers_unique'] = int(d.customer_id.nunique())
# validation rules
rules = {'unique id': d.customer_id.is_unique, 'tenure 0 to 72': d.tenure_months.between(0,72).all(),
         'monthly charges above 0': (d.monthly_charges>0).all(), 'total charges not negative': (d.total_charges>=0).all(),
         'age 18 to 100': d.age.between(18,100).all(), 'satisfaction 1 to 5 or empty': d.satisfaction_score.dropna().between(1,5).all(),
         'counts not negative': ((d.support_calls_90d>=0)&(d.late_payments_6m>=0)).all(), 'churn is Yes or No': d.churn.isin(['Yes','No']).all()}
R['rules'] = {k: bool(v) for k,v in rules.items()}
# overview
R['desc'] = {c: {'mean': float(d[c].mean()), 'median': float(d[c].median()), 'std': float(d[c].std()), 'min': float(d[c].min()), 'max': float(d[c].max())}
             for c in ['tenure_months','monthly_charges','total_charges','support_calls_90d','late_payments_6m','data_usage_gb','satisfaction_score','age']}
def rate(col, order=None):
    g = d.groupby(col)['churn_flag'].agg(['count','mean','sum'])
    if order: g = g.loc[order]
    return {str(k): {'n': int(r['count']), 'churners': int(r['sum']), 'rate': float(r['mean']*100)} for k, r in g.iterrows()}
R['by_contract'] = rate('contract', ['Month-to-month','One year','Two year'])
R['by_internet'] = rate('internet_service', ['Fiber optic','DSL','No'])
R['by_payment'] = rate('payment_method')
R['by_tenure'] = rate('tenure_group', ['0-12','13-24','25-48','49-72'])
R['by_addons'] = rate('num_addons')
R['by_calls'] = rate(d['support_calls_90d'].clip(upper=4).astype(int).astype(str).replace({'4':'4+'}))
R['by_sat'] = rate(d['satisfaction_score'].fillna(-1).astype(int))
R['by_city'] = rate('city')
R['by_tech'] = rate('tech_support'); R['by_sec'] = rate('online_security')
R['by_price_rise'] = rate('price_rise'); R['by_autopay'] = rate('auto_pay'); R['by_highsupport']=rate('high_support')
R['by_bundle'] = rate('protection_bundle'); R['by_paperless']=rate('paperless_billing')
R['by_senior'] = rate('senior_citizen'); R['by_gender']=rate('gender')
R['by_fiber_m2m'] = rate(((d.internet_service=='Fiber optic')&(d.contract=='Month-to-month')).astype(int))
R['means_by_churn'] = {c: {'stay': float(d.loc[y==0,c].mean()), 'churn': float(d.loc[y==1,c].mean()),
                           'stay_med': float(d.loc[y==0,c].median()), 'churn_med': float(d.loc[y==1,c].median())}
                       for c in ['tenure_months','monthly_charges','support_calls_90d','late_payments_6m','satisfaction_score','data_usage_gb','num_addons','total_charges']}
R['share_contract'] = (d.contract.value_counts(normalize=True)*100).round(1).to_dict()
R['share_internet'] = (d.internet_service.value_counts(normalize=True)*100).round(1).to_dict()
R['share_new12'] = float((d.tenure_months<=12).mean()*100)
# correlation with churn
num_for_corr = ['tenure_months','monthly_charges','total_charges','support_calls_90d','late_payments_6m','data_usage_gb','satisfaction_score','num_addons','price_rise','auto_pay']
cm = d[num_for_corr+['churn_flag']].corr()
R['corr_churn'] = cm['churn_flag'].drop('churn_flag').round(3).to_dict()
R['corr_tenure_total'] = float(d[['tenure_months','total_charges']].corr().iloc[0,1])
pickle.dump(cm, open('corr.pkl','wb'))
# statistical tests
tests = []
def chi(col, name, q):
    ct = pd.crosstab(d[col], d.churn_flag); c2, p, dof, _ = stats.chi2_contingency(ct)
    v = np.sqrt(c2/(len(d)*(min(ct.shape)-1)))
    tests.append({'id':name,'q':q,'test':'Chi-square','stat':float(c2),'dof':int(dof),'p':float(p),'effect':f"Cramér's V = {v:.2f}", 'v': float(v)})
chi('contract','T1','Does churn differ by contract type?')
chi('payment_method','T2','Does churn differ by payment method?')
chi('internet_service','T3','Does churn differ by internet service?')
chi('price_rise','T4','Is churn higher after a recent price rise?')
chi('tech_support','T5','Is churn different with or without tech support?')
a, b = d.loc[y==1,'tenure_months'], d.loc[y==0,'tenure_months']
t, p = stats.ttest_ind(a, b, equal_var=False); diff = a.mean()-b.mean()
se = np.sqrt(a.var()/len(a)+b.var()/len(b)); df_w = (a.var()/len(a)+b.var()/len(b))**2/((a.var()/len(a))**2/(len(a)-1)+(b.var()/len(b))**2/(len(b)-1))
ci = (diff-stats.t.ppf(.975,df_w)*se, diff+stats.t.ppf(.975,df_w)*se)
tests.append({'id':'T6','q':'Do churners have a shorter tenure?','test':'Welch t-test','stat':float(t),'p':float(p),'effect':f"{diff:.1f} months (95% CI {ci[0]:.1f} to {ci[1]:.1f})", 'diff': float(diff)})
a, b = d.loc[y==1,'monthly_charges'], d.loc[y==0,'monthly_charges']
u, p = stats.mannwhitneyu(a, b); r_ = 1-2*u/(len(a)*len(b))
tests.append({'id':'T7','q':'Do churners pay different monthly charges?','test':'Mann–Whitney','stat':float(u),'p':float(p),'effect':f"median Rs {a.median():.0f} vs Rs {b.median():.0f}"})
rho, p = stats.spearmanr(d.support_calls_90d, y)
tests.append({'id':'T8','q':'Do more support calls go with churn?','test':'Spearman correlation','stat':float(rho),'p':float(p),'effect':f"rho = {rho:.2f}"})
s = d.dropna(subset=['satisfaction_score']); rho, p = stats.spearmanr(s.satisfaction_score, s.churn_flag)
tests.append({'id':'T9','q':'Does higher satisfaction go with less churn?','test':'Spearman correlation','stat':float(rho),'p':float(p),'effect':f"rho = {rho:.2f}"})
R['tests'] = tests
# logistic regression odds ratios (Wald), explanatory model on all cleaned rows
X = pd.DataFrame({
 'Tenure (per extra 12 months)': d.tenure_months/12,
 'Month-to-month contract (vs one year)': (d.contract=='Month-to-month').astype(int),
 'Two-year contract (vs one year)': (d.contract=='Two year').astype(int),
 'Fiber optic (vs DSL)': (d.internet_service=='Fiber optic').astype(int),
 'No internet (vs DSL)': (d.internet_service=='No').astype(int),
 'Tech support': (d.tech_support=='Yes').astype(int),
 'Online security': (d.online_security=='Yes').astype(int),
 'Cash or cheque (vs UPI)': (d.payment_method=='Cash or cheque').astype(int),
 'Auto-pay (vs UPI)': d.auto_pay,
 'Monthly charges (per Rs 100)': d.monthly_charges/100,
 'Support calls (per call)': d.support_calls_90d,
 'Late payments (per payment)': d.late_payments_6m,
 'Satisfaction (per point)': d.satisfaction_score.fillna(d.satisfaction_score.median()),
 'Satisfaction missing': d.satisfaction_missing,
 'Recent price rise': d.price_rise})
A = np.column_stack([np.ones(len(X)), X.values]); beta = np.zeros(A.shape[1])
for _ in range(50):
    pr = 1/(1+np.exp(-A@beta)); W = pr*(1-pr)
    H = A.T@(A*W[:,None]); g = A.T@(y.values-pr); step = np.linalg.solve(H, g); beta += step
    if np.abs(step).max()<1e-8: break
cov = np.linalg.inv(H); se = np.sqrt(np.diag(cov)); z = beta/se
pv = 2*(1-stats.norm.cdf(np.abs(z)))
R['logit'] = [{'term': n, 'or': float(np.exp(beta[i+1])), 'lo': float(np.exp(beta[i+1]-1.96*se[i+1])), 'hi': float(np.exp(beta[i+1]+1.96*se[i+1])), 'p': float(pv[i+1])} for i, n in enumerate(X.columns)]
# Kaplan-Meier by contract
def km(dur, ev):
    out=[(0,1.0)]; S=1.0
    for t_ in np.sort(np.unique(dur)):
        nr=(dur>=t_).sum(); dd=((dur==t_)&(ev==1)).sum()
        if nr>0: S*=1-dd/nr
        out.append((int(t_),float(S)))
    return out
dk = d[d.tenure_months>0]
kmres = {}
for c in ['Month-to-month','One year','Two year']:
    sub = dk[dk.contract==c]; curve = km(sub.tenure_months.values, sub.churn_flag.values)
    def at(m): return [s for t_,s in curve if t_<=m][-1]
    kmres[c] = {'curve': curve, 'S12': at(12), 'S24': at(24), 'S36': at(36), 'S60': at(60)}
R['km'] = kmres
# segmentation
seg = d[['tenure_months','monthly_charges','num_addons','support_calls_90d','satisfaction_score','data_usage_gb']].copy()
seg['satisfaction_score'] = seg.satisfaction_score.fillna(seg.satisfaction_score.median()); seg['data_usage_gb'] = np.log1p(seg.data_usage_gb)
Z = StandardScaler().fit_transform(seg)
sil = {}
for k in range(3,7):
    km_ = KMeans(k, n_init=10, random_state=RS).fit(Z); sil[k] = float(silhouette_score(Z, km_.labels_))
R['silhouette'] = sil
kbest = 4; R["k"] = kbest
km_ = KMeans(kbest, n_init=10, random_state=RS).fit(Z); d['segment'] = km_.labels_
prof = d.groupby('segment').agg(n=('churn_flag','size'), churn=('churn_flag','mean'), tenure=('tenure_months','mean'), monthly=('monthly_charges','mean'),
                                addons=('num_addons','mean'), calls=('support_calls_90d','mean'), sat=('satisfaction_score','mean'), gb=('data_usage_gb','median'),
                                m2m=('contract', lambda s:(s=='Month-to-month').mean()), fiber=('internet_service', lambda s:(s=='Fiber optic').mean()))
prof['share'] = prof.n/len(d)*100; prof['churn']*=100; prof['m2m']*=100; prof['fiber']*=100
prof['churn_share'] = d.groupby('segment')['churn_flag'].sum()/d.churn_flag.sum()*100
R['segments'] = prof.round(2).reset_index().to_dict(orient='records')
R['d_stats'] = {'avg_monthly': float(d.monthly_charges.mean())}
pickle.dump(d, open('clean.pkl','wb'))
json.dump(R, open('results_A.json','w'), indent=1, default=py)
# print key bits
print(json.dumps({k:R[k] for k in ['log','leak','reasons','n','n_churn','churn_rate','rules','by_contract','by_internet','by_payment','by_tenure','by_addons','by_calls','by_price_rise','by_autopay','by_highsupport','by_bundle','by_fiber_m2m','corr_churn','corr_tenure_total','silhouette','k']}, indent=0, default=py)[:6000])
print([ (t['id'], round(t['p'],6), t['effect']) for t in tests])
print(pd.DataFrame(R['logit']).round(3).to_string())
print({c:(v['S12'],v['S24'],v['S36'],v['S60']) for c,v in kmres.items()})
print(prof.round(1).to_string())
print(json.dumps(R['means_by_churn'], default=py)[:1500])
print(R['by_sat'], R['by_senior'], R['by_gender'])
