"""Generates the simulated NovaTel customer file used in the Task 6 capstone.
Random seed 2026. The records are simulated and are not data from a real company."""
import numpy as np, pandas as pd

rng = np.random.default_rng(2026)
N = 5000

cities = ['Mumbai', 'Delhi', 'Bengaluru', 'Hyderabad', 'Pune', 'Chennai']
city = rng.choice(cities, N, p=[.24, .21, .19, .13, .12, .11])
gender = rng.choice(['Male', 'Female'], N)
age = np.clip(rng.normal(40, 13, N), 18, 85).round().astype(int)
senior = (age >= 60).astype(int)

contract = rng.choice(['Month-to-month', 'One year', 'Two year'], N, p=[.52, .24, .24])
mean_ten = {'Month-to-month': 16, 'One year': 32, 'Two year': 46}
tenure = np.array([min(72, max(1, int(rng.gamma(2.0, mean_ten[c] / 2.0)))) for c in contract])
tenure[rng.choice(N, 12, replace=False)] = 0          # brand-new customers, not yet billed

m2m = (contract == 'Month-to-month').astype(int)
two = (contract == 'Two year').astype(int)

pf = np.where(m2m == 1, .46, .38); pd_ = np.where(m2m == 1, .30, .38)
u = rng.random(N)
internet = np.where(u < pf, 'Fiber optic', np.where(u < pf + pd_, 'DSL', 'No'))
phone = np.where(rng.random(N) < .90, 'Yes', 'No')
phone[(phone == 'No') & (internet == 'No')] = 'Yes'

def addon(p_dsl, p_fiber, boost):
    p = np.where(internet == 'DSL', p_dsl, p_fiber) + boost * (1 - m2m)
    v = np.where(rng.random(N) < p, 'Yes', 'No')
    return np.where(internet == 'No', 'No internet service', v)

security = addon(.33, .27, .08)
tech = addon(.32, .26, .08)
device = addon(.33, .31, .06)
stream = addon(.40, .58, .00)

pay = np.empty(N, dtype=object)
for i in range(N):
    pr = [.20, .12, .22, .46] if senior[i] else [.30, .20, .22, .28]
    pay[i] = rng.choice(['UPI', 'Credit card auto-pay', 'Bank auto-debit', 'Cash or cheque'], p=pr)
cash = (pay == 'Cash or cheque').astype(int)
autopay = np.isin(pay, ['Credit card auto-pay', 'Bank auto-debit']).astype(int)
paperless = np.where(rng.random(N) < np.where(cash == 1, .40, .66), 'Yes', 'No')

p0 = (np.where(phone == 'Yes', 300, 0) + np.where(internet == 'Fiber optic', 650, np.where(internet == 'DSL', 400, 0))
      + 90 * (security == 'Yes') + 110 * (tech == 'Yes') + 90 * (device == 'Yes') + 150 * (stream == 'Yes'))
p0 = p0 * np.where(contract == 'One year', .96, np.where(contract == 'Two year', .92, 1.0)) + rng.normal(0, 25, N)
p0 = (np.round(p0 / 5) * 5).clip(250)
fiber = (internet == 'Fiber optic').astype(int)
hike = ((rng.random(N) < np.where(fiber == 1, .38, .24)) & (tenure > 6)).astype(int)
monthly = np.round(p0 * (1 + .12 * hike) / 5) * 5
noise = rng.uniform(.98, 1.02, N)
total = np.where(hike == 1, p0 * np.maximum(tenure - 6, 0) + monthly * np.minimum(tenure, 6), monthly * tenure) * noise
total = np.round(total, 0)

calls = rng.poisson(np.clip(.45 + .55 * fiber + .25 * m2m - .30 * (tech == 'Yes'), .15, None))
late = rng.poisson(.22 + .55 * cash + .18 * m2m)
gb = np.where(internet == 'Fiber optic', np.exp(rng.normal(5.3, .6, N)),
              np.where(internet == 'DSL', np.exp(rng.normal(4.6, .6, N)), np.exp(rng.normal(2.9, .6, N))))
gb = np.round(gb, 1)
sat_lat = 4.1 - .30 * calls - .35 * hike - .18 * late + .15 * (tech == 'Yes') + rng.normal(0, .75, N)
sat = np.clip(np.round(sat_lat), 1, 5)

z = (1.10 * m2m - .85 * two - .030 * tenure + .55 * (tenure <= 6) + .55 * fiber - .45 * (internet == 'No')
     - .55 * (tech == 'Yes') - .45 * (security == 'Yes') + .45 * cash - .30 * autopay + .18 * (paperless == 'Yes')
     + .22 * calls + .25 * late - .45 * (sat - 3.8) + .45 * hike + .35 * (monthly - 650) / 300
     + .20 * senior + .40 * (fiber * m2m) + rng.normal(0, .85, N))
lo, hi = -10, 10
for _ in range(60):
    mid = (lo + hi) / 2
    if (1 / (1 + np.exp(-(z + mid)))).mean() > .265: hi = mid
    else: lo = mid
p = 1 / (1 + np.exp(-(z + mid)))
churn = rng.random(N) < p
reasons = rng.choice(['Better offer from a competitor', 'Price too high', 'Poor network or service quality',
                      'Relocation', 'Other'], N, p=[.30, .27, .22, .11, .10])
reason = np.where(churn, reasons, '')

df = pd.DataFrame({
    'customer_id': ['NT%05d' % (10001 + i) for i in range(N)], 'gender': gender, 'age': age, 'city': city,
    'tenure_months': tenure, 'contract': contract, 'phone_service': phone, 'internet_service': internet,
    'online_security': security, 'tech_support': tech, 'device_protection': device, 'streaming_tv': stream,
    'payment_method': pay, 'paperless_billing': paperless, 'monthly_charges': monthly, 'total_charges': total,
    'support_calls_90d': calls, 'late_payments_6m': late, 'data_usage_gb': gb, 'satisfaction_score': sat,
    'churn_reason': reason, 'churn': np.where(churn, 'Yes', 'No')})

# ---- planted data-quality problems -------------------------------------------------------------
df['total_charges'] = df['total_charges'].astype(object)
df.loc[df['tenure_months'] == 0, 'total_charges'] = ' '                       # blank text, not a number
df.loc[rng.choice(N, 18, replace=False), 'monthly_charges'] = np.nan
df.loc[rng.random(N) < .08, 'satisfaction_score'] = np.nan
df.loc[rng.choice(N, 6, replace=False), 'data_usage_gb'] *= 1000              # unit error (MB typed as GB)
df.loc[rng.choice(N, 5, replace=False), 'age'] = [150, 199, 0, 175, 144]      # impossible ages
for idx in rng.choice(N, 70, replace=False):
    c = df.at[idx, 'city']
    df.at[idx, 'city'] = rng.choice([c.lower(), c.upper(), c + ' ', 'Bangalore' if c == 'Bengaluru' else c.lower()])
for idx in rng.choice(df.index[df['contract'] == 'Month-to-month'], 55, replace=False):
    df.at[idx, 'contract'] = rng.choice(['month-to-month', 'Month to month', 'MONTH-TO-MONTH'])
dups = df.sample(40, random_state=7)
df = pd.concat([df, dups]).sample(frac=1, random_state=11).reset_index(drop=True)
df.to_csv('novatel_customers_raw.csv', index=False)
print(df.shape, (df['churn'] == 'Yes').mean())
