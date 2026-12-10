import io, json, contextlib, warnings
warnings.filterwarnings('ignore')
L = {}
L['L1'] = ("Listing 1: Loading, checking and cleaning the data", '''import pandas as pd, numpy as np

raw = pd.read_csv('novatel_customers_raw.csv')
print('Raw rows:', len(raw), '| columns:', raw.shape[1], '| repeated rows:', raw.duplicated().sum())

df = raw.drop_duplicates().reset_index(drop=True)
df['city'] = df['city'].str.strip().str.title().replace({'Bangalore': 'Bengaluru'})
df['contract'] = (df['contract'].str.strip().str.lower().str.replace(' ', '-')
                  .map({'month-to-month': 'Month-to-month', 'one-year': 'One year', 'two-year': 'Two year'}))
df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
df.loc[df['tenure_months'] == 0, 'total_charges'] = 0.0          # new customers, not yet billed
df['monthly_charges'] = df['monthly_charges'].fillna(
    df.groupby(['internet_service', 'contract'])['monthly_charges'].transform('median'))
unit_error = df['data_usage_gb'] > 5000                           # MB typed as GB
df.loc[unit_error, 'data_usage_gb'] /= 1000
bad_age = (df['age'] < 18) | (df['age'] > 100)
df.loc[bad_age, 'age'] = df.loc[~bad_age, 'age'].median()
df['satisfaction_missing'] = df['satisfaction_score'].isna().astype(int)
df['senior_citizen'] = (df['age'] >= 60).astype(int)
df['churn_flag'] = (df['churn'] == 'Yes').astype(int)

print('Clean rows:', len(df), '| cities:', df['city'].nunique(), '| contract labels:', df['contract'].nunique())
print('Unit errors fixed:', unit_error.sum(), '| invalid ages fixed:', bad_age.sum(),
      '| empty ratings:', df['satisfaction_score'].isna().sum())
print('Churn rate:', round(df['churn_flag'].mean() * 100, 1), '%')
''')
L['L2'] = ("Listing 2: Feature engineering, split and preprocessing", '''from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

addons = ['online_security', 'tech_support', 'device_protection', 'streaming_tv']
df['tenure_group'] = pd.cut(df['tenure_months'], [-1, 12, 24, 48, 72], labels=['0-12', '13-24', '25-48', '49-72']).astype(str)
df['num_addons'] = (df[addons] == 'Yes').sum(axis=1)
df['avg_monthly_spend'] = df['total_charges'] / df['tenure_months'].clip(lower=1)
df['price_rise'] = ((df['tenure_months'] >= 7) & (df['monthly_charges'] > 1.03 * df['avg_monthly_spend'])).astype(int)
df['auto_pay'] = df['payment_method'].isin(['Credit card auto-pay', 'Bank auto-debit']).astype(int)
df['high_support'] = (df['support_calls_90d'] >= 3).astype(int)
df['protection_bundle'] = ((df['online_security'] == 'Yes') & (df['tech_support'] == 'Yes')).astype(int)

num = ['tenure_months', 'monthly_charges', 'total_charges', 'support_calls_90d', 'late_payments_6m', 'data_usage_gb',
       'satisfaction_score', 'num_addons', 'avg_monthly_spend', 'price_rise', 'auto_pay', 'high_support',
       'protection_bundle', 'satisfaction_missing']
cat = ['contract', 'internet_service', 'online_security', 'tech_support', 'device_protection', 'streaming_tv',
       'payment_method', 'paperless_billing', 'phone_service', 'city', 'tenure_group']
# gender, age, senior_citizen, customer_id and churn_reason are NOT model inputs

X_train, X_test, y_train, y_test = train_test_split(df[num + cat], df['churn_flag'], test_size=0.20,
                                                    stratify=df['churn_flag'], random_state=42)
preprocess = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat)])

print('Train:', len(X_train), '| test:', len(X_test))
print('Churn rate train / test:', round(y_train.mean() * 100, 1), '/', round(y_test.mean() * 100, 1))
print('Columns after encoding:', preprocess.fit(X_train).transform(X_train).shape[1])
''')
L['L3'] = ("Listing 3: Cross-validated comparison of the candidate models", '''from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    'Baseline (always No)': DummyClassifier(strategy='most_frequent'),
    'Logistic regression': LogisticRegression(max_iter=3000, class_weight='balanced'),
    'Decision tree': DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight='balanced', random_state=42),
    'Random forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight='balanced_subsample', random_state=42),
    'Gradient boosting': HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=15,
                                                        class_weight='balanced', random_state=42)}
for name, model in models.items():
    scores = cross_val_score(Pipeline([('prep', preprocess), ('model', model)]), X_train, y_train, cv=cv, scoring='roc_auc')
    print(f'{name:22s} ROC-AUC {scores.mean():.3f} (+/- {scores.std():.3f})')
''')
L['L4'] = ("Listing 4: Tuning, choosing the threshold and testing once", '''from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_score, recall_score

pipe = Pipeline([('prep', preprocess), ('model', LogisticRegression(max_iter=3000, class_weight='balanced'))])
search = GridSearchCV(pipe, {'model__C': [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, scoring='roc_auc', cv=cv).fit(X_train, y_train)
final = search.best_estimator_
print('Best C:', search.best_params_['model__C'], '| CV ROC-AUC:', round(search.best_score_, 3))

# business value of contacting one customer: saved with probability 0.30, worth 12 months of 30% margin, costs Rs 300
value = lambda idx: 12 * 0.30 * df.loc[idx, 'monthly_charges'].values
oof = cross_val_predict(final, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
def net(contact, y, val): return float((contact * (y * 0.30 * val - 300)).sum())
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
best_t = max(grid, key=lambda t: net(oof >= t, y_train.values, value(X_train.index)))
print('Threshold chosen on training rows only:', best_t)

p = final.predict_proba(X_test)[:, 1]
pred = (p >= best_t).astype(int)
print('Test ROC-AUC:', round(roc_auc_score(y_test, p), 3), '| precision:', round(precision_score(y_test, pred), 3),
      '| recall:', round(recall_score(y_test, pred), 3))
print(confusion_matrix(y_test, pred))
''')
L['L5'] = ("Listing 5: Business value of the campaign options", '''val_test = value(X_test.index)
y_t = y_test.values
is_m2m = (df.loc[X_test.index, 'contract'] == 'Month-to-month').values
is_fiber = (df.loc[X_test.index, 'internet_service'] == 'Fiber optic').values
options = {'Contact everyone': np.ones(len(y_t), bool),
           'Contact all month-to-month': is_m2m,
           'Contact month-to-month fiber': is_m2m & is_fiber,
           'Model: score above threshold': p >= best_t}
for name, contact in options.items():
    print(f'{name:30s} contacted {contact.sum():4d} | net value Rs {net(contact, y_t, val_test):>10,.0f}')
''')
ns = {}
out = {}
for k, (title, code) in L.items():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, ns)
    out[k] = {'title': title, 'code': code.strip('\n'), 'output': buf.getvalue().strip('\n')}
    print(out[k]['output']); print('---')
json.dump(out, open('listings.json', 'w'), indent=1)
