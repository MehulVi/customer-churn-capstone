import json, numpy as np, pandas as pd
RS = 42
ADDONS = ['online_security', 'tech_support', 'device_protection', 'streaming_tv']

def py(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, pd.Series): return o.to_dict()
    return str(o)

def clean(raw):
    log = {}
    df = raw.copy()
    log['raw_rows'], log['raw_cols'] = raw.shape
    log['dup_rows'] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log['rows_clean'] = len(df)
    b = df['city'].copy()
    df['city'] = df['city'].str.strip().str.title().replace({'Bangalore': 'Bengaluru'})
    log['city_labels_before'], log['city_labels_after'] = int(b.nunique()), int(df['city'].nunique())
    log['city_rows_changed'] = int((b != df['city']).sum())
    b = df['contract'].copy()
    df['contract'] = (df['contract'].str.strip().str.lower().str.replace(' ', '-')
                      .map({'month-to-month': 'Month-to-month', 'one-year': 'One year', 'two-year': 'Two year'}))
    log['contract_labels_before'], log['contract_labels_after'] = int(b.nunique()), int(df['contract'].nunique())
    log['contract_rows_changed'] = int((b != df['contract']).sum())
    tc = pd.to_numeric(df['total_charges'], errors='coerce')
    log['total_blank'] = int(tc.isna().sum())
    log['total_blank_tenure0'] = int((tc.isna() & (df['tenure_months'] == 0)).sum())
    df['total_charges'] = tc.where(~(tc.isna() & (df['tenure_months'] == 0)), 0.0)
    log['monthly_missing'] = int(df['monthly_charges'].isna().sum())
    grp = df.groupby(['internet_service', 'contract'])['monthly_charges'].transform('median')
    df['monthly_charges'] = df['monthly_charges'].fillna(grp)
    m = df['data_usage_gb'] > 5000
    log['usage_errors'] = int(m.sum())
    df.loc[m, 'data_usage_gb'] = df.loc[m, 'data_usage_gb'] / 1000
    log['usage_heavy_kept'] = int((df['data_usage_gb'] > 1000).sum())
    bad = (df['age'] < 18) | (df['age'] > 100)
    log['age_invalid'] = int(bad.sum())
    df.loc[bad, 'age'] = df.loc[~bad, 'age'].median()
    log['sat_missing'] = int(df['satisfaction_score'].isna().sum())
    df['satisfaction_missing'] = df['satisfaction_score'].isna().astype(int)
    df['senior_citizen'] = (df['age'] >= 60).astype(int)
    df['churn_flag'] = (df['churn'] == 'Yes').astype(int)
    return df, log

def add_features(df):
    d = df.copy()
    d['tenure_group'] = pd.cut(d['tenure_months'], bins=[-1, 12, 24, 48, 72], labels=['0-12', '13-24', '25-48', '49-72']).astype(str)
    d['num_addons'] = (d[ADDONS] == 'Yes').sum(axis=1)
    d['avg_monthly_spend'] = d['total_charges'] / d['tenure_months'].clip(lower=1)
    d['price_rise'] = ((d['tenure_months'] >= 7) & (d['monthly_charges'] > 1.03 * d['avg_monthly_spend'])).astype(int)
    d['auto_pay'] = d['payment_method'].isin(['Credit card auto-pay', 'Bank auto-debit']).astype(int)
    d['high_support'] = (d['support_calls_90d'] >= 3).astype(int)
    d['protection_bundle'] = ((d['online_security'] == 'Yes') & (d['tech_support'] == 'Yes')).astype(int)
    return d

NUM = ['tenure_months', 'monthly_charges', 'total_charges', 'support_calls_90d', 'late_payments_6m',
       'data_usage_gb', 'satisfaction_score', 'num_addons', 'avg_monthly_spend', 'price_rise', 'auto_pay',
       'high_support', 'protection_bundle', 'satisfaction_missing']
CAT = ['contract', 'internet_service', 'online_security', 'tech_support', 'device_protection', 'streaming_tv',
       'payment_method', 'paperless_billing', 'phone_service', 'city', 'tenure_group']

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier

def preprocessor():
    return ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), NUM),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT)])

def make_models():
    return {
        'Baseline (always No)': DummyClassifier(strategy='most_frequent'),
        'Logistic regression': LogisticRegression(max_iter=3000, class_weight='balanced'),
        'Decision tree': DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, class_weight='balanced', random_state=RS),
        'Random forest': RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight='balanced_subsample', random_state=RS),
        'Gradient boosting': HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=15, class_weight='balanced', random_state=RS)}

def split(d, seed=RS):
    return train_test_split(d[NUM + CAT], d['churn_flag'], test_size=0.20, stratify=d['churn_flag'], random_state=seed)


def prepare_new_customers(raw):
    """Prepare NEW customers (no churn column needed) for the saved model.
    Applies the same label fixes and features as the training pipeline.
    Empty monthly charges are left empty: the model pipeline fills them with the training median."""
    d = raw.copy()
    d['city'] = d['city'].astype(str).str.strip().str.title().replace({'Bangalore': 'Bengaluru'})
    d['contract'] = (d['contract'].astype(str).str.strip().str.lower().str.replace(' ', '-')
                     .map({'month-to-month': 'Month-to-month', 'one-year': 'One year', 'two-year': 'Two year'}))
    tc = pd.to_numeric(d['total_charges'], errors='coerce')
    d['total_charges'] = tc.where(~(tc.isna() & (d['tenure_months'] == 0)), 0.0)
    d.loc[d['data_usage_gb'] > 5000, 'data_usage_gb'] = d['data_usage_gb'] / 1000
    d['satisfaction_missing'] = d['satisfaction_score'].isna().astype(int)
    return add_features(d)
