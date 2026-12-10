"""Score customers with the saved churn model.

Example (run from the src folder):
    python predict.py --input ../data/sample_new_customers.csv --output ../outputs/sample_scored_customers.csv

The input file needs the same raw columns as novatel_customers_raw.csv (the churn and churn_reason columns are not needed).
The output lists every customer with a churn score, a contact flag, a rank and the top three reasons for the score.
"""
import argparse, json, os
import joblib, numpy as np, pandas as pd
from common import prepare_new_customers, NUM, CAT

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, '..', 'models')

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, help='CSV with raw customer columns')
    ap.add_argument('--output', required=True, help='where to write the scored CSV')
    ap.add_argument('--threshold', type=float, default=None, help='score at or above which a customer is flagged (default: value saved with the model)')
    a = ap.parse_args()

    model = joblib.load(os.path.join(MODELS, 'churn_logistic_regression.joblib'))
    info = json.load(open(os.path.join(MODELS, 'model_info.json')))
    thr = a.threshold if a.threshold is not None else info['decision_threshold']

    raw = pd.read_csv(a.input)
    X = prepare_new_customers(raw)[NUM + CAT]
    score = model.predict_proba(X)[:, 1]

    pre, lr = model.named_steps['pre'], model.named_steps['m']
    names = [n.replace('num__', '').replace('cat__', '') for n in pre.get_feature_names_out()]
    contrib = pre.transform(X) * lr.coef_[0]                      # contribution of each input to the score (log-odds)
    top = [', '.join(names[i] for i in np.argsort(-row)[:3]) for row in contrib]

    out = pd.DataFrame({'customer_id': raw.get('customer_id', pd.Series(range(len(raw)))), 'churn_score': score.round(3),
                        'contact': np.where(score >= thr, 'Yes', 'No'), 'top_reasons': top})
    out['rank'] = out['churn_score'].rank(ascending=False, method='first').astype(int)
    out = out.sort_values('rank')
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f'Scored {len(out)} customers with threshold {thr}: {int((out.contact == "Yes").sum())} flagged for contact.')
    print(out.head(5).to_string(index=False))

if __name__ == '__main__':
    main()
