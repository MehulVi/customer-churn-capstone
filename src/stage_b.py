import sys, json, time, pickle, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV, GridSearchCV
from common import *
warnings.filterwarnings('ignore')
d = pickle.load(open('clean.pkl', 'rb'))
Xtr, Xte, ytr, yte = split(d)
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
SC = {'roc_auc': 'roc_auc', 'pr_auc': 'average_precision', 'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1'}
step = sys.argv[1]
if step == 'baseline':
    out = {}
    for name, m in make_models().items():
        t = time.time()
        r = cross_validate(Pipeline([('pre', preprocessor()), ('m', m)]), Xtr, ytr, cv=cv, scoring=SC, return_train_score=True)
        out[name] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in r.items() if k.startswith(('test_', 'train_roc'))}
        out[name]['secs'] = time.time() - t
        print(name, {k: round(v[0], 3) for k, v in out[name].items() if k != 'secs'}, round(out[name]['secs'], 1))
    json.dump(out, open('cv_baseline.json', 'w'), indent=1)
else:
    grids = {
     'lr': (LogisticRegression(max_iter=3000, class_weight='balanced'), {'m__C': [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, 'grid'),
     'rf': (RandomForestClassifier(n_estimators=200, class_weight='balanced_subsample', random_state=RS),
            {'m__max_depth': [4, 6, 8, 12, None], 'm__min_samples_leaf': [3, 5, 10, 20], 'm__max_features': ['sqrt', 0.3, 0.5]}, 'rand'),
     'hgb': (HistGradientBoostingClassifier(class_weight='balanced', random_state=RS),
             {'m__learning_rate': [0.03, 0.05, 0.1], 'm__max_iter': [100, 150, 250], 'm__max_leaf_nodes': [7, 15, 31],
              'm__min_samples_leaf': [20, 40, 80], 'm__l2_regularization': [0, 1, 5]}, 'rand')}
    est, grid, kind = grids[step]
    pipe = Pipeline([('pre', preprocessor()), ('m', est)])
    t = time.time()
    s = GridSearchCV(pipe, grid, scoring='roc_auc', cv=cv) if kind == 'grid' else RandomizedSearchCV(pipe, grid, n_iter=10, scoring='roc_auc', cv=cv, random_state=RS)
    s.fit(Xtr, ytr)
    res = {'best_params': {k: (v if v is None or isinstance(v, str) else float(v)) for k, v in s.best_params_.items()}, 'best_cv_auc': float(s.best_score_),
           'n_combinations': len(s.cv_results_['params']), 'secs': time.time() - t,
           'grid': {k: [str(x) for x in v] for k, v in grid.items()}}
    pickle.dump((res, s.best_estimator_), open(f'tuned_{step}.pkl', 'wb'))
    print(step, res)
