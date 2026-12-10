from figlib import *
d = pickle.load(open('clean.pkl', 'rb'))
base = A['churn_rate']
def shade(vals, hi=None):
    m = max(vals) if hi is None else hi
    return [DOR if v == m else OR for v in vals]
# ---------- Fig 4: churn by contract and tenure group
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3))
c = A['by_contract']; names = list(c); v = [c[k]['rate'] for k in names]
b = axs[0].bar(names, v, color=shade(v)); barlabels(axs[0], b, '{:.1f}%', 0.6)
for bb, k in zip(b, names): axs[0].text(bb.get_x() + bb.get_width() / 2, 1.2, f"n = {c[k]['n']:,}", ha='center', fontsize=7.5, color='white' if c[k]['rate'] > 6 else INK)
axs[0].axhline(base, color=INK, ls='--', lw=1); axs[0].text(2.45, base + 0.8, f'all customers {base:.1f}%', ha='right', fontsize=7.5)
axs[0].set_ylabel('Customers who churned (%)'); axs[0].set_title('Churn by contract type'); axs[0].set_ylim(0, 50)
t = A['by_tenure']; names = list(t); v = [t[k]['rate'] for k in names]
b = axs[1].bar([n + '\nmonths' for n in names], v, color=shade(v)); barlabels(axs[1], b, '{:.1f}%', 0.6)
for bb, k in zip(b, names): axs[1].text(bb.get_x() + bb.get_width() / 2, 1.2, f"n = {t[k]['n']:,}", ha='center', fontsize=7.5, color='white' if t[k]['rate'] > 6 else INK)
axs[1].axhline(base, color=INK, ls='--', lw=1); axs[1].set_title('Churn by time with the company'); axs[1].set_ylim(0, 50)
fig.suptitle('Customers with no contract and customers in their first year leave the most', fontsize=10.5, y=1.02)
fig.tight_layout(); save(fig, 'fig04_contract_tenure')
# ---------- Fig 5: four factors
fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.6))
def panel(ax, dct, order, title, xl=None, rot=0):
    vals = [dct[k]['rate'] for k in order]; b = ax.bar([str(k) for k in order], vals, color=shade(vals)); barlabels(ax, b, '{:.1f}', 0.8, 7.5)
    ax.axhline(base, color=INK, ls='--', lw=1); ax.set_title(title, fontsize=9.5); ax.set_ylim(0, max(vals) * 1.2); ax.set_ylabel('Churn rate (%)')
    if xl: ax.set_xlabel(xl)
    ax.tick_params(axis='x', labelsize=7.5, rotation=rot)
panel(axs[0, 0], A['by_internet'], ['Fiber optic', 'DSL', 'No'], 'Internet service', 'No = mobile only')
panel(axs[0, 1], A['by_calls'], ['0', '1', '2', '3', '4+'], 'Support calls in the last 90 days', 'Number of calls')
pm = A['by_payment']; order = sorted(pm, key=lambda k: -pm[k]['rate'])
panel(axs[1, 0], pm, order, 'Payment method', None, 12)
panel(axs[1, 1], {k: v for k, v in A['by_sat'].items() if k != '-1'}, ['1', '2', '3', '4', '5'], 'Satisfaction score (1 to 5)', 'Score (empty scores left out)')
fig.suptitle('Churn rises with fiber, support calls and cash payment, and falls with satisfaction (dashed line = all customers)', fontsize=10, y=1.0)
fig.tight_layout(); save(fig, 'fig05_factors')
# ---------- Fig 6: correlation heatmap
cm = pickle.load(open('corr.pkl', 'rb'))
lab = {'tenure_months': 'Tenure', 'monthly_charges': 'Monthly charges', 'total_charges': 'Total charges', 'support_calls_90d': 'Support calls', 'late_payments_6m': 'Late payments', 'data_usage_gb': 'Data usage', 'satisfaction_score': 'Satisfaction', 'num_addons': 'Add-ons', 'price_rise': 'Price rise', 'auto_pay': 'Auto-pay', 'churn_flag': 'Churn'}
cm = cm.rename(index=lab, columns=lab)
cmap = LinearSegmentedColormap.from_list('c', ['#4B5563', '#FFFFFF', DOR])
fig, ax = plt.subplots(figsize=(6.6, 5.4))
im = ax.imshow(cm.values, cmap=cmap, vmin=-0.9, vmax=0.9)
ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=40, ha='right'); ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.index)
for i in range(len(cm)):
    for j in range(len(cm)): ax.text(j, i, f'{cm.values[i, j]:.2f}', ha='center', va='center', fontsize=6.8, color='white' if abs(cm.values[i, j]) > 0.55 else INK)
ax.spines[:].set_visible(False); ax.set_title('Correlations between the numeric variables and churn', fontsize=10.5)
fig.colorbar(im, ax=ax, shrink=0.75).set_label('Correlation')
fig.tight_layout(); save(fig, 'fig06_corr')
# ---------- Fig 8: odds ratio forest plot
lg = pd.DataFrame(A['logit']).drop(index=[13]).sort_values('or')
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for i, (_, r) in enumerate(lg.iterrows()):
    sig = r['p'] < 0.05; col = (DOR if r['or'] > 1 else '#4B5563') if sig else GREY
    ax.plot([r['lo'], r['hi']], [i, i], color=col, lw=2); ax.scatter([r['or']], [i], color=col, s=34, zorder=3, facecolor=col if sig else 'white', edgecolor=col)
    ax.text(5.6, i, f"{r['or']:.2f}", va='center', fontsize=7.5)
ax.set_yticks(range(len(lg))); ax.set_yticklabels(lg['term'], fontsize=7.8); ax.axvline(1, color=INK, lw=1)
ax.set_xscale('log'); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xlim(0.25, 7.5); ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(['0.25', '0.5', '1', '2', '4'])
ax.set_xlabel('Odds ratio for churn (log scale); 1 = no effect'); ax.set_title('Contract, fiber service and tenure have the largest effects on churn', fontsize=10, pad=16)
ax.text(0.97, len(lg) - 0.3, '< protective', color='#4B5563', fontsize=8, va='bottom', ha='right'); ax.text(1.03, len(lg) - 0.3, 'raises risk >', color=DOR, fontsize=8, va='bottom')
fig.tight_layout(); save(fig, 'fig08_odds')
# ---------- Fig 9: Kaplan-Meier
fig, ax = plt.subplots(figsize=(6.8, 3.8))
for k, col in [('Month-to-month', DOR), ('One year', OR), ('Two year', INK)]:
    cu = np.array(A['km'][k]['curve']); ax.step(cu[:, 0], cu[:, 1] * 100, where='post', color=col, lw=2, label=k)
    for m in (12, 24, 36):
        s_ = A['km'][k][f'S{m}'] * 100
        if k != 'Two year' or m == 36: ax.scatter([m], [s_], color=col, s=22, zorder=3)
        if k == 'Month-to-month': ax.text(m + 0.8, s_ + 2.2, f'{s_:.0f}%', fontsize=7.5, color=col)
ax.set_xlabel('Months as a customer'); ax.set_ylabel('Customers still active (%)'); ax.set_ylim(0, 102); ax.set_xlim(0, 72)
ax.legend(frameon=False, loc='lower left', fontsize=8); ax.set_title('Month-to-month customers keep leaving; annual customers mostly stay', fontsize=10)
fig.tight_layout(); save(fig, 'fig09_km')
# ---------- Fig 10: segments
seg = pd.DataFrame(A['segments']); nm = {2: 'Unhappy\nheavy users', 0: 'Mainstream\ninternet users', 1: 'Basic mobile\nusers', 3: 'Loyal\nlong-tenure'}
seg['name'] = seg.segment.map(nm); seg = seg.sort_values('churn', ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
b = axs[0].bar(seg.name, seg.churn, color=shade(list(seg.churn))); barlabels(axs[0], b, '{:.1f}%', 0.8)
axs[0].axhline(base, color=INK, ls='--', lw=1); axs[0].set_ylabel('Churn rate (%)'); axs[0].set_title('Churn rate by segment'); axs[0].tick_params(axis='x', labelsize=7.5); axs[0].set_ylim(0, 60)
x = np.arange(len(seg)); b1 = axs[1].bar(x - 0.2, seg.share, 0.4, color=GREY, label='Share of customers'); b2 = axs[1].bar(x + 0.2, seg.churn_share, 0.4, color=OR, label='Share of churners')
barlabels(axs[1], b1, '{:.0f}', 0.5, 7.5); barlabels(axs[1], b2, '{:.0f}', 0.5, 7.5)
axs[1].set_xticks(x); axs[1].set_xticklabels(seg.name, fontsize=7.5); axs[1].set_ylabel('% of total'); axs[1].legend(frameon=False, fontsize=8); axs[1].set_title('Who the churners are'); axs[1].set_ylim(0, 55)
fig.tight_layout(); save(fig, 'fig10_segments')
# ---------- Fig 12: model comparison
names = ['Baseline (always No)', 'Decision tree', 'Random forest', 'Gradient boosting', 'Logistic regression']
mean = [B[k]['test_roc_auc'][0] for k in names]; sd = [B[k]['test_roc_auc'][1] for k in names]; trn = [B[k]['train_roc_auc'][0] for k in names]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), gridspec_kw={'width_ratios': [1.15, 1]})
y_ = np.arange(len(names)); cols = [GREY, OR, OR, OR, DOR]
axs[0].barh(y_ + 0.19, mean, 0.36, xerr=sd, color=cols, error_kw={'lw': 1}); axs[0].barh(y_ - 0.19, trn, 0.36, color='#E5E7EB')
for i, (m_, t_) in enumerate(zip(mean, trn)):
    axs[0].text(m_ + sd[i] + 0.008, i + 0.19, f'{m_:.3f}', va='center', fontsize=7.5); axs[0].text(t_ + 0.005, i - 0.19, f'{t_:.3f}', va='center', fontsize=7.5, color=MID)
axs[0].set_yticks(y_); axs[0].set_yticklabels([n.replace(' (always No)', '\n(always No)') for n in names], fontsize=8); axs[0].set_xlim(0.45, 1.05)
axs[0].set_xlabel('ROC-AUC'); axs[0].set_title('ROC-AUC, default settings: five-fold CV (colour) and training (grey)', fontsize=9)
for k, col, lab_ in [('lr', DOR, 'Logistic regression'), ('hgb', OR, 'Gradient boosting'), ('rf', INK, 'Random forest')]:
    f_, t_ = ARR['roc'][k]; axs[1].plot(f_, t_, color=col, lw=1.8, label=f"{lab_} ({C['test_all'][k]['roc_auc']:.3f})")
axs[1].plot([0, 1], [0, 1], color=GREY, ls='--', lw=1); axs[1].set_xlabel('False positive rate'); axs[1].set_ylabel('True positive rate'); axs[1].legend(frameon=False, fontsize=7.5, loc='lower right'); axs[1].set_title('ROC curves on the test set', fontsize=9)
fig.tight_layout(); save(fig, 'fig12_models')
# ---------- Fig 13: threshold
thr = pd.read_pickle('thr.pkl')
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4))
axs[0].plot(thr.t, thr.net / 1000, color=INK, lw=2); axs[0].axvline(C['t_val'], color=DOR, ls='--'); axs[0].set_xlabel('Score threshold (contact customers at or above)'); axs[0].set_ylabel('Net value, Rs thousand (training rows)')
i = thr.net.idxmax(); axs[0].scatter([thr.t[i]], [thr.net[i] / 1000], color=DOR, zorder=3); axs[0].annotate(f"best: {thr.t[i]:.2f}", (thr.t[i], thr.net[i] / 1000), xytext=(thr.t[i] + 0.08, thr.net[i] / 1000 - 40), fontsize=8, color=DOR, arrowprops=dict(arrowstyle='-', color=DOR))
axs[0].set_title('The value peaks at one threshold', fontsize=9.5)
axs[1].plot(thr.t, thr.recall * 100, color=DOR, lw=2, label='Recall'); axs[1].plot(thr.t, thr.precision * 100, color=OR, lw=2, label='Precision')
axs[1].axvline(C['t_val'], color=DOR, ls='--'); axs[1].axhline(C['breakeven_precision'] * 100, color=GREY, ls=':'); axs[1].text(0.06, C['breakeven_precision'] * 100 + 2, f"break-even precision {C['breakeven_precision']*100:.0f}%", fontsize=7.5, color=MID)
axs[1].set_xlabel('Score threshold'); axs[1].set_ylabel('%'); axs[1].legend(frameon=False, fontsize=8, loc='center left'); axs[1].set_title('Higher threshold: fewer, surer contacts', fontsize=9.5)
fig.tight_layout(); save(fig, 'fig13_threshold')
# ---------- Fig 14: confusion matrix and gains
tt = C['test_thr']['value']; cmv = np.array([[tt['tn'], tt['fp']], [tt['fn'], tt['tp']]])
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.7))
ax = axs[0]; ax.imshow(cmv, cmap=LinearSegmentedColormap.from_list('o', ['#FFFFFF', OR]), vmin=0, vmax=700)
labs = [['True negative', 'False positive'], ['False negative', 'True positive']]
for i in range(2):
    for j in range(2): ax.text(j, i, f'{labs[i][j]}\n{cmv[i, j]}\n({cmv[i, j] / cmv.sum() * 100:.1f}%)', ha='center', va='center', fontsize=8.5, fontweight='bold' if i == j else None, color=INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Predicted: stays', 'Predicted: churns']); ax.set_yticks([0, 1]); ax.set_yticklabels(['Actually\nstayed', 'Actually\nchurned']); ax.spines[:].set_visible(False)
ax.set_title(f"Confusion matrix at threshold {C['t_val']:.2f} (1,000 test customers)", fontsize=9)
dec = pd.DataFrame(C['deciles']); xg = [0] + [i * 10 for i in range(1, 11)]; yg = [0] + list(dec.cum_capture)
axs[1].plot(xg, yg, color=DOR, lw=2.2, marker='o', ms=3.5, label='Model'); axs[1].plot([0, 100], [0, 100], color=GREY, ls='--', label='Random order')
axs[1].set_xlabel('Customers contacted, highest score first (%)'); axs[1].set_ylabel('Churners reached (%)'); axs[1].legend(frameon=False, fontsize=8, loc='lower right')
axs[1].annotate(f"top 20% reaches {C['top20_capture']:.0f}%", (20, C['top20_capture']), xytext=(48, 22), fontsize=8, color=DOR, arrowprops=dict(arrowstyle='-', color=DOR)); axs[1].set_title('Gains chart: the model puts churners first', fontsize=9.5)
fig.tight_layout(); save(fig, 'fig14_confusion_gains')
# ---------- Fig 15: error analysis
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3))
e = C['err']['contract']; v = [r['recall'] for r in e]; b = axs[0].bar([f"{r['seg']}\n({r['churners']} churners)" for r in e], v, color=[DOR if x_ < 30 else OR for x_ in v]); barlabels(axs[0], b, '{:.0f}%', 1.2)
axs[0].set_ylim(0, 105); axs[0].set_ylabel('Recall: churners found (%)'); axs[0].set_title('By contract type', fontsize=9.5)
e = C['err']['tenure_group']; v = [r['recall'] for r in e]; b = axs[1].bar([f"{r['seg']} months\n({r['churners']} churners)" for r in e], v, color=[DOR if x_ < 30 else OR for x_ in v]); barlabels(axs[1], b, '{:.0f}%', 1.2)
axs[1].set_ylim(0, 105); axs[1].set_title('By time with the company', fontsize=9.5)
fig.suptitle('The model finds most churners on month-to-month plans and in the first two years, and few elsewhere', fontsize=10, y=1.02)
axs[0].tick_params(axis='x', labelsize=7.8); axs[1].tick_params(axis='x', labelsize=7.5)
fig.tight_layout(); save(fig, 'fig15_errors')
# ---------- Fig 16: importance and PDP
fig, axs = plt.subplots(1, 3, figsize=(9.2, 3.3), gridspec_kw={'width_ratios': [1.35, 1, 1]})
pm_ = pd.DataFrame(C['perm']).head(8).iloc[::-1]
nm_ = {'contract': 'Contract', 'tenure_months': 'Tenure', 'internet_service': 'Internet service', 'monthly_charges': 'Monthly charges', 'satisfaction_score': 'Satisfaction', 'auto_pay': 'Auto-pay', 'tech_support': 'Tech support', 'late_payments_6m': 'Late payments', 'support_calls_90d': 'Support calls'}
b = axs[0].barh([nm_.get(f, f) for f in pm_.feature], pm_['mean'], xerr=pm_['sd'], color=[DOR if f in ('contract', 'tenure_months') else OR for f in pm_.feature], error_kw={'lw': 1})
axs[0].set_xlabel('Drop in ROC-AUC when shuffled'); axs[0].set_title('Permutation importance', fontsize=9.5)
for ax, f, xl in [(axs[1], 'tenure_months', 'Tenure (months)'), (axs[2], 'monthly_charges', 'Monthly charges (Rs)')]:
    g_, a_ = ARR['pdp'][f]; ax.plot(g_, a_, color=DOR, lw=2); ax.set_xlabel(xl); ax.set_ylabel('Average predicted score'); ax.set_title('Partial dependence', fontsize=9.5)
fig.tight_layout(); save(fig, 'fig16_importance')
# ---------- Fig 17: learning curve
lc = C['lc']; fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(lc['sizes'], lc['train'], color=GREY, lw=2, marker='o', label='Training score'); ax.plot(lc['sizes'], lc['val'], color=DOR, lw=2, marker='o', label='Cross-validation score')
ax.fill_between(lc['sizes'], np.array(lc['val']) - np.array(lc['val_sd']), np.array(lc['val']) + np.array(lc['val_sd']), color=OR, alpha=0.2)
ax.set_xlabel('Training rows'); ax.set_ylabel('ROC-AUC'); ax.legend(frameon=False, fontsize=8); ax.set_ylim(0.78, 0.89); ax.set_title('The two curves meet near 0.84 and flatten', fontsize=10)
fig.tight_layout(); save(fig, 'fig17_learning')
# ---------- Fig 18: dashboard
S = {s['name']: s for s in C['strategies']}; tt = C['test_thr']['value']
fig = plt.figure(figsize=(9.4, 7.0)); outer = fig.add_gridspec(3, 1, height_ratios=[0.8, 2.2, 2.2], hspace=0.5)
top = outer[0].subgridspec(1, 4, wspace=0.12); mid = outer[1].subgridspec(1, 2, wspace=0.4); bot = outer[2].subgridspec(1, 2, wspace=0.7)
cards = [(f"{A['churn_rate']:.1f}%", 'Churn rate', f"{A['n_churn']:,} of {A['n']:,} customers"), (f"{C['test_all']['lr']['roc_auc']:.3f}", 'ROC-AUC (test)', f"95% interval {C['auc_ci'][0]:.2f} to {C['auc_ci'][1]:.2f}"),
         (f"{tt['recall']*100:.1f}%", 'Churners found', f"precision {tt['precision']*100:.1f}%"), (f"Rs {tt['net']/1000:.0f} k", 'Net campaign value', 'per 1,000 customers')]
for i, (big, lab_, sub) in enumerate(cards):
    ax = fig.add_subplot(top[0, i]); ax.axis('off'); ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.9, boxstyle='round,pad=0,rounding_size=0.05', fc=LIGHT, ec='none', transform=ax.transAxes))
    ax.text(0.5, 0.68, big, ha='center', va='center', fontsize=17, fontweight='bold', color=DOR, transform=ax.transAxes); ax.text(0.5, 0.38, lab_, ha='center', va='center', fontsize=8.5, color=INK, transform=ax.transAxes); ax.text(0.5, 0.18, sub, ha='center', va='center', fontsize=7, color=MID, transform=ax.transAxes)
ax = fig.add_subplot(mid[0, 0]); c_ = A['by_contract']; v = [c_[k]['rate'] for k in c_]; b = ax.bar(list(c_), v, color=shade(v)); barlabels(ax, b, '{:.1f}%', 0.6); ax.set_title('Churn by contract type', fontsize=9); ax.set_ylim(0, 50); ax.tick_params(axis='x', labelsize=8)
ax = fig.add_subplot(mid[0, 1]); ax.plot(xg, yg, color=DOR, lw=2.2, marker='o', ms=3); ax.plot([0, 100], [0, 100], color=GREY, ls='--'); ax.set_title('Churners reached by contacting top-scored customers (%)', fontsize=9); ax.set_xlabel('Customers contacted (%)', fontsize=8)
ax = fig.add_subplot(bot[0, 0]); keys = ['Contact everyone', 'Contact all month-to-month', 'Contact month-to-month fiber', 'Model: score above threshold']; lbl = ['Everyone', 'Month-\nto-month', 'Month-to-\nmonth fiber', 'Model']
v = [S[k]['net'] / 1000 for k in keys]; b = ax.bar(lbl, v, color=[DOR if x_ < 0 else (OR if i < 3 else INK) for i, x_ in enumerate(v)]); barlabels(ax, b, '{:.0f}', 3); ax.axhline(0, color=INK, lw=0.8); ax.set_ylim(-45, 140); ax.set_title('Net value of campaign options (Rs thousand)', fontsize=9); ax.tick_params(axis='x', labelsize=7.5)
ax = fig.add_subplot(bot[0, 1]); pm2 = pd.DataFrame(C['perm']).head(6).iloc[::-1]; ax.barh([nm_.get(f, f) for f in pm2.feature], pm2['mean'], color=OR); ax.set_title('What the model relies on most', fontsize=9); ax.set_xlabel('Drop in ROC-AUC', fontsize=8); ax.tick_params(axis='y', labelsize=8)
fig.suptitle('NovaTel churn model dashboard', fontsize=12, y=0.95); save(fig, 'fig18_dashboard')
# ---------- Fig 19: strategies and sensitivity
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={'width_ratios': [1.15, 1]})
st = [s for s in C['strategies']]; nmz = [s['name'].replace('Model: ', 'Model: ').replace(' (upper limit)', '\n(upper limit)') for s in st][::-1]; v = [s['net'] / 1000 for s in st][::-1]
cols = [DOR if x_ < 0 else (INK if 'score above' in n else (GREY if ('foresight' in n or 'nothing' in n) else OR)) for x_, n in zip(v, nmz)]
b = axs[0].barh(nmz, v, color=cols); barlabels(axs[0], b, '{:.0f}', 4, horizontal=True); axs[0].axvline(0, color=INK, lw=0.8); axs[0].set_xlabel('Net value, Rs thousand (1,000 test customers)'); axs[0].tick_params(axis='y', labelsize=7.5); axs[0].set_xlim(-45, 230)
axs[0].set_title('Targeting beats contacting everyone', fontsize=9.5)
sm = np.array(C['sens']['model']) / 1000; axs[1].imshow(sm, cmap=LinearSegmentedColormap.from_list('d', [DOR, '#FFFFFF', OR]), norm=matplotlib.colors.TwoSlopeNorm(0, vmin=-80, vmax=300), aspect='auto')
for i in range(sm.shape[0]):
    for j in range(sm.shape[1]): axs[1].text(j, i, f'{sm[i, j]:.0f}', ha='center', va='center', fontsize=8)
axs[1].set_xticks(range(5)); axs[1].set_xticklabels([f'{int(s_*100)}%' for s_ in C['sens']['success']]); axs[1].set_yticks(range(4)); axs[1].set_yticklabels([f'Rs {c_}' for c_ in C['sens']['cost']])
axs[1].set_xlabel('Share of reached churners who are saved'); axs[1].set_ylabel('Cost per contact'); axs[1].spines[:].set_visible(False); axs[1].set_title('Model strategy: net value (Rs thousand)', fontsize=9.5)
fig.tight_layout(); save(fig, 'fig19_value')
print('charts done')
