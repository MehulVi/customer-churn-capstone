from figlib import *
# ---------- Figure 1: lifecycle
fig, ax = setup(9.2, 3.6)
names = ['Define the\nproblem', 'Collect &\nprepare data', 'Apply data\nscience\ntechniques', 'Build &\nevaluate the\nsolution', 'Analyze results,\nerrors & limits', 'Insights &\nrecom-\nmendations', 'Document\n& present']
outs = ['Problem\nstatement', 'Clean data,\nfeatures, EDA', 'Tests, segments,\nmodel choice', 'Tuned model,\nmetrics', 'Error analysis,\nimprovements', 'Charts, ROI,\nactions', 'Report and\npresentation']
w, g, x0 = 1.12, 0.2, 0.08
xs = [x0 + i * (w + g) for i in range(7)]
for i, (x, n, o) in enumerate(zip(xs, names, outs)):
    box(ax, x, 1.75, w, 1.2, '\n' + n, fc=NAVY, ec=NAVY, tc='white', fs=8)
    ax.text(x + w / 2, 2.78, str(i + 1), color='#FDBA74', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(x + w / 2, 1.6, o, ha='center', va='top', fontsize=7.5, color=MID, linespacing=1.3)
    if i < 6: arrow(ax, (x + w + 0.01, 2.35), (xs[i + 1] - 0.01, 2.35), lw=1.4)
arrow(ax, (xs[3] + w / 2, 2.98), (xs[1] + w / 2, 2.98), color=DOR, ls='--', rad=0.5)
ax.text((xs[1] + xs[3]) / 2 + w / 2, 3.85, 'weak result: improve data and features', color=DOR, ha='center', fontsize=7.5, style='italic')
arrow(ax, (xs[4] + w / 2, 0.95), (xs[2] + w / 2, 0.95), color=DOR, ls='--', rad=-0.5)
ax.text((xs[2] + xs[4]) / 2 + w / 2, 0.05, 'errors found: try other methods or features', color=DOR, ha='center', fontsize=7.5, style='italic')
ax.set_ylim(0, 4.0)
save(fig, 'fig01_lifecycle')
# ---------- Figure 2: business problem to data science task
fig, ax = setup(9.2, 2.9)
heads = ['Business problem', 'Analytics question', 'Data science task', 'Success metric', 'Business action']
bodies = ['Customers are\nleaving. About 26%\nchurned, and a new\ncustomer costs more\nthan keeping one.', 'Which customers will\nleave next, and\nwhat is driving\nthem to leave?', 'Binary classification\n(churn: yes or no)\nplus driver analysis\nand segmentation.', 'ROC-AUC of 0.80 or\nmore, recall of 70%\nor more, precision\nof 40% or more.', 'Contact the likely\nleavers with a\nretention offer; fix\nthe root causes.']
w, g = 1.65, 0.24
for i in range(5):
    x = 0.05 + i * (w + g)
    box(ax, x, 1.95, w, 0.5, heads[i], fc=DOR if i in (0, 4) else NAVY, ec='none', tc='white', fs=8.5)
    box(ax, x, 0.35, w, 1.5, bodies[i], fc=LIGHT, ec=OR, weight='normal', fs=8)
    if i < 4: arrow(ax, (x + w + 0.01, 1.4), (x + w + g - 0.01, 1.4))
ax.text(4.6, 2.75, 'Each box is answered by the box before it', ha='center', fontsize=8.5, color=MID, style='italic')
ax.set_ylim(0.2, 2.95)
save(fig, 'fig02_problem_chain')
# ---------- Figure 3: data preparation pipeline
fig, ax = setup(9.4, 3.2)
st = ['Raw file', 'Audit', 'Clean', 'EDA and\nfeatures', 'Pre-\nprocess', 'Split', 'Model-\nready']
cap = ['5,040 rows\n22 columns', '40 repeats,\n9 checks', '5,000 rows,\nlabels fixed', '7 new features,\nrepeated as needed', 'impute, encode,\nscale', '4,000 train\n1,000 test', '25 inputs, 50\ncolumns encoded']
w, g = 1.1, 0.27
for i in range(7):
    x = 0.08 + i * (w + g)
    col = DOR if i == 5 else NAVY
    box(ax, x, 1.5, w, 0.95, st[i], fc=col, ec='none', tc='white', fs=8.5)
    ax.text(x + w / 2, 1.38, cap[i], ha='center', va='top', fontsize=7.5, color=MID, linespacing=1.3)
    if i < 6: arrow(ax, (x + w + 0.01, 1.97), (x + w + g - 0.01, 1.97))
ax.text(0.08 + 5 * (w + g) + w / 2, 0.42, 'Test rows are locked away here.\nNothing below this line may learn from them.', ha='center', fontsize=7.5, color=DOR, fontweight='bold')
ax.plot([0.08 + 5 * (w + g) - 0.3, 9.3], [0.8, 0.8], color=DOR, lw=1, ls=':')
ax.set_ylim(0.2, 2.8)
save(fig, 'fig03_pipeline')
# ---------- Figure 7: technique decision flow
fig, ax = setup(9.2, 4.6)
box(ax, 3.1, 4.0, 3.0, 0.5, 'What do we need to find out?', fc=NAVY, ec='none', tc='white', fs=9)
qs = ['Is a claim about\ngroups true?', 'How long until\nan event?', 'Which customers\nare alike?', 'Can we predict a\nknown outcome?']
techs = ['Hypothesis tests\nchi-square, Welch t,\nMann-Whitney', 'Survival analysis\nKaplan-Meier curves', 'Clustering\nK-means segments', 'Supervised learning']
used = [True, True, True, True]
xs = [0.1, 2.4, 4.7, 7.0]; w = 2.0
for i in range(4):
    x = xs[i]
    arrow(ax, (4.6, 4.0), (x + w / 2, 3.35), lw=1.1)
    box(ax, x, 2.75, w, 0.6, qs[i], fc=LIGHT, ec=OR, fs=8)
    arrow(ax, (x + w / 2, 2.75), (x + w / 2, 2.35), lw=1.1)
    box(ax, x, 1.45 if i == 3 else 1.55, w, 0.8 if i != 3 else 0.9, techs[i], fc=DOR, ec='none', tc='white', fs=8)
# supervised branch
arrow(ax, (xs[3] + 0.5, 1.45), (6.7, 1.0), lw=1.1); arrow(ax, (xs[3] + 1.5, 1.45), (8.3, 1.0), lw=1.1)
box(ax, 5.9, 0.3, 1.6, 0.7, 'Target is a number:\nregression', fc='white', ec=GREY, tc=MID, weight='normal', fs=7.5)
box(ax, 7.65, 0.3, 1.5, 0.7, 'Target is a category:\nclassification', fc=LIGHT, ec=DOR, tc=DOR, fs=7.5, lw=2)
ax.text(1.1, 1.35, 'Used here to confirm which\nfactors really matter (Section 3.2)', ha='center', va='top', fontsize=7.3, color=MID)
ax.text(3.4, 1.35, 'Used to show when customers\nleave (Section 3.3)', ha='center', va='top', fontsize=7.3, color=MID)
ax.text(5.7, 1.35, 'Used to describe customer\ngroups (Section 3.3)', ha='center', va='top', fontsize=7.3, color=MID)
ax.text(0.1, 0.4, 'Dark boxes: techniques used in this project.\nGrey box: not needed, because the target\n(churn) is a category.', ha='left', va='center', fontsize=7.5, color=INK, style='italic')
ax.set_xlim(0, 9.2); ax.set_ylim(0, 4.6)
save(fig, 'fig07_technique_flow')
# ---------- Figure 11: modelling workflow
fig, ax = setup(9.4, 3.9)
w, h = 1.95, 0.85
r1 = [('1. Clean data', '5,000 customers'), ('2. Stratified split', '4,000 train / 1,000 test'), ('3. Cross-validation', '5 folds, 5 candidate models'), ('4. Tune the top 3', 'grid / random search')]
r2 = [('5. Select the model', 'best CV ROC-AUC; simplest\nif within 0.01'), ('6. Choose threshold', 'out-of-fold scores,\nbusiness value'), ('7. Final test, once', '1,000 locked customers')]
x1 = [0.1 + i * (w + 0.5) for i in range(4)]
for i, (a, b) in enumerate(r1):
    box(ax, x1[i], 2.55, w, h, a + '\n', fc=NAVY, ec='none', tc='white', fs=8.5)
    ax.text(x1[i] + w / 2, 2.72, b, ha='center', va='center', fontsize=7.5, color='white', linespacing=1.2)
    if i < 3: arrow(ax, (x1[i] + w + 0.01, 2.97), (x1[i + 1] - 0.01, 2.97))
x2 = [x1[3] - i * (w + 0.5) for i in range(3)]
for i, (a, b) in enumerate(r2):
    box(ax, x2[i], 0.95, w, h, a + '\n', fc=DOR if i == 2 else NAVY, ec='none', tc='white', fs=8.5)
    ax.text(x2[i] + w / 2, 1.12, b, ha='center', va='center', fontsize=7.5, color='white', linespacing=1.2)
    if i < 2: arrow(ax, (x2[i] - 0.01, 1.37), (x2[i + 1] + w + 0.01, 1.37))
arrow(ax, (x1[3] + w / 2, 2.55), (x2[0] + w / 2, 1.8))
arrow(ax, (x1[1] + w / 2, 2.55), (x1[1] + w / 2, 1.82), color=DOR, ls='--', lw=1.2)
ax.text(x1[1] + w / 2 + 0.08, 2.18, 'test rows stay locked', color=DOR, fontsize=7.5, style='italic', va='center')
ax.text(0.1, 3.75, 'Everything in the top row and in steps 5 and 6 uses training rows only.', fontsize=8, color=MID, style='italic')
ax.set_ylim(0.7, 3.95)
save(fig, 'fig11_workflow')
# ---------- Figure 20: priority map
fig, ax = plt.subplots(figsize=(6.2, 4.8))
pts = {'R1': (3.2, 8.6), 'R2': (5.8, 8.0), 'R3': (2.6, 6.2), 'R4': (6.6, 6.9), 'R5': (3.4, 4.1), 'R6': (1.6, 5.4)}
ax.axhline(5, color=GREY, lw=1); ax.axvline(5, color=GREY, lw=1)
for k, (x, y) in pts.items():
    ax.scatter([x], [y], s=900, color=OR, edgecolor=INK, lw=1.3, zorder=3); ax.text(x, y, k, ha='center', va='center', fontweight='bold', fontsize=9.5, zorder=4)
ax.text(0.2, 9.55, 'Do first', color=DOR, fontweight='bold', fontsize=11); ax.text(5.2, 9.55, 'Plan carefully', color=INK, fontweight='bold', fontsize=11)
ax.text(0.2, 0.3, 'Quick extras', color=INK, fontweight='bold', fontsize=11); ax.text(5.2, 0.3, 'Do later', color=INK, fontweight='bold', fontsize=11)
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xlabel('Effort needed (low to high)'); ax.set_ylabel('Expected impact (low to high)')
ax.set_title('Which recommendation first?', fontsize=11.5)
save(fig, 'fig20_priority')
# ---------- Figure 21: storyline
fig, ax = setup(9.4, 2.7)
acts = [('Problem', 1.0, '1-2'), ('Data and\npreparation', 1.5, '3-4'), ('Methods and\nmodels', 1.5, '5-6'), ('Results', 2.0, '7-8'), ('Insights', 1.0, '9'), ('Actions', 2.0, '10-11'), ('Limits and\nnext steps', 1.0, '12')]
tot = sum(a[1] for a in acts); scale = 9.0 / tot; x = 0.2
cols = [NAVY, NAVY, NAVY, DOR, DOR, DOR, NAVY]
for (n, m, s), c in zip(acts, cols):
    box(ax, x, 1.15, m * scale - 0.04, 0.95, n, fc=c, ec='none', tc='white', fs=8)
    ax.text(x + (m * scale - 0.04) / 2, 0.95, f'{m:g} min', ha='center', va='top', fontsize=8, color=INK)
    ax.text(x + (m * scale - 0.04) / 2, 0.62, f'slides {s}', ha='center', va='top', fontsize=7.5, color=MID)
    x += m * scale
ax.text(0.2, 2.5, 'A ten-minute talk in seven acts (then five minutes of questions)', fontsize=9, color=INK)
ax.text(0.2, 0.2, 'Orange-red acts carry the findings and the decision: spend the most time there.', fontsize=8, color=DOR, style='italic')
ax.set_ylim(0.1, 2.75)
save(fig, 'fig21_storyline')
print('diagrams done')
