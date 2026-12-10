"""Runs every step of the Task 6 capstone in order. Run capstone_data_generation.py first.
Usage:  python capstone_data_generation.py   then   python capstone_analysis.py
The tuning steps take a few minutes on one CPU core."""
import subprocess, sys
steps = [['stage_a.py'], ['stage_b.py', 'baseline'], ['stage_b.py', 'lr'], ['stage_b.py', 'hgb'], ['stage_b.py', 'rf'],
         ['stage_c.py'], ['stage_d.py'], ['stage_e.py'], ['figs_diagrams.py'], ['figs_charts.py'], ['listings.py']]
for s in steps:
    print('Running', ' '.join(s), flush=True)
    subprocess.run([sys.executable] + s, check=True)
print('Done. Figures are in the fig folder; results are in the results_*.json files.')
