import json, pickle, numpy as np, pandas as pd
import os, matplotlib, matplotlib.ticker
os.makedirs('fig', exist_ok=True)
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.colors import LinearSegmentedColormap
OR = '#ED9B54'; DOR = '#C2410C'; GREY = '#9CA3AF'; INK = '#1F2937'; LIGHT = '#FFF7ED'; NAVY = '#002060'; MID = '#6B7280'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titleweight': 'normal',
                     'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'savefig.dpi': 200, 'figure.dpi': 100})
A = json.load(open('results_A.json')); C = json.load(open('results_C.json')); D = json.load(open('results_D.json'))
B = json.load(open('cv_baseline.json')); ARR = pickle.load(open('arrays.pkl', 'rb'))
def save(fig, name): fig.savefig(f'fig/{name}.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
def setup(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis('off'); return fig, ax
def box(ax, x, y, w, h, text, fc=LIGHT, ec=OR, tc=INK, fs=8.5, weight='bold', lw=1.3, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.07', fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc, fontweight=weight, linespacing=1.3)
def arrow(ax, p1, p2, color=INK, ls='-', rad=0, lw=1.3, ms=11):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, ls=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
def barlabels(ax, bars, fmt='{:.1f}', pad=0.01, fs=8, horizontal=False):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if horizontal: ax.text(v + pad, b.get_y() + b.get_height() / 2, fmt.format(v), va='center', fontsize=fs)
        else: ax.text(b.get_x() + b.get_width() / 2, v + pad, fmt.format(v), ha='center', va='bottom', fontsize=fs)
