#!/usr/bin/env python
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Comparison with RFMIP transient piClim-histall effective radiative forcing
#
# Compares the total ERF diagnosed with our method (script 13, `forcing_fitted`, historical
# extended with SSP2-4.5) with the transient `piClim-histall` ERF from RFMIP tier 2
# (`data/rfmip_cmip6_tier2_erf.pickle`, 1850-2100, following SSP2-4.5 after 2014).
#
# The RFMIP pickles hold raw net TOA flux from the fixed-SST experiments, not anomalies: the 1850-1900
# mean of piClim-histall equals the piClim-control mean (tier 1, `data/rfmip_cmip6_tier1_erf.pickle`).
# The ERF is therefore piClim-histall minus the model's piClim-control mean. Control members are
# matched to the tier 2 runs on the initialisation and physics indices (the `i` and `p` of
# `rXiXpXfX`) and averaged over the matching members.
#
# Only models with a `histall` experiment in the RFMIP file and SSP2-4.5 runs in our results are
# compared. Both are averaged over runs to one series per model. The prescribed-SST experiments are
# noisy in individual years, so in addition to annual values we compare 11-year running means.
# Series are aligned by year (index 0 = 1850) and compared over their common length: CNRM-CM6-1
# has piClim-histall only to 2014, and HadGEM3-GC31-LL's ends in 2099.

# %%
import os
import string

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
import pickle
import re

from common.paths import plot_path

# %%
SAVE_CSV = True

# %%
pl.style.use('../defaults.mplstyle')

# %%
with open('../output/results_scenarios.pickle', 'rb') as handle:
    ours = pickle.load(handle)

with open('../data/rfmip_cmip6_tier2_erf.pickle', 'rb') as handle:
    rfmip = pickle.load(handle)

with open('../data/rfmip_cmip6_tier1_erf.pickle', 'rb') as handle:
    rfmip_tier1 = pickle.load(handle)

# %%
SCENARIO = 'ssp245'
EXPERIMENT = 'histall'
SMOOTH = 11  # years, centred running mean
BASELINE = (1850, 1860)  # common baseline (inclusive) removed from both methods for the difference plots

# (label, first year, last year) of periods for the mean-forcing comparison
periods = [('2005-2014', 2005, 2014), ('2046-2055', 2046, 2055), ('2090-2099', 2090, 2099)]


# %%
def model_mean(runs):
    """Mean over the runs of full (longest) length; shorter runs are dropped (as in script 17)."""
    n = max(len(r) for r in runs)
    full = [r for r in runs if len(r) == n]
    return np.mean(full, axis=0), len(full)


def ip_index(run):
    """Initialisation and physics indices of a run name, e.g. 'r1i1p2f1' -> ('i1', 'p2')."""
    return re.match(r'r\d+(i\d+)(p\d+)f\d+', run).groups()


def control_mean(model, run):
    """piClim-control net TOA mean (W m-2) of the tier 1 members matching `run` in i and p."""
    members = [
        rfmip_tier1[model][r]['control'] for r in rfmip_tier1.get(model, {})
        if 'control' in rfmip_tier1[model][r] and ip_index(r) == ip_index(run)
    ]
    if len(members) == 0:
        return np.nan
    return np.mean([m.mean() for m in members])


def smooth(x, n=SMOOTH):
    return pd.Series(x).rolling(n, center=True, min_periods=n).mean().values


series = {}
for model in rfmip:
    # ERF = piClim-histall minus the matching piClim-control mean
    runs_rfmip = [
        rfmip[model][run][EXPERIMENT] - control_mean(model, run)
        for run in rfmip[model] if EXPERIMENT in rfmip[model][run]
    ]
    if np.isnan(runs_rfmip).any() if len(runs_rfmip) and len(set(map(len, runs_rfmip))) == 1 else False:
        print(f"{model}: no matching piClim-control, skipped")
        continue
    if len(runs_rfmip) == 0 or model not in ours or SCENARIO not in ours[model]:
        continue
    runs_ours = [ours[model][SCENARIO][run]['forcing_fitted'] for run in ours[model][SCENARIO]]
    if len(runs_ours) == 0:
        continue
    f_rfmip, n_rfmip = model_mean(runs_rfmip)
    f_ours, n_ours = model_mean(runs_ours)
    n = min(len(f_rfmip), len(f_ours))
    series[model] = {
        'ours': f_ours[:n],
        'rfmip': f_rfmip[:n],
        'n_runs_ours': n_ours,
        'n_runs_rfmip': n_rfmip,
        'years': np.arange(1850, 1850 + n),
    }
    print(f"{model:18s} ours: {n_ours:2d} runs, RFMIP: {n_rfmip} runs, years 1850-{1849 + n}")

# %%
# per-model statistics
rows = []
for model, s in series.items():
    years = s['years']
    diff = s['ours'] - s['rfmip']
    diff_s = smooth(s['ours']) - smooth(s['rfmip'])
    base = years <= 1900
    base_sel = (years >= BASELINE[0]) & (years <= BASELINE[1])
    base_diff = s['ours'][base].mean() - s['rfmip'][base].mean()
    row = {
        'model': model,
        'resid_1850-1900': -base_diff,  # RFMIP ERF minus ours in 1850-1900: should be ~0
        'n_runs_ours': s['n_runs_ours'],
        'n_runs_rfmip': s['n_runs_rfmip'],
        'last_year': years[-1],
        'rmse_annual': np.sqrt(np.mean(diff ** 2)),
        'rmse_smoothed': np.sqrt(np.nanmean(diff_s ** 2)),
        'corr_smoothed': np.corrcoef(smooth(s['ours'])[~np.isnan(diff_s)], smooth(s['rfmip'])[~np.isnan(diff_s)])[0, 1],
    }
    for label, y0, y1 in periods:
        sel = (years >= y0) & (years <= y1)
        if sel.sum() == y1 - y0 + 1:
            row[f'ours_{label}'] = s['ours'][sel].mean()
            row[f'rfmip_{label}'] = s['rfmip'][sel].mean()
            row[f'diff_{label}'] = row[f'ours_{label}'] - row[f'rfmip_{label}']
            # same difference after removing each method's own BASELINE mean
            row[f'diff_rebased_{label}'] = (
                (s['ours'][sel].mean() - s['ours'][base_sel].mean())
                - (s['rfmip'][sel].mean() - s['rfmip'][base_sel].mean())
            )
    rows.append(row)

df_stats = pd.DataFrame(rows).set_index('model')
df_stats

# %%
# multi-model mean difference in each period
for label, _, _ in periods:
    col = f'diff_{label}'
    if col in df_stats:
        d = df_stats[col].dropna()
        print(f"{label}: ours - RFMIP, mean over {len(d)} models = {d.mean():+.2f} W m-2 "
              f"(range {d.min():+.2f} to {d.max():+.2f})")
        d = df_stats[f'diff_rebased_{label}'].dropna()
        print(f"{label}: ours - RFMIP relative to {BASELINE[0]}-{BASELINE[1]}, mean over {len(d)} models = "
              f"{d.mean():+.2f} W m-2 (range {d.min():+.2f} to {d.max():+.2f})")

# %%
if SAVE_CSV:
    os.makedirs('../output/tables', exist_ok=True)
    df_stats.round(3).to_csv('../output/tables/rfmip_histall_comparison.csv')


# %%
# combined figure: time series per model (annual thin, 11-year running mean thick) in the upper
# panels, and model-mean forcing in each period (ours vs RFMIP) as scatter plots in the bottom row.
# Time series use 3 columns at 18 cm wide; the spare panel after the last model holds the legend.
c_ours, c_rfmip = '#f69320', '#003466'
n = len(series)
ncols = 3
nrows = int(np.ceil((n + 1) / ncols))
h_ts, h_sc = 4.8 * nrows, 6.5
fig = pl.figure(figsize=(18 / 2.54, (h_ts + h_sc) / 2.54), layout='constrained')
gs = fig.add_gridspec(2, 1, height_ratios=[h_ts, h_sc])
gs_ts = gs[0].subgridspec(nrows, ncols)
gs_sc = gs[1].subgridspec(1, len(periods))
ax = []
for i in range(nrows * ncols):
    ax.append(fig.add_subplot(gs_ts[i // ncols, i % ncols], sharex=ax[0] if ax else None))
for iax, (model, s) in enumerate(series.items()):
    a = ax[iax]
    for key, color in [('rfmip', c_rfmip), ('ours', c_ours)]:
        a.plot(s['years'], s[key], color=color, lw=0.4, alpha=0.35)
        a.plot(s['years'], smooth(s[key]), color=color, lw=1.0)
    a.axhline(0, ls=':', color='k', lw=0.5)
    a.set_xlim(1850, 2100)
    a.set_title(f"({string.ascii_lowercase[iax]}) {model} ({s['n_runs_rfmip']}, {s['n_runs_ours']})", fontsize=7)
    if iax % ncols == 0:
        a.set_ylabel('W m$^{-2}$')
    a.tick_params(labelbottom=True)
# legend in the first spare panel
ax_leg = ax[n]
ax_leg.axis('off')
handles = [
    pl.Line2D([], [], color=c_rfmip, lw=1.0, label='RFMIP piClim-histall'),
    pl.Line2D([], [], color=c_ours, lw=1.0, label='This study, SSP2-4.5'),
    pl.Line2D([], [], color='0.4', lw=0.4, alpha=0.6, label='Annual'),
    pl.Line2D([], [], color='0.4', lw=1.0, label=f'{SMOOTH}-year running mean'),
]
ax_leg.legend(handles=handles, loc='center left', frameon=False, fontsize=7,
              title='Panel titles give number\nof runs (RFMIP, this study)', title_fontsize=6, alignment='left')
for a in ax[n + 1:]:
    a.set_visible(False)

# scatter row: model-mean forcing in each period
ax_sc = [fig.add_subplot(gs_sc[0, i]) for i in range(len(periods))]
for iax, (label, _, _) in enumerate(periods):
    d = df_stats.dropna(subset=[f'ours_{label}'])
    ax_sc[iax].scatter(d[f'rfmip_{label}'], d[f'ours_{label}'], s=12, color=c_ours, zorder=3)
    for model, r in d.iterrows():
        ax_sc[iax].annotate(model, (r[f'rfmip_{label}'], r[f'ours_{label}']), fontsize=4.5,
                            xytext=(2, 2), textcoords='offset points')
    lo = min(d[f'rfmip_{label}'].min(), d[f'ours_{label}'].min()) - 0.3
    hi = max(d[f'rfmip_{label}'].max(), d[f'ours_{label}'].max()) + 0.3
    ax_sc[iax].plot([lo, hi], [lo, hi], color='k', lw=0.5, ls='--')
    ax_sc[iax].set_xlim(lo, hi)
    ax_sc[iax].set_ylim(lo, hi)
    ax_sc[iax].set_aspect('equal')
    ax_sc[iax].set_xlabel('RFMIP piClim-histall ERF (W m$^{-2}$)')
    ax_sc[iax].set_title(f'({string.ascii_lowercase[n + iax]}) {label} mean', fontsize=7)
ax_sc[0].set_ylabel('This study, total ERF (W m$^{-2}$)')
pl.savefig(plot_path('rfmip-histall-comparison.png'))
pl.savefig(plot_path('rfmip-histall-comparison.pdf'))

# %%
# differences (ours - RFMIP) after removing each method's own BASELINE mean, so that any offset
# in the reference state between the two methods is excluded. Annual (thin) and running mean (thick).
c_diff = '#a02020'
fig, ax = pl.subplots(nrows, ncols, figsize=(18 / 2.54, 4.8 / 2.54 * nrows), squeeze=False, sharex=True, sharey=True)
ax = ax.ravel()
b0, b1 = BASELINE
diff_rebased = {}
for iax, (model, s) in enumerate(series.items()):
    a = ax[iax]
    bsel = (s['years'] >= b0) & (s['years'] <= b1)
    d = (s['ours'] - s['ours'][bsel].mean()) - (s['rfmip'] - s['rfmip'][bsel].mean())
    diff_rebased[model] = pd.Series(d, index=s['years'])
    a.axvspan(b0, b1, color='0.85', lw=0)
    a.plot(s['years'], d, color=c_diff, lw=0.4, alpha=0.35)
    a.plot(s['years'], smooth(d), color=c_diff, lw=1.0)
    a.axhline(0, ls=':', color='k', lw=0.5)
    a.set_xlim(1850, 2100)
    a.set_title(f"({string.ascii_lowercase[iax]}) {model}", fontsize=7)
    if iax % ncols == 0:
        a.set_ylabel('W m$^{-2}$')
    a.tick_params(labelbottom=True)
# multi-model mean difference in the first spare panel, with legend
df_diff = pd.DataFrame(diff_rebased)
ax_mm = ax[n]
ax_mm.axvspan(b0, b1, color='0.85', lw=0)
for model in df_diff:
    ax_mm.plot(df_diff.index, smooth(df_diff[model].values), color='0.6', lw=0.4)
mm = smooth(df_diff.mean(axis=1).values)  # over models with data in each year
ax_mm.plot(df_diff.index, mm, color=c_diff, lw=1.2)
ax_mm.axhline(0, ls=':', color='k', lw=0.5)
ax_mm.set_xlim(1850, 2100)
ax_mm.set_title(f'({string.ascii_lowercase[n]}) All models', fontsize=7)
ax_mm.tick_params(labelbottom=True)
if n % ncols == 0:
    ax_mm.set_ylabel('W m$^{-2}$')
handles = [
    pl.Line2D([], [], color=c_diff, lw=1.0, label='Model mean, this study $-$ RFMIP'),
    pl.Line2D([], [], color='0.6', lw=0.4, label=f'Each model, {SMOOTH}-yr mean'),
    pl.Rectangle((0, 0), 1, 1, color='0.85', label=f'Baseline {b0}-{b1}'),
]
ax_mm.legend(handles=handles, loc='best', frameon=False, fontsize=5)
for a in ax[n + 1:]:
    a.set_visible(False)
fig.tight_layout()
pl.savefig(plot_path('rfmip-histall-comparison-difference.png'))
pl.savefig(plot_path('rfmip-histall-comparison-difference.pdf'))

# %%
