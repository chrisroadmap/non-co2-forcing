# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Total and non-CO2 forcing: multi-model mean and range
#
# Historical (1850-2014, black) and SSP scenarios (2015-2100, SSP colours).
# For each model, runs are first averaged to a single model-mean series. The plotted line is
# the mean over models and the plume is the range (min to max) across model means.

# %%
import pickle

import os
import string

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

# %%
SAVE_CSV = True  # write the 2014 and 2100 multi-model summary table to ../output/tables/

# %%
pl.style.use('../defaults.mplstyle')

# %%
with open('../output/results_scenarios.pickle', 'rb') as handle:
    data = pickle.load(handle)

# %%
# same exclusions as script 11 (guarded in case they have already been dropped upstream)
for model, scenario, run in [
    ('E3SM-1-0', 'historical', 'r1i1p1f1'),
    ('E3SM-1-0', 'historical', 'r4i1p1f1'),
    ('EC-Earth3-Veg', 'historical', 'r10i1p1f1'),
]:
    data.get(model, {}).get(scenario, {}).pop(run, None)
for model in ['MPI-ESM-1-2-HAM', 'BCC-ESM1']:
    data.get(model, {}).pop('ssp370', None)

# %%
scenarios = ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']

colors = {
    'historical': '#000000',
    'ssp119'    : '#00a9cf',
    'ssp126'    : '#003466',
    'ssp245'    : '#f69320',
    'ssp370'    : '#df0000',
    'ssp585'    : '#980002',
}

fullnames = {
    'historical': 'Historical',
    'ssp119'    : 'SSP1-1.9',
    'ssp126'    : 'SSP1-2.6',
    'ssp245'    : 'SSP2-4.5',
    'ssp370'    : 'SSP3-7.0',
    'ssp585'    : 'SSP5-8.5',
}

titles = {
    'forcing_fitted': 'Total effective radiative forcing',
    'forcing_co2'   : 'CO$_2$ effective radiative forcing',
    'forcing_nonco2': 'Non-CO$_2$ effective radiative forcing',
}

# first and last index (inclusive of start, exclusive of end) into the 1850-2100 series
hist_slice = slice(0, 165)       # 1850-2014
scen_slice = slice(165, 251)     # 2015-2100
hist_years = np.arange(1850, 2015)
scen_years = np.arange(2015, 2101)


# %%
def model_means(scenario, variable, sl, n_years):
    """One mean series per model (averaged over runs). Runs that do not cover the full period are skipped."""
    series = {}
    for model in data:
        if scenario not in data[model]:
            continue
        runs = [
            data[model][scenario][run][variable][sl]
            for run in data[model][scenario]
            if len(data[model][scenario][run][variable][sl]) == n_years
        ]
        if len(runs) > 0:
            series[model] = np.mean(runs, axis=0)
    return series


def summarise(series):
    arr = np.array(list(series.values()))
    return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0)


# %%
def plot_forcing(variables, filename, figsize, share_y=()):
    """share_y: indices of panels that are given a common y-axis range.

    Each panel has a narrow, frameless axis to its right (sharing the y-axis) showing the 2100
    multi-model mean (marker) and range across model means (bar) for each scenario."""
    n = len(variables)
    fig = pl.figure(figsize=figsize)
    outer = fig.add_gridspec(1, n)
    ax, ax_bar = [], []
    for i in range(n):
        inner = outer[i].subgridspec(1, 2, width_ratios=[1, 0.16], wspace=0.04)
        a = fig.add_subplot(inner[0])
        ax.append(a)
        ax_bar.append(fig.add_subplot(inner[1], sharey=a))

    for iax, variable in enumerate(variables):
        # historical
        hist = model_means('historical', variable, hist_slice, len(hist_years))
        mean, lo, hi = summarise(hist)
        ax[iax].fill_between(hist_years, lo, hi, color=colors['historical'], alpha=0.15, lw=0)
        ax[iax].plot(hist_years, mean, color=colors['historical'], lw=1, label=f"{fullnames['historical']} ({len(hist)})")

        # scenarios
        for iscen, scenario in enumerate(scenarios):
            scen = model_means(scenario, variable, scen_slice, len(scen_years))
            mean, lo, hi = summarise(scen)
            ax[iax].fill_between(scen_years, lo, hi, color=colors[scenario], alpha=0.15, lw=0)
            ax[iax].plot(scen_years, mean, color=colors[scenario], lw=1, label=f"{fullnames[scenario]} ({len(scen)})")

            # end-of-century (2100) multi-model mean and range
            ax_bar[iax].plot([iscen, iscen], [lo[-1], hi[-1]], color=colors[scenario], lw=2, solid_capstyle='butt')
            ax_bar[iax].plot(iscen, mean[-1], marker='o', ms=3, mfc='w', mec=colors[scenario], mew=1)

        ax[iax].set_xlim(1850, 2100)
        ax[iax].set_title(f'({string.ascii_lowercase[iax]}) {titles[variable]}')
        ax[iax].axhline(0, ls=':', color='k', lw=0.5)

        ax_bar[iax].set_xlim(-0.8, len(scenarios) - 0.2)
        ax_bar[iax].axhline(0, ls=':', color='k', lw=0.5)
        ax_bar[iax].set_frame_on(False)
        ax_bar[iax].set_xticks([])
        ax_bar[iax].tick_params(which='both', left=False, right=False, top=False, bottom=False,
                                labelleft=False, labelright=False, labelbottom=False)

    if len(share_y) > 1:
        lims = np.array([ax[i].get_ylim() for i in share_y])
        for i in share_y:
            ax[i].set_ylim(lims[:, 0].min(), lims[:, 1].max())

    ax[0].set_ylabel('W m$^{-2}$')
    ax[0].legend(loc='upper left', frameon=False, title='(number of models)', title_fontsize=6, fontsize=6)
    fig.tight_layout()
    pl.savefig(f'../plots/{filename}.png')
    pl.savefig(f'../plots/{filename}.pdf')


# %%
plot_forcing(['forcing_fitted', 'forcing_nonco2'], 'forcing-timeseries', (18/2.54, 8/2.54))

# %%
plot_forcing(['forcing_fitted', 'forcing_co2', 'forcing_nonco2'], 'forcing-timeseries-with-co2', (18/2.54, 7/2.54), share_y=(0, 1))

# %%
# multi-model mean and range (min-max across model means) in 2014 (historical) and 2100 (scenarios)
rows = []
for variable in titles:
    hist = model_means('historical', variable, hist_slice, len(hist_years))
    mean, lo, hi = summarise(hist)
    rows.append((variable, 'historical', 2014, len(hist), mean[-1], lo[-1], hi[-1]))
    for scenario in scenarios:
        scen = model_means(scenario, variable, scen_slice, len(scen_years))
        mean, lo, hi = summarise(scen)
        rows.append((variable, scenario, 2100, len(scen), mean[-1], lo[-1], hi[-1]))

df_summary = pd.DataFrame(rows, columns=['variable', 'scenario', 'year', 'n_models', 'mean', 'min', 'max'])
df_summary['variable'] = df_summary['variable'].map({
    'forcing_fitted': 'total', 'forcing_co2': 'co2', 'forcing_nonco2': 'non-co2'
})
df_summary

# %%
if SAVE_CSV:
    os.makedirs('../output/tables', exist_ok=True)
    df_summary.round(3).to_csv('../output/tables/forcing_2014_2100_multimodel.csv', index=False)

# %%
