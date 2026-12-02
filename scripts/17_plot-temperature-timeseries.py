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
# # Temperature from CO2 and non-CO2 forcing: multi-model mean and range
#
# Temperature counterpart of panels (b) and (c) of script 13's three-panel figure.
# Reads the output of script 16. Historical (1850-2014, black) and SSP scenarios
# (2015-2100, SSP colours). Runs are averaged to one series per model, expressed relative
# to the model's own 1850-1900 mean; the line is the mean over models and the plume is
# the range (min to max) across model means.

# %%
import pickle
import string

import matplotlib.pyplot as pl
import numpy as np

# %%
pl.style.use('../defaults.mplstyle')

# %%
with open('../output/results_temperature_attribution.pickle', 'rb') as handle:
    data = pickle.load(handle)

# %%
# same exclusions as script 13 (guarded in case they have already been dropped upstream)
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
    'temperature_total' : 'Total warming',
    'temperature_co2'   : 'Warming from CO$_2$ forcing',
    'temperature_nonco2': 'Warming from non-CO$_2$ forcing',
}

hist_slice = slice(0, 165)       # 1850-2014
scen_slice = slice(165, 251)     # 2015-2100
hist_years = np.arange(1850, 2015)
scen_years = np.arange(2015, 2101)
baseline = slice(0, 51)          # 1850-1900


# %%
def get_series(run_data, variable):
    if variable == 'temperature_total':
        return run_data['temperature_co2'] + run_data['temperature_nonco2']
    return run_data[variable]


def model_means(scenario, variable, sl, n_years):
    """One mean series per model (averaged over runs), relative to 1850-1900.

    Runs that do not cover the full period are skipped.
    """
    series = {}
    for model in data:
        if scenario not in data[model]:
            continue
        runs = [
            get_series(data[model][scenario][run], variable)
            for run in data[model][scenario]
            if len(get_series(data[model][scenario][run], variable)[sl]) == n_years
        ]
        if len(runs) > 0:
            # every series, scenarios included, starts in 1850 so the baseline is the same slice
            n_common = min(len(r) for r in runs)
            full = np.mean([r[:n_common] for r in runs], axis=0)
            series[model] = (full - full[baseline].mean())[sl]
    return series


def summarise(series):
    arr = np.array(list(series.values()))
    return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0)


# %%
def plot_temperature(variables, filename, figsize, share_y=()):
    """share_y: indices of panels that are given a common y-axis range.

    Each panel has a narrow axis to its right (sharing the y-axis) showing the 2100 multi-model
    mean (marker) and range across model means (bar) for each scenario.
    """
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
        hist = model_means('historical', variable, hist_slice, len(hist_years))
        mean, lo, hi = summarise(hist)
        ax[iax].fill_between(hist_years, lo, hi, color=colors['historical'], alpha=0.15, lw=0)
        ax[iax].plot(hist_years, mean, color=colors['historical'], lw=1, label=f"{fullnames['historical']} ({len(hist)})")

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
        ax_bar[iax].set_xticks([])
        ax_bar[iax].tick_params(which='both', left=False, right=False, top=False, bottom=False,
                                labelleft=False, labelright=False, labelbottom=False)
        ax_bar[iax].set_frame_on(False)

    if len(share_y) > 1:
        lims = np.array([ax[i].get_ylim() for i in share_y])
        for i in share_y:
            ax[i].set_ylim(lims[:, 0].min(), lims[:, 1].max())

    ax[0].set_ylabel('K relative to 1850-1900')
    ax[0].legend(loc='upper left', frameon=False, title='(number of models)', title_fontsize=6, fontsize=6)
    fig.tight_layout()
    pl.savefig(f'../plots/{filename}.png')
    pl.savefig(f'../plots/{filename}.pdf')


# %%
plot_temperature(['temperature_co2', 'temperature_nonco2'], 'temperature-timeseries', (18/2.54, 8/2.54))

# %%

# %%
plot_temperature(
    ['temperature_total', 'temperature_co2', 'temperature_nonco2'],
    'temperature-timeseries-with-co2', (18/2.54, 7/2.54), share_y=(0, 1),
)

# %%
