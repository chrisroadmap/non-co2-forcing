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

# %%
import pickle

import matplotlib
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from common.paths import plot_path
from common.scenario_sets import CMIP7_BRANCH_YEAR, CMIP7_SCENARIO_SETS, FILLED, PICKLE_SUFFIX, SCENARIO_SETS

# %%
pl.style.use('../defaults.mplstyle')

# %%
with open(f'../output/results_scenarios{PICKLE_SUFFIX}.pickle', 'rb') as handle:
    data = pickle.load(handle)

# %%
# delete problematic scenarios
data['E3SM-1-0']['historical'].pop('r1i1p1f1', None)
data['E3SM-1-0']['historical'].pop('r4i1p1f1', None)
data['EC-Earth3-Veg']['historical'].pop('r10i1p1f1', None)
if not FILLED:  # filled: replaced by script 22
    del data['MPI-ESM-1-2-HAM']['ssp370']
    del data['BCC-ESM1']['ssp370']

# %%
colors = {
    'historical': '#000000',
    'ssp119'    : '#00a9cf',
    'ssp126'    : '#003466',
    'ssp245'    : '#f69320',
    'ssp370'    : '#df0000',
    'ssp585'    : '#980002',
    'ssp434'    : '#2274ae',
    'ssp460'    : '#b0724e',
    'ssp534-over': '#92397a',
}

# %%
for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
    for run in data['CanESM5'][scenario]:
        pl.plot(data['CanESM5'][scenario][run]['temperature_fitted'], color=colors[scenario], ls='--', alpha=1)
        pl.plot(data['CanESM5'][scenario][run]['temperature_truth'], color=colors[scenario], ls='-', alpha=1)

# %%
df_can = pd.DataFrame(index=np.arange(1850,2101))
#for run in data['CanESM5'][scenario]:
df_can = pd.concat([pd.Series(data['CanESM5'][scenario][run]['forcing_nonco2'], name=run, index=np.arange(1850,2101)) for run in data['CanESM5'][scenario]], axis=1)

# %%
np.min(df_can, axis=1)

# %%
df_can = pd.concat([pd.Series(data['CanESM5']['historical'][run]['forcing_nonco2'], name=run, index=np.arange(1850,2015)) for run in data['CanESM5']['historical']], axis=1)
pl.fill_between(
    np.arange(1850, 2015),
    np.min(df_can, axis=1),
    np.max(df_can, axis=1),
    color=colors['historical'],
    alpha=0.15,
    lw=0,
)
pl.plot(
    np.arange(1850, 2015),
    np.mean(df_can, axis=1),
    color=colors['historical'],
)

for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
    df_can = pd.concat([pd.Series(data['CanESM5'][scenario][run]['forcing_nonco2'], name=run, index=np.arange(1850,2101)) for run in data['CanESM5'][scenario]], axis=1)
    pl.fill_between(
        np.arange(2014, 2101),
        np.min(df_can, axis=1)[164:],
        np.max(df_can, axis=1)[164:],
        color=colors[scenario],
        alpha=0.15,
        lw=0,
    )
    pl.plot(
        np.arange(2014, 2101),
        np.mean(df_can, axis=1)[164:],
        color=colors[scenario],
    )
pl.ylim(-2.5, 2.5)
pl.xlim(1850, 2100)

# %%
sorted(data)

# %%
fullnames = {
    'historical': 'Historical',
    'ssp119'    : 'SSP1-1.9',
    'ssp126'    : 'SSP1-2.6',
    'ssp245'    : 'SSP2-4.5',
    'ssp370'    : 'SSP3-7.0',
    'ssp585'    : 'SSP5-8.5',
    'ssp434'    : 'SSP4-3.4',
    'ssp460'    : 'SSP4-6.0',
    'ssp534-over': 'SSP5-3.4-OS',
}

# %% [markdown]
# The CMIP6 and CMIP7 panels are drawn by the same function, so that they look alike. With 43 models the CMIP6
# panels are small, so their scenarios are smoothed with an 11-year centred running mean (the window shortens at
# 2015 and 2100). Each run is smoothed before taking the mean and range. History is never smoothed, to keep the
# volcanic eruptions.

# %%
LINE_WIDTH = 0.5
SHADE_ALPHA = 0.15
LEGEND_LINE_WIDTH = 1
FRAME_WIDTH = 0.4        # axes and major ticks: thinner than the data lines
MINOR_TICK_WIDTH = 0.3
CMIP6_SMOOTHING = 11  # years, scenarios only


def smooth_runs(df, window):
    """Centred running mean of each run (column), leaving years without data empty."""
    return df.rolling(window, center=True, min_periods=window // 2 + 1).mean().where(df.notna())


# filled results only (script 22): line style of a scenario that the model did not run itself
FILL_STYLES = {'transferred': (0, (4, 1.5)), 'emulated': (0, (1, 1))}


def fill_style(runs):
    """Line style of a scenario's runs: solid for the model's own, including runs extended by a year or two."""
    return FILL_STYLES.get(next(iter(runs.values())).get('source'), '-')


def fill_legend(a, data, scenarios):
    """Handles and labels for the line styles of the filled series present (none if the results are not filled)."""
    if not FILLED:
        return [], []
    sources = {run.get('source') for model in data for s in scenarios for run in data[model].get(s, {}).values()}
    styles = {'model run': '-', **{name: ls for name, ls in FILL_STYLES.items() if name in sources}}
    handles = [a.plot(0, 0, color='0.4', lw=LEGEND_LINE_WIDTH, ls=ls)[0] for ls in styles.values()]
    return handles, list(styles)


def plot_runs(a, df, color, label=None, start=None, ls='-'):
    """Mean (line) and range (shading) over runs. `start`: (year, value) that the line and shading join from."""
    mean, low, high = df.mean(axis=1), df.min(axis=1), df.max(axis=1)
    if start is not None:
        year, value = start
        mean, low, high = (pd.concat([pd.Series({year: value}), x]) for x in (mean, low, high))
    a.fill_between(mean.index, low, high, color=color, alpha=SHADE_ALPHA, lw=0)
    a.plot(mean.index, mean, color=color, lw=LINE_WIDTH, label=label, ls=ls)


def format_panel(a, xticklabels=('1850', '1975', '2100')):
    a.set_ylim(-3, 3.5 if FILLED else 3)  # CMCC-CM2-SR5's emulated ssp434 passes 3
    a.set_xlim(1850, 2100)
    a.set_xticks([1850, 1975, 2100], xticklabels)
    ticks = a.xaxis.get_major_ticks()
    ticks[0].label1.set_horizontalalignment('left')
    ticks[-1].label1.set_horizontalalignment('right')
    a.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))
    a.tick_params(which='major', width=FRAME_WIDTH)
    a.tick_params(which='minor', width=MINOR_TICK_WIDTH)
    for spine in a.spines.values():
        spine.set_linewidth(FRAME_WIDTH)


def legend_labels(data, keys, names):
    """Each scenario's name with the number of models that have runs of it."""
    return [f'{names[key]} ({sum(1 for model in data if data[model].get(key))})' for key in keys]


# %%
# the main scenarios, and a copy with all of them (scenario_sets.py)
for suffix, scenarios in SCENARIO_SETS.items():
    fig, ax = pl.subplots(7, 7, figsize=(18/2.54, 22/2.54))

    for idx, model in enumerate(sorted(data)):
        panel = ax[idx//7, idx%7]
        panel.set_title(model, fontsize=6)
        df_hist = pd.concat([pd.Series(data[model]['historical'][run]['forcing_nonco2'][:165], name=run, index=np.arange(1850,2015)) for run in data[model]['historical']], axis=1)
        plot_runs(panel, df_hist, colors['historical'])

        for scenario in scenarios:
            if scenario not in data[model]:
                continue
            df_future = pd.concat([pd.Series(data[model][scenario][run]['forcing_nonco2'], name=run, index=np.arange(1850,len(data[model][scenario][run]['forcing_nonco2'])+1850)) for run in data[model][scenario]], axis=1)
            plot_runs(panel, smooth_runs(df_future.loc[2015:2100], CMIP6_SMOOTHING), colors[scenario],
                      start=(2014, df_hist.loc[2014].mean()), ls=fill_style(data[model][scenario]))
        format_panel(panel, xticklabels=('1850', '', '2100'))  # no room for the middle label

        if idx%7==0:
            panel.set_ylabel('W m$^{-2}$')

    ax[6, 3].axis('off')
    ax[6, 4].axis('off')
    ax[6, 5].axis('off')
    ax[6, 6].axis('off')

    handles = [ax[6, 3].plot(0, 0, color=colors[key], lw=LEGEND_LINE_WIDTH)[0] for key in ['historical'] + scenarios]
    style_handles, style_labels = fill_legend(ax[6, 3], data, scenarios)
    legend = ax[6, 3].legend(handles + style_handles,
                             legend_labels(data, ['historical'] + scenarios, fullnames) + style_labels, loc='upper left',
                             frameon=False, ncols=3 if FILLED else 2, title=f'(number of models)\nScenarios: {CMIP6_SMOOTHING}-year running mean', alignment='left')
    legend.set_in_layout(False)  # it spreads over the empty panels; counting it would squash every column

    fig.tight_layout()
    pl.savefig(plot_path(f'non-co2-timeseries{suffix}.png'))
    pl.savefig(plot_path(f'non-co2-timeseries{suffix}.pdf'))

# %% [markdown]
# ## CMIP7
#
# Non-CO2 forcing in each CMIP7 model: the historical runs (1850-2021) and the scenario runs
# (`scen7-vl`, `scen7-m`, `scen7-h`, 2022-2100; `-all-ssps` copies add `scen7-hl` and the PolMIP `vl-cf`, from 2016, and `SSP2-com-CMIP7`), emissions-driven (`esm`) where those have CO2 and
# concentration-driven otherwise (`cmip7_tracks.py`). Line: mean over runs; shading: range over runs. Each
# scenario is drawn from 2021, the last historical year, so that it joins the historical line.

# %%
from common.cmip7_tracks import select_tracks
from common.palette import SCEN_COLOR

with open(f'../output/results_scenarios_cmip7{PICKLE_SUFFIX}.pickle', 'rb') as handle:
    data_cmip7, tracks_cmip7 = select_tracks(pickle.load(handle))

colors_cmip7 = {
    'historical': '#000000',
    'scen7-vl': SCEN_COLOR['vl'],
    'scen7-hl': SCEN_COLOR['hl'],
    'scen7-m': SCEN_COLOR['m'],
    'scen7-h': SCEN_COLOR['h'],
    'vl-cf': SCEN_COLOR['vl-cf'],
    'SSP2-com-CMIP7': SCEN_COLOR['ssp2-com'],
}
fullnames_cmip7 = {
    'historical': 'Historical',
    'scen7-vl': 'Very low (VL)',
    'scen7-hl': 'High-to-low (HL)',
    'scen7-m': 'Medium (M)',
    'scen7-h': 'High (H)',
    'vl-cf': 'VL counterfactual (VL-CF)',
    'SSP2-com-CMIP7': 'SSP2-com',
}
N_HIST_CMIP7 = 172  # 1850-2021
LAST_HIST_INDEX = N_HIST_CMIP7 - 1


def forcing_frame(runs, length=None):
    """Non-CO2 forcing of the runs as columns, indexed from 1850."""
    return pd.concat(
        [pd.Series(run['forcing_nonco2'][:length], name=name,
                   index=np.arange(1850, 1850 + len(run['forcing_nonco2'][:length])))
         for name, run in runs.items()],
        axis=1,
    )


# %%
for suffix, scenarios in CMIP7_SCENARIO_SETS.items():
    models_cmip7 = sorted(m for m in data_cmip7 if 'historical' in data_cmip7[m])
    ncols = 3
    nrows = int(np.ceil((len(models_cmip7) + 1) / ncols))  # one extra panel for the legend
    fig, ax = pl.subplots(nrows, ncols, figsize=(18/2.54, 5.5 * nrows / 2.54), squeeze=False)
    ax = ax.ravel()

    for idx, model in enumerate(models_cmip7):
        a = ax[idx]
        a.set_title(f'{model} (esm)' if tracks_cmip7[model] == 'esm' else model, fontsize=7)
        df_hist = forcing_frame(data_cmip7[model]['historical'], N_HIST_CMIP7)
        plot_runs(a, df_hist, colors_cmip7['historical'])

        for scenario in scenarios:
            if len(data_cmip7[model].get(scenario, {})) == 0:
                continue
            df_future = forcing_frame(data_cmip7[model][scenario])
            plot_runs(a, df_future.loc[CMIP7_BRANCH_YEAR.get(scenario, 1850 + N_HIST_CMIP7) - 1:], colors_cmip7[scenario],
                      ls=fill_style(data_cmip7[model][scenario]))
        format_panel(a)
        if idx % ncols == 0:
            a.set_ylabel('W m$^{-2}$')

    # the first unused panel holds the legend; the rest are hidden
    legend_ax = ax[len(models_cmip7)]
    legend_ax.axis('off')
    handles = [legend_ax.plot(0, 0, color=colors_cmip7[key], lw=LEGEND_LINE_WIDTH)[0] for key in ['historical'] + scenarios]
    style_handles, style_labels = fill_legend(legend_ax, data_cmip7, scenarios)
    legend_ax.legend(handles + style_handles,
                     legend_labels(data_cmip7, ['historical'] + scenarios, fullnames_cmip7) + style_labels, loc='upper left',
                     frameon=False, title='(number of models)', alignment='left')
    for a in ax[len(models_cmip7) + 1:]:
        a.axis('off')

    fig.tight_layout()
    pl.savefig(plot_path(f'non-co2-timeseries-cmip7{suffix}.png'))
    pl.savefig(plot_path(f'non-co2-timeseries-cmip7{suffix}.pdf'))
