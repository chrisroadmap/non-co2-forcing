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

from scenario_sets import CMIP7_SCENARIO_SETS, SCENARIO_SETS

# %%
pl.style.use('../defaults.mplstyle')

# %%
with open('../output/results_scenarios.pickle', 'rb') as handle:
    data = pickle.load(handle)

# %%
# delete problematic scenarios
del data['E3SM-1-0']['historical']['r1i1p1f1']
del data['E3SM-1-0']['historical']['r4i1p1f1']
del data['EC-Earth3-Veg']['historical']['r10i1p1f1']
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

# %%
# the main scenarios, and a copy with all of them (scenario_sets.py)
for suffix, scenarios in SCENARIO_SETS.items():
    fig, ax = pl.subplots(7, 7, figsize=(18/2.54, 22/2.54))

    for idx, model in enumerate(sorted(data)):
        ax[idx//7, idx%7].set_title(model, fontsize=7)
        df_hist = pd.concat([pd.Series(data[model]['historical'][run]['forcing_nonco2'][:165], name=run, index=np.arange(1850,2015)) for run in data[model]['historical']], axis=1)
        if model=='CanESM5':
            label = fullnames['historical']
        else:
            label = None
        ax[idx//7, idx%7].fill_between(
            np.arange(1850, 2015),
            np.min(df_hist, axis=1),
            np.max(df_hist, axis=1),
            color=colors['historical'],
            alpha=0.15,
            lw=0,
        )
        ax[idx//7, idx%7].plot(
            np.arange(1850, 2015),
            np.mean(df_hist, axis=1),
            color=colors['historical'],
            lw=0.5,
            label=label
        )

        for scenario in scenarios:
            if scenario not in data[model]:
                continue
            if model=='CanESM5':
                label = fullnames[scenario]
            else:
                label = None
            df_future = pd.concat([pd.Series(data[model][scenario][run]['forcing_nonco2'], name=run, index=np.arange(1850,len(data[model][scenario][run]['forcing_nonco2'])+1850)) for run in data[model][scenario]], axis=1)
            ax[idx//7, idx%7].fill_between(
                np.arange(2014, 1850+len(df_future)),
                np.min(df_future, axis=1)[164:],
                np.max(df_future, axis=1)[164:],
                color=colors[scenario],
                alpha=0.15,
                lw=0,
            )
            ax[idx//7, idx%7].plot(
                np.arange(2014, 1850+len(df_future)),
                np.mean(df_future, axis=1)[164:],
                color=colors[scenario],
                lw=0.5,
                label=label
            )
        ax[idx//7, idx%7].set_ylim(-3, 3)
        ax[idx//7, idx%7].set_xlim(1850, 2100)


        if idx%7==0:
            ax[idx//7, idx%7].set_ylabel('W m$^{-2}$')
    #     ax[idx//7, idx%7].set_xlim(0, 150)
    #     ax[idx//7, idx%7].set_ylim(0, 8)
        ax[idx//7, idx%7].set_xticks([1850, 1975, 2100])
        xTick_objects = ax[idx//7, idx%7].xaxis.get_major_ticks()
        xTick_objects[0].label1.set_horizontalalignment('left')
        xTick_objects[-1].label1.set_horizontalalignment('right')
        ax[idx//7, idx%7].xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))

    ax[6, 3].axis('off')
    ax[6, 4].axis('off')
    ax[6, 5].axis('off')
    ax[6, 6].axis('off')

    l = {}
    for scenario in ['historical'] + scenarios:
        l[scenario] = ax[6, 3].plot(0, 0, color=colors[scenario], lw=0.5, label=label)

    ax[6, 3].legend([val[0] for val in l.values()], [fullnames[key] for key in l.keys()], loc='upper left', frameon=False)

    fig.tight_layout()
    pl.savefig(f'../plots/non-co2-timeseries{suffix}.png')
    pl.savefig(f'../plots/non-co2-timeseries{suffix}.pdf')

# %% [markdown]
# ## CMIP7
#
# Non-CO2 forcing in each CMIP7 model: the historical runs (1850-2021) and the scenario runs
# (`scen7-vl`, `scen7-m`, `scen7-h`, 2022-2100; `-all-ssps` copies add `scen7-hl`), emissions-driven (`esm`) where those have CO2 and
# concentration-driven otherwise (`cmip7_tracks.py`). Line: mean over runs; shading: range over runs. Each
# scenario is drawn from 2021, the last historical year, so that it joins the historical line.

# %%
from cmip7_tracks import select_tracks
from palette import SCEN_COLOR

with open('../output/results_scenarios_cmip7.pickle', 'rb') as handle:
    data_cmip7, tracks_cmip7 = select_tracks(pickle.load(handle))

colors_cmip7 = {
    'historical': '#000000',
    'scen7-vl': SCEN_COLOR['vl'],
    'scen7-hl': SCEN_COLOR['hl'],
    'scen7-m': SCEN_COLOR['m'],
    'scen7-h': SCEN_COLOR['h'],
}
fullnames_cmip7 = {
    'historical': 'Historical',
    'scen7-vl': 'Very low (VL)',
    'scen7-hl': 'High-to-low (HL)',
    'scen7-m': 'Medium (M)',
    'scen7-h': 'High (H)',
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
        a.fill_between(df_hist.index, df_hist.min(axis=1), df_hist.max(axis=1),
                       color=colors_cmip7['historical'], alpha=0.15, lw=0)
        a.plot(df_hist.index, df_hist.mean(axis=1), color=colors_cmip7['historical'], lw=0.5)

        for scenario in scenarios:
            if len(data_cmip7[model].get(scenario, {})) == 0:
                continue
            df_future = forcing_frame(data_cmip7[model][scenario])
            future = df_future.loc[1850 + LAST_HIST_INDEX:]
            a.fill_between(future.index, future.min(axis=1), future.max(axis=1),
                           color=colors_cmip7[scenario], alpha=0.15, lw=0)
            a.plot(future.index, future.mean(axis=1), color=colors_cmip7[scenario], lw=0.5)
        a.set_ylim(-3, 3)
        a.set_xlim(1850, 2100)
        if idx % ncols == 0:
            a.set_ylabel('W m$^{-2}$')
        a.set_xticks([1850, 1975, 2100])
        ticks = a.xaxis.get_major_ticks()
        ticks[0].label1.set_horizontalalignment('left')
        ticks[-1].label1.set_horizontalalignment('right')
        a.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))

    # the first unused panel holds the legend; the rest are hidden
    legend_ax = ax[len(models_cmip7)]
    legend_ax.axis('off')
    handles = [legend_ax.plot(0, 0, color=colors_cmip7[key], lw=1)[0] for key in ['historical'] + scenarios]
    legend_ax.legend(handles, [fullnames_cmip7[key] for key in ['historical'] + scenarios], loc='upper left', frameon=False)
    for a in ax[len(models_cmip7) + 1:]:
        a.axis('off')

    fig.tight_layout()
    pl.savefig(f'../plots/non-co2-timeseries-cmip7{suffix}.png')
    pl.savefig(f'../plots/non-co2-timeseries-cmip7{suffix}.pdf')
