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
# # Total and non-CO2 forcing: multi-model mean and range
#
# CMIP6: historical (1850-2014, black) and SSP scenarios (2015-2100, SSP colours).
# CMIP7: historical (1850-2021, black) and the scenarios `scen7-vl`, `scen7-m` and `scen7-h` (2022-2100, palette
# colours). Each CMIP7 model uses its emissions-driven `esm-*` runs where they have CO2 and its
# concentration-driven runs otherwise (`cmip7_tracks.py`). CMIP7 outputs have a `-cmip7` suffix.
# For each model, runs are first averaged to a single model-mean series. The plotted line is
# the mean over models and the plume is the range (min to max) across model means.

# %%
import pickle

import os
import string

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from cmip7_tracks import select_tracks
from palette import SCEN_COLOR

# %%
SAVE_CSV = True  # write the end-of-history and 2100 multi-model summary tables to ../output/tables/

# %%
pl.style.use('../defaults.mplstyle')

# %%
titles = {
    'forcing_fitted': 'Total effective radiative forcing',
    'forcing_co2'   : 'CO$_2$ effective radiative forcing',
    'forcing_nonco2': 'Non-CO$_2$ effective radiative forcing',
}

# first and last index (inclusive of start, exclusive of end) into the 1850-2100 series
eras = {
    'CMIP6': {
        'pickle': '../output/results_scenarios.pickle',
        'suffix': '',
        'scenarios': ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585'],
        'colors': {
            'historical': '#000000',
            'ssp119'    : '#00a9cf',
            'ssp126'    : '#003466',
            'ssp245'    : '#f69320',
            'ssp370'    : '#df0000',
            'ssp585'    : '#980002',
        },
        'fullnames': {
            'historical': 'Historical',
            'ssp119'    : 'SSP1-1.9',
            'ssp126'    : 'SSP1-2.6',
            'ssp245'    : 'SSP2-4.5',
            'ssp370'    : 'SSP3-7.0',
            'ssp585'    : 'SSP5-8.5',
        },
        'hist_slice': slice(0, 165),       # 1850-2014
        'scen_slice': slice(165, 251),     # 2015-2100
        'hist_years': np.arange(1850, 2015),
        'scen_years': np.arange(2015, 2101),
        'table': 'forcing_2014_2100_multimodel',
    },
    'CMIP7': {
        'pickle': '../output/results_scenarios_cmip7.pickle',
        'suffix': '-cmip7',
        'scenarios': ['scen7-vl', 'scen7-m', 'scen7-h'],
        'colors': {
            'historical': '#000000',
            'scen7-vl': SCEN_COLOR['vl'],
            'scen7-m': SCEN_COLOR['m'],
            'scen7-h': SCEN_COLOR['h'],
        },
        'fullnames': {
            'historical': 'Historical',
            'scen7-vl': 'Very low (VL)',
            'scen7-m': 'Medium (M)',
            'scen7-h': 'High (H)',
        },
        'hist_slice': slice(0, 172),       # 1850-2021
        'scen_slice': slice(172, 251),     # 2022-2100
        'hist_years': np.arange(1850, 2022),
        'scen_years': np.arange(2022, 2101),
        'table': 'forcing_2021_2100_multimodel_cmip7',
    },
}


def load(era):
    with open(eras[era]['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    if era == 'CMIP7':
        data, tracks = select_tracks(data)
        print('CMIP7 models using esm-* runs: ' + ', '.join(m for m, track in tracks.items() if track == 'esm'))
    if era == 'CMIP6':
        # same exclusions as script 17 (guarded in case they have already been dropped upstream)
        for model, scenario, run in [
            ('E3SM-1-0', 'historical', 'r1i1p1f1'),
            ('E3SM-1-0', 'historical', 'r4i1p1f1'),
            ('EC-Earth3-Veg', 'historical', 'r10i1p1f1'),
        ]:
            data.get(model, {}).get(scenario, {}).pop(run, None)
        for model in ['MPI-ESM-1-2-HAM', 'BCC-ESM1']:
            data.get(model, {}).pop('ssp370', None)
    return data


# %%
def model_means(data, scenario, variable, sl, n_years):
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
def plot_forcing(data, cfg, variables, filename, figsize, share_y=()):
    """share_y: indices of panels that are given a common y-axis range.

    Each panel has a narrow, frameless axis to its right (sharing the y-axis) showing the 2100
    multi-model mean (marker) and range across model means (bar) for each scenario."""
    scenarios, colors, fullnames = cfg['scenarios'], cfg['colors'], cfg['fullnames']
    hist_years, scen_years = cfg['hist_years'], cfg['scen_years']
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
        hist = model_means(data, 'historical', variable, cfg['hist_slice'], len(hist_years))
        mean, lo, hi = summarise(hist)
        ax[iax].fill_between(hist_years, lo, hi, color=colors['historical'], alpha=0.15, lw=0)
        ax[iax].plot(hist_years, mean, color=colors['historical'], lw=1, label=f"{fullnames['historical']} ({len(hist)})")

        # scenarios
        for iscen, scenario in enumerate(scenarios):
            scen = model_means(data, scenario, variable, cfg['scen_slice'], len(scen_years))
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


def summary_table(data, cfg):
    """Multi-model mean and range (min-max across model means) at the end of the historical period and in 2100."""
    rows = []
    for variable in titles:
        hist = model_means(data, 'historical', variable, cfg['hist_slice'], len(cfg['hist_years']))
        mean, lo, hi = summarise(hist)
        rows.append((variable, 'historical', cfg['hist_years'][-1], len(hist), mean[-1], lo[-1], hi[-1]))
        for scenario in cfg['scenarios']:
            scen = model_means(data, scenario, variable, cfg['scen_slice'], len(cfg['scen_years']))
            mean, lo, hi = summarise(scen)
            rows.append((variable, scenario, 2100, len(scen), mean[-1], lo[-1], hi[-1]))

    df_summary = pd.DataFrame(rows, columns=['variable', 'scenario', 'year', 'n_models', 'mean', 'min', 'max'])
    df_summary['variable'] = df_summary['variable'].map({
        'forcing_fitted': 'total', 'forcing_co2': 'co2', 'forcing_nonco2': 'non-co2'
    })
    return df_summary


def make_outputs(era):
    cfg = eras[era]
    data = load(era)
    plot_forcing(data, cfg, ['forcing_fitted', 'forcing_nonco2'], f"forcing-timeseries{cfg['suffix']}", (18/2.54, 8/2.54))
    plot_forcing(data, cfg, ['forcing_fitted', 'forcing_co2', 'forcing_nonco2'],
                 f"forcing-timeseries-with-co2{cfg['suffix']}", (18/2.54, 7/2.54), share_y=(0, 1))
    df_summary = summary_table(data, cfg)
    if SAVE_CSV:
        os.makedirs('../output/tables', exist_ok=True)
        df_summary.round(3).to_csv(f"../output/tables/{cfg['table']}.csv", index=False)
    return df_summary


# %%
df_summary_cmip6 = make_outputs('CMIP6')
df_summary_cmip6

# %%
df_summary_cmip7 = make_outputs('CMIP7')
df_summary_cmip7


# %% [markdown]
# ## CMIP6 and CMIP7 together
#
# Multi-model means of both eras on the same axes: CMIP6 dashed, CMIP7 solid. The annual plumes are left out
# to keep the lines readable; the range across models in 2100 is shown in the panel below each time series
# (CMIP6 scenarios first, then CMIP7, with a gap between them).

# %%
# fixed y-axis limits: (time series, 2100 ranges)
ylims = {
    'forcing_fitted': ((-2, 10), (0, 14)),
    'forcing_co2'   : ((-2, 10), (0, 14)),
    'forcing_nonco2': ((-2, 1.5), (-1, 3)),
}


def plot_forcing_both(datasets, variables, filename, figsize):
    styles = {'CMIP6': {'ls': (0, (3, 1)), 'lw': 0.7}, 'CMIP7': {'ls': '-', 'lw': 0.8}}
    historical_color = {'CMIP6': '0.6', 'CMIP7': '#000000'}
    n = len(variables)
    fig, axes = pl.subplots(2, n, figsize=figsize, squeeze=False, height_ratios=[1, 0.45])
    ax, ax_bar = axes[0], axes[1]
    short_names = {'scen7-vl': 'VL', 'scen7-m': 'M', 'scen7-h': 'H'}

    for iax, variable in enumerate(variables):
        position = 0
        ticks, ticklabels = [], []
        for era, data in datasets.items():
            cfg = eras[era]
            hist = model_means(data, 'historical', variable, cfg['hist_slice'], len(cfg['hist_years']))
            ax[iax].plot(cfg['hist_years'], summarise(hist)[0], color=historical_color[era],
                         label=f"{era} historical ({len(hist)})", **styles[era])
            for scenario in cfg['scenarios']:
                color = cfg['colors'][scenario]
                scen = model_means(data, scenario, variable, cfg['scen_slice'], len(cfg['scen_years']))
                mean, lo, hi = summarise(scen)
                name = cfg['fullnames'][scenario] if era == 'CMIP6' else f"{era} {short_names[scenario]}"
                ax[iax].plot(cfg['scen_years'], mean, color=color, label=f"{name} ({len(scen)})", **styles[era])
                ax_bar[iax].plot([position, position], [lo[-1], hi[-1]], color=color, lw=1.5,
                                 solid_capstyle='butt')
                ax_bar[iax].plot(position, mean[-1], marker='s' if era == 'CMIP6' else 'o', ms=2.5,
                                 mfc='w', mec=color, mew=0.8)
                ticks.append(position)
                ticklabels.append(short_names.get(scenario, cfg['fullnames'][scenario]))
                position += 1
            position += 1  # gap between the eras

        ax[iax].set_xlim(1850, 2100)
        ax[iax].set_title(f'({string.ascii_lowercase[iax]}) {titles[variable]}', fontsize=7 if n < 3 else 6)
        ax[iax].axhline(0, ls=':', color='k', lw=0.5)

        ax_bar[iax].set_xlim(-0.8, position - 1.2)
        ax_bar[iax].set_xticks(ticks, ticklabels, rotation=90, fontsize=5)
        ax_bar[iax].tick_params(axis='x', which='both', bottom=False, top=False)
        ax_bar[iax].tick_params(axis='x', which='minor', labelbottom=False)
        ax_bar[iax].set_title(f'({string.ascii_lowercase[n + iax]}) 2100', fontsize=6)
        ax_bar[iax].axhline(0, ls=':', color='k', lw=0.5)

    for iax, variable in enumerate(variables):
        ax[iax].set_ylim(ylims[variable][0])
        ax_bar[iax].set_ylim(ylims[variable][1])

    ax[0].set_ylabel('W m$^{-2}$')
    ax_bar[0].set_ylabel('W m$^{-2}$')
    # one legend below the panels, so that it does not cover any lines
    handles, labels = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=6,
               title='(number of models)', title_fontsize=6)
    pl.savefig(f'../plots/{filename}.png')
    pl.savefig(f'../plots/{filename}.pdf')


# %%
datasets = {era: load(era) for era in eras}
plot_forcing_both(datasets, ['forcing_fitted', 'forcing_nonco2'], 'forcing-timeseries-cmip6-cmip7', (18/2.54, 14/2.54))
plot_forcing_both(datasets, ['forcing_fitted', 'forcing_co2', 'forcing_nonco2'],
                  'forcing-timeseries-with-co2-cmip6-cmip7', (18/2.54, 13/2.54))
