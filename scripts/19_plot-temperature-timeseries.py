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
# # Temperature from CO2 and non-CO2 forcing: multi-model mean and range
#
# Temperature counterpart of panels (b) and (c) of script 17's three-panel figure.
# Reads the output of script 18. CMIP6: historical (1850-2014, black) and SSP scenarios
# (2015-2100, SSP colours). CMIP7: historical (1850-2021) and `scen7-vl`, `scen7-hl`, `scen7-m`, `scen7-h`
# (2022-2100, palette colours), with a `-cmip7` suffix on the outputs. Each CMIP7 model uses
# its emissions-driven `esm-*` runs where they have CO2 (`cmip7_tracks.py`). Runs are averaged to one series per model, relative to
# pre-industrial (the piControl state), as the forcing is; the line is the mean over models and the plume is
# the range (min to max) across model means.

# %%
import pickle
import string

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from common.cmip7_tracks import select_tracks
from common.paths import plot_path
from common.scenario_sets import (ALL, CMIP7_ALL, CMIP7_BRANCH_YEAR, CMIP7_CORE, CMIP7_SCENARIO_SETS, FILLED, PICKLE_SUFFIX,
                           SCENARIO_SETS)
from common.palette import SCEN_COLOR

# %%
pl.style.use('../defaults.mplstyle')

# %%
eras = {
    'CMIP6': {
        'pickle': f'../output/results_temperature_attribution{PICKLE_SUFFIX}.pickle',
        'suffix': '',
        'scenarios': ALL,
        'colors': {
            'historical': '#000000',
            'ssp119'    : '#00a9cf',
            'ssp126'    : '#003466',
            'ssp245'    : '#f69320',
            'ssp370'    : '#df0000',
            'ssp585'    : '#980002',
            'ssp434': '#2274ae',
            'ssp460': '#b0724e',
            'ssp534-over': '#92397a',
        },
        'fullnames': {
            'historical': 'Historical',
            'ssp119'    : 'SSP1-1.9',
            'ssp126'    : 'SSP1-2.6',
            'ssp245'    : 'SSP2-4.5',
            'ssp370'    : 'SSP3-7.0',
            'ssp585'    : 'SSP5-8.5',
            'ssp434': 'SSP4-3.4',
            'ssp460': 'SSP4-6.0',
            'ssp534-over': 'SSP5-3.4-OS',
        },
        'hist_slice': slice(0, 165),       # 1850-2014
        'scen_slice': slice(165, 251),     # 2015-2100
        'hist_years': np.arange(1850, 2015),
        'scen_years': np.arange(2015, 2101),
    },
    'CMIP7': {
        'pickle': f'../output/results_temperature_attribution_cmip7{PICKLE_SUFFIX}.pickle',
        'suffix': '-cmip7',
        'scenarios': CMIP7_CORE,
        'colors': {
            'historical': '#000000',
            'scen7-vl': SCEN_COLOR['vl'],
            'scen7-hl': SCEN_COLOR['hl'],
            'scen7-m': SCEN_COLOR['m'],
            'scen7-h': SCEN_COLOR['h'],
            'vl-cf': SCEN_COLOR['vl-cf'],
            'SSP2-com-CMIP7': SCEN_COLOR['ssp2-com'],
        },
        'fullnames': {
            'historical': 'Historical',
            'scen7-vl': 'Very low (VL)',
            'scen7-hl': 'High-to-low (HL)',
            'scen7-m': 'Medium (M)',
            'scen7-h': 'High (H)',
            'vl-cf': 'VL counterfactual (VL-CF)',
            'SSP2-com-CMIP7': 'SSP2-com',
        },
        'hist_slice': slice(0, 172),       # 1850-2021
        'scen_slice': slice(172, 251),     # 2022-2100
        'hist_years': np.arange(1850, 2022),
        'scen_years': np.arange(2022, 2101),
    },
}

titles = {
    'temperature_total' : 'Total warming',
    'temperature_co2'   : 'Warming from CO$_2$ forcing',
    'temperature_nonco2': 'Warming from non-CO$_2$ forcing',
}



def load(era):
    with open(eras[era]['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    if era == 'CMIP7':
        data, _ = select_tracks(data)
    if era == 'CMIP6':
        # same exclusions as script 17 (guarded in case they have already been dropped upstream)
        for model, scenario, run in [
            ('E3SM-1-0', 'historical', 'r1i1p1f1'),
            ('E3SM-1-0', 'historical', 'r4i1p1f1'),
            ('EC-Earth3-Veg', 'historical', 'r10i1p1f1'),
        ]:
            data.get(model, {}).get(scenario, {}).pop(run, None)
        for model in [] if FILLED else ['MPI-ESM-1-2-HAM', 'BCC-ESM1']:  # filled: replaced by script 22
            data.get(model, {}).pop('ssp370', None)
    return data


# %%
def get_series(run_data, variable):
    if variable == 'temperature_total':
        return run_data['temperature_co2'] + run_data['temperature_nonco2']
    return run_data[variable]


def model_means(data, scenario, variable, sl, n_years):
    """One mean series per model (averaged over runs), relative to pre-industrial.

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
            n_common = min(len(r) for r in runs)
            full = np.mean([r[:n_common] for r in runs], axis=0)
            series[model] = full[sl]
    return series


def summarise(series):
    arr = np.array(list(series.values()))
    return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0)


# %%
def scenario_years(cfg, scenario):
    """(slice, years) over which a scenario is drawn: from its branch year if it starts before the others."""
    if scenario not in CMIP7_BRANCH_YEAR:
        return cfg['scen_slice'], cfg['scen_years']
    first = CMIP7_BRANCH_YEAR[scenario]
    return slice(first - 1850, 251), np.arange(first, 2101)


def plot_temperature(data, cfg, variables, filename, figsize, share_y=()):
    """share_y: indices of panels that are given a common y-axis range.

    Each panel has a narrow axis to its right (sharing the y-axis) showing the 2100 multi-model
    mean (marker) and range across model means (bar) for each scenario.
    """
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
        hist = model_means(data, 'historical', variable, cfg['hist_slice'], len(hist_years))
        mean, lo, hi = summarise(hist)
        ax[iax].fill_between(hist_years, lo, hi, color=colors['historical'], alpha=0.15, lw=0)
        ax[iax].plot(hist_years, mean, color=colors['historical'], lw=1, label=f"{fullnames['historical']} ({len(hist)})")

        for iscen, scenario in enumerate(scenarios):
            sl, years = scenario_years(cfg, scenario)
            scen = model_means(data, scenario, variable, sl, len(years))
            mean, lo, hi = summarise(scen)
            ax[iax].fill_between(years, lo, hi, color=colors[scenario], alpha=0.15, lw=0)
            ax[iax].plot(years, mean, color=colors[scenario], lw=1, label=f"{fullnames[scenario]} ({len(scen)})")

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

    ax[0].set_ylabel('K relative to pre-industrial')
    ax[0].legend(loc='upper left', frameon=False, title='(number of models)', title_fontsize=6, fontsize=6)
    fig.tight_layout()
    pl.savefig(plot_path(f'{filename}.png'))
    pl.savefig(plot_path(f'{filename}.pdf'))


def make_outputs(era):
    cfg = eras[era]
    data = load(era)
    plot_temperature(data, cfg, ['temperature_co2', 'temperature_nonco2'],
                     f"temperature-timeseries{cfg['suffix']}", (18/2.54, 8/2.54))
    plot_temperature(data, cfg, ['temperature_total', 'temperature_co2', 'temperature_nonco2'],
                     f"temperature-timeseries-with-co2{cfg['suffix']}", (18/2.54, 7/2.54), share_y=(0, 1))


# %%
def use_scenario_set(suffix):
    """Point both configurations at one of the two scenario sets (scenario_sets.py)."""
    eras['CMIP6'].update(scenarios=SCENARIO_SETS[suffix], suffix=suffix)
    eras['CMIP7'].update(scenarios=CMIP7_SCENARIO_SETS[suffix], suffix=f'-cmip7{suffix}')


for suffix in SCENARIO_SETS:
    use_scenario_set(suffix)
    make_outputs('CMIP6')
    make_outputs('CMIP7')


# %% [markdown]
# ## CMIP6 and CMIP7 together
#
# Multi-model means of both eras on the same axes: CMIP6 dashed, CMIP7 solid. The annual plumes are left out
# to keep the lines readable; the panel below each time series shows the multi-model mean and range across
# models in single years, laid out as in script 17: first the historical runs (CMIP6 in 2014; CMIP7 in 2014,
# the same year for comparison, and 2021), then 2100 (CMIP6 scenarios followed by CMIP7), with gaps between
# the groups. For the scenarios whose forcing declines (SSP1-1.9, SSP1-2.6, SSP5-3.4-OS, VL, HL, VL-CF and SSP2-com) the peak warming is shown
# as a triangle beside the 2100 value: the maximum from 2000 of the 11-year running mean of each model's
# ensemble-mean series (each variable peaks in its own year).

# %%
# historical years shown beside the 2100 values
historical_years = {'CMIP6': [2014], 'CMIP7': [2014, 2021]}

# scenarios for which the peak warming is also shown
peak_scenarios = ['ssp119', 'ssp126', 'ssp534-over', 'scen7-vl', 'scen7-hl', 'vl-cf', 'SSP2-com-CMIP7']
PEAK_WINDOW = 11          # years, centred running mean (as in script 17)
PEAK_SEARCH_START = 2000  # first year in which the peak is searched for (as in script 17)


def peak_warming(data, scenario, variable):
    """dict: model -> peak of the smoothed ensemble-mean series."""
    series = model_means(data, scenario, variable, slice(0, 251), 251)
    return {
        model: np.nanmax(
            pd.Series(x).rolling(PEAK_WINDOW, center=True, min_periods=PEAK_WINDOW // 2 + 1).mean()
            .values[PEAK_SEARCH_START - 1850:]
        )
        for model, x in series.items()
    }


# fixed y-axis limits: (time series, single-year ranges)
ylims = {
    'temperature_total' : ((-1, 6), (0, 8)),
    'temperature_co2'   : ((-1, 6), (0, 8)),
    'temperature_nonco2': ((-0.5, 1), (-1, 2)),
}


short_titles = {'temperature_total': 'Total', 'temperature_co2': 'CO$_2$', 'temperature_nonco2': 'non-CO$_2$'}


def plot_temperature_both(datasets, variables, filename, figsize):
    styles = {'CMIP6': {'ls': (0, (3, 1)), 'lw': 0.7}, 'CMIP7': {'ls': '-', 'lw': 0.8}}
    historical_color = {'CMIP6': '0.6', 'CMIP7': '#000000'}
    n = len(variables)
    fig, axes = pl.subplots(2, n, figsize=figsize, squeeze=False, height_ratios=[1, 0.8])
    ax, ax_bar = axes[0], axes[1]
    short_names = {'scen7-vl': 'VL', 'scen7-hl': 'HL', 'scen7-m': 'M', 'scen7-h': 'H',
                   'vl-cf': 'VL-CF', 'SSP2-com-CMIP7': 'SSP2-com'}
    markers = {'CMIP6': 's', 'CMIP7': 'o'}

    def plot_range(a, position, series, index, color, era):
        """Range across models (bar) and multi-model mean (marker) in one year."""
        mean, lo, hi = summarise(series)
        a.plot([position, position], [lo[index], hi[index]], color=color, lw=1.5, solid_capstyle='butt')
        a.plot(position, mean[index], marker=markers[era], ms=2.5, mfc='w', mec=color, mew=0.8)

    for iax, variable in enumerate(variables):
        position = 0
        ticks, ticklabels = [], []

        # historical years first
        for era, data in datasets.items():
            cfg = eras[era]
            hist = model_means(data, 'historical', variable, cfg['hist_slice'], len(cfg['hist_years']))
            for year in historical_years[era]:
                plot_range(ax_bar[iax], position, hist, year - cfg['hist_years'][0], historical_color[era], era)
                ticks.append(position)
                ticklabels.append(str(year))
                position += 1
        position += 1  # gap before the 2100 values

        for era, data in datasets.items():
            cfg = eras[era]
            hist = model_means(data, 'historical', variable, cfg['hist_slice'], len(cfg['hist_years']))
            ax[iax].plot(cfg['hist_years'], summarise(hist)[0], color=historical_color[era],
                         label=f"{era} historical ({len(hist)})", **styles[era])
            for scenario in cfg['scenarios']:
                color = cfg['colors'][scenario]
                sl, years = scenario_years(cfg, scenario)
                scen = model_means(data, scenario, variable, sl, len(years))
                mean, lo, hi = summarise(scen)
                name = cfg['fullnames'][scenario] if era == 'CMIP6' else f"{era} {short_names[scenario]}"
                ax[iax].plot(years, mean, color=color, label=f"{name} ({len(scen)})", **styles[era])
                tick = position
                if scenario in peak_scenarios:
                    peaks = np.array(list(peak_warming(data, scenario, variable).values()))
                    ax_bar[iax].plot([position, position], [peaks.min(), peaks.max()], color=color, lw=1.5,
                                     alpha=0.45, solid_capstyle='butt')
                    ax_bar[iax].plot(position, peaks.mean(), marker='^', ms=3, mfc='w', mec=color, mew=0.8)
                    tick = position + 0.3
                    position += 0.6
                plot_range(ax_bar[iax], position, scen, -1, color, era)
                ticks.append(tick)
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
        ax_bar[iax].set_title(f'({string.ascii_lowercase[n + iax]}) Historical, peak and 2100 ({short_titles[variable]})', fontsize=6)
        ax_bar[iax].axhline(0, ls=':', color='k', lw=0.5)

    for iax, variable in enumerate(variables):
        ax[iax].set_ylim(ylims[variable][0])
        ax_bar[iax].set_ylim(ylims[variable][1])
        # guide lines every 1 K behind the ranges
        low, high = ylims[variable][1]
        for level in range(int(np.ceil(low)), int(np.floor(high)) + 1):
            ax_bar[iax].axhline(level, color='0.75', lw=0.4, ls=(0, (4, 3)), zorder=0)

    ax[0].set_ylabel('K relative to pre-industrial')
    ax_bar[0].set_ylabel('K relative to pre-industrial')
    # legends in the empty upper left of the first two time series panels: CMIP6 in the first, CMIP7 (and the
    # peak marker of the lower panels) in the second
    handles, labels = ax[0].get_legend_handles_labels()
    n_cmip6 = 1 + len(eras['CMIP6']['scenarios'])
    peak = pl.Line2D([], [], color='0.4', ls='none', marker='^', ms=3, mfc='w')
    fig.tight_layout()
    for a, h, lab in [(ax[0], handles[:n_cmip6], labels[:n_cmip6]),
                      (ax[1], handles[n_cmip6:] + [peak], labels[n_cmip6:] + ['Peak (lower panels)'])]:
        a.legend(h, lab, loc='upper left', frameon=True, facecolor='w', edgecolor='none', framealpha=1,
                 fontsize=5, title='(number of models)', title_fontsize=5, handlelength=1.8, labelspacing=0.3,
                 borderaxespad=0.3)
    pl.savefig(plot_path(f'{filename}.png'))
    pl.savefig(plot_path(f'{filename}.pdf'))


# %%
# %%
for suffix in SCENARIO_SETS:
    use_scenario_set(suffix)
    datasets = {era: load(era) for era in eras}
    plot_temperature_both(datasets, ['temperature_co2', 'temperature_nonco2'],
                          f'temperature-timeseries-cmip6-cmip7{suffix}', (18/2.54, 14/2.54))
    plot_temperature_both(datasets, ['temperature_total', 'temperature_co2', 'temperature_nonco2'],
                          f'temperature-timeseries-with-co2-cmip6-cmip7{suffix}', (18/2.54, 14/2.54))

    # check that the fixed limits of the single-year panels do not clip any range
    for era, data in datasets.items():
        cfg = eras[era]
        for variable in titles:
            for scenario in ['historical'] + cfg['scenarios']:
                if scenario == 'historical':
                    series = model_means(data, scenario, variable, cfg['hist_slice'], len(cfg['hist_years']))
                    values = [x[year - cfg['hist_years'][0]] for x in series.values() for year in historical_years[era]]
                else:
                    series = model_means(data, scenario, variable, cfg['scen_slice'], len(cfg['scen_years']))
                    values = [x[-1] for x in series.values()]
                    if scenario in peak_scenarios:
                        values += list(peak_warming(data, scenario, variable).values())
                low, high = ylims[variable][1]
                if min(values) < low or max(values) > high:
                    print(f'{era} {scenario} {variable}: CLIPPED ({min(values):.2f} to {max(values):.2f})')
