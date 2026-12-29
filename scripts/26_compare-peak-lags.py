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
# # Lag between the peaks of F, N and T in the low-forcing scenarios
#
# In the low scenarios the forcing F peaks and then declines. The top-of-atmosphere imbalance N
# and the temperature T follow with different delays. N and T are the ESM output (truth) and F is
# our fitted forcing.
#
# For each model:
# 1. average N, T and F over the available runs of the scenario (reduces internal variability),
# 2. smooth with a centred `WINDOW`-year running mean,
# 3. find the year of the maximum within `SEARCH_START`-2100,
# 4. discard the peak if it falls within half a window of either end of that search period
#    (the variable has not clearly peaked there),
# 5. exclude, for the whole analysis, models whose T does not peak before 2100 (`EXCLUDE_NO_T_PEAK`),
# 6. compute the lags N-F and T-F (positive = peaks later than F).
#
# CMIP6 uses SSP1-1.9 and SSP1-2.6. CMIP7 uses the very low scenario `scen7-vl`, the only
# CMIP7 scenario in which F peaks before 2100; outputs have a `-cmip7` suffix.
# Each CMIP7 model uses its emissions-driven `esm-*` runs where they have CO2 (`cmip7_tracks.py`).
#
# A second figure adds the peak of CO2 emissions (RCMIP, IMAGE SSP1-1.9 and SSP1-2.6) and of the
# CO2 forcing (log-CO2 formula from the SSP concentrations, as in script 09). For CMIP7 it shows the CO2
# forcing but not the CO2 emissions, as no CMIP7 emissions file is in `data/`.

# %%
import os
import string
import pickle

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from common.cmip7_tracks import select_tracks
from common.palette import SCEN_COLOR
from common.paths import plot_path

# %%
WINDOW = 11          # years, centred running mean
SEARCH_START = 2000  # first year in which a peak is searched for
SAVE_CSV = True
EXCLUDE_NO_T_PEAK = True  # drop models (per scenario) whose T has not clearly peaked by 2100

# %%
pl.style.use('../defaults.mplstyle')

# %%
eras = {
    'CMIP6': {
        'pickle': '../output/results_scenarios.pickle',
        'suffix': '',
        'scenarios': ['ssp119', 'ssp126'],
        'colors': {'ssp119': '#00a9cf', 'ssp126': '#003466'},
        'fullnames': {'ssp119': 'SSP1-1.9', 'ssp126': 'SSP1-2.6'},
        'xoffset': {'ssp119': -0.15, 'ssp126': 0.15},
        'emissions': True,
    },
    'CMIP7': {
        'pickle': '../output/results_scenarios_cmip7.pickle',
        'suffix': '-cmip7',
        'scenarios': ['scen7-vl'],
        'colors': {'scen7-vl': SCEN_COLOR['vl']},
        'fullnames': {'scen7-vl': 'Very low (VL)'},
        'xoffset': {'scen7-vl': 0.0},
        'emissions': False,
    },
}

# variable: (key in pickle, axis label)
# in the order the peaks occur: N, then F, then T
variables = {
    'N': ('toa_truth', 'N (W m$^{-2}$)'),
    'F': ('forcing_fitted', 'F (W m$^{-2}$)'),
    'T': ('temperature_truth', 'T (K)'),
}

years = np.arange(1850, 2101)
n_total = len(years)
half = WINDOW // 2
start = SEARCH_START - 1850 - 50


# %%
def smooth(x):
    return pd.Series(x).rolling(WINDOW, center=True, min_periods=half + 1).mean().values


def model_series(data, scenario):
    """dict: model -> {variable: smoothed ensemble-mean series (1850-2100)}"""
    out = {}
    for model in data:
        if scenario not in data[model]:
            continue
        runs = [r for r in data[model][scenario] if len(data[model][scenario][r]['forcing_fitted']) == n_total]
        if len(runs) == 0:
            continue
        out[model] = {
            var: smooth(np.mean([data[model][scenario][r][key] for r in runs], axis=0))
            for var, (key, _) in variables.items()
        }
    return out


def peak_year(series):
    """Year of the maximum within SEARCH_START-2100, or NaN if it is at (or near) either end."""
    first = SEARCH_START - 1850
    sub = series[first:]
    idx = int(np.nanargmax(sub))
    if idx < half or idx > len(sub) - 1 - half:
        return np.nan
    return float(years[first + idx])


# %%
# SSP CO2 emissions (GtCO2/yr, world, fossil + land use). The small file is extracted once from
# the RCMIP annual-means file (v5.1.0), downloaded from
# https://rcmip-protocols-au.s3-ap-southeast-2.amazonaws.com/v5.1.0/rcmip-emissions-annual-means-v5-1-0.csv
# into ../data/rcmip/. The 48 MB raw file can be deleted afterwards.
emis_file = '../data/ssp_co2_emissions.csv'
raw_file = '../data/rcmip/rcmip-emissions-annual-means-v5-1-0.csv'
if not os.path.exists(emis_file):
    raw = pd.read_csv(raw_file)
    raw = raw[(raw.Region == 'World') & (raw.Variable == 'Emissions|CO2') & (raw.Mip_Era == 'CMIP6')]
    raw = raw[raw.Scenario.str.startswith('ssp') & (raw.Unit == 'Mt CO2/yr')]
    assert raw.Scenario.is_unique, 'more than one row per scenario'
    out = raw.set_index('Scenario')[[str(y) for y in years]].T / 1000  # GtCO2/yr
    out.index = years
    out.index.name = 'year'
    out.sort_index(axis=1).to_csv(emis_file)
df_emis = pd.read_csv(emis_file, index_col=0)


# %%
def analyse(era):
    cfg = eras[era]
    suffix, scenarios, colors, fullnames = cfg['suffix'], cfg['scenarios'], cfg['colors'], cfg['fullnames']
    with open(cfg['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    if era == 'CMIP7':
        data, _ = select_tracks(data)

    series = {scenario: model_series(data, scenario) for scenario in scenarios}

    excluded = {}
    if EXCLUDE_NO_T_PEAK:
        for scenario in scenarios:
            excluded[scenario] = [m for m, s in series[scenario].items() if np.isnan(peak_year(s['T']))]
            for m in excluded[scenario]:
                del series[scenario][m]
            print(f'{era} {scenario}: kept {len(series[scenario])} models, excluded {len(excluded[scenario])} without a T peak: {excluded[scenario]}')

    # per-model peak years and lags
    rows = []
    for scenario in scenarios:
        for model, s in series[scenario].items():
            peaks = {var: peak_year(s[var]) for var in variables}
            rows.append({
                'scenario': scenario,
                'model': model,
                'peak_F': peaks['F'],
                'peak_N': peaks['N'],
                'peak_T': peaks['T'],
                'lag_N_minus_F': peaks['N'] - peaks['F'],
                'lag_T_minus_F': peaks['T'] - peaks['F'],
                'lag_T_minus_N': peaks['T'] - peaks['N'],
            })
    df_lags = pd.DataFrame(rows)

    summary = []
    for scenario in scenarios:
        sub = df_lags[df_lags.scenario == scenario]
        for col in ['peak_F', 'peak_N', 'peak_T', 'lag_N_minus_F', 'lag_T_minus_F', 'lag_T_minus_N']:
            x = sub[col].dropna()
            summary.append({
                'scenario': scenario, 'quantity': col, 'n_models': len(x), 'n_total': len(sub),
                'mean': x.mean(), 'median': x.median(), 'min': x.min(), 'max': x.max(),
            })
    df_summary = pd.DataFrame(summary)

    if SAVE_CSV:
        os.makedirs('../output/tables', exist_ok=True)
        df_lags.to_csv(f'../output/tables/peak_lags_per_model{suffix}.csv', index=False)
        df_summary.round(2).to_csv(f'../output/tables/peak_lags_summary{suffix}.csv', index=False)

    # Figure 1: multi-model mean (line) and range (plume) of smoothed F, N and T
    fig, ax = pl.subplots(3, len(scenarios), figsize=(18/2.54 * (len(scenarios) / 2) ** 0.5 if len(scenarios) < 2 else 18/2.54, 14/2.54),
                          sharex='col', squeeze=False)
    panel = 0
    for irow, (var, (_, ylabel)) in enumerate(variables.items()):
        for icol, scenario in enumerate(scenarios):
            a = ax[irow, icol]
            arr = np.array([s[var] for s in series[scenario].values()])
            mean, lo, hi = np.nanmean(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)
            sl = slice(SEARCH_START - 1850 - 50, None)
            a.fill_between(years[sl], lo[sl], hi[sl], color=colors[scenario], alpha=0.15, lw=0)
            a.plot(years[sl], mean[sl], color=colors[scenario], lw=1)

            # peak of the multi-model mean: grey line for F (reference), dashed in colour for the variable
            peak_F = peak_year(np.array([np.nanmean(np.array([s['F'] for s in series[scenario].values()]), axis=0)])[0])
            peak_var = peak_year(mean)
            a.axvline(peak_F, color='0.5', lw=0.75, ls=':')
            if not np.isnan(peak_var):
                a.axvline(peak_var, color=colors[scenario], lw=0.75, ls='--')
                lag = peak_var - peak_F
                a.text(0.97, 0.05, f'peak {peak_var:.0f}' + ('' if var == 'F' else f' ({lag:+.0f} yr vs F)'),
                       transform=a.transAxes, ha='right', va='bottom', fontsize=6,
                       bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
            else:
                a.text(0.97, 0.05, 'no clear peak', transform=a.transAxes, ha='right', va='bottom', fontsize=6,
                       bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))

            a.set_title(f'({string.ascii_lowercase[panel]}) {fullnames[scenario]}: {var} ({len(series[scenario])} models)', fontsize=7)
            if icol == 0:
                a.set_ylabel(ylabel)
            a.set_xlim(SEARCH_START - 50, 2100)
            panel += 1

    fig.tight_layout()
    pl.savefig(plot_path(f'peak-lags-timeseries{suffix}.png'))
    pl.savefig(plot_path(f'peak-lags-timeseries{suffix}.pdf'))

    # Figure 2: lag of the N and T peaks relative to the F peak, per model
    fig, ax = pl.subplots(figsize=(9/2.54, 8/2.54))
    rng = np.random.default_rng(0)
    for scenario in scenarios:
        sub = df_lags[df_lags.scenario == scenario]
        for ix, col in enumerate(['lag_N_minus_F', 'lag_T_minus_F']):
            x = sub[col].dropna().values
            xpos = ix + cfg['xoffset'][scenario]
            ax.scatter(xpos + rng.uniform(-0.07, 0.07, len(x)), x, s=6, color=colors[scenario], alpha=0.5, lw=0,
                       label=f'{fullnames[scenario]}' if ix == 0 else None)
            ax.scatter(xpos, np.mean(x), marker='_', s=200, color=colors[scenario], zorder=5)

    ax.axhline(0, ls=':', color='k', lw=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['N peak − F peak', 'T peak − F peak'])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel('Lag relative to forcing peak (years)')
    ax.set_title('Peak lag per model (bar = mean)')
    ax.legend(frameon=False, loc='upper left', fontsize=6)
    fig.tight_layout()
    pl.savefig(plot_path(f'peak-lags-per-model{suffix}.png'))
    pl.savefig(plot_path(f'peak-lags-per-model{suffix}.pdf'))

    # Figure 3: N, F and T on one graph per scenario, each multi-model mean normalised by its own peak value
    var_colors = {'N': '#0072B2', 'F': '#000000', 'T': '#D55E00'}
    order = ['N', 'F', 'T']  # chronological order of the peaks

    fig, ax = pl.subplots(1, len(scenarios), figsize=(18/2.54 * max(len(scenarios), 1) / 2, 8/2.54), sharey=True, squeeze=False)
    ax = ax[0]
    for icol, scenario in enumerate(scenarios):
        a = ax[icol]
        means = {var: np.nanmean(np.array([s[var] for s in series[scenario].values()]), axis=0) for var in order}
        peaks = {var: peak_year(means[var]) for var in order}
        for var in order:
            norm = np.nanmax(means[var][SEARCH_START - 1850:])
            label = f'{var}: peak {peaks[var]:.0f}'
            if var != 'F':
                label += f' ({peaks[var] - peaks["F"]:+.0f} yr vs F)'
            a.plot(years[start:], means[var][start:] / norm, color=var_colors[var], lw=1, label=label)
            a.axvline(peaks[var], color=var_colors[var], lw=0.75, ls='--')
        a.set_xlim(SEARCH_START - 50, 2100)
        a.set_title(f'({string.ascii_lowercase[icol]}) {fullnames[scenario]} ({len(series[scenario])} models)')
        a.axhline(0, ls=':', color='k', lw=0.5)
        a.legend(loc='upper left', frameon=False, fontsize=6)
    ax[0].set_ylabel('Multi-model mean, normalised to own peak')
    fig.tight_layout()
    pl.savefig(plot_path(f'peak-lags-combined{suffix}.png'))
    pl.savefig(plot_path(f'peak-lags-combined{suffix}.pdf'))

    # Figure 4: as figure 3, adding CO2 forcing (and CO2 emissions where available); curves and legend ordered by peak year
    curve_colors = {
        'CO$_2$ emissions': '#CC79A7',
        'N': '#0072B2',
        'F': '#000000',
        'CO$_2$ forcing': '#009E73',
        'T': '#D55E00',
    }

    fig, ax = pl.subplots(1, len(scenarios), figsize=(18/2.54 * max(len(scenarios), 1) / 2, 8/2.54), sharey=True, squeeze=False)
    ax = ax[0]
    peak_rows = []

    for icol, scenario in enumerate(scenarios):
        a = ax[icol]
        curves = {name: np.nanmean(np.array([s[name] for s in series[scenario].values()]), axis=0) for name in ['N', 'F', 'T']}
        co2_forcing = {}
        for model in series[scenario]:
            runs = [r for r in data[model][scenario] if len(data[model][scenario][r]['forcing_fitted']) == n_total]
            co2_forcing[model] = smooth(np.mean([data[model][scenario][r]['forcing_co2'] for r in runs], axis=0))
        curves['CO$_2$ forcing'] = np.nanmean(np.array(list(co2_forcing.values())), axis=0)
        if cfg['emissions']:
            # SSP pathways are given at 2015, 2020, 2030, ...: interpolate linearly between the nodes (no smoothing needed)
            curves['CO$_2$ emissions'] = df_emis[scenario].reindex(years).interpolate(limit_area='inside').values
        peaks = {name: peak_year(c) for name, c in curves.items()}

        # net-zero CO2 emissions: first time after the emissions peak that emissions reach zero (linear crossing)
        net_zero = np.nan
        if cfg['emissions']:
            emis = curves['CO$_2$ emissions']
            i_peak = int(peaks['CO$_2$ emissions'] - 1850)
            below = np.where(emis[i_peak:] <= 0)[0]
            if len(below) > 0:
                i1 = i_peak + below[0]
                net_zero = years[i1 - 1] + emis[i1 - 1] / (emis[i1 - 1] - emis[i1])

        for name in curves:
            peak_rows.append({'scenario': scenario, 'quantity': name + ' peak', 'year': peaks[name],
                              'lag_vs_F': peaks[name] - peaks['F']})
        if cfg['emissions']:
            peak_rows.append({'scenario': scenario, 'quantity': 'CO$_2$ emissions net zero', 'year': net_zero,
                              'lag_vs_F': net_zero - peaks['F']})

        entries = []  # (year, handle, label)
        for name in curves:
            c = curves[name]
            norm = np.nanmax(c[SEARCH_START - 1850:])
            label = f'{name}: peak {peaks[name]:.0f}'
            if name != 'F':
                label += f' ({peaks[name] - peaks["F"]:+.0f} yr vs F)'
            line, = a.plot(years[start:], c[start:] / norm, color=curve_colors[name], lw=1)
            a.axvline(peaks[name], color=curve_colors[name], lw=0.75, ls='--')
            entries.append((peaks[name], line, label))
        if not np.isnan(net_zero):
            nz_line = a.axvline(net_zero, color=curve_colors['CO$_2$ emissions'], lw=1, ls=':')
            entries.append((net_zero, nz_line,
                            f'CO$_2$ emissions net zero: {net_zero:.0f} ({net_zero - peaks["F"]:+.0f} yr vs F)'))
        entries.sort(key=lambda e: e[0])  # chronological

        a.set_xlim(SEARCH_START - 50, 2100)
        a.set_ylim(None, 1.95)
        a.set_title(f'({string.ascii_lowercase[icol]}) {fullnames[scenario]} ({len(series[scenario])} models)')
        a.axhline(0, ls=':', color='k', lw=0.5)
        a.legend([e[1] for e in entries], [e[2] for e in entries], loc='upper left', frameon=False, fontsize=6)
    ax[0].set_ylabel('Multi-model mean, normalised to own peak')
    fig.tight_layout()
    pl.savefig(plot_path(f'peak-lags-combined-with-co2{suffix}.png'))
    pl.savefig(plot_path(f'peak-lags-combined-with-co2{suffix}.pdf'))

    df_peaks_co2 = pd.DataFrame(peak_rows)
    if SAVE_CSV:
        df_peaks_co2.to_csv(f'../output/tables/peak_lags_with_co2{suffix}.csv', index=False)
    return df_lags, df_summary, df_peaks_co2


# %%
df_lags_cmip6, df_summary_cmip6, df_peaks_co2_cmip6 = analyse('CMIP6')
df_summary_cmip6.round(1)

# %%
df_lags_cmip7, df_summary_cmip7, df_peaks_co2_cmip7 = analyse('CMIP7')
df_summary_cmip7.round(1)
