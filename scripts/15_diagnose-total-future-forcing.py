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
import os

import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as pl
from matplotlib.ticker import MultipleLocator
from scipy.stats import linregress

from common.calibration_compare import load_calibrations, plot_calibration_points
from common.cmip7_tracks import select_tracks
from common.palette import SCEN_COLOR
from common.paths import plot_path
from common.scenario_sets import ALL, CMIP7_ALL, CMIP7_CORE, CMIP7_POLMIP, CMIP7_SCENARIO_SETS, SCENARIO_SETS

# %%
pl.style.use('../defaults.mplstyle')

# %% [markdown]
# CMIP6 (SSPs) and CMIP7 (`scen7-vl`, `scen7-hl`, `scen7-m`, `scen7-h`, and PolMIP `vl-cf`, `SSP2-com-CMIP7`) are treated alike. Each CMIP7 model uses its
# emissions-driven `esm-*` runs where they have CO2 and its concentration-driven runs otherwise
# (`cmip7_tracks.py`). Index 0 of every series is 1850. CMIP6 history ends in 2014 and CMIP7 history in 2021.
# CMIP6 outputs keep their names; CMIP7 outputs have a `-cmip7` suffix. Both eras have `-all-ssps` copies with the
# extra scenarios (`scenario_sets.py`).
#
# - CMIP6: historical 2005-14, future 2090-99.
# - CMIP7: historical 2005-14 and 2012-21, future 2090-99. The regression of future on historical fraction uses
#   2012-21, the last decade of the CMIP7 history.

# %%
eras = {
    'CMIP6': {
        'pickle': '../output/results_scenarios.pickle',
        'suffix': '',
        'scenarios_future': ALL,
        # group: (key in the results, first index, last index (exclusive)); 'historical' is the one used for sorting
        'windows': {
            'historical': ('historical', 155, 165),
            'ssp119': ('ssp119', 240, 250),
            'ssp434': ('ssp434', 240, 250),
            'ssp534-over': ('ssp534-over', 240, 250),
            'ssp460': ('ssp460', 240, 250),
            'ssp126': ('ssp126', 240, 250),
            'ssp245': ('ssp245', 240, 250),
            'ssp370': ('ssp370', 240, 250),
            'ssp585': ('ssp585', 240, 250),
        },
        'n_hist': 165,
        # symmetric y limits of the residual plot: N (W m-2), T (K), and the tick spacing of each
        'residual_ylim': ((0.8, 0.4), (0.5, 0.25)),
        # exclude models not running to end of century
        'exclude_future': ['MPI-ESM-1-2-HAM', 'BCC-ESM1'],
        'title': 'non-CO$_2$ radiative forcing fraction in CMIP6 historical (2005-14) and future (2090-99) simulations',
        'colors': {
            'historical': '#000000',
            'ssp119': '#00a9cf',
            'ssp126': '#003466',
            'ssp245': '#f69320',
            'ssp370': '#df0000',
            'ssp585': '#980002',
            'ssp434': '#2274ae',
            'ssp460': '#b0724e',
            'ssp534-over': '#92397a',
        },
        'fullnames': {
            'historical': 'Historical',
            'ssp119': 'SSP1-1.9',
            'ssp126': 'SSP1-2.6',
            'ssp245': 'SSP2-4.5',
            'ssp370': 'SSP3-7.0',
            'ssp585': 'SSP5-8.5',
            'ssp434': 'SSP4-3.4',
            'ssp460': 'SSP4-6.0',
            'ssp534-over': 'SSP5-3.4-OS',
        },
        'xoffset': {
            'historical': -0.36, 'ssp119': -0.27, 'ssp126': -0.18, 'ssp434': -0.09, 'ssp534-over': 0,
            'ssp245': +0.09, 'ssp460': +0.18, 'ssp370': +0.27, 'ssp585': +0.36,
        },
        'markersize': {
            'historical': 49, 'ssp119': 25, 'ssp126': 25, 'ssp434': 25, 'ssp534-over': 25, 'ssp245': 25,
            'ssp460': 25, 'ssp370': 25, 'ssp585': 25,
        },
    },
    'CMIP7': {
        'pickle': '../output/results_scenarios_cmip7.pickle',
        'suffix': '-cmip7',
        'scenarios_future': CMIP7_CORE,
        'windows': {
            'historical-2005-14': ('historical', 155, 165),
            'historical': ('historical', 162, 172),
            'scen7-vl': ('scen7-vl', 240, 250),
            'scen7-m': ('scen7-m', 240, 250),
            'scen7-h': ('scen7-h', 240, 250),
        },
        'n_hist': 172,
        'residual_ylim': ((0.4, 0.2), (0.3, 0.15)),
        'exclude_future': [],
        'title': 'non-CO$_2$ radiative forcing fraction in CMIP7 historical (2005-14, 2012-21) and future (2090-99) simulations',
        # scenario colours of the cmip7-analysis palette (palette.py)
        'colors': {
            'historical-2005-14': '#7f7f7f',
            'historical': '#000000',
            'scen7-vl': SCEN_COLOR['vl'],
            'scen7-m': SCEN_COLOR['m'],
            'scen7-h': SCEN_COLOR['h'],
        },
        'fullnames': {
            'historical-2005-14': 'Historical 2005-14',
            'historical': 'Historical 2012-21',
            'scen7-vl': 'Very low (VL)',
            'scen7-m': 'Medium (M)',
            'scen7-h': 'High (H)',
        },
        'xoffset': {
            'historical-2005-14': -0.3, 'historical': -0.15, 'scen7-vl': 0, 'scen7-m': +0.15, 'scen7-h': +0.30,
        },
        'markersize': {
            'historical-2005-14': 49, 'historical': 49, 'scen7-vl': 25, 'scen7-m': 25, 'scen7-h': 25,
        },
    },
}


# %%
def non_co2_tables(data, cfg):
    """Non-CO2 forcing fraction and absolute value, by model, group and run, and their means over runs."""
    non_co2_fraction = {}
    non_co2_absolute = {}
    for model in data.keys():
        non_co2_fraction[model] = {}
        non_co2_absolute[model] = {}
        for group, (key, start, end) in cfg['windows'].items():
            if key not in data[model]:
                continue
            if model in cfg['exclude_future'] and key != 'historical':
                continue
            runs = data[model][key]
            n_runs = len(runs)
            non_co2_fraction[model][group] = {}
            non_co2_absolute[model][group] = {}
            tempsum_fraction = 0
            tempsum_absolute = 0
            for run in runs:
                forcing_nonco2 = runs[run]['forcing_nonco2'][start:end].mean()
                non_co2_fraction[model][group][run] = forcing_nonco2 / runs[run]['forcing_fitted'][start:end].mean()
                non_co2_absolute[model][group][run] = forcing_nonco2
                if not np.isnan(non_co2_fraction[model][group][run]):
                    tempsum_fraction = tempsum_fraction + non_co2_fraction[model][group][run]
                    tempsum_absolute = tempsum_absolute + forcing_nonco2
                else:
                    n_runs = n_runs - 1
            non_co2_fraction[model][group]['mean'] = tempsum_fraction / n_runs if n_runs else np.nan
            non_co2_absolute[model][group]['mean'] = tempsum_absolute / n_runs if n_runs else np.nan

    fraction_mean = {
        model: {g: non_co2_fraction[model][g]['mean'] for g in cfg['windows'] if g in non_co2_fraction[model]}
        for model in non_co2_fraction
    }
    absolute_mean = {
        model: {g: non_co2_absolute[model][g]['mean'] for g in cfg['windows'] if g in non_co2_absolute[model]}
        for model in non_co2_absolute
    }
    return non_co2_fraction, non_co2_absolute, pd.DataFrame(fraction_mean).T, pd.DataFrame(absolute_mean).T


def plot_fraction(data, cfg, non_co2_fraction, fraction_mean_df):
    pl.rcParams['xtick.minor.visible'] = False
    pl.rcParams['xtick.major.top'] = False
    pl.rcParams['xtick.top'] = False
    pl.rcParams['xtick.major.size'] = 0

    fig, ax = pl.subplots(figsize=(18/2.54, 10/2.54))
    imodel = 0
    for fillbounds in np.arange(-0.5, len(data.keys()), 2):
        ax.fill_between([fillbounds, fillbounds+1], -1, 0.45, color='0.95')
    for model, row in fraction_mean_df.sort_values('historical').iterrows():
        for group, (key, start, end) in cfg['windows'].items():
            if key not in data[model] or group not in non_co2_fraction[model]:
                continue
            # temporary flag for either missing model or wrong output data in dict: will be fixed
            if model in cfg['exclude_future'] and key != 'historical':
                continue
            for run in data[model][key]:
                ax.scatter(imodel + cfg['xoffset'][group], non_co2_fraction[model][group][run], marker='x',
                           color=cfg['colors'][group], s=9, alpha=0.75/len(data[model][key]))
            ax.scatter(imodel + cfg['xoffset'][group], row[group], marker='_', color=cfg['colors'][group],
                       s=cfg['markersize'][group], zorder=7)
        imodel = imodel + 1
    ax.axhline(0, ls=':', color='k')
    ax.set_xticks(np.arange(len(fraction_mean_df)))
    ax.set_xticklabels(fraction_mean_df.sort_values('historical').index, rotation=90)
    ax.set_xlim(-0.8, len(fraction_mean_df)-0.2)
    ax.set_ylim(-1, 0.45)
    ax.set_title(cfg['title'])
    handles = [
        pl.Line2D([], [], color=cfg['colors'][group], ls='none', marker='_', ms=cfg['markersize'][group] ** 0.5,
                  label=cfg['fullnames'][group])
        for group in cfg['windows']
    ]
    ax.legend(handles=handles, loc='lower right', ncols=2 if len(handles) > 6 else 1)
    fig.tight_layout()
    pl.savefig(plot_path(f"non-co2-fraction-historical-future{cfg['suffix']}.png"))
    pl.savefig(plot_path(f"non-co2-fraction-historical-future{cfg['suffix']}.pdf"))
    return fig


def plot_regression(cfg, fraction_mean_df):
    pl.rcParams['xtick.minor.visible'] = True
    pl.rcParams['xtick.major.top'] = True
    pl.rcParams['xtick.top'] = True
    pl.rcParams['xtick.major.size'] = 3.5

    fig, ax = pl.subplots(figsize=(9/2.54, 9/2.54))
    for scenario in cfg['scenarios_future']:
        ax.scatter(fraction_mean_df['historical'], fraction_mean_df[scenario], facecolor='None',
                   edgecolors=cfg['colors'][scenario])
        mask = ~np.isnan(fraction_mean_df['historical']) & ~np.isnan(fraction_mean_df[scenario])
        if mask.sum() < 3:  # too few models for a regression (the PolMIP scenarios)
            continue
        lr = linregress(fraction_mean_df['historical'][mask], fraction_mean_df[scenario][mask])
        xmin = fraction_mean_df['historical'].min()
        xmax = fraction_mean_df['historical'].max()
        pl.plot(np.linspace(xmin, xmax), np.linspace(xmin, xmax) * lr.slope + lr.intercept,
                color=cfg['colors'][scenario])
        print(scenario, lr)
    return fig


def plot_residuals(data, cfg):
    """Emulator fit residuals: ESM minus two-layer EBM (ESM-calibrated) fit.

    left: TOA imbalance N; right: surface temperature T
    thin lines: one per model (mean over its runs); thick line: multi-model mean
    mean style: white with black outline; with fewer than FEW_MODELS models it is a solid line in the colour
    of its period instead, and the model lines are faded so that it stands out
    black: historical simulations; coloured: scenario simulations
    """
    n_hist = cfg['n_hist']
    scenarios_future = cfg['scenarios_future']
    years_hist = np.arange(1850, 1850 + n_hist)
    years_fut = np.arange(1850 + n_hist, 2101)
    variables = (('toa', 0), ('temperature', 1))

    def model_residuals(scenario, length, sl):
        """Per-model residual (truth - fitted), averaged over runs, for each variable."""
        resid = {var: {} for var, _ in variables}
        for model in data:
            if scenario not in data[model]:
                continue
            if scenario != 'historical' and model in cfg['exclude_future']:
                continue
            for var, _ in variables:
                diffs = [
                    (run[f'{var}_truth'] - run[f'{var}_fitted'])[sl]
                    for run in data[model][scenario].values()
                    if len(run[f'{var}_truth']) == length
                ]
                if diffs:
                    resid[var][model] = np.mean(diffs, axis=0)
        return resid

    FEW_MODELS = 10

    def plot_lines(a, x, series, color):
        """One line per model and the multi-model mean."""
        few = len(series) < FEW_MODELS
        for diff in series.values():
            a.plot(x, diff, color=color, lw=0.3, alpha=0.4 if few else 1)
        mean = np.nanmean(list(series.values()), axis=0)
        if few:
            a.plot(x, mean, color=color, lw=1.2, zorder=3)
        else:
            a.plot(x, mean, color='k', lw=2.3)
            a.plot(x, mean, color='w', lw=1.5)

    fig, ax = pl.subplots(len(scenarios_future), 2, figsize=(18/2.54, (4 * len(scenarios_future)) / 2.54),
                          sharex=True, sharey='col', squeeze=False)
    hist = model_residuals('historical', n_hist, slice(None))
    for irow, scenario in enumerate(scenarios_future):
        fut = model_residuals(scenario, 251, slice(n_hist, None))
        for var, icol in variables:
            a = ax[irow, icol]
            plot_lines(a, years_hist, hist[var], 'k')
            plot_lines(a, years_fut, fut[var], cfg['colors'][scenario])
            # a thinner zero line where it would otherwise compete with a solid mean
            a.axhline(0, ls=':', color='k', lw=0.6 if len(hist[var]) < FEW_MODELS else pl.rcParams['lines.linewidth'])
            a.set_xlim(1850, 2100)
            a.text(0.98, 0.04, cfg['fullnames'][scenario], transform=a.transAxes, ha='right', va='bottom')
        ax[irow, 0].set_ylabel('W m$^{-2}$')
        ax[irow, 1].set_ylabel('K')
    # the panels of a column share their y axis
    for icol, (limit, step) in enumerate(cfg['residual_ylim']):
        ax[0, icol].set_ylim(-limit, limit)
        ax[0, icol].yaxis.set_major_locator(MultipleLocator(step))
    ax[0, 0].set_title('Top-of-atmosphere imbalance, ESM $-$ EBM')
    ax[0, 1].set_title('Surface temperature, ESM $-$ EBM')
    ax[-1, 0].set_xlabel('Year')
    ax[-1, 1].set_xlabel('Year')
    fig.tight_layout()
    pl.savefig(plot_path(f"ebm-residuals-N-T{cfg['suffix']}.png"))
    pl.savefig(plot_path(f"ebm-residuals-N-T{cfg['suffix']}.pdf"))
    return fig


def with_scenarios(cfg, suffix, scenarios):
    """An era's configuration restricted to one scenario set, with that set's filename suffix."""
    keep = ['historical'] + scenarios
    out = dict(cfg, suffix=cfg['suffix'] + suffix, scenarios_future=scenarios)
    out['windows'] = {g: w for g, w in cfg['windows'].items() if w[0] in keep}
    if 'scen7-hl' in scenarios:  # closer spacing to fit the extra scenarios
        out['xoffset'] = {
            'historical-2005-14': -0.38, 'historical': -0.27, 'vl-cf': -0.16, 'scen7-vl': -0.05,
            'SSP2-com-CMIP7': +0.06, 'scen7-hl': +0.17, 'scen7-m': +0.28, 'scen7-h': +0.39,
        }
    elif suffix == '' and 'ssp119' in scenarios:  # wider spacing for the fewer points
        out['xoffset'] = {
            'historical': 0, 'ssp119': -0.3, 'ssp126': -0.15, 'ssp245': 0, 'ssp370': +0.15, 'ssp585': +0.30,
        }
    return out


def diagnose(era, cfg=None):
    cfg = eras[era] if cfg is None else cfg
    with open(cfg['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    if era == 'CMIP7':
        data, tracks = select_tracks(data)
        print('CMIP7 models using esm-* runs: ' + ', '.join(m for m, track in tracks.items() if track == 'esm'))
    print(f'{era}: {len(data)} models')
    non_co2_fraction, non_co2_absolute, fraction_mean_df, absolute_mean_df = non_co2_tables(data, cfg)
    plot_fraction(data, cfg, non_co2_fraction, fraction_mean_df)
    plot_regression(cfg, fraction_mean_df)
    plot_residuals(data, cfg)
    return data, fraction_mean_df, absolute_mean_df


# %%
fractions_cmip6 = {}
for suffix, scenarios in SCENARIO_SETS.items():
    cfg = with_scenarios(eras['CMIP6'], suffix, scenarios)
    data_cmip6, fraction_cmip6, absolute_cmip6 = diagnose('CMIP6', cfg)
    fractions_cmip6[suffix] = fraction_cmip6

# %%
fraction_cmip6.mean()

# %%
fraction_cmip6.sort_values('historical')

# %%
# the CMIP7 configuration as written has the main scenarios; add what the extra ones need
cfg_cmip7_all = dict(
    eras['CMIP7'],
    windows=dict(eras['CMIP7']['windows'], **{s: (s, 240, 250) for s in ['scen7-hl'] + CMIP7_POLMIP}),
    colors=dict(eras['CMIP7']['colors'], **{
        'scen7-hl': SCEN_COLOR['hl'], 'vl-cf': SCEN_COLOR['vl-cf'], 'SSP2-com-CMIP7': SCEN_COLOR['ssp2-com']}),
    fullnames=dict(eras['CMIP7']['fullnames'], **{
        'scen7-hl': 'High-to-low (HL)', 'vl-cf': 'VL counterfactual (VL-CF)', 'SSP2-com-CMIP7': 'SSP2-com'}),
    markersize=dict(eras['CMIP7']['markersize'], **{s: 25 for s in ['scen7-hl'] + CMIP7_POLMIP}),
)
# legend and point order follows the windows
cfg_cmip7_all['windows'] = {g: cfg_cmip7_all['windows'][g] for g in ['historical-2005-14', 'historical'] + CMIP7_ALL}
fractions_cmip7 = {}
for suffix, scenarios in CMIP7_SCENARIO_SETS.items():
    cfg = with_scenarios(cfg_cmip7_all, suffix, scenarios)
    data_cmip7, fraction_cmip7, absolute_cmip7 = diagnose('CMIP7', cfg)
    fractions_cmip7[suffix] = fraction_cmip7

# %%
fraction_cmip7.mean()

# %%
fraction_cmip7.sort_values('historical')

# %%

# %% [markdown]
# ## CO2 and non-CO2 proportions of total forcing
#
# Summary table counterpart of the one in script 11, for history and scenarios: each model's non-CO2 fraction
# (mean over its runs, as plotted above), then the mean and standard deviation across models. CO2 is one minus
# non-CO2, so it has the same standard deviation.

# %%
rows = []
for era, fraction in [('CMIP6', fractions_cmip6['-all-ssps']), ('CMIP7', fractions_cmip7['-all-ssps'])]:
    windows = cfg_cmip7_all['windows'] if era == 'CMIP7' else eras[era]['windows']
    for group, (experiment, start, end) in windows.items():
        values = fraction[group].dropna()
        rows.append({
            'era': era,
            'experiment': experiment,
            'period': f'{1850 + start}-{1849 + end}',
            'n_models': len(values),
            'co2_mean': 1 - values.mean(),
            'nonco2_mean': values.mean(),
            'std': values.std(),
        })
df_proportions = pd.DataFrame(rows)
os.makedirs('../output/tables', exist_ok=True)
for suffix, scenarios in SCENARIO_SETS.items():
    keep = scenarios + CMIP7_SCENARIO_SETS[suffix]
    excluded = df_proportions['experiment'].isin([s for s in ALL + CMIP7_ALL if s not in keep])
    df_proportions[~excluded].round(3).to_csv(
        f'../output/tables/forcing_fraction_scenarios_cmip6_cmip7{suffix}.csv', index=False)
df_proportions.round(2)

# %% [markdown]
# ## 150-year, 300-year and full-length EBM calibrations
#
# CMIP7 non-CO2 forcing fraction (top) and non-CO2 forcing (bottom) with each calibration, for the models with
# a 300-year one (plus full-length where run beyond 300 years), one track per model: history in 2012-21 and the
# scenarios in 2090-99.

# %%
pl.rcParams['xtick.major.size'] = 2
data_calibrations, tracks = load_calibrations('scenarios')
columns = [('historical', 'historical', 2012, 2021)] + [
    (scenario, f'{scenario.removeprefix("scen7-").upper()} 2090-99', 2090, 2099)
    for scenario in eras['CMIP7']['scenarios_future']
]
panels = [
    (f'{name} 2012-21' if experiment == 'historical' else name, ylabel, experiment, 'forcing_nonco2', first, last, fraction)
    for ylabel, fraction in [('non-CO$_2$ fraction', True), ('non-CO$_2$ forcing (W m$^{-2}$)', False)]
    for experiment, name, first, last in columns
]
fig = plot_calibration_points(panels, data_calibrations, tracks, 'calibration-150-300-non-co2-cmip7',
                              (18/2.54, 12/2.54), ncols=len(columns))
