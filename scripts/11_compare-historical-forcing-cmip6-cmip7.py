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
# # Historical forcing in CMIP6 and CMIP7
#
# Compares the total, CO2 and non-CO2 effective radiative forcing diagnosed by script 09 for the
# historical runs of the two MIP eras. CMIP7 models use `esm-hist` where it has CO2 and `historical` otherwise
# (`cmip7_tracks.py`). CMIP6 ends in 2014 and CMIP7 in 2021, so
# the eras are compared to 2014. Forcing is relative to the pre-industrial control.
#
# Each model is one series: the mean over its longest runs. A model that does not reach the end of its
# era's historical period is left out, so that the multi-model mean has the same members in every year.
# The two ensembles contain different sets of models, so the differences of the multi-model means mix
# changes in forcing with changes in which models are included. The model-family pairs are a partial check.

# %%
import os
import pickle

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from common.calibration_compare import load_calibrations
from common.cmip7_tracks import select_tracks
from common.palette import CALIBRATION_COLOR, SLOTS
from common.paths import plot_path

# %%
pl.style.use('../defaults.mplstyle')

# %%
eras = {
    'CMIP6': {
        'pickle': '../output/results_historical.pickle',
        'last_year': 2014,
        # offset in 1pctCO2 and a warm-started historical run, as in script 10
        'exclude': ['KIOST-ESM'],
        'color': SLOTS[0],
    },
    'CMIP7': {
        'pickle': '../output/results_historical_cmip7.pickle',
        'last_year': 2021,
        'exclude': [],
        'color': SLOTS[1],
    },
}
variables = {'forcing_fitted': 'Total', 'forcing_co2': 'CO$_2$', 'forcing_nonco2': 'Non-CO$_2$'}
periods = [('1850-1900', 1850, 1900), ('1995-2014', 1995, 2014), ('2005-14', 2005, 2014), ('2012-21', 2012, 2021)]
# (CMIP6 model, CMIP7 model) of the same model family
pairs = [
    ('ACCESS-ESM1-5', 'ACCESS-ESM1-6'),
    ('CanESM5', 'CanESM5-1'),
    ('CanESM5', 'CanESM6-0-MR'),
    ('FGOALS-g3', 'FGOALS-g3-5'),
    ('UKESM1-0-LL', 'UKESM1-3-LL'),
]


# %%
def load(era, experiment='historical', select=True):
    """For each variable, a (year x model) table of run-mean forcing."""
    cfg = eras[era]
    with open(cfg['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    if era == 'CMIP7' and select:
        data, tracks = select_tracks(data)
        print('CMIP7 models using esm-hist: ' + ', '.join(m for m, track in tracks.items() if track == 'esm'))
    years = np.arange(1850, cfg['last_year'] + 1)
    out = {variable: {} for variable in variables}
    for model, experiments in data.items():
        if model in cfg['exclude'] or experiment not in experiments:
            continue
        runs = list(experiments[experiment].values())
        length = max(len(run['forcing_fitted']) for run in runs)
        if length < len(years):
            print(f'{era}: {model} left out, ends in {1849 + length}')
            continue
        full = [run for run in runs if len(run['forcing_fitted']) == length]
        for variable in variables:
            # emissions-driven runs without their own CO2 have no CO2 or non-CO2 forcing
            values = [run[variable][:len(years)] for run in full]
            values = [v for v in values if not np.isnan(v).any()]
            if values:
                out[variable][model] = np.mean(values, axis=0)
    out = {variable: pd.DataFrame(series, index=years) for variable, series in out.items()}
    print(f"{era} {experiment}: " + ', '.join(f'{out[v].shape[1]} models ({v})' for v in variables))
    return out


forcing = {era: load(era) for era in eras}

# %%
# period means: mean and standard deviation across models
rows = []
for label, first, last in periods:
    for variable in variables:
        row = {'period': label, 'variable': variable}
        for era, cfg in eras.items():
            if last > cfg['last_year']:
                continue
            values = forcing[era][variable].loc[first:last].mean()
            row[f'{era}_mean'] = values.mean()
            row[f'{era}_std'] = values.std()
            row[f'{era}_n'] = len(values)
        if 'CMIP6_mean' in row:
            row['CMIP7-CMIP6'] = row['CMIP7_mean'] - row['CMIP6_mean']
        rows.append(row)
df_periods = pd.DataFrame(rows).set_index(['period', 'variable'])
os.makedirs('../output/tables', exist_ok=True)
df_periods.round(3).to_csv('../output/tables/historical_forcing_cmip6_cmip7.csv')
df_periods.round(2)

# %%
# CO2 and non-CO2 forcing as a proportion of the total: the ratio of period means in each model, then the mean
# and standard deviation across models, so that the two proportions add to one
rows = []
for label, first, last in periods:
    if label == '1850-1900':  # total forcing is close to zero, so proportions are meaningless
        continue
    for variable in ['forcing_co2', 'forcing_nonco2']:
        row = {'period': label, 'variable': variable}
        for era, cfg in eras.items():
            if last > cfg['last_year']:
                continue
            values = (forcing[era][variable].loc[first:last].mean()
                      / forcing[era]['forcing_fitted'].loc[first:last].mean()).dropna()
            row[f'{era}_mean'] = values.mean()
            row[f'{era}_std'] = values.std()
            row[f'{era}_n'] = len(values)
        if 'CMIP6_mean' in row:
            row['CMIP7-CMIP6'] = row['CMIP7_mean'] - row['CMIP6_mean']
        rows.append(row)
df_fractions = pd.DataFrame(rows).set_index(['period', 'variable'])
df_fractions.round(3).to_csv('../output/tables/historical_forcing_fraction_cmip6_cmip7.csv')
df_fractions.round(2)

# %%
# multi-model mean time series, with +/- 1 standard deviation across models
fig, ax = pl.subplots(1, 3, figsize=(18/2.54, 7/2.54), sharex=True, sharey=True)
for iax, (variable, title) in enumerate(variables.items()):
    for era, cfg in eras.items():
        df = forcing[era][variable]
        mean, std = df.mean(axis=1), df.std(axis=1)
        ax[iax].fill_between(df.index, mean - std, mean + std, color=cfg['color'], alpha=0.2, lw=0)
        ax[iax].plot(df.index, mean, color=cfg['color'], lw=0.8, label=f'{era} ({df.shape[1]} models)')
    ax[iax].axhline(0, ls=':', color='k', lw=0.5)
    ax[iax].set_xlim(1850, 2021)
    ax[iax].set_title(f"({'abc'[iax]}) {title}")
ax[0].set_ylabel('W m$^{-2}$')
ax[0].legend(loc='upper left', frameon=False)
fig.tight_layout()
os.makedirs('../plots', exist_ok=True)
pl.savefig(plot_path('historical-forcing-cmip6-cmip7.png'))
pl.savefig(plot_path('historical-forcing-cmip6-cmip7.pdf'))

# %%
# model-family pairs: total (solid) and non-CO2 (dashed) forcing
fig, ax = pl.subplots(2, 3, figsize=(18/2.54, 11/2.54), sharex=True, sharey=True)
ax = ax.ravel()
available = [p for p in pairs if p[0] in forcing['CMIP6']['forcing_fitted'] and p[1] in forcing['CMIP7']['forcing_fitted']]
for iax, pair in enumerate(available):
    for era, model in zip(eras, pair):
        for variable, ls in [('forcing_fitted', '-'), ('forcing_nonco2', '--')]:
            series = forcing[era][variable][model]
            ax[iax].plot(series.index, series, color=eras[era]['color'], ls=ls, lw=0.6,
                         label=f'{model}, {variables[variable].lower() if variable == "forcing_fitted" else variables[variable]}')
    ax[iax].axhline(0, ls=':', color='k', lw=0.5)
    ax[iax].set_xlim(1850, 2021)
    ax[iax].set_title(f"({'abcdef'[iax]}) {pair[0]} / {pair[1]}", fontsize=6)
    ax[iax].legend(loc='upper left', frameon=False, fontsize=4.5)
for a in ax[len(available):]:
    a.set_visible(False)
for a in ax[::3]:
    a.set_ylabel('W m$^{-2}$')
fig.tight_layout()
pl.savefig(plot_path('historical-forcing-cmip6-cmip7-pairs.png'))
pl.savefig(plot_path('historical-forcing-cmip6-cmip7-pairs.pdf'))

# %% [markdown]
# ## With the emissions-driven runs
#
# Compares the two CMIP7 tracks: `historical` for every model that ran it, and `esm-hist`, where CO2 forcing comes from each run's own CO2
# (CMIP6 has no `esm-hist` results here). Fewer models have CO2 and non-CO2 forcing than total forcing for
# `esm-hist`, so the number of models is given in each panel.

# %%
esm = load('CMIP7', 'esm-hist', select=False)
concentration = load('CMIP7', select=False)
lines = [
    ('CMIP6 historical', forcing['CMIP6'], eras['CMIP6']['color']),
    ('CMIP7 historical', concentration, eras['CMIP7']['color']),
    ('CMIP7 esm-hist', esm, SLOTS[2]),
]
fig, ax = pl.subplots(1, 3, figsize=(18/2.54, 7/2.54), sharex=True, sharey=True)
for iax, (variable, title) in enumerate(variables.items()):
    for label, data, color in lines:
        df = data[variable]
        mean, std = df.mean(axis=1), df.std(axis=1)
        ax[iax].fill_between(df.index, mean - std, mean + std, color=color, alpha=0.15, lw=0)
        ax[iax].plot(df.index, mean, color=color, lw=0.6, label=f'{label} ({df.shape[1]} models)')
    ax[iax].axhline(0, ls=':', color='k', lw=0.5)
    ax[iax].set_xlim(1850, 2021)
    ax[iax].set_title(f"({'abc'[iax]}) {title}")
    ax[iax].legend(loc='upper left', frameon=False, fontsize=5)
ax[0].set_ylabel('W m$^{-2}$')
fig.tight_layout()
pl.savefig(plot_path('historical-forcing-cmip6-cmip7-esm-hist.png'))
pl.savefig(plot_path('historical-forcing-cmip6-cmip7-esm-hist.pdf'))

# %% [markdown]
# ## 150-year, 300-year and full-length EBM calibrations
#
# Top: CMIP7 multi-model mean with the 150-year and 300-year calibrations, for the models that have both.
# Middle: the 300-year minus 150-year difference in each of those models. Bottom: full-length minus 150-year,
# for the models run beyond 300 years. One track per model. There is no multi-model mean of the full-length
# calibration, as it covers fewer models.

# %%
data_calibrations, tracks = load_calibrations('historical')
years = np.arange(1850, 2022)


def run_mean_series(results, variable):
    """(year x model) table of run-mean `variable` from the CMIP7 historical period."""
    return pd.DataFrame({
        model: np.mean([run[variable][:len(years)] for run in experiments['historical'].values()], axis=0)
        for model, experiments in results.items()
    }, index=years)


fig, ax = pl.subplots(3, 3, figsize=(18/2.54, 15/2.54), sharex=True, sharey='row')
for iax, (variable, title) in enumerate(variables.items()):
    series = {label: run_mean_series(results, variable) for label, results in data_calibrations.items()}
    for label in ['150 yr', '300 yr']:
        ax[0, iax].plot(years, series[label].mean(axis=1), color=CALIBRATION_COLOR[label], lw=0.6,
                        label=f'{label} calibration ({series[label].shape[1]} models)')
    # a model keeps its colour in both difference rows
    colors = dict(zip(series['150 yr'], SLOTS))
    for irow, label in [(1, '300 yr'), (2, 'full')]:
        for model in series[label]:
            name = f'{model} (esm)' if tracks[model] == 'esm' else model
            ax[irow, iax].plot(years, series[label][model] - series['150 yr'][model], color=colors[model],
                               lw=0.5, label=name)
    ax[0, iax].set_title(f"({'abc'[iax]}) {title}")
    ax[1, iax].set_title(f"({'def'[iax]}) {title}, 300 yr $-$ 150 yr")
    ax[2, iax].set_title(f"({'ghi'[iax]}) {title}, full $-$ 150 yr")
    for a in ax[:, iax]:
        a.axhline(0, ls=':', color='k', lw=0.5)
        a.set_xlim(1850, 2021)
# the two difference rows share one scale, so that their sizes compare
limits = np.array([ax[1, 0].get_ylim(), ax[2, 0].get_ylim()])
for row in (1, 2):
    ax[row, 0].set_ylim(limits[:, 0].min(), limits[:, 1].max())
for a in ax[:, 0]:
    a.set_ylabel('W m$^{-2}$')
ax[0, 0].legend(loc='upper left', frameon=False, fontsize=5)
for a in ax[1:, 0]:
    a.legend(loc='upper left', frameon=False, fontsize=4, ncol=2)
fig.tight_layout()
pl.savefig(plot_path('calibration-150-300-historical-timeseries-cmip7.png'))
pl.savefig(plot_path('calibration-150-300-historical-timeseries-cmip7.pdf'))
