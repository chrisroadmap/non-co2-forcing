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
# # EBM forcing fit for the scenario extensions beyond 2100
#
# Repeats the forcing fit of 13_estimate-total-future-forcing-cmip6.py for every run whose CMIP6 data
# extend to 2200 or later (to 2299/2300 or 2500), using the full length of the data, and plots
# temperature and TOA imbalance (CMIP6 model vs EBM fit, ensemble members and ensemble mean) in
# one A4-sized figure, one panel pair per model and scenario. Nothing is written to
# results_scenarios.pickle.

# %%
import glob
import pickle
from pathlib import PurePath

import numpy as np
import pandas as pd
import matplotlib.pyplot as pl

from common.paths import plot_path

from fair.energy_balance_model import EnergyBalanceModel

# %%
pl.style.use('../defaults.mplstyle')

# %%
with open('../output/results_historical.pickle', 'rb') as handle:
    data = pickle.load(handle)
ebm_df = pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv')
sigma_lookup = pd.read_csv('../output/calibrations/piControl_sigma_cmip6.csv', index_col='model')
df_co2_conc_ssp = pd.read_csv('../data/ssp_co2_concentration.csv', index_col=0)

# %%
scenarios = ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']
fullnames = {
    'ssp119': 'SSP1-1.9',
    'ssp126': 'SSP1-2.6',
    'ssp245': 'SSP2-4.5',
    'ssp370': 'SSP3-7.0',
    'ssp585': 'SSP5-8.5',
}
colors = {
    'ssp119': '#00a9cf',
    'ssp126': '#003466',
    'ssp245': '#f69320',
    'ssp370': '#df0000',
    'ssp585': '#980002',
}
MIN_LAST_YEAR = 2200  # extension runs end 2299, 2300 or 2500 (a few others end 2101: not extensions)

overrides = {model: '*' for model in data}
overrides['GISS-E2-1-G'] = 'r*i1p1f2'
overrides['GISS-E2-1-H'] = 'r*i1p1f2'
overrides['CanESM5'] = 'r*i1p2f1'
del data['KIOST-ESM']  # as in 07


# %%
# --- fitting functions, as in script 09 ---
def make_ebm(C1, C2, kappa1, kappa2, epsilon):
    return EnergyBalanceModel(
        ocean_heat_capacity=[C1, C2],
        ocean_heat_transfer=[kappa1, kappa2],
        deep_ocean_efficacy=epsilon,
        gamma_autocorrelation=1000,
    )


def response_matrices(n, C1, C2, kappa1, kappa2, epsilon):
    impulse = np.zeros(n)
    impulse[0] = 1.0
    ebm = make_ebm(C1, C2, kappa1, kappa2, epsilon)
    ebm.add_forcing(impulse, timestep=1)
    ebm.run()
    kernel_T = ebm.temperature[:, 0]
    kernel_N = ebm.toa_imbalance
    lag = np.arange(n)[:, None] - np.arange(n)[None, :]
    valid = lag >= 0
    lag = np.where(valid, lag, 0)
    return np.where(valid, kernel_T[lag], 0.0), np.where(valid, kernel_N[lag], 0.0)


def solve_forcing(tas_truth, rndt_truth, sigma_T, sigma_N, C1, C2, kappa1, kappa2, epsilon):
    n = len(tas_truth)
    A_T, A_N = response_matrices(n, C1, C2, kappa1, kappa2, epsilon)
    A = np.vstack([A_T / sigma_T, A_N / sigma_N])
    y = np.concatenate([tas_truth / sigma_T, rndt_truth / sigma_N])
    forcing, *_ = np.linalg.lstsq(A, y, rcond=None)
    chi2 = np.sum(((A_T @ forcing - tas_truth) / sigma_T) ** 2 + ((A_N @ forcing - rndt_truth) / sigma_N) ** 2)
    return forcing, chi2


# 1850 CO2 concentration (ppm), from the concentration file
X0 = df_co2_conc_ssp.loc[1850, 'ssp245']


def myhre(x, alpha, x0=X0):
    return alpha * np.log(x / x0)


# %%
results = {}  # (model, scenario) -> {run: dict}
for model in data:
    p = ebm_df.loc[ebm_df['model'] == model].iloc[0]
    C1, C2, kappa1, kappa2, epsilon = p[['C1', 'C2', 'kappa1', 'kappa2', 'epsilon']]
    sigma_T = sigma_lookup.loc[model, 'sigma_T']
    sigma_N = sigma_lookup.loc[model, 'sigma_N']
    for scenario in scenarios:
        for file in glob.glob(f"../data/cmip6-hbf/cmip_data/{model}/{scenario}/*{overrides[model]}*.csv"):
            run = PurePath(file).parts[6].split('_')[2]
            if run not in data[model]['historical']:
                continue
            scen_df = pd.read_csv(file, index_col=0)
            if scen_df.index.max() < MIN_LAST_YEAR:
                continue
            rndt = (scen_df['rsdt'] - scen_df['rsut'] - scen_df['rlut']).values
            n = 165 + len(scen_df)
            toa = np.concatenate([data[model]['historical'][run]['toa_truth'][:165], rndt])
            tas = np.concatenate([data[model]['historical'][run]['temperature_truth'][:165], scen_df['tas'].values])
            forcing, chi2 = solve_forcing(tas, toa, sigma_T, sigma_N, C1, C2, kappa1, kappa2, epsilon)
            ebm = make_ebm(C1, C2, kappa1, kappa2, epsilon)
            ebm.add_forcing(forcing, timestep=1)
            ebm.run()
            co2_forcing = myhre(df_co2_conc_ssp[scenario].values[:n], p['F_4xCO2'] / np.log(4))
            results.setdefault((model, scenario), {})[run] = {
                'years': np.arange(1850, 1850 + n),
                'temperature_truth': tas,
                'temperature_fitted': ebm.temperature[:, 0],
                'toa_truth': toa,
                'toa_fitted': ebm.toa_imbalance,
                'forcing': forcing,
                'forcing_nonco2': forcing - co2_forcing,
                'chi2': chi2,
                'sigma_T': sigma_T,
                'sigma_N': sigma_N,
            }
len(results), sum(len(v) for v in results.values())

# %% [markdown]
# ## Fit quality
#
# chi2 per datum = chi2 / (2 n_years); for a perfect noise-limited fit this is about 1.
# RMSE is over the extension period only (after 2100).

# %%
rows = []
for (model, scenario), runs in results.items():
    for run, r in runs.items():
        after = r['years'] > 2100
        rows.append({
            'model': model,
            'scenario': scenario,
            'run': run,
            'last_year': r['years'][-1],
            'chi2_per_datum': r['chi2'] / (2 * len(r['years'])),
            'rmse_T_after_2100': np.sqrt(np.mean((r['temperature_truth'] - r['temperature_fitted'])[after] ** 2)),
            'rmse_N_after_2100': np.sqrt(np.mean((r['toa_truth'] - r['toa_fitted'])[after] ** 2)),
            'bias_N_after_2100': np.mean((r['toa_truth'] - r['toa_fitted'])[after]),
        })
summary = pd.DataFrame(rows)
summary_combo = summary.groupby(['model', 'scenario']).agg(
    n_runs=('run', 'count'),
    last_year=('last_year', 'max'),
    chi2_per_datum=('chi2_per_datum', 'median'),
    rmse_T=('rmse_T_after_2100', 'median'),
    rmse_N=('rmse_N_after_2100', 'median'),
    bias_N=('bias_N_after_2100', 'median'),
).sort_values('chi2_per_datum', ascending=False)
summary_combo.round(3)

# %% [markdown]
# ## Combined diagnostic figure
#
# One row per model and scenario, ordered by fit quality (worst first, by median chi2 per datum).
# Columns: temperature and TOA imbalance. Coloured: CMIP6 model; black: EBM fit. Thin lines are
# individual ensemble members; thick coloured line: model ensemble mean; black dashed: EBM fit mean.

# %%
def ensemble_mean(runs, key):
    """Mean over runs at each year; runs may have different lengths."""
    n = max(len(r[key]) for r in runs.values())
    arr = np.full((len(runs), n), np.nan)
    for i, r in enumerate(runs.values()):
        arr[i, :len(r[key])] = r[key]
    return np.nanmean(arr, axis=0)


# %%
# two blocks of (T, N) side by side, filled down the left block first, to fit on an A4 page
order = list(summary_combo.index)
n_block_rows = int(np.ceil(len(order) / 2))
fig, ax = pl.subplots(n_block_rows, 4, figsize=(18/2.54, 25/2.54), squeeze=False)
for a in ax.ravel():
    a.set_visible(False)
for i, (model, scenario) in enumerate(order):
    block, irow = divmod(i, n_block_rows)
    runs = results[(model, scenario)]
    for icol, var in enumerate(['temperature', 'toa']):
        a = ax[irow, 2 * block + icol]
        a.set_visible(True)
        for r in runs.values():
            a.plot(r['years'], r[f'{var}_truth'], color=colors[scenario], lw=0.3, alpha=0.5)
            a.plot(r['years'], r[f'{var}_fitted'], color='k', lw=0.3, alpha=0.5)
        years = np.arange(1850, 1850 + max(len(r[f'{var}_truth']) for r in runs.values()))
        a.plot(years, ensemble_mean(runs, f'{var}_truth'), color=colors[scenario], lw=2)
        a.plot(years, ensemble_mean(runs, f'{var}_fitted'), color='k', lw=0.9, ls=(0, (3, 2)))
        a.set_xlim(1850, years[-1])
        a.tick_params(labelsize=6)
    row = summary_combo.loc[(model, scenario)]
    ax[irow, 2 * block].text(
        0.97, 0.04, f'{model}\n{fullnames[scenario]} ({int(row.n_runs)} run{"s" if row.n_runs > 1 else ""})',
        transform=ax[irow, 2 * block].transAxes, ha='right', va='bottom', fontsize=5.5,
    )
for block in range(2):
    ax[0, 2 * block].set_title('T (K)', fontsize=7)
    ax[0, 2 * block + 1].set_title('N (W m$^{-2}$)', fontsize=7)
fig.supxlabel('Year', fontsize=7)
fig.tight_layout()
pl.savefig(plot_path('extension-scenarios-combined.png'), dpi=200)
pl.savefig(plot_path('extension-scenarios-combined.pdf'))

# %%
