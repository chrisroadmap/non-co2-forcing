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
# # Temperature contribution from CO2 and non-CO2 forcing
#
# Drives each model's calibrated two-layer EBM separately with the CO2 forcing and the
# non-CO2 forcing derived in scripts 04 and 07. The EBM is linear, so
# `temperature_co2 + temperature_nonco2 == temperature_fitted` (checked below).
#
# Outputs:
# - `../output/results_temperature_attribution.pickle`: per model/scenario/run time series
#   (annual, from 1850) of `temperature_co2`, `temperature_nonco2`
# - `../output/tables/temperature_2014_2100_multimodel.csv`: multi-model mean and range of
#   total warming and warming from CO2 and non-CO2 forcing in 2014 (historical) and 2100 (scenarios),
#   summarised in the same way as the forcing table from script 13

# %%
import os
import pickle

import numpy as np
import pandas as pd
from fair.energy_balance_model import EnergyBalanceModel

# %%
with open('../output/results_scenarios.pickle', 'rb') as handle:
    data = pickle.load(handle)

ebm_df = pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv').set_index('model')

# same exclusion as script 09: odd offset in 1pctCO2 and a warm-started historical run
data.pop('KIOST-ESM', None)


# %%
def run_ebm(forcing, pars):
    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[pars.C1, pars.C2],
        ocean_heat_transfer=[pars.kappa1, pars.kappa2],
        deep_ocean_efficacy=pars.epsilon,
        gamma_autocorrelation=1000,
    )
    ebm.add_forcing(forcing, timestep=1)
    ebm.run()
    return ebm.temperature[:, 0]


# %%
results = {}
for model, experiments in data.items():
    pars = ebm_df.loc[model]
    results[model] = {}
    for experiment, runs in experiments.items():
        results[model][experiment] = {}
        for run, d in runs.items():
            if np.isnan(d['forcing_co2']).any() or np.isnan(d['forcing_nonco2']).any():
                continue
            t_co2 = run_ebm(d['forcing_co2'], pars)
            t_nonco2 = run_ebm(d['forcing_nonco2'], pars)

            # linearity: the two pieces must reconstruct the temperature from the total forcing
            np.testing.assert_allclose(
                t_co2 + t_nonco2, d['temperature_fitted'], atol=1e-4,
                err_msg=f'{model} {experiment} {run}: CO2 + non-CO2 != total',
            )
            results[model][experiment][run] = {'temperature_co2': t_co2, 'temperature_nonco2': t_nonco2}

# %%
os.makedirs('../output/tables', exist_ok=True)
with open('../output/results_temperature_attribution.pickle', 'wb') as handle:
    pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)

# %%
# Summary in the same way as script 13: runs are averaged to one series per model, the
# multi-model mean and range (min to max across model means) are taken in 2014 (historical)
# and 2100 (scenarios). Warming is relative to each model's own 1850-1900 mean.

# same exclusions as script 13 (guarded in case they have already been dropped upstream)
for model, scenario, run in [
    ('E3SM-1-0', 'historical', 'r1i1p1f1'),
    ('E3SM-1-0', 'historical', 'r4i1p1f1'),
    ('EC-Earth3-Veg', 'historical', 'r10i1p1f1'),
]:
    results.get(model, {}).get(scenario, {}).pop(run, None)
for model in ['MPI-ESM-1-2-HAM', 'BCC-ESM1']:
    results.get(model, {}).pop('ssp370', None)

scenarios = ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']
hist_slice = slice(0, 165)    # 1850-2014
scen_slice = slice(165, 251)  # 2015-2100
baseline = slice(0, 51)       # 1850-1900


def get_series(run_data, variable):
    if variable == 'temperature_total':
        return run_data['temperature_co2'] + run_data['temperature_nonco2']
    return run_data[variable]


def model_means(scenario, variable, sl, n_years):
    """One mean series per model (averaged over runs), relative to 1850-1900.

    Runs that do not cover the full period are skipped.
    """
    series = {}
    for model in results:
        if scenario not in results[model]:
            continue
        runs = [
            get_series(run_data, variable)
            for run_data in results[model][scenario].values()
            if len(get_series(run_data, variable)[sl]) == n_years
        ]
        if len(runs) > 0:
            n_common = min(len(r) for r in runs)
            full = np.mean([r[:n_common] for r in runs], axis=0)
            series[model] = (full - full[baseline].mean())[sl]
    return series


def summarise(series):
    arr = np.array(list(series.values()))
    return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0)


variables = {'temperature_total': 'total', 'temperature_co2': 'co2', 'temperature_nonco2': 'non-co2'}
rows = []
for variable, label in variables.items():
    hist = model_means('historical', variable, hist_slice, 165)
    mean, lo, hi = summarise(hist)
    rows.append((label, 'historical', 2014, len(hist), mean[-1], lo[-1], hi[-1]))
    for scenario in scenarios:
        scen = model_means(scenario, variable, scen_slice, 86)
        mean, lo, hi = summarise(scen)
        rows.append((label, scenario, 2100, len(scen), mean[-1], lo[-1], hi[-1]))

df_summary = pd.DataFrame(rows, columns=['variable', 'scenario', 'year', 'n_models', 'mean', 'min', 'max'])
df_summary

# %%
# Per-model non-CO2 share of warming, as script 08 does for forcing: for each run the ratio of
# the mean non-CO2 warming to the mean total warming over the last 10 years of the period
# (2005-2014 historical, 2091-2100 scenarios), relative to 1850-1900; runs with a NaN ratio are
# dropped and the rest averaged to one value per model.
windows = {'historical': slice(155, 165)}
windows.update({scenario: slice(241, 251) for scenario in scenarios})

non_co2_fraction_mean = {}
for model in results:
    non_co2_fraction_mean[model] = {}
    for scenario in ['historical'] + scenarios:
        if scenario not in results[model]:
            continue
        ratios = []
        for run_data in results[model][scenario].values():
            t_nonco2 = run_data['temperature_nonco2']
            t_total = get_series(run_data, 'temperature_total')
            if len(t_total) < windows[scenario].stop:
                continue
            t_nonco2 = t_nonco2 - t_nonco2[baseline].mean()
            t_total = t_total - t_total[baseline].mean()
            ratios.append(t_nonco2[windows[scenario]].mean() / t_total[windows[scenario]].mean())
        ratios = [r for r in ratios if not np.isnan(r)]
        if len(ratios) > 0:
            non_co2_fraction_mean[model][scenario] = np.mean(ratios)

non_co2_fraction_mean_df = pd.DataFrame(non_co2_fraction_mean).T[['historical'] + scenarios]

# %%
non_co2_fraction_mean_df

# %%
non_co2_fraction_mean_df.mean()

# %%
non_co2_fraction_mean_df.quantile((0.05, 0.5, 0.95))

# %%
non_co2_fraction_mean_df.sort_values('historical')

# %%
df_summary.round(3).to_csv('../output/tables/temperature_2014_2100_multimodel.csv', index=False)
print(df_summary.round(3).to_string(index=False))
