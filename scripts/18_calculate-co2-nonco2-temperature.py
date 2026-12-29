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
# # Temperature contribution from CO2 and non-CO2 forcing
#
# Drives each model's calibrated two-layer EBM separately with the CO2 forcing and the
# non-CO2 forcing derived in scripts 09, 13 and 14. The EBM is linear, so
# `temperature_co2 + temperature_nonco2 == temperature_fitted` (checked below).
#
# The same is done for CMIP7 (EBM calibrations from the first 150 years of abrupt-4xCO2, one per model,
# forcing from scripts 09, 13 and 14). CMIP7 outputs have a `_cmip7` suffix.
#
# Outputs:
# - `../output/results_temperature_attribution.pickle`: per model/scenario/run time series
#   (annual, from 1850) of `temperature_co2`, `temperature_nonco2`
# - `../output/tables/temperature_2014_2100_multimodel.csv` (CMIP7: `temperature_2021_2100_multimodel_cmip7.csv`): multi-model mean and range of
#   total warming and warming from CO2 and non-CO2 forcing in 2014 (historical) and 2100 (scenarios),
#   summarised in the same way as the forcing table from script 17

# %%
import os
import pickle

import numpy as np
import pandas as pd
from fair.energy_balance_model import EnergyBalanceModel

from common.cmip7_tracks import select_tracks
from common.latex_tables import latex_table
from common.scenario_sets import (ALL, CAPTION_NOTE, CMIP7_ALL, CMIP7_CORE, CMIP7_SCENARIO_SETS, FILLED, PICKLE_SUFFIX,
                           SCENARIO_SETS)

# %%
eras = {
    'CMIP6': {
        'pickle': f'../output/results_scenarios{PICKLE_SUFFIX}.pickle',
        'ebm_file': '../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv',
        'out_pickle': f'../output/results_temperature_attribution{PICKLE_SUFFIX}.pickle',
        'out_table': '../output/tables/temperature_2014_2100_multimodel.csv',
        'scenarios': ALL,
        'hist_slice': slice(0, 165),    # 1850-2014
        'scen_slice': slice(165, 251),  # 2015-2100
        'hist_year': 2014,
        # windows for the non-CO2 share: label -> (experiment, slice)
        'windows': {'historical': ('historical', slice(155, 165))},  # 2005-14
        'scen_window': slice(241, 251),  # 2091-2100
    },
    'CMIP7': {
        'pickle': f'../output/results_scenarios_cmip7{PICKLE_SUFFIX}.pickle',
        'ebm_file': '../output/calibrations/4xCO2_cummins_ebm2_cmip7.csv',
        'out_pickle': f'../output/results_temperature_attribution_cmip7{PICKLE_SUFFIX}.pickle',
        'out_table': '../output/tables/temperature_2021_2100_multimodel_cmip7.csv',
        'scenarios': CMIP7_ALL,
        'hist_slice': slice(0, 172),    # 1850-2021
        'scen_slice': slice(172, 251),  # 2022-2100
        'hist_year': 2021,
        'windows': {'historical 2005-14': ('historical', slice(155, 165)),
                    'historical 2012-21': ('historical', slice(162, 172))},
        'scen_window': slice(241, 251),  # 2091-2100
    },
}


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


def get_series(run_data, variable):
    if variable == 'temperature_total':
        return run_data['temperature_co2'] + run_data['temperature_nonco2']
    return run_data[variable]


def summarise(series):
    arr = np.array(list(series.values()))
    return arr.mean(axis=0), arr.min(axis=0), arr.max(axis=0)


# %%
def attribute(era):
    """Drive each model's EBM with its CO2 and non-CO2 forcing separately."""
    cfg = eras[era]
    with open(cfg['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    ebm_df = pd.read_csv(cfg['ebm_file'])
    # one calibration per model (CMIP7 FGOALS-g3-5 has two members; use the first, as in script 09)
    ebm_df = ebm_df.drop_duplicates(subset='model', keep='first').set_index('model')

    if era == 'CMIP6':
        # same exclusion as script 24: odd offset in 1pctCO2 and a warm-started historical run
        data.pop('KIOST-ESM', None)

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

    os.makedirs('../output/tables', exist_ok=True)
    with open(cfg['out_pickle'], 'wb') as handle:
        pickle.dump(results, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return results


# %%
def model_means(results, scenario, variable, sl, n_years):
    """One mean series per model (averaged over runs), relative to pre-industrial.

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
            series[model] = full[sl]
    return series


def summary_table(results, cfg):
    """Multi-model mean and range (min to max across model means) at the end of the historical period and in 2100.

    Warming is relative to pre-industrial (the piControl state the EBM starts from), as the forcing is."""
    n_hist = cfg['hist_slice'].stop
    n_scen = cfg['scen_slice'].stop - cfg['scen_slice'].start
    variables = {'temperature_total': 'total', 'temperature_co2': 'co2', 'temperature_nonco2': 'non-co2'}
    rows = []
    for variable, label in variables.items():
        hist = model_means(results, 'historical', variable, cfg['hist_slice'], n_hist)
        mean, lo, hi = summarise(hist)
        rows.append((label, 'historical', cfg['hist_year'], len(hist), mean[-1], lo[-1], hi[-1]))
        for scenario in cfg['scenarios']:
            scen = model_means(results, scenario, variable, cfg['scen_slice'], n_scen)
            mean, lo, hi = summarise(scen)
            rows.append((label, scenario, 2100, len(scen), mean[-1], lo[-1], hi[-1]))
    return pd.DataFrame(rows, columns=['variable', 'scenario', 'year', 'n_models', 'mean', 'min', 'max'])


def non_co2_share(results, cfg):
    """Per-model non-CO2 share of warming, as script 15 does for forcing.

    For each run the ratio of the mean non-CO2 warming to the mean total warming over the last 10 years of
    the period, relative to pre-industrial; runs with a NaN ratio are dropped and the rest averaged to one value
    per model."""
    windows = dict(cfg['windows'])
    windows.update({scenario: (scenario, cfg['scen_window']) for scenario in cfg['scenarios']})
    out = {}
    for model in results:
        out[model] = {}
        for column, (experiment, window) in windows.items():
            if experiment not in results[model]:
                continue
            ratios = []
            for run_data in results[model][experiment].values():
                t_nonco2 = run_data['temperature_nonco2']
                t_total = get_series(run_data, 'temperature_total')
                if len(t_total) < window.stop:
                    continue
                ratios.append(t_nonco2[window].mean() / t_total[window].mean())
            ratios = [r for r in ratios if not np.isnan(r)]
            if len(ratios) > 0:
                out[model][column] = np.mean(ratios)
    return pd.DataFrame(out).T[list(windows)]


# %%
results_cmip6 = attribute('CMIP6')

# same exclusions as script 17 (guarded in case they have already been dropped upstream)
for model, scenario, run in [
    ('E3SM-1-0', 'historical', 'r1i1p1f1'),
    ('E3SM-1-0', 'historical', 'r4i1p1f1'),
    ('EC-Earth3-Veg', 'historical', 'r10i1p1f1'),
]:
    results_cmip6.get(model, {}).get(scenario, {}).pop(run, None)
for model in [] if FILLED else ['MPI-ESM-1-2-HAM', 'BCC-ESM1']:  # filled: replaced by script 22
    results_cmip6.get(model, {}).pop('ssp370', None)

# %%
df_summary_cmip6 = summary_table(results_cmip6, eras['CMIP6'])
df_summary_cmip6

# %%
non_co2_fraction_mean_df = non_co2_share(results_cmip6, eras['CMIP6'])
non_co2_fraction_mean_df

# %%
non_co2_fraction_mean_df.mean()

# %%
non_co2_fraction_mean_df.quantile((0.05, 0.5, 0.95))

# %%
non_co2_fraction_mean_df.sort_values('historical')

# %%
summaries_cmip6 = {}
for suffix, scenarios in SCENARIO_SETS.items():
    summaries_cmip6[suffix] = df_summary_cmip6[df_summary_cmip6['scenario'].isin(['historical'] + scenarios)]
    root, ext = os.path.splitext(eras['CMIP6']['out_table'])
    summaries_cmip6[suffix].round(3).to_csv(f'{root}{suffix}{ext}', index=False)
print(df_summary_cmip6.round(3).to_string(index=False))

# %% [markdown]
# ## CMIP7
#
# Calibrations are the first-150-year fits, one per model. The `esm-hist` and `esm-scen7-*` runs are included
# in the attribution pickle where they have CO2 (see script 09). The summary tables use one track per model,
# `esm-*` where it has CO2 and concentration-driven otherwise (`cmip7_tracks.py`), as scripts 15 and 17 do.

# %%
results_cmip7 = attribute('CMIP7')
selected_cmip7, tracks_cmip7 = select_tracks(results_cmip7)
tracks_cmip7

# %%
df_summary_cmip7 = summary_table(selected_cmip7, eras['CMIP7'])
df_summary_cmip7

# %%
non_co2_fraction_cmip7_df = non_co2_share(selected_cmip7, eras['CMIP7'])
non_co2_fraction_cmip7_df.round(3)

# %%
non_co2_fraction_cmip7_df.mean()

# %%
summaries_cmip7 = {}
for suffix, scenarios in CMIP7_SCENARIO_SETS.items():
    summaries_cmip7[suffix] = df_summary_cmip7[df_summary_cmip7['scenario'].isin(['historical'] + scenarios)]
    root, ext = os.path.splitext(eras['CMIP7']['out_table'])
    summaries_cmip7[suffix].round(3).to_csv(f'{root}{suffix}{ext}', index=False)
print(df_summary_cmip7.round(3).to_string(index=False))

# %% [markdown]
# ## LaTeX table
#
# Warming for both eras, laid out like the forcing table of script 17.


# %%
def historical_values(results, cfg, year):
    """(mean, min, max) across models of total, CO2 and non-CO2 warming in one historical year."""
    values = []
    for variable in ['temperature_total', 'temperature_co2', 'temperature_nonco2']:
        hist = model_means(results, 'historical', variable, cfg['hist_slice'], cfg['hist_slice'].stop)
        values.append(tuple(x[year - 1850] for x in summarise(hist)))
    return values


# %%
cmip7_2014 = historical_values(selected_cmip7, eras['CMIP7'], 2014)
for suffix, summary in summaries_cmip6.items():
    table = latex_table(
        summary, summaries_cmip7[suffix], cmip7_2014,
        heading='Warming relative to pre-industrial (K)',
        caption=(r'Year 2014 (end of historical period) and year 2100 warming contributions estimated using the '
                 r'two-layer EBM. Central estimate is the multi-model mean, bracketed ranges show the full model '
                 r'spread.' + CAPTION_NOTE),
        label=f'tab:warming-cmip6-cmip7{suffix}',
    )
    with open(f'../output/tables/warming_cmip6_cmip7{suffix}.tex', 'w') as handle:
        handle.write(table)
    print(table)
