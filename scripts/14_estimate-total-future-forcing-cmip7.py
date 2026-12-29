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
import numpy as np
import pandas as pd

from common.calibration_compare import VARIABLES, load_calibrations, window_means
from common.scenario_fit import run_era
from common.scenario_sets import CMIP7_BRANCH_YEAR, CMIP7_POLMIP, CMIP7_SCENARIO_SETS


# %% [markdown]
# # Fit the forcing in the CMIP7 scenario runs
#
# Each scenario run is joined to its historical run and the forcing over the whole period is fitted as in
# script 09 (see `scenario_fit.py`). CMIP6 is in script 13.
#
# `scen7-h`, `scen7-hl`, `scen7-m` and `scen7-vl` are joined to the `historical` run with the same
# realisation, `i` and `p` index (the forcing index can differ, e.g. UKESM1-3-LL scenarios are f1 and its
# historical runs f2), and the emissions-driven `esm-scen7-*` runs are joined to `esm-hist`. History ends in
# 2021; scenarios run 2022-2100 (ACCESS-ESM1-6 files that go to 2150 are cut at 2100). CO2 for the split: the
# prescribed scenario concentration for `scen7-*`, the run's own CO2 for `esm-scen7-*` (NaN where the run has
# none). A scenario with no data files is skipped.
#
# The PolMIP scenarios `SSP2-com-CMIP7` (branches in 2022) and `vl-cf` (in 2016) are treated the same way, except
# that their member numbers differ from those of their historical parents.

# %%
SCENARIOS = ['h', 'hl', 'm', 'vl']

# FGOALS-g3-5 PolMIP member -> parent historical member, from the files' `parent_variant_label`
FGOALS_POLMIP_PARENTS = {'r1i1p1f1': 'r8i1p1f1', 'r2i1p1f1': 'r7i1p1f1', 'r3i1p1f1': 'r3i1p1f1', 'r4i1p1f1': 'r9i1p1f1'}

cfg = {
    'historical_pickle': '../output/results_historical_cmip7.pickle',
    'ebm_file': '../output/calibrations/4xCO2_cummins_ebm2_cmip7.csv',
    'sigma_file': '../output/calibrations/piControl_sigma_cmip7.csv',
    'data_dir': '../data/cmip7_anomalies/cmip_data',
    'out_pickle': '../output/results_scenarios_cmip7.pickle',
    'co2_file': '../data/cmip7_co2_concentration.csv',
    'n_history': 172,  # 1850-2021
    'last_year': 2100,
    'scenarios': {
        **{f'scen7-{s}': ('historical', f'scen7-{s}') for s in SCENARIOS},
        **{f'esm-scen7-{s}': ('esm-hist', None) for s in SCENARIOS},
        **{s: ('historical', s) for s in CMIP7_POLMIP},
        **{f'esm-{s}': ('esm-hist', None) for s in CMIP7_POLMIP},
    },
    'branch_years': {f'{esm}{s}': year for s, year in CMIP7_BRANCH_YEAR.items() for esm in ['', 'esm-']},
    'parent_runs': {('FGOALS-g3-5', s): FGOALS_POLMIP_PARENTS for s in CMIP7_POLMIP},
}

# %%
data_cmip7 = run_era('cmip7', cfg)

# %%
# CMIP7 summary: runs joined per model and scenario, and mean fitted forcing in 2081-2100
pd.DataFrame({
    (model, scenario): {
        'n_runs': len(runs),
        'forcing_2081_2100': np.mean([r['forcing_fitted'][-20:].mean() for r in runs.values()]),
        'nonco2_2081_2100': np.mean([r['forcing_nonco2'][-20:].mean() for r in runs.values()]),
    }
    for model, d in data_cmip7.items()
    for scenario, runs in d.items()
    if scenario in cfg['scenarios'] and len(runs) > 0
}).T

# %% [markdown]
# ## 300-year and full-length calibrations
#
# The same fit with the EBM calibrated to 300 years, or the full length (runs beyond 300 years), of
# abrupt-4xCO2 (history from script 09), for the models that have those calibrations, and the effect on the
# forcing in 2081-2100.

# %%
for suffix in ['_300yr', '_full']:
    run_era('cmip7', {
        **cfg,
        'historical_pickle': f'../output/results_historical_cmip7{suffix}.pickle',
        'ebm_file': f'../output/calibrations/4xCO2_cummins_ebm2_cmip7{suffix}.csv',
        'out_pickle': f'../output/results_scenarios_cmip7{suffix}.pickle',
        'diagnostics': False,
    })

# %%
# per model and scenario (one track per model, the same runs for each calibration): 2081-2100 means
data_calibrations, tracks = load_calibrations('scenarios')
rows = []
for scenario in [f'scen7-{s}' for s in SCENARIOS] + CMIP7_POLMIP:
    for variable in VARIABLES:
        values = pd.DataFrame({
            label: window_means(results, scenario, variable, 2081, 2100)
            for label, results in data_calibrations.items()
        })
        for model, row in values.iterrows():
            rows.append({'model': model, 'track': tracks[model], 'scenario': scenario, 'variable': variable,
                         **row, '300 - 150': row['300 yr'] - row['150 yr'], 'full - 150': row['full'] - row['150 yr']})
df_calibration = pd.DataFrame(rows)
for suffix, scenarios in CMIP7_SCENARIO_SETS.items():
    df_calibration[df_calibration['scenario'].isin(scenarios)].round(3).to_csv(
        f'../output/tables/calibration_150_300_forcing_2081_2100_cmip7{suffix}.csv', index=False)

# %%
# multi-model means over all models with a 300-year calibration
df_calibration.groupby(['scenario', 'variable'], sort=False)[['150 yr', '300 yr', '300 - 150']].mean().round(3)

# %%
# multi-model means over only the models that also have a full-length calibration
df_calibration.dropna(subset=['full']).groupby(['scenario', 'variable'], sort=False)[
    ['150 yr', '300 yr', 'full', '300 - 150', 'full - 150']].mean().round(3)
