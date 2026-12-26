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

from scenario_fit import run_era


# %% [markdown]
# # Fit the forcing in the CMIP7 scenario runs
#
# Each scenario run is joined to its historical run and the forcing over the whole period is fitted as in
# script 07 (see `scenario_fit.py`). CMIP6 is in script 11.
#
# `scen7-h`, `scen7-hl`, `scen7-m` and `scen7-vl` are joined to the `historical` run with the same
# realisation, `i` and `p` index (the forcing index can differ, e.g. UKESM1-3-LL scenarios are f1 and its
# historical runs f2), and the emissions-driven `esm-scen7-*` runs are joined to `esm-hist`. History ends in
# 2021; scenarios run 2022-2100 (ACCESS-ESM1-6 files that go to 2150 are cut at 2100). CO2 for the split: the
# prescribed scenario concentration for `scen7-*`, the run's own CO2 for `esm-scen7-*` (NaN where the run has
# none). A scenario with no data files is skipped.

# %%
SCENARIOS = ['h', 'hl', 'm', 'vl']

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
    },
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
    if scenario.startswith(('scen7', 'esm-scen7')) and len(runs) > 0
}).T
