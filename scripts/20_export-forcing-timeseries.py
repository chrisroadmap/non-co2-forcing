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
# # Export the CMIP6 and CMIP7 ERF time series to CSV
#
# Diagnosed total, CO2 and non-CO2 effective radiative forcing of every model, from scripts 13 and 14, in ScmData
# layout (one timeseries per row, one column per year). Ensemble means over `n_members` runs.
#
# - `historical` and `esm-hist` cover the historical period only; scenario rows run from 1850 to 2100.
# - PolMIP scenarios (`SSP2-com-CMIP7`, `vl-cf`) keep those names; `vl-cf` leaves the historical run in 2016.
# - CMIP7 concentration-driven and emissions-driven (`esm-`) runs are both given.
# - Runs excluded from the figures (script 17) are excluded here.
# - Runs that stop early are left out, unless a model has no complete run for that experiment. Its row then ends
#   where the shortest run does.
# - The CO2 / non-CO2 split only uses runs that have CO2, so its `n_members` can be smaller than for the total.

# %%
import pickle

import numpy as np
import pandas as pd

# %%
OUT_FILE = '../output/forcing_timeseries_scmdata.csv'
YEARS = np.arange(1850, 2101)

ERAS = {
    'CMIP6': {'pickle': '../output/results_scenarios.pickle', 'n_hist': 165},  # 1850-2014
    'CMIP7': {'pickle': '../output/results_scenarios_cmip7.pickle', 'n_hist': 172},  # 1850-2021
}
VARIABLES = {
    'forcing_fitted': 'Effective Radiative Forcing',
    'forcing_co2': 'Effective Radiative Forcing|CO2',
    'forcing_nonco2': 'Effective Radiative Forcing|Non-CO2',
}
# the same exclusions as script 17
EXCLUDED_RUNS = [
    ('E3SM-1-0', 'historical', 'r1i1p1f1'),
    ('E3SM-1-0', 'historical', 'r4i1p1f1'),
    ('EC-Earth3-Veg', 'historical', 'r10i1p1f1'),
]
EXCLUDED_EXPERIMENTS = [('MPI-ESM-1-2-HAM', 'ssp370'), ('BCC-ESM1', 'ssp370')]

# %%
rows = []
for era, cfg in ERAS.items():
    with open(cfg['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    for model, experiments in data.items():
        for experiment, runs in experiments.items():
            if experiment == 'esm-piControl' or (model, experiment) in EXCLUDED_EXPERIMENTS:
                continue
            n_full = cfg['n_hist'] if experiment in ('historical', 'esm-hist') else len(YEARS)
            for key, variable in VARIABLES.items():
                series = [
                    np.asarray(run[key][:n_full]) for name, run in runs.items()
                    if (model, experiment, name) not in EXCLUDED_RUNS and np.isfinite(run[key][:n_full]).all()
                ]
                if not series:
                    continue
                complete = [x for x in series if len(x) == n_full]
                if complete:
                    series = complete
                n = min(len(x) for x in series)
                values = np.full(len(YEARS), np.nan)
                values[:n] = np.mean([x[:n] for x in series], axis=0)
                rows.append({
                    'model': model, 'scenario': experiment, 'region': 'World', 'variable': variable,
                    'unit': 'W/m^2', 'mip_era': era, 'n_members': len(series), 'end_year': YEARS[n - 1],
                    **dict(zip(YEARS, values.round(4))),
                })

table = pd.DataFrame(rows)
table.to_csv(OUT_FILE, index=False)
print(f'{len(table)} series written to {OUT_FILE}')

# %%
# number of models with a total forcing series
table[table['variable'] == VARIABLES['forcing_fitted']].groupby(['mip_era', 'scenario'])['model'].count()
