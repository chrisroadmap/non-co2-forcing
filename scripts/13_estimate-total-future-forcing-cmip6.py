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
import pandas as pd

from common.scenario_fit import run_era


# %% [markdown]
# # Fit the forcing in the CMIP6 scenario runs
#
# Each SSP run is joined to the historical run of the same member (history ends in 2014) and the forcing over
# the whole period is fitted as in script 09 (see `scenario_fit.py`). CMIP7 is in script 14. This is one of
# the slower analyses, so it only needs re-running if the CMIP6 data, calibrations or method change.

#
# `ssp434`, `ssp460` and `ssp534-over` are not in the HBF data; they come from `01_get-cmip6-scenarios.py`
# (`data/cmip6-scens`). EC-Earth3 has no usable runs for them (all are from the excluded r101+ ensemble).

# %%
extra = ['ssp434', 'ssp460', 'ssp534-over']

cfg = {
    'historical_pickle': '../output/results_historical.pickle',
    'ebm_file': '../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv',
    'sigma_file': '../output/calibrations/piControl_sigma_cmip6.csv',
    'data_dir': '../data/cmip6-hbf/cmip_data',
    'out_pickle': '../output/results_scenarios.pickle',
    'co2_file': '../data/ssp_co2_concentration.csv',
    'n_history': 165,  # 1850-2014
    'last_year': None,
    # experiments: scenario -> (parent experiment, CO2 concentration column or None for the run's own CO2)
    'scenarios': {
        s: ('historical', s) for s in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585'] + extra
    },
    'scenario_dirs': {s: '../data/cmip6-scens/cmip_data' for s in extra},
    # ssp534-over branches from ssp585 in 2040; prepend ssp585 to the runs that start there
    'bridges': {'ssp534-over': 'ssp585'},
    # CanESM5 is calibrated with r*i1p2f1, but only p1 members were run for these scenarios
    'member_exceptions': {('CanESM5', s): 'r*i1p1f1' for s in extra},
}

# %%
data = run_era('cmip6', cfg)
