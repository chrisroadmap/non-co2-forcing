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
# # Forcing and warming figures and tables with every scenario filled
#
# Runs scripts 16, 17, 18 and 19 on the filled results of script 22. All scenarios are included, and every output
# name ends in `-filled`.

# %%
import os
import runpy

os.environ['SCENARIO_FILL'] = '1'  # read by scenario_sets.py, so set before anything imports it

import matplotlib.pyplot as pl  # noqa: E402

# %%
for script in ['16_plot-non-co2-by-model.py', '17_plot-forcing-timeseries.py', '18_calculate-co2-nonco2-temperature.py',
               '19_plot-temperature-timeseries.py']:
    print(f'=== {script} (filled) ===')
    runpy.run_path(script, run_name='__main__')
    pl.close('all')
