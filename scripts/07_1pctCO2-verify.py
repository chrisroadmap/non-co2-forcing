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
# # Check calibration and EBM against 1pctCO2 run
#
# CMIP6: the EBM calibrated to 150 years of abrupt-4xCO2, against 1pctCO2 tas and rndt.
#
# CMIP7: the three EBM calibrations (to 150 years, 300 years and the full length of the
# abrupt-4xCO2 run), against 1pctCO2 tas and, where the exported anomaly files carry
# rlut, rsut and rsdt, the top-of-atmosphere imbalance N (rndt). Runs without radiation
# are left out of the N plot.

# %%
import os
import glob

import matplotlib.ticker
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from common.paths import plot_path

from fair.energy_balance_model import EnergyBalanceModel
from scipy.optimize import minimize

# %%
pl.style.use('../defaults.mplstyle')

# %%
# 1850 CO2 concentration (ppm), from the concentration file
x0 = pd.read_csv('../data/ssp_co2_concentration.csv', index_col=0, encoding='utf-8-sig').loc[1850, 'ssp245']

def myhre(x, alpha, x0=x0):
    return alpha * np.log(x/x0)

co2_conc_1pct = 1.01 ** np.arange(151) * x0


# %%
ebm_df = pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv')

# %%
alpha = ebm_df['F_4xCO2'] / np.log(4)

# %%
ebm_df['alpha'] = alpha

# %%
ebm_df

# %%
myhre(1.01 ** np.arange(151) * x0, ebm_df.loc[ebm_df['model']=='UKESM1-0-LL', 'alpha'].values[0])

# %%
# we don't have 1pctCO2 or scenario projections from KACE or FIO, so delete them now
ebm_df_exists = ebm_df.drop(ebm_df.loc[(ebm_df["model"].isin(("KACE-1-0-G", "FIO-ESM-2-0")))].index)

# %%
ebm_df_sorted = ebm_df_exists.sort_values(by=['model']).reset_index(drop=True)

# %%
fig, ax = pl.subplots(7, 7, figsize=(18/2.54, 22/2.54))

for idx, row in ebm_df_sorted.iterrows():
    test_df = pd.read_csv(f'../data/cmip6-hbf/cmip_data/{row.model}/1pctCO2/{row.model}_1pctCO2_{row.run}_anomalies.csv', index_col=0)
    # res, ebm = run_model(test_df, row.model)
    test_df['rndt'] = test_df['rsdt'] - test_df['rsut'] - test_df['rlut']
    C1 = row.C1
    C2 = row.C2
    kappa1 = row.kappa1
    kappa2 = row.kappa2
    epsilon = row.epsilon
    
    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[C1, C2],
        ocean_heat_transfer=[kappa1, kappa2],
        deep_ocean_efficacy=epsilon
    )

    ebm.add_forcing(myhre(1.01 ** np.arange(len(test_df.tas.values)) * x0, row.alpha), timestep=1)
    ebm.run()

    l1, = ax[idx//7, idx%7].plot(test_df.tas.values, color='r', ls='--', label='ESM', lw=1)
    l2, = ax[idx//7, idx%7].plot(ebm.temperature[:, 0], color='k', label='EBM fit', lw=1)

    if row.model=='GISS-E2-1-G':
        ebm2xhold = EnergyBalanceModel(
            ocean_heat_capacity=[C1, C2],
            ocean_heat_transfer=[kappa1, kappa2],
            deep_ocean_efficacy=epsilon
        )
        ebm2xhold.add_forcing(myhre(np.concatenate([1.01 ** np.arange(70), np.ones(80)*2]) * x0, row.alpha), timestep=1)
        ebm2xhold.run()
        ax[idx//7, idx%7].plot(ebm2xhold.temperature[:, 0], color='k', ls='--', lw=1)
    
    ax[idx//7, idx%7].set_title(row.model, fontsize=7)

    if idx%7==0:
        ax[idx//7, idx%7].set_ylabel('°C')
    ax[idx//7, idx%7].set_xlim(0, 150)
    ax[idx//7, idx%7].set_ylim(0, 8)
    ax[idx//7, idx%7].set_xticks([0, 75, 150])
    xTick_objects = ax[idx//7, idx%7].xaxis.get_major_ticks()
    xTick_objects[0].label1.set_horizontalalignment('left')
    xTick_objects[-1].label1.set_horizontalalignment('right')
    ax[idx//7, idx%7].xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))
   
ax[6, 5].axis('off')
ax[6, 6].axis('off')

ax[6, 5].legend([l1, l2], ['ESM', 'EBM fit'], loc='upper left', frameon=False)

fig.tight_layout()
pl.savefig(plot_path('1pctCO2-validation-tas.png'))
pl.savefig(plot_path('1pctCO2-validation-tas.pdf'))

# %% [markdown]
# Notes:
#
# exclude the following scenarios
#
# - FIO-ESM-2-0 (missing 1pctCO2)
# - KACE-1-0-G (missing 1pctCO2)
# - GISS-E2-1-G (looks like 1pctCO2 is held after 70 years)
# - KIOST-ESM (doesn't seem to be in balance in year zero)

# %%
fig, ax = pl.subplots(7, 7, figsize=(18/2.54, 22/2.54))

for idx, row in ebm_df_sorted.iterrows():
    test_df = pd.read_csv(f'../data/cmip6-hbf/cmip_data/{row.model}/1pctCO2/{row.model}_1pctCO2_{row.run}_anomalies.csv', index_col=0)
    # res, ebm = run_model(test_df, row.model)
    test_df['rndt'] = test_df['rsdt'] - test_df['rsut'] - test_df['rlut']
    C1 = row.C1
    C2 = row.C2
    kappa1 = row.kappa1
    kappa2 = row.kappa2
    epsilon = row.epsilon
    
    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[C1, C2],
        ocean_heat_transfer=[kappa1, kappa2],
        deep_ocean_efficacy=epsilon
    )

    ebm.add_forcing(myhre(1.01 ** np.arange(len(test_df.tas.values)) * x0, row.alpha), timestep=1)
    ebm.run()
   
    l1, = ax[idx//7, idx%7].plot(test_df.rndt.values, color='g', ls='--', label='ESM', lw=1)
    l2, = ax[idx//7, idx%7].plot(ebm.toa_imbalance, color='k', label='EBM fit', lw=1)

    if row.model=='GISS-E2-1-G':
        ebm2xhold = EnergyBalanceModel(
            ocean_heat_capacity=[C1, C2],
            ocean_heat_transfer=[kappa1, kappa2],
            deep_ocean_efficacy=epsilon
        )
        ebm2xhold.add_forcing(myhre(np.concatenate([1.01 ** np.arange(70), np.ones(80)*2]) * x0, row.alpha), timestep=1)
        ebm2xhold.run()
        ax[idx//7, idx%7].plot(ebm2xhold.toa_imbalance, color='k', ls='--', lw=1)
    
    ax[idx//7, idx%7].set_title(row.model, fontsize=7)

    # if idx==3:
    #     ax[idx//7, idx%7].legend(frameon=False)
    if idx%7==0:
        ax[idx//7, idx%7].set_ylabel('W m$^{-2}$')
    ax[idx//7, idx%7].set_xlim(0, 150)
    ax[idx//7, idx%7].set_ylim(-1, 4)
    ax[idx//7, idx%7].set_xticks([0, 75, 150])
    xTick_objects = ax[idx//7, idx%7].xaxis.get_major_ticks()
    xTick_objects[0].label1.set_horizontalalignment('left')
    xTick_objects[-1].label1.set_horizontalalignment('right')
    ax[idx//7, idx%7].xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))
   

ax[6, 5].axis('off')
ax[6, 6].axis('off')

ax[6, 5].legend([l1, l2], ['ESM', 'EBM fit'], loc='upper left', frameon=False)

fig.tight_layout()
pl.savefig(plot_path('1pctCO2-validation-rndt.png'))
pl.savefig(plot_path('1pctCO2-validation-rndt.pdf'))

# %% [markdown]
# ## CMIP7
#
# Each model's 1pctCO2 run is compared against the EBM calibrated to its abrupt-4xCO2 run of
# the same ensemble member. Here year 1 of the ESM lines up with the EBM after one year of
# 1% per year CO2 increase (index 0 of the EBM is its initial state), as in scripts 05 and 06.

# %%
# the 1% per year increase starts from the CMIP7 1850 CO2 concentration, not the CMIP6 one above
x0_cmip7 = pd.read_csv('../data/cmip7_co2_concentration.csv', index_col=0).loc[1850, 'scen7-m']
print(f'1850 CO2: CMIP6 {x0:.3f} ppm, CMIP7 {x0_cmip7:.3f} ppm')

# %%
cmip7_fits = {
    "150 yr": "",
    "300 yr": "_300yr",
    "full": "_full",
}
# categorical slots 1-3 of the cmip7-analysis palette (palette.py), in fixed order, matching scripts
# 04 and 05
from common.palette import CALIBRATION_COLOR
cmip7_colors = CALIBRATION_COLOR

ebm7 = {}
for fit, suffix in cmip7_fits.items():
    df = pd.read_csv(f"../output/calibrations/4xCO2_cummins_ebm2_cmip7{suffix}.csv")
    df["alpha"] = df["F_4xCO2"] / np.log(4)
    ebm7[fit] = df

# runs with both an EBM calibration and a 1pctCO2 run
runs7 = []
for _, row in ebm7["150 yr"].iterrows():
    file = (
        f"../data/cmip7_anomalies/cmip_data/{row.model}/1pctCO2/"
        f"{row.model}_1pctCO2_{row.run}_anomalies.csv"
    )
    if os.path.exists(file):
        runs7.append((row.model, row.run, file))
    else:
        print(f"No CMIP7 1pctCO2 run for {row.model} {row.run}")
runs7 = sorted(runs7, key=lambda r: (r[0].lower(), r[1]))

# %%
ncols7 = 3
nrows7 = int(np.ceil(len(runs7) / ncols7))
fig, ax = pl.subplots(
    nrows7,
    ncols7,
    figsize=(18 / 2.54, (5 * nrows7 + 1.5) / 2.54),
    sharex=True,
    sharey=True,
    squeeze=False,
)
fit_handles = {}

for idx, (model, run, file) in enumerate(runs7):
    axi = ax[idx // ncols7, idx % ncols7]
    tas = pd.read_csv(file)["tas"].values
    years = np.arange(1, len(tas) + 1)
    (esm_handle,) = axi.plot(years, tas, color="0.5", lw=1)

    ecs_text = []
    for fit, df in ebm7.items():
        match = df[(df["model"] == model) & (df["run"] == run)]
        if match.empty:
            continue
        row = match.iloc[0]
        ebm = EnergyBalanceModel(
            ocean_heat_capacity=[row.C1, row.C2],
            ocean_heat_transfer=[row.kappa1, row.kappa2],
            deep_ocean_efficacy=row.epsilon,
        )
        ebm.add_forcing(
            myhre(1.01 ** np.arange(len(tas) + 1) * x0_cmip7, row.alpha, x0_cmip7), timestep=1
        )
        ebm.run()
        (fit_handles[fit],) = axi.plot(
            years, ebm.temperature[1:, 0], color=cmip7_colors[fit], lw=1
        )
        ecs_text.append(f"{fit}: {row.F_4xCO2 / row.kappa1 / 2:.1f}°C")

    axi.text(
        0.05,
        0.95,
        "ECS\n" + "\n".join(ecs_text),
        ha="left",
        va="top",
        transform=axi.transAxes,
        fontsize=5,
    )
    axi.set_title(model, fontsize=7)
    if idx % ncols7 == 0:
        axi.set_ylabel("°C")
    if idx // ncols7 == nrows7 - 1:
        axi.set_xlabel("Year")

for idx in range(len(runs7), nrows7 * ncols7):
    ax[idx // ncols7, idx % ncols7].set_visible(False)

for axi in ax.flat:
    axi.set_xlim(0, 170)
    axi.set_ylim(0, 8)
    axi.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(50))
    axi.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))

fig.legend(
    [esm_handle] + list(fit_handles.values()),
    ["ESM 1pctCO2"]
    + [
        f"EBM calibrated to {fit} of abrupt-4xCO2"
        if fit != "full"
        else "EBM calibrated to full abrupt-4xCO2 run"
        for fit in fit_handles
    ],
    loc="lower center",
    ncol=2,
    frameon=False,
)
fig.tight_layout(rect=(0, 0.1, 1, 1))
pl.savefig(plot_path("1pctCO2-validation-tas-cmip7.png"))
pl.savefig(plot_path("1pctCO2-validation-tas-cmip7.pdf"))

# %% [markdown]
# ### CMIP7 top-of-atmosphere imbalance (N)
#
# As above, but for N = rsdt - rsut - rlut. Only runs whose anomaly file has all three
# radiation columns (written by `export_anomalies.py` when the 1pctCO2 run and its control
# both have them) are shown.

# %%
runs7_n = []
for model, run, file in runs7:
    cols = pd.read_csv(file, nrows=0).columns
    if {"rlut", "rsut", "rsdt"} <= set(cols):
        runs7_n.append((model, run, file))
    else:
        print(f"No CMIP7 1pctCO2 radiation for {model} {run}: left out of the N plot")

# %%
if not runs7_n:
    print("No CMIP7 1pctCO2 run has radiation output, so there is no CMIP7 N plot")
else:
    nrows7n = int(np.ceil(len(runs7_n) / ncols7))
    fig, ax = pl.subplots(
        nrows7n,
        ncols7,
        figsize=(18 / 2.54, (5 * nrows7n + 1.5) / 2.54),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fit_handles = {}

    for idx, (model, run, file) in enumerate(runs7_n):
        axi = ax[idx // ncols7, idx % ncols7]
        df_esm = pd.read_csv(file)
        rndt = (df_esm["rsdt"] - df_esm["rsut"] - df_esm["rlut"]).values
        years = np.arange(1, len(rndt) + 1)
        (esm_handle,) = axi.plot(years, rndt, color="0.5", lw=1)

        for fit, df in ebm7.items():
            match = df[(df["model"] == model) & (df["run"] == run)]
            if match.empty:
                continue
            row = match.iloc[0]
            ebm = EnergyBalanceModel(
                ocean_heat_capacity=[row.C1, row.C2],
                ocean_heat_transfer=[row.kappa1, row.kappa2],
                deep_ocean_efficacy=row.epsilon,
            )
            ebm.add_forcing(
                myhre(1.01 ** np.arange(len(rndt) + 1) * x0_cmip7, row.alpha, x0_cmip7), timestep=1
            )
            ebm.run()
            (fit_handles[fit],) = axi.plot(
                years, ebm.toa_imbalance[1:], color=cmip7_colors[fit], lw=1
            )

        axi.set_title(model, fontsize=7)
        if idx % ncols7 == 0:
            axi.set_ylabel("W m$^{-2}$")
        if idx // ncols7 == nrows7n - 1:
            axi.set_xlabel("Year")

    for idx in range(len(runs7_n), nrows7n * ncols7):
        ax[idx // ncols7, idx % ncols7].set_visible(False)

    for axi in ax.flat:
        axi.set_xlim(0, 170)
        axi.set_ylim(-1, 4)
        axi.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(50))
        axi.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))

    fig.legend(
        [esm_handle] + list(fit_handles.values()),
        ["ESM 1pctCO2"]
        + [
            f"EBM calibrated to {fit} of abrupt-4xCO2"
            if fit != "full"
            else "EBM calibrated to full abrupt-4xCO2 run"
            for fit in fit_handles
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    pl.savefig(plot_path("1pctCO2-validation-rndt-cmip7.png"))
    pl.savefig(plot_path("1pctCO2-validation-rndt-cmip7.pdf"))

# %%
