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
# # abrupt-4xCO2 time series: ESM output against the two-layer EBM fits
#
# For each model, compare the ESM's near-surface temperature anomaly (T) and
# top-of-atmosphere net radiative flux (N) from abrupt-4xCO2 against the calibrated
# Cummins two-layer EBM (with deep-ocean efficacy) run with a step forcing of F_4xCO2.
#
# CMIP6: the 49 models, years 1-150, one figure for T and one for N.
#
# CMIP7: one figure for T and one for N, as for CMIP6. Each run is shown over its full
# length (so the x axes differ), and the three calibrations are overlaid: to the first 150 years, the first 300 years (runs of at
# least 300 years) and the full length of the run (runs longer than 300 years). Each
# fit is solid over the years it was calibrated to and dashed beyond.

# %%
import os

import matplotlib.pyplot as pl
import matplotlib.ticker
import numpy as np
import pandas as pd

from common.paths import plot_path

from fair.energy_balance_model import EnergyBalanceModel

# %%
pl.style.use("../defaults.mplstyle")

# %%
print("Making abrupt-4xCO2 time series plots with EBM fits...")


# %%
def run_ebm(row, n_years):
    """Run a calibrated EBM with a step 4xCO2 forcing; return T and N for years 1-n."""
    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[row.C1, row.C2],
        ocean_heat_transfer=[row.kappa1, row.kappa2],
        deep_ocean_efficacy=row.epsilon,
        gamma_autocorrelation=row.gamma,
        forcing_4co2=row.F_4xCO2,
    )
    # index 0 is the pre-step initial state; indices 1..n line up with ESM years 1..n
    ebm.add_forcing(np.ones(n_years + 1) * row.F_4xCO2, timestep=1)
    ebm.run()
    return ebm.temperature[1:, 0], ebm.toa_imbalance[1:]


def get_esm(esm_df, model, run):
    """Return ESM T and N for one run, trimmed to the years with data."""
    sel = (esm_df["climate_model"] == model) & (esm_df["member_id"] == run)
    year_cols = [col for col in esm_df.columns if col.startswith("X")]
    tas = esm_df.loc[sel & (esm_df["variable"] == "tas"), year_cols].values.squeeze()
    rndt = esm_df.loc[sel & (esm_df["variable"] == "rndt"), year_cols].values.squeeze()
    n_years = int(np.sum(~np.isnan(tas)))
    return tas[:n_years], rndt[:n_years]


variables = {
    "tas": {"label": "T, °C", "ylim": (0, 10), "index": 0},
    "rndt": {"label": "N, W m$^{-2}$", "ylim": (-1, 9), "index": 1},
}

os.makedirs("../plots", exist_ok=True)

# %% [markdown]
# ## CMIP6

# %%
n_years_cmip6 = 150

ebm6_df = (
    pd.read_csv("../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv")
    .sort_values(by=["model"], key=lambda s: s.str.lower())
    .reset_index(drop=True)
)
esm6_df = pd.read_csv("../output/calibrations/4xCO2_cmip6.csv")
years6 = np.arange(1, n_years_cmip6 + 1)

# %%
for var, props in variables.items():
    fig, ax = pl.subplots(
        7, 7, figsize=(18 / 2.54, 22 / 2.54), sharex=True, sharey=True
    )
    for idx, row in ebm6_df.iterrows():
        axi = ax[idx // 7, idx % 7]
        esm = get_esm(esm6_df, row.model, row.run)[props["index"]][:n_years_cmip6]
        ebm = run_ebm(row, n_years_cmip6)[props["index"]]

        l1 = axi.scatter(years6, esm, s=2, lw=0, color="0.5", label="ESM")
        (l2,) = axi.plot(years6, ebm, color="k", lw=1, label="EBM fit")

        axi.set_title(row.model, fontsize=6)
        axi.axhline(0, color="0.7", lw=0.4, zorder=0)
        if idx % 7 == 0:
            axi.set_ylabel(props["label"])
        if idx // 7 == 6:
            axi.set_xlabel("Year")

    for axi in ax.flat:
        axi.set_xlim(0, n_years_cmip6)
        axi.set_ylim(*props["ylim"])
        axi.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(50))

    fig.legend(
        [l1, l2],
        ["ESM abrupt-4xCO2", "EBM fit (years 1-150)"],
        loc="lower center",
        ncol=2,
        frameon=False,
        markerscale=2,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    pl.savefig(plot_path(f"abrupt-4xCO2-ebm-timeseries-cmip6-{var}.png"))
    pl.savefig(plot_path(f"abrupt-4xCO2-ebm-timeseries-cmip6-{var}.pdf"))

# %% [markdown]
# ## CMIP7

# %%
cmip7_fits = {
    "150 yr": "",
    "300 yr": "_300yr",
    "full": "_full",
}
# categorical slots 1-3 of the cmip7-analysis palette (palette.py), in fixed order, matching the
# CMIP7 Gregory plot
from common.cmip7_tracks import drop_excluded_runs
from common.palette import CALIBRATION_COLOR
cmip7_colors = CALIBRATION_COLOR

ebm7 = {
    fit: drop_excluded_runs(pd.read_csv(f"../output/calibrations/4xCO2_cummins_ebm2_cmip7{suffix}.csv"))
    for fit, suffix in cmip7_fits.items()
}
esm7_df = pd.read_csv("../output/calibrations/4xCO2_cmip7.csv")

runs7 = (
    ebm7["150 yr"][["model", "run"]]
    .sort_values(by=["model", "run"], key=lambda s: s.str.lower())
    .reset_index(drop=True)
)
multi_member = runs7["model"].duplicated(keep=False)

# %%
# the data and fits of each run
panels = []
for idx, (model, run) in runs7.iterrows():
    esm = get_esm(esm7_df, model, run)
    n_years_run = len(esm[0])
    fits = {}
    for fit, df in ebm7.items():
        match = df[(df["model"] == model) & (df["run"] == run)]
        if match.empty:
            continue
        row = match.iloc[0]
        n_fit = int(row.n_years) if fit == "full" else int(fit.split()[0])
        fits[fit] = (n_fit, run_ebm(row, n_years_run))
    panels.append((f"{model} {run}" if multi_member[idx] else model, esm, fits))

# %%
ncols7 = 4
nrows7 = int(np.ceil(len(panels) / ncols7))
for var, props in variables.items():
    i = props["index"]
    fig, ax = pl.subplots(
        nrows7,
        ncols7,
        figsize=(18 / 2.54, (4.5 * nrows7 + 1.5) / 2.54),
        sharey=True,
        squeeze=False,
    )
    fit_handles = {}
    for idx, (title, esm, fits) in enumerate(panels):
        axi = ax[idx // ncols7, idx % ncols7]
        n_years_run = len(esm[i])
        years = np.arange(1, n_years_run + 1)
        esm_handle = axi.scatter(years, esm[i], s=2, lw=0, color="0.5")
        for fit, (n_fit, ebm) in fits.items():
            color = cmip7_colors[fit]
            (fit_handles[fit],) = axi.plot(years[:n_fit], ebm[i][:n_fit], color=color, lw=1)
            axi.plot(years[n_fit - 1 :], ebm[i][n_fit - 1 :], color=color, ls="--", lw=0.6)
        axi.axhline(0, color="0.7", lw=0.4, zorder=0)
        axi.set_xlim(0, n_years_run)
        axi.set_ylim(*props["ylim"])
        axi.set_title(f"{title} ({n_years_run} yr)", fontsize=6)
        if idx % ncols7 == 0:
            axi.set_ylabel(props["label"])
        if idx + ncols7 >= len(panels):  # no panel below
            axi.set_xlabel("Year")

    for idx in range(len(panels), nrows7 * ncols7):
        ax[idx // ncols7, idx % ncols7].set_visible(False)

    fig.legend(
        [esm_handle]
        + list(fit_handles.values())
        + [pl.Line2D([], [], color="k", ls="--", lw=0.6)],
        ["ESM abrupt-4xCO2"]
        + [f"EBM fit to {fit}" if fit != "full" else "EBM fit to full run" for fit in fit_handles]
        + ["EBM beyond calibration period"],
        loc="lower center",
        ncol=5,
        frameon=False,
        markerscale=2,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    pl.savefig(plot_path(f"abrupt-4xCO2-ebm-timeseries-cmip7-{var}.png"))
    pl.savefig(plot_path(f"abrupt-4xCO2-ebm-timeseries-cmip7-{var}.pdf"))
