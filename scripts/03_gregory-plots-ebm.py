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
# # Gregory plots of abrupt-4xCO2 with two-layer EBM fits
#
# For each of the 49 CMIP6 models, scatter top-of-atmosphere net radiative flux (N)
# against near-surface temperature anomaly (T) from abrupt-4xCO2, and overlay the
# trajectory of the calibrated Cummins two-layer EBM (with deep-ocean efficacy) run
# with a step forcing of F_4xCO2. The EBM is run beyond 150 years (dashed) to show
# the approach to equilibrium.
#
# Where available (18 models), the RFMIP piClim-4xCO2 effective radiative forcing is shown
# on the N axis for comparison with the EBM's fitted F_4xCO2. The tier 1 pickle holds raw net
# TOA flux from the fixed-SST experiments, so the ERF is the time-mean of piClim-4xCO2 minus
# the time-mean of piClim-control for the same member, averaged over members.
#
# A second figure does the same for the CMIP7 models, overlaying the three EBM
# calibrations: to the first 150 years, the first 300 years (runs of at least 300 years)
# and the full length of the run (runs longer than 300 years).

# %%
import os
import pickle

import matplotlib.colors
import matplotlib.pyplot as pl
import matplotlib.ticker
import numpy as np
import pandas as pd

from fair.energy_balance_model import EnergyBalanceModel

# %%
pl.style.use("../defaults.mplstyle")

# %%
print("Making Gregory plots with EBM fits...")

# %%
ebm_df = (
    pd.read_csv("../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv")
    .sort_values(by=["model"], key=lambda s: s.str.lower())
    .reset_index(drop=True)
)
esm_df = pd.read_csv("../output/calibrations/4xCO2_cmip6.csv")
year_cols = [f"X{year}" for year in range(1, 151)]

# %%
with open("../data/rfmip_cmip6_tier1_erf.pickle", "rb") as handle:
    rfmip_tier1 = pickle.load(handle)

rfmip_erf_4xco2 = {}
for model, runs in rfmip_tier1.items():
    erfs = [
        np.mean(data["4xCO2"]) - np.mean(data["control"])
        for data in runs.values()
        if "4xCO2" in data and "control" in data
    ]
    if erfs:
        rfmip_erf_4xco2[model] = np.mean(erfs)

print(f"RFMIP piClim-4xCO2 ERF available for {len(rfmip_erf_4xco2)} models")

# %%
n_years_esm = 150
n_years_long = 3000


def run_ebm(row):
    """Run a calibrated EBM with a step 4xCO2 forcing; return T and N for years 1-n."""
    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[row.C1, row.C2],
        ocean_heat_transfer=[row.kappa1, row.kappa2],
        deep_ocean_efficacy=row.epsilon,
        gamma_autocorrelation=row.gamma,
        forcing_4co2=row.F_4xCO2,
    )
    # index 0 is the pre-step initial state; indices 1..n line up with ESM years 1..n
    ebm.add_forcing(np.ones(n_years_long + 1) * row.F_4xCO2, timestep=1)
    ebm.run()
    return ebm.temperature[1:, 0], ebm.toa_imbalance[1:]


def format_axes(axs):
    for axi in axs.flat:
        axi.set_xlim(0, 14)
        axi.set_ylim(-1, 11)
        axi.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
        axi.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        axi.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(4))
        axi.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))


# %%
fig, ax = pl.subplots(7, 7, figsize=(18 / 2.54, 22 / 2.54), sharex=True, sharey=True)

for idx, row in ebm_df.iterrows():
    axi = ax[idx // 7, idx % 7]
    sel = (esm_df["climate_model"] == row.model) & (esm_df["member_id"] == row.run)
    tas = esm_df.loc[sel & (esm_df["variable"] == "tas"), year_cols].values.squeeze()
    rndt = esm_df.loc[sel & (esm_df["variable"] == "rndt"), year_cols].values.squeeze()

    ebm_T, ebm_N = run_ebm(row)
    ecs = row.F_4xCO2 / row.kappa1

    l1 = axi.scatter(
        tas, rndt, c=np.arange(n_years_esm), cmap="viridis", s=2, lw=0, label="ESM"
    )
    (l2,) = axi.plot(
        np.concatenate([[0], ebm_T[:n_years_esm]]),
        np.concatenate([[row.F_4xCO2], ebm_N[:n_years_esm]]),
        color="k",
        lw=1,
        label="EBM fit (years 1-150)",
    )
    (l3,) = axi.plot(
        ebm_T[n_years_esm - 1 :],
        ebm_N[n_years_esm - 1 :],
        color="k",
        ls="--",
        lw=0.6,
        label=f"EBM fit (to year {n_years_long})",
    )
    l4 = axi.scatter(
        [0, ecs],
        [row.F_4xCO2, 0],
        marker="o",
        s=8,
        facecolor="none",
        edgecolor="r",
        lw=0.6,
        zorder=5,
        clip_on=False,
        label=r"EBM $F_{4\times}$ and $2\times$ECS",
    )
    label = f"ECS={ecs / 2:.1f}°C\n" + rf"$F_{{4\times}}$={row.F_4xCO2:.1f}"
    if row.model in rfmip_erf_4xco2:
        erf = rfmip_erf_4xco2[row.model]
        l5 = axi.scatter(
            0,
            erf,
            marker="D",
            s=8,
            color="tab:blue",
            lw=0,
            zorder=6,
            clip_on=False,
        )
        label = label + f"\nRFMIP={erf:.1f}"
    axi.text(
        0.9,
        0.92,
        label,
        ha="right",
        va="top",
        transform=axi.transAxes,
        fontsize=5,
    )

    axi.set_title(row.model, fontsize=6)
    axi.axhline(0, color="0.7", lw=0.4, zorder=0)
    if idx % 7 == 0:
        axi.set_ylabel("N, W m$^{-2}$")
    if idx // 7 == 6:
        axi.set_xlabel("T, °C")

format_axes(ax)

fig.legend(
    [l1, l2, l3, l4, l5],
    [
        "ESM abrupt-4xCO2 (colour = year 1-150)",
        "EBM fit (years 1-150)",
        f"EBM extended to year {n_years_long}",
        r"EBM $F_{4\times}$ and equilibrium",
        "RFMIP piClim-4xCO2 ERF",
    ],
    loc="lower center",
    ncol=3,
    frameon=False,
    markerscale=2,
)

fig.tight_layout(rect=(0, 0.04, 1, 1))
os.makedirs("../plots", exist_ok=True)
pl.savefig("../plots/gregory-4xCO2-ebm-fits.png")
pl.savefig("../plots/gregory-4xCO2-ebm-fits.pdf")

# %% [markdown]
# ## CMIP7
#
# Each panel is one abrupt-4xCO2 run. The ESM data are shown for the full length of the
# run, coloured by year on a log scale. Each EBM calibration is solid over the years it
# was fitted to and dashed beyond, to year 3000.

# %%
cmip7_fits = {
    "150 yr": "",
    "300 yr": "_300yr",
    "full": "_full",
}
# categorical slots 1-3 of the cmip7-analysis palette (palette.py), in fixed order
from palette import CALIBRATION_COLOR
cmip7_colors = CALIBRATION_COLOR

ebm7 = {
    fit: pd.read_csv(f"../output/calibrations/4xCO2_cummins_ebm2_cmip7{suffix}.csv")
    for fit, suffix in cmip7_fits.items()
}
esm7_df = pd.read_csv("../output/calibrations/4xCO2_cmip7.csv")
year_cols7 = [col for col in esm7_df.columns if col.startswith("X")]

runs7 = (
    ebm7["150 yr"][["model", "run"]]
    .sort_values(by=["model", "run"], key=lambda s: s.str.lower())
    .reset_index(drop=True)
)
multi_member = runs7["model"].duplicated(keep=False)

# %%
ncols7 = 4
nrows7 = int(np.ceil(len(runs7) / ncols7))
fig, ax = pl.subplots(
    nrows7,
    ncols7,
    figsize=(18 / 2.54, (4.5 * nrows7 + 2.5) / 2.54),
    sharex=True,
    sharey=True,
    squeeze=False,
)
year_norm = matplotlib.colors.LogNorm(vmin=1, vmax=len(year_cols7))
fit_handles = {}

for idx, (model, run) in runs7.iterrows():
    axi = ax[idx // ncols7, idx % ncols7]
    sel = (esm7_df["climate_model"] == model) & (esm7_df["member_id"] == run)
    tas = esm7_df.loc[sel & (esm7_df["variable"] == "tas"), year_cols7].values.squeeze()
    rndt = esm7_df.loc[sel & (esm7_df["variable"] == "rndt"), year_cols7].values.squeeze()
    n_years_run = int(np.sum(~np.isnan(tas)))
    years = np.arange(1, n_years_run + 1)

    sc = axi.scatter(
        tas[:n_years_run],
        rndt[:n_years_run],
        c=years,
        norm=year_norm,
        cmap="viridis",
        s=2,
        lw=0,
    )

    ecs_text = []
    for fit, df in ebm7.items():
        match = df[(df["model"] == model) & (df["run"] == run)]
        if match.empty:
            continue
        row = match.iloc[0]
        n_fit = int(row.n_years) if fit == "full" else int(fit.split()[0])
        ebm_T, ebm_N = run_ebm(row)
        ecs = row.F_4xCO2 / row.kappa1
        color = cmip7_colors[fit]
        (fit_handles[fit],) = axi.plot(
            np.concatenate([[0], ebm_T[:n_fit]]),
            np.concatenate([[row.F_4xCO2], ebm_N[:n_fit]]),
            color=color,
            lw=1,
        )
        axi.plot(ebm_T[n_fit - 1 :], ebm_N[n_fit - 1 :], color=color, ls="--", lw=0.6)
        axi.scatter(
            [0, ecs],
            [row.F_4xCO2, 0],
            marker="o",
            s=8,
            facecolor="none",
            edgecolor=color,
            lw=0.6,
            zorder=5,
            clip_on=False,
        )
        ecs_text.append(f"{fit}: {ecs / 2:.1f}°C")

    axi.text(
        0.95,
        0.95,
        "ECS\n" + "\n".join(ecs_text),
        ha="right",
        va="top",
        transform=axi.transAxes,
        fontsize=5,
    )
    title = f"{model} {run}" if multi_member[idx] else model
    axi.set_title(f"{title} ({n_years_run} yr)", fontsize=6)
    axi.axhline(0, color="0.7", lw=0.4, zorder=0)
    if idx % ncols7 == 0:
        axi.set_ylabel("N, W m$^{-2}$")
    if idx // ncols7 == nrows7 - 1:
        axi.set_xlabel("T, °C")

for idx in range(len(runs7), nrows7 * ncols7):
    ax[idx // ncols7, idx % ncols7].set_visible(False)

format_axes(ax)

fig.legend(
    list(fit_handles.values()) + [pl.Line2D([], [], color="k", ls="--", lw=0.6)],
    [f"EBM fit to {fit}" if fit != "full" else "EBM fit to full run" for fit in fit_handles]
    + [f"EBM extended to year {n_years_long}"],
    loc="lower left",
    bbox_to_anchor=(0.02, 0),
    ncol=2,
    frameon=False,
)

fig.tight_layout(rect=(0, 0.1, 1, 1))
cax = fig.add_axes((0.62, 0.075, 0.3, 0.015))
cbar = fig.colorbar(sc, cax=cax, orientation="horizontal")
cbar.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
cbar.set_label("ESM abrupt-4xCO2 year")
pl.savefig("../plots/gregory-4xCO2-ebm-fits-cmip7.png")
pl.savefig("../plots/gregory-4xCO2-ebm-fits-cmip7.pdf")
