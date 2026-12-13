# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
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

# %%
import os
import pickle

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
year_cols = [f"X{year}" for year in range(1850, 2000)]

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

# %%
fig, ax = pl.subplots(7, 7, figsize=(18 / 2.54, 22 / 2.54), sharex=True, sharey=True)

for idx, row in ebm_df.iterrows():
    axi = ax[idx // 7, idx % 7]
    sel = (esm_df["climate_model"] == row.model) & (esm_df["member_id"] == row.run)
    tas = esm_df.loc[sel & (esm_df["variable"] == "tas"), year_cols].values.squeeze()
    rndt = esm_df.loc[sel & (esm_df["variable"] == "rndt"), year_cols].values.squeeze()

    ebm = EnergyBalanceModel(
        ocean_heat_capacity=[row.C1, row.C2],
        ocean_heat_transfer=[row.kappa1, row.kappa2],
        deep_ocean_efficacy=row.epsilon,
        gamma_autocorrelation=row.gamma,
        forcing_4co2=row.F_4xCO2,
    )
    # index 0 is the pre-step initial state; indices 1..150 line up with ESM years 1..150
    ebm.add_forcing(np.ones(n_years_long + 1) * row.F_4xCO2, timestep=1)
    ebm.run()
    ebm_T = ebm.temperature[1:, 0]
    ebm_N = ebm.toa_imbalance[1:]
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

for axi in ax.flat:
    axi.set_xlim(0, 14)
    axi.set_ylim(-1, 11)
    axi.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(4))
    axi.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    axi.xaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(4))
    axi.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator(5))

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
