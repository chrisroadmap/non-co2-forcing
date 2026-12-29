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

from common.cmip7_tracks import drop_excluded_runs

# %%
df = pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv')

# %%
df_sorted = df.sort_values(by=["model"])
df_sorted


# %%
def significant(x, n=2):
    if x == 0:
        res = x
    else:
        res = round(x, -int(np.floor(np.log10(abs(x)))) + (n - 1))
    if res >= 10**n:
        res = int(res)
    return res


# %%
round(8983, 2)

# %%
def print_table(df, caption, label, with_years=False):
    """Print a LaTeX table of the EBM parameters, one row per model and run."""
    columns = "rr|rrrrrrr" + ("|r" if with_years else "")
    header = r"Model & Run & $C_1$ & $C_2$ & $\kappa_1$ & $\kappa_2$ & $\epsilon$ & $F_{4\times\mathrm{CO}_2}$ & $\alpha$"
    if with_years:
        header += " & Years"

    print(r"\begin{table}[]")
    print(rf"\begin{{tabular}}{{{columns}}}")
    print(header + r" \\")
    print(r"\midrule")

    for idx, row in df.sort_values(by=["model", "run"]).iterrows():
        years = f" & {int(row.n_years)}" if with_years else ""
        print(rf"{row.model} & {row.run} & {row.C1:.1f} & {row.C2:.0f} & {row.kappa1:.2f} & {row.kappa2:.2f} & {row.epsilon:.2f} & {row.F_4xCO2:.2f} & {row.F_4xCO2/np.log(4):.2f}{years} \\")

    print(r"\end{tabular}")
    print(rf"    \caption{{{caption}}}")
    print(rf"    \label{{{label}}}")
    print(r"\end{table}")
    print()


# %% [markdown]
# ## CMIP6

# %%
print_table(
    df_sorted,
    caption=(
        r"Energy balance model parameters from CMIP6 models from 150 years of \emph{abrupt-4xCO2}. "
        r"Units: $C_1$, $C_2$ [W m$^{-2}$ K$^{-1}$ yr], $\kappa_1$, $\kappa_2$ [W m$^{-2}$ K$^{-1}$], "
        r"$\epsilon$ [dimensionless], $F_{4\times\mathrm{CO}_2}$, $\alpha$ [W m$^{-2}$]"
    ),
    label="SI-tab:energy_balance_model_parameters",
)

# %% [markdown]
# ## CMIP7
#
# Calibrated to the first 150 years of each abrupt-4xCO2 run (as for CMIP6), to the first 300 years
# (runs of at least 300 years) and to the full length of each run longer than 300 years. Of the two
# FGOALS-g3-5 members only r1i1p1f1 is shown.

# %%
df_cmip7 = drop_excluded_runs(pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip7.csv'))
print_table(
    df_cmip7,
    caption=r"As Table S1, for CMIP7 models using the first 150 years of \emph{abrupt-4xCO2}",
    label="SI-tab:energy_balance_model_parameters_cmip7",
)

# %%
df_cmip7_300 = drop_excluded_runs(pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip7_300yr.csv'))
print_table(
    df_cmip7_300,
    caption=r"As Table S1, for CMIP7 models using the first 300 years of \emph{abrupt-4xCO2}",
    label="SI-tab:energy_balance_model_parameters_cmip7_300",
)

# %%
df_cmip7_full = drop_excluded_runs(pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip7_full.csv'))
df_cmip7_full['n_years'] = df_cmip7_full['n_years'].astype(int)
print_table(
    df_cmip7_full,
    caption=r"As Table S1, for CMIP7 models using all available years of \emph{abrupt-4xCO2}",
    label="SI-tab:energy_balance_model_parameters_cmip7_full",
    with_years=True,
)
