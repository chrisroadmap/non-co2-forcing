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
# # TCRE with 2015-24 as the reference decade
#
# Same method as 24_estimate-tcre.py (which uses 2005-14 and the historical simulations), but:
# - warming, cumulative emissions and the non-CO2 fraction are changes from 1850-99 to 2015-24;
# - 2015-24 lies beyond the CMIP6 historical simulations, so the non-CO2 fraction comes from
#   the SSP simulations, and one Monte Carlo simulation is run per scenario.
#
# Emissions and temperature draws are shared across scenarios (common random numbers), so
# differences between scenarios come only from the non-CO2 fraction.

# %%
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as pl

from common.paths import plot_path

# %%
pl.style.use('../defaults.mplstyle')

# %%
with open('../output/results_scenarios.pickle', 'rb') as handle:
    data = pickle.load(handle)

# %%
scenarios = ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']
fullnames = {
    'ssp119': 'SSP1-1.9',
    'ssp126': 'SSP1-2.6',
    'ssp245': 'SSP2-4.5',
    'ssp370': 'SSP3-7.0',
    'ssp585': 'SSP5-8.5',
}
colors = {
    'ssp119': '#00a9cf',
    'ssp126': '#003466',
    'ssp245': '#f69320',
    'ssp370': '#df0000',
    'ssp585': '#980002',
}

# SSP arrays start in 1850, so 2015-2024 is indices 165:175
REF_START, REF_END = 2015, 2024
BASE_START, BASE_END = 1850, 1899


def non_co2_share(run, first_year, last_year):
    """Non-CO2 share of the forcing change from 1850-1899 to first_year-last_year."""
    window = slice(first_year - 1850, last_year - 1850 + 1)
    base = slice(BASE_START - 1850, BASE_END - 1850 + 1)
    change = {key: run[key][window].mean() - run[key][base].mean() for key in ['forcing_nonco2', 'forcing_fitted']}
    return change['forcing_nonco2'] / change['forcing_fitted']


# KIOST-ESM: offset issues (as in script 10); the other two have incorrect future output (as in script 09)
exclude = {'KIOST-ESM'}
exclude_future = {'MPI-ESM-1-2-HAM', 'BCC-ESM1'}

# %% [markdown]
# ## Non-CO2 forcing fraction, 2015-24, by model and scenario

# %%
non_co2_fraction = {scenario: {} for scenario in scenarios}
for model in data:
    if model in exclude | exclude_future:
        continue
    for scenario in scenarios:
        if scenario not in data[model]:
            continue
        fractions = []
        for run in data[model][scenario].values():
            f = non_co2_share(run, REF_START, REF_END)
            if not np.isnan(f):
                fractions.append(f)
        if fractions:
            non_co2_fraction[scenario][model] = np.mean(fractions)  # run mean per model

non_co2_fraction_df = pd.DataFrame(non_co2_fraction)
non_co2_fraction_df

# %%
non_co2_fraction_df.describe()

# %%
# mean and range (min to max across models) of f_nc for each scenario
for scenario in scenarios:
    f_nc = non_co2_fraction_df[scenario].dropna()
    print(f'{fullnames[scenario]}: f_nc mean {f_nc.mean():.3f}, range {f_nc.min():.3f} to {f_nc.max():.3f} '
          f'({len(f_nc)} models)')

# %% [markdown]
# ## Emissions and temperature

# %%
# GCB: net the cement carbonation sink off fossil (positive = removal, blank before tabulated)
df_gcb = pd.read_csv('../data/gcb_2025_v1.0.csv', index_col=0)
df_gcb['fossil'] = df_gcb['fossil'] - df_gcb['cement_carbonation'].fillna(0)
df_gcb = df_gcb.drop(columns='cement_carbonation')

# %%
df_hadcrut = pd.read_csv('../data/HadCRUT.5.1.0.0.analysis.ensemble_series.global.annual.csv', index_col=0)
realizations = [f'Realization {real}' for real in range(1, 201)]
df_hadcrut_rebased = df_hadcrut[realizations] - df_hadcrut.loc[1850:1899, realizations].mean()

# %%
delta_T_ens = df_hadcrut_rebased.loc[REF_START:REF_END].mean().values  # 200 members
delta_T = delta_T_ens.mean()
delta_T

# %%
df_hadcrut_rebased.loc[2015:2024].mean().median()

# %%
df_hadcrut_rebased.loc[2015:2024].mean().quantile((0.05, 0.95))

# %%
def period_weights(first_year, last_year):
    """Weights on annual emissions giving mean cumulative emissions over first_year-last_year minus the
    1850-1899 mean."""
    def share(start, end):  # fraction of the years start..end whose cumulative total includes each year
        return np.mean([df_gcb.index.values <= year for year in range(start, end + 1)], axis=0)
    return share(first_year, last_year) - share(BASE_START, BASE_END)


cumul_E = period_weights(REF_START, REF_END) @ df_gcb.sum(axis=1).values
cumul_E

# %% [markdown]
# ## Monte Carlo uncertainty in cumulative CO2 emissions
#
# Friedlingstein et al. (2026, Global Carbon Budget 2025), all +/-1 sigma:
# - fossil: +/-5% of annual emissions;
# - land use: +/-0.7 GtC/yr from 1960; before 1960 a relative uncertainty chosen so that
#   cumulative 1850-2024 E_LUC is ~ +/-60 GtC as in the paper (my calibration);
# - errors fully correlated in time within each term and period; terms and periods independent.

# %%
# fixed, separate seeds per sampled quantity so draws are reproducible and identical
# between 09 and 10 regardless of the order in which things are sampled
SEED_EMISSIONS, SEED_TEMPERATURE, SEED_NONCO2 = 3211, 3212, 3213
rng = np.random.default_rng(SEED_EMISSIONS)
N_MC = 100000
FOSSIL_REL = 0.05
LUC_ABS_POST1960 = 0.7  # GtC/yr
LUC_REL_PRE1960 = 0.29

years = df_gcb.index.values
pre1960 = years < 1960
fossil_c = df_gcb['fossil'].values
land_c = df_gcb['land'].values

eps_fossil = rng.standard_normal(N_MC)
eps_luc_pre = rng.standard_normal(N_MC)
eps_luc_post = rng.standard_normal(N_MC)

fossil_mc = fossil_c[None, :] * (1 + FOSSIL_REL * eps_fossil[:, None])
land_mc = land_c[None, :] + np.where(
    pre1960[None, :],
    LUC_REL_PRE1960 * land_c[None, :] * eps_luc_pre[:, None],
    LUC_ABS_POST1960 * eps_luc_post[:, None],
)


# %%
def cumulative_mc(first_year, last_year):
    """Change in cumulative emissions (GtC), fossil, land and total, for each MC draw."""
    weights = period_weights(first_year, last_year)
    f = fossil_mc @ weights
    l = land_mc @ weights
    return f, l, f + l


# sanity check against paper: 1850-2024 fossil 495+/-25, land 250+/-60, total 745+/-65
f, l = fossil_mc.sum(axis=1), land_mc.sum(axis=1)
t = f + l
print(f'fossil {f.mean():.0f} +/- {f.std():.0f}; land {l.mean():.0f} +/- {l.std():.0f}; total {t.mean():.0f} +/- {t.std():.0f}')

# %%
_, _, cumul_E_mc = cumulative_mc(REF_START, REF_END)
print(f'central {cumul_E:.0f}; MC mean {cumul_E_mc.mean():.0f}, 1 sigma {cumul_E_mc.std():.0f}, '
      f'5-95% {np.percentile(cumul_E_mc, 5):.0f}-{np.percentile(cumul_E_mc, 95):.0f} GtC')

# %% [markdown]
# ## TCRE: one simulation per scenario
#
# TCRE = delta_T / E * (1 - f_nc), with E and delta_T draws shared across scenarios and f_nc
# resampled from the per-model 2015-24 values of that scenario (each model equally likely).

# %%
delta_T_mc = np.random.default_rng(SEED_TEMPERATURE).choice(delta_T_ens, N_MC)

tcre_mc = {}
rows = []
for scenario in scenarios:
    f_nc_models = non_co2_fraction_df[scenario].dropna().values
    f_nc_mc = np.random.default_rng(SEED_NONCO2).choice(f_nc_models, N_MC)
    tcre_mc[scenario] = 1000 * delta_T_mc / cumul_E_mc * (1 - f_nc_mc)  # K (1000 GtC)-1
    rows.append({
        'scenario': fullnames[scenario],
        'n_models': len(f_nc_models),
        'f_nc mean': f_nc_models.mean(),
        'f_nc std': f_nc_models.std(ddof=1),
        'TCRE mean': tcre_mc[scenario].mean(),
        'TCRE 5%': np.percentile(tcre_mc[scenario], 5),
        'TCRE 50%': np.percentile(tcre_mc[scenario], 50),
        'TCRE 95%': np.percentile(tcre_mc[scenario], 95),
    })
tcre_summary = pd.DataFrame(rows).set_index('scenario')
tcre_summary.round(3)

# %% [markdown]
# ## Historical comparison: 2005-14 reference decade (as in script 10)
#
# Repeats 24_estimate-tcre.py for comparison: 2005-14 warming and non-CO2 fraction from the
# historical simulations, cumulative emissions on the same footing. With the fixed per-quantity seeds
# this reproduces the Monte Carlo samples (and numbers) of 09 exactly.

# %%
with open('../output/results_historical.pickle', 'rb') as handle:
    data_hist = pickle.load(handle)

non_co2_fraction_hist = {}
for model in data_hist:
    if model in exclude:
        continue
    fractions = []
    for run in data_hist[model]['historical'].values():
        f = non_co2_share(run, 2005, 2014)
        if not np.isnan(f):
            fractions.append(f)
    if fractions:
        non_co2_fraction_hist[model] = np.mean(fractions)
f_nc_hist_models = np.array(list(non_co2_fraction_hist.values()))

_, _, cumul_E_hist_mc = cumulative_mc(2005, 2014)
delta_T_hist_ens = df_hadcrut_rebased.loc[2005:2014].mean().values
delta_T_hist_mc = np.random.default_rng(SEED_TEMPERATURE).choice(delta_T_hist_ens, N_MC)
f_nc_hist_mc = np.random.default_rng(SEED_NONCO2).choice(f_nc_hist_models, N_MC)
tcre_hist_mc = 1000 * delta_T_hist_mc / cumul_E_hist_mc * (1 - f_nc_hist_mc)  # K (1000 GtC)-1

hist_row = pd.DataFrame([{
    'scenario': 'Historical (2005-14)',
    'n_models': len(f_nc_hist_models),
    'f_nc mean': f_nc_hist_models.mean(),
    'f_nc std': f_nc_hist_models.std(ddof=1),
    'TCRE mean': tcre_hist_mc.mean(),
    'TCRE 5%': np.percentile(tcre_hist_mc, 5),
    'TCRE 50%': np.percentile(tcre_hist_mc, 50),
    'TCRE 95%': np.percentile(tcre_hist_mc, 95),
}]).set_index('scenario')
pd.concat([hist_row, tcre_summary]).round(3)

# %%
fig, ax = pl.subplots(figsize=(8.8/2.54, 6.6/2.54))
bins = np.linspace(0, 3.5, 140)
ax.hist(tcre_hist_mc, bins=bins, histtype='step', color='k',
        label='Historical (2005-14)', density=True)
for scenario in scenarios:
    ax.hist(tcre_mc[scenario], bins=bins, histtype='step', color=colors[scenario],
            label=f'{fullnames[scenario]} ({REF_START}-{str(REF_END)[2:]})', density=True)
ax.set_xlabel('TCRE, K (EgC)$^{-1}$')
ax.set_ylabel('Probability density')
ax.legend(frameon=False)
ax.set_xlim(0.7, 3.5)
ax.set_ylim(0, ax.get_ylim()[1])
ax.set_yticks([])
ax.yaxis.set_minor_locator(pl.NullLocator())
fig.tight_layout()
pl.savefig(plot_path('tcre-distributions.png'))
pl.savefig(plot_path('tcre-distributions.pdf'))

# %%

# %% [markdown]
# ## LaTeX table
#
# Central values: ensemble mean warming, central emissions and multi-model mean f_nc, with the median of the
# Monte Carlo for TCRE. Ranges: 5-95% for warming, emissions and TCRE; full model range for f_nc.

# %%
def number(x, decimals):
    """Fixed decimals, with a proper minus sign and no negative zero."""
    text = f'{x:.{decimals}f}'
    if text.startswith('-'):
        return text[1:] if float(text) == 0 else '$-$' + text[1:]
    return text


def value_and_range(central, low, high, decimals):
    """'central (low--high)', or 'central (low to high)' if the range goes below zero."""
    low, high = number(low, decimals), number(high, decimals)
    separator = ' to ' if low.startswith('$') else '--'
    return number(central, decimals), f'({low}{separator}{high})'


def fnc_cell(values):
    return ' '.join(value_and_range(values.mean(), values.min(), values.max(), 3))


def tcre_cell(draws):
    return ' '.join(value_and_range(*np.percentile(draws, [50, 5, 95]), 2))


def warming_and_emissions(warming, first_year, last_year):
    """(central, range) strings of warming (K) and cumulative emissions (PgC) for one reference decade."""
    central_E = period_weights(first_year, last_year) @ df_gcb.sum(axis=1).values
    draws_E = cumulative_mc(first_year, last_year)[2]
    return (
        value_and_range(warming.mean(), *np.percentile(warming, [5, 95]), 3),
        value_and_range(central_E, *np.percentile(draws_E, [5, 95]), 0),
    )


# %%
(T_hist, T_hist_range), (E_hist, E_hist_range) = warming_and_emissions(delta_T_hist_ens, 2005, 2014)
(T_ref, T_ref_range), (E_ref, E_ref_range) = warming_and_emissions(delta_T_ens, REF_START, REF_END)
n = len(scenarios)

lines = [
    r'\begin{table}[th]',
    r'    \centering',
    r'\begin{tabular}{c|c|ccc|c}',
    r'  Period & Scenario & $\Delta T_1$ (K) & $\Delta E$ (PgC) & $\Delta f_{\mathrm{nc}}$ & TCRE (K EgC$^{-1}$) \\',
    r'  \midrule',
    r'  \multirow{2}{*}{2005--14} & \multirow{2}{*}{Historical}',
    rf'    & {T_hist} & {E_hist}',
    rf'    & \multirow{{2}}{{*}}{{{fnc_cell(f_nc_hist_models)}}} & \multirow{{2}}{{*}}{{{tcre_cell(tcre_hist_mc)}}} \\',
    rf'    & & {T_hist_range} & {E_hist_range} & & \\',
    r'  \midrule',
    rf'  \multirow{{{n}}}{{*}}{{2015--24}}',
]
for i, scenario in enumerate(scenarios):
    if i == 0:  # warming and emissions are the same for every scenario
        shared = (rf'\multirow{{{n}}}{{*}}{{\shortstack{{{T_ref}\\{T_ref_range}}}}} & '
                  rf'\multirow{{{n}}}{{*}}{{\shortstack{{{E_ref}\\{E_ref_range}}}}}')
    else:
        shared = '&'
    fnc = fnc_cell(non_co2_fraction_df[scenario].dropna().values)
    lines.append(rf'    & {fullnames[scenario]} & {shared} & {fnc} & {tcre_cell(tcre_mc[scenario])} \\')
lines += [
    r'\end{tabular}',
    r'    \caption{Observational estimate of TCRE from GMST records ($\Delta T$, HadCRUT5), cumulative emissions '
    r'($\Delta E$, Global Carbon Budget) and the fraction of non-CO$_2$ effective radiative forcing '
    r'$\Delta f_{\mathrm{nc}}$ from historical and scenarios. $\Delta T$, $\Delta E$ and '
    r'$\Delta f_{\mathrm{nc}}$ are changes relative to 1850--99. Brackets show 5--95\% ranges, except for '
    r'$\Delta f_{\mathrm{nc}}$ (multi-model mean and full model range). TCRE is the median.}',
    r'    \label{tab:tcre}',
    r'\end{table}',
]
table = '\n'.join(lines) + '\n'
with open('../output/tables/tcre_cmip6.tex', 'w') as handle:
    handle.write(table)
print(table)
