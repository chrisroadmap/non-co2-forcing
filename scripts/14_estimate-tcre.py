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
import copy

from tqdm.auto import tqdm
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as pl

# %%
with open('../output/results_historical.pickle', 'rb') as handle:
    data = pickle.load(handle)

# %%
# has a strange offset issue in 1pctCO2 and historical simulation also starts a bit warm - better to not trust
del data['KIOST-ESM']

# %%
non_co2_fraction = {}
non_co2_absolute = {}
all_absolute = {}
for model in data.keys():
    all_absolute[model] = {}
    non_co2_absolute[model] = {}
    non_co2_fraction[model] = {}
    n_runs = len(data[model]['historical'])
    tempsum_non_co2_absolute = 0
    tempsum_all_absolute = 0
    for irun, run in enumerate(data[model]['historical']):
        all_absolute[model][run] = data[model]['historical'][run]['forcing_fitted']
        non_co2_absolute[model][run] = data[model]['historical'][run]['forcing_nonco2']
        if not np.sum(np.isnan(non_co2_absolute[model][run])) and len(non_co2_absolute[model][run])>=165:
            tempsum_all_absolute = tempsum_all_absolute + data[model]['historical'][run]['forcing_fitted'][:165]
            tempsum_non_co2_absolute = tempsum_non_co2_absolute + data[model]['historical'][run]['forcing_nonco2'][:165]
        else:
            n_runs = n_runs - 1
    non_co2_fraction[model]['mean'] = tempsum_non_co2_absolute / tempsum_all_absolute / n_runs
    non_co2_absolute[model]['mean'] = tempsum_non_co2_absolute / n_runs
    all_absolute[model]['mean'] = tempsum_all_absolute / n_runs


# %%
def moving_average(a, window=11):
    ret = np.cumsum(a, dtype=float)
    ret[window:] = ret[window:] - ret[:-window]
    return ret[window - 1:] / window


# %%
for model in data.keys():
    pl.plot(np.arange(1855, 2010), moving_average(non_co2_absolute[model]['mean'])/moving_average(all_absolute[model]['mean']))
pl.ylim(-1, 1);

# %%
for model in data.keys():
    plotted = moving_average(non_co2_absolute[model]['mean'])/moving_average(all_absolute[model]['mean'])
    plotted[plotted<-5] = np.nan
    plotted[plotted>5] = np.nan
    pl.plot(np.arange(1855, 2010), plotted);

# %%
for model in data.keys():
    pl.plot(np.arange(1850, 2015), non_co2_absolute[model]['mean']);
pl.xlim(1850, 1900);

# %%
for model in data.keys():
    pl.plot(np.arange(1850, 2015), non_co2_absolute[model]['mean']);

# %%
for model in data.keys():
    pl.plot(np.arange(1860, 2005), moving_average(non_co2_absolute[model]['mean'], 21));

# %%
plotted = copy.deepcopy(non_co2_fraction)

# %%
for model in data.keys():
    plotted[model]['mean'][plotted[model]['mean'] > 0.5] = np.nan
    plotted[model]['mean'][plotted[model]['mean'] < -0.5] = np.nan

# %%
for model in data.keys():
    pl.plot(np.arange(1850, 2015), plotted[model]['mean']);
pl.ylim(-0.5, 0.5)

# %%
pl.plot(np.arange(1850, 2015), non_co2_absolute['CanESM5']['mean']);

# %%
pl.plot(np.arange(1850, 2015), non_co2_fraction['CanESM5']['mean']);
pl.ylim(-1, 1)

# %%
# Damon Matthews estimate

# TCRE = \delta T / E * (1-f_nc)
# since CMIP includes natural forcing too, don't do anthro only

# %%
df_gcb = pd.read_csv('../data/gcb_2025_v1.0.csv', index_col=0)
# cement carbonation is a sink (positive = removal, blank before it is tabulated): net it off fossil
# so that every column of df_gcb is a net emission and the row/column sums below stay correct
df_gcb['fossil'] = df_gcb['fossil'] - df_gcb['cement_carbonation'].fillna(0)
df_gcb = df_gcb.drop(columns='cement_carbonation')

# %%
df_gcb

# %%
df_gcb.cumsum().sum(axis=1)

# %%
df_gcb_rebased = df_gcb - df_gcb.loc[1850:1900].mean()
df_gcb_rebased

# %%
df_gcb_rebased.cumsum().loc[2024]

# %%
df_gcb.cumsum().loc[2024] - df_gcb.cumsum().loc[1900]

# %%
df_gcb.cumsum().loc[2024] - df_gcb.cumsum().loc[1876]

# %%
df_hadcrut = pd.read_csv('../data/HadCRUT.5.1.0.0.analysis.ensemble_series.global.annual.csv', index_col=0)
df_hadcrut_rebased = pd.DataFrame()
for real in range(1, 201):
    df_hadcrut_rebased[f'Realization {real}'] = df_hadcrut[f'Realization {real}'] - df_hadcrut.loc[1850:1899, f'Realization {real}'].mean()

# %%
df_hadcrut_rebased

# %%
df_hadcrut_rebased.loc[1900].mean()

# %%
delta_T = df_hadcrut_rebased.loc[2005:2014].mean().mean()

# %%
delta_T

# %%
df_hadcrut_rebased.loc[2005:2014].mean().median()

# %%
df_hadcrut_rebased.loc[2005:2014].mean().quantile((0.05, 0.95))

# %%
cumul_E = (df_gcb.cumsum().loc[2009] - df_gcb.cumsum().loc[1874]).sum()

# %%
df_gcb.cumsum().loc[2000:]

# %%
cumul_E

# %% [markdown]
# ## Monte Carlo uncertainty in cumulative CO2 emissions
#
# Following Friedlingstein et al. (2026, Global Carbon Budget 2025), all +/-1 sigma:
# - fossil: +/-5% of annual emissions;
# - land use (E_LUC): +/-0.7 GtC/yr from 1960; before 1960 a relative uncertainty
#   (EMIS_LUC_REL_PRE1960) chosen so that cumulative 1850-2024 E_LUC is ~ +/-60 GtC
#   as in the paper (the paper bases this on DGVM spread; value is my calibration);
# - errors are fully correlated in time within each term and period (one draw each,
#   so cumulative uncertainty grows linearly, not as sqrt(N)); terms and periods
#   are independent of each other (the paper's quadrature sums imply this).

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

# shape (N_MC, n_years)
fossil_mc = fossil_c[None, :] * (1 + FOSSIL_REL * eps_fossil[:, None])
land_mc = land_c[None, :] + np.where(
    pre1960[None, :],
    LUC_REL_PRE1960 * land_c[None, :] * eps_luc_pre[:, None],
    LUC_ABS_POST1960 * eps_luc_post[:, None],
)


# %%
def cumulative_mc(start, end):
    """Cumulative emissions (GtC) over start..end inclusive for each MC draw."""
    sel = (years >= start) & (years <= end)
    f = fossil_mc[:, sel].sum(axis=1)
    l = land_mc[:, sel].sum(axis=1)
    return f, l, f + l


# sanity check against paper: 1850-2024 fossil 495+/-25, land 250+/-60, total 745+/-65
f, l, t = cumulative_mc(1850, 2024)
print(f'fossil {f.mean():.0f} +/- {f.std():.0f}; land {l.mean():.0f} +/- {l.std():.0f}; total {t.mean():.0f} +/- {t.std():.0f}')

# %%
# cumulative emissions used for TCRE: 1875-2009 (as above)
f, l, cumul_E_mc = cumulative_mc(1875, 2009)
print(f'central {cumul_E:.0f}; MC mean {cumul_E_mc.mean():.0f}, 1 sigma {cumul_E_mc.std():.0f}, '
      f'5-95% {np.percentile(cumul_E_mc, 5):.0f}-{np.percentile(cumul_E_mc, 95):.0f} GtC')

# %%
pl.hist(cumul_E_mc, bins=100)
pl.axvline(cumul_E, color='k')
pl.xlabel('Cumulative CO2 emissions 1875-2009, GtC');

# %%
non_co2_fraction_20052014 = {}
non_co2_absolute_20052014 = {}
for model in data.keys():
    non_co2_fraction_20052014[model] = {}
    non_co2_absolute_20052014[model] = {}
    n_runs = len(data[model]['historical'])
    tempsum_fraction = 0
    tempsum_absolute = 0
    for irun, run in enumerate(data[model]['historical']):
        non_co2_fraction_20052014[model][run] = (
            data[model]['historical'][run]['forcing_nonco2'][155:165].mean() / 
            data[model]['historical'][run]['forcing_fitted'][155:165].mean()
        )
        non_co2_absolute_20052014[model][run] = data[model]['historical'][run]['forcing_nonco2'][155:165].mean()
        if not np.isnan(non_co2_fraction_20052014[model][run]):
            tempsum_fraction = tempsum_fraction + non_co2_fraction_20052014[model][run]
            tempsum_absolute = tempsum_absolute + data[model]['historical'][run]['forcing_nonco2'][155:165].mean()
        else:
            n_runs = n_runs - 1
    non_co2_fraction_20052014[model]['mean'] = tempsum_fraction / n_runs
    non_co2_absolute_20052014[model]['mean'] = tempsum_absolute / n_runs

# %%
non_co2_fraction_mean_20052014 = {}
non_co2_absolute_mean_20052014 = {}
for model in data.keys():
    non_co2_fraction_mean_20052014[model] = non_co2_fraction_20052014[model]['mean']
    non_co2_absolute_mean_20052014[model] = non_co2_absolute_20052014[model]['mean']

non_co2_fraction_mean_20052014_df = pd.DataFrame(non_co2_fraction_mean_20052014, index = ['mean']).T
non_co2_absolute_mean_20052014_df = pd.DataFrame(non_co2_absolute_mean_20052014, index = ['mean']).T

# %%
pl.hist(non_co2_fraction_mean_20052014_df)

# %%
non_co2_fraction_mean_20052014_df.median()

# %%
non_co2_fraction_mean_20052014_df.quantile((0.05, 0.95))

# %%
non_co2_fraction_mean_20052014_df.mean()

# %%
delta_T / cumul_E * (1-non_co2_fraction_mean_20052014_df.mean())  # K GtC-1
1000 * delta_T / cumul_E * (1-non_co2_fraction_mean_20052014_df.mean())  # K (1000 GtC)-1
#1000 * delta_T / (44.009 / 12.011 * cumul_E) * (1-non_co2_fraction_mean_df.mean())  # K (1000 GtCO2)-1
# since CMIP includes natural forcing too, don't do anthro only

# %%

# %%
# propagate to TCRE: MC cumulative emissions x HadCRUT5 ensemble (delta_T) x CMIP non-CO2 fraction
# f_nc is resampled from the per-model 2005-2014 values (each model equally likely), so the
# spread reflects inter-model range rather than just the multi-model mean
delta_T_ens = df_hadcrut_rebased.loc[2005:2014].mean().values  # 200 members
delta_T_mc = np.random.default_rng(SEED_TEMPERATURE).choice(delta_T_ens, N_MC)
f_nc_models = non_co2_fraction_mean_20052014_df['mean'].dropna().values
print(f'f_nc across {len(f_nc_models)} models: mean {f_nc_models.mean():.3f}, std {f_nc_models.std(ddof=1):.3f}, '
      f'range {f_nc_models.min():.3f} to {f_nc_models.max():.3f}')
f_nc_mc = np.random.default_rng(SEED_NONCO2).choice(f_nc_models, N_MC)
tcre_mc = 1000 * delta_T_mc / cumul_E_mc * (1 - f_nc_mc)  # K (1000 GtC)-1
print(f'TCRE (K per 1000 GtC): mean {tcre_mc.mean():.3f}, 5-95% '
      f'{np.percentile(tcre_mc, 5):.3f}-{np.percentile(tcre_mc, 95):.3f}')

# %%
pl.hist(tcre_mc, bins=100)
pl.xlabel('TCRE, K (1000 GtC)-1');

# %% [markdown]
# ## TCRE with CMIP6 and CMIP7 non-CO2 fractions
#
# The same calculation for CMIP7, and for CMIP6 as a check that this function reproduces the cells above.
# The temperature change and the cumulative emissions for a decade are matched: warming over 2005-14 goes with
# cumulative emissions from 1875 (the midpoint of 1850-1900) to 2009, and warming over 2012-21 with emissions to
# 2016. The CMIP7 historical simulations run to 2021, so both decades are available. The non-CO2 fraction
# is the per-model mean over runs of the decade's non-CO2 forcing divided by total forcing, from the
# concentration-driven `historical` runs. The Monte Carlo draws use the seeds above, so the emissions and
# temperature draws are the same for each era and decade.

# %%
with open('../output/results_historical_cmip7.pickle', 'rb') as handle:
    data_cmip7 = pickle.load(handle)


# %%
def non_co2_fraction_by_model(results, first_year, last_year):
    """Per-model non-CO2 fraction of forcing over first_year-last_year, averaged over runs (NaN runs left out)."""
    window = slice(first_year - 1850, last_year - 1850 + 1)
    fractions = {}
    for model, experiments in results.items():
        values = [
            run['forcing_nonco2'][window].mean() / run['forcing_fitted'][window].mean()
            for run in experiments['historical'].values()
        ]
        values = [v for v in values if not np.isnan(v)]
        if values:
            fractions[model] = np.mean(values)
    return pd.Series(fractions)


def tcre_estimate(results, first_year, last_year, cumulative_end):
    """TCRE (K per 1000 GtC): central estimate and Monte Carlo summary for one era and decade."""
    f_nc = non_co2_fraction_by_model(results, first_year, last_year)
    delta_T_ens = df_hadcrut_rebased.loc[first_year:last_year].mean().values
    delta_T_point = delta_T_ens.mean()
    cumul_E_point = (df_gcb.cumsum().loc[cumulative_end] - df_gcb.cumsum().loc[1874]).sum()
    _, _, cumul_E_draws = cumulative_mc(1875, cumulative_end)
    delta_T_draws = np.random.default_rng(SEED_TEMPERATURE).choice(delta_T_ens, N_MC)
    f_nc_draws = np.random.default_rng(SEED_NONCO2).choice(f_nc.values, N_MC)
    tcre_draws = 1000 * delta_T_draws / cumul_E_draws * (1 - f_nc_draws)
    summary = {
        'n_models': len(f_nc),
        'delta_T': delta_T_point,
        'cumulative_E_GtC': cumul_E_point,
        'f_nc_mean': f_nc.mean(),
        'f_nc_std': f_nc.std(ddof=1),
        'TCRE_central': 1000 * delta_T_point / cumul_E_point * (1 - f_nc.mean()),
        'TCRE_mc_mean': tcre_draws.mean(),
        'TCRE_5': np.percentile(tcre_draws, 5),
        'TCRE_95': np.percentile(tcre_draws, 95),
    }
    return summary, tcre_draws


# %%
tcre_runs = {
    ('CMIP6', '2005-14'): tcre_estimate(data, 2005, 2014, 2009),
    ('CMIP7', '2005-14'): tcre_estimate(data_cmip7, 2005, 2014, 2009),
    ('CMIP7', '2012-21'): tcre_estimate(data_cmip7, 2012, 2021, 2016),
}
tcre_table = pd.DataFrame({key: summary for key, (summary, _) in tcre_runs.items()}).T
tcre_draws = {key: draws for key, (_, draws) in tcre_runs.items()}
tcre_table.round(3)

# %%
# check: the CMIP6 row reproduces the Monte Carlo result of the cells above
np.testing.assert_allclose(tcre_table.loc[('CMIP6', '2005-14'), 'TCRE_mc_mean'], tcre_mc.mean())
np.testing.assert_allclose(
    tcre_table.loc[('CMIP6', '2005-14'), 'TCRE_central'],
    float(1000 * delta_T / cumul_E * (1 - non_co2_fraction_mean_20052014_df.mean()).iloc[0]),
)

# %%
# per-model CMIP7 non-CO2 fraction in the two decades
pd.DataFrame({
    '2005-14': non_co2_fraction_by_model(data_cmip7, 2005, 2014),
    '2012-21': non_co2_fraction_by_model(data_cmip7, 2012, 2021),
}).sort_values('2012-21')

# %%
# overlapping TCRE distributions: CMIP6 (2005-14) and CMIP7 for the two decades
from palette import SLOTS

hist_styles = {
    ('CMIP6', '2005-14'): ('CMIP6 (2005-14)', '0.35'),
    ('CMIP7', '2005-14'): ('CMIP7 (2005-14)', SLOTS[0]),
    ('CMIP7', '2012-21'): ('CMIP7 (2012-21)', SLOTS[1]),
}
with pl.style.context('../defaults.mplstyle'):
    fig, ax = pl.subplots(figsize=(8.8/2.54, 6.6/2.54))
    bins = np.linspace(0, 3.5, 140)
    for key, (label, color) in hist_styles.items():
        ax.hist(tcre_draws[key], bins=bins, color=color, alpha=0.35, density=True, label=label)
        ax.hist(tcre_draws[key], bins=bins, histtype='step', color=color, density=True)
    ax.set_xlabel('TCRE, K (EgC)$^{-1}$')
    ax.set_ylabel('Probability density')
    ax.legend(frameon=False)
    ax.set_xlim(0.7, 3.5)
    ax.set_ylim(0, ax.get_ylim()[1])
    ax.set_yticks([])
    ax.yaxis.set_minor_locator(pl.NullLocator())
    fig.tight_layout()
    pl.savefig('../plots/tcre-distributions-historical.png')
    pl.savefig('../plots/tcre-distributions-historical.pdf')
