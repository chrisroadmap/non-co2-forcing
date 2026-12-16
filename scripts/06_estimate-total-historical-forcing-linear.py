# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Calculate total, CO2 and non-CO2 forcing in each model
#
# We take the EBM calibrations from 4xCO2 and estimate F so that the EBM matches the ESM N and T.
#
# The EBM is linear in the forcing, so (T, N) = A F, where A is a lower-triangular Toeplitz matrix
# built from the EBM's response to a unit impulse of forcing. The noise-weighted chi-squared
# is then minimised exactly with one weighted linear least-squares solve, rather than iteratively.
# Optionally a second-difference smoothness penalty `LAMBDA_SMOOTH` can be applied (0 = none).

# %%
import os
import glob
import pickle
from pathlib import PurePath

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from fair.energy_balance_model import EnergyBalanceModel

# %%
ebm_df = pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv')


# %%
def detrended_variance(x):
    """Variance of a series about its least-squares linear trend (removes drift)."""
    t = np.arange(len(x))
    resid = x - np.polyval(np.polyfit(t, x, 1), t)
    return np.sum(resid ** 2) / (len(x) - 2), len(x) - 2


sigma_records = []
for model in ebm_df.model:
    files = glob.glob(f'../data/cmip6-hbf/cmip_data/{model}/piControl/*_anomalies.csv')
    var_T, var_N, dof = [], [], []
    for file in files:
        pic = pd.read_csv(file, index_col=0).dropna()
        if len(pic) < 50:  # too short to say anything useful
            continue
        rndt = (pic['rsdt'] - pic['rsut'] - pic['rlut']).values
        vT, d = detrended_variance(pic['tas'].values)
        vN, _ = detrended_variance(rndt)
        var_T.append(vT)
        var_N.append(vN)
        dof.append(d)
    if len(dof) == 0:
        print(f'No usable piControl for {model}')
        continue
    # pool across piControl segments, weighting by degrees of freedom
    sigma_records.append({
        'model': model,
        'sigma_T': np.sqrt(np.average(var_T, weights=dof)),
        'sigma_N': np.sqrt(np.average(var_N, weights=dof)),
        'n_years': int(np.sum(dof)) + 2 * len(dof),
        'n_segments': len(dof),
    })

sigma_df = pd.DataFrame(sigma_records)
os.makedirs('../output/calibrations', exist_ok=True)
sigma_df.to_csv('../output/calibrations/piControl_sigma_cmip6.csv', index=False)
sigma_df.describe()

# %%
sigma_lookup = sigma_df.set_index('model')


# %%
LAMBDA_SMOOTH = 0.0  # weight on squared second differences of F (chi-squared units per (W m-2)^2); 0 = off


def make_ebm(C1, C2, kappa1, kappa2, epsilon):
    return EnergyBalanceModel(
        ocean_heat_capacity=[C1, C2],
        ocean_heat_transfer=[kappa1, kappa2],
        deep_ocean_efficacy=epsilon,
        gamma_autocorrelation=1000,
    )


def response_matrices(n, C1, C2, kappa1, kappa2, epsilon):
    """Matrices A_T, A_N (n x n) such that T = A_T @ F and N = A_N @ F.

    The EBM is linear and time-invariant, so one run with a unit pulse of forcing in the
    first year gives the kernel; the matrices are lower-triangular Toeplitz.
    """
    impulse = np.zeros(n)
    impulse[0] = 1.0
    ebm = make_ebm(C1, C2, kappa1, kappa2, epsilon)
    ebm.add_forcing(impulse, timestep=1)
    ebm.run()
    kernel_T = ebm.temperature[:, 0]
    kernel_N = ebm.toa_imbalance
    lag = np.arange(n)[:, None] - np.arange(n)[None, :]
    valid = lag >= 0
    lag = np.where(valid, lag, 0)
    return np.where(valid, kernel_T[lag], 0.0), np.where(valid, kernel_N[lag], 0.0)


def solve_forcing(tas_truth, rndt_truth, sigma_T, sigma_N, C1, C2, kappa1, kappa2, epsilon, lam=LAMBDA_SMOOTH):
    """Minimise the weighted chi-squared (plus optional smoothness penalty) exactly."""
    n = len(tas_truth)
    A_T, A_N = response_matrices(n, C1, C2, kappa1, kappa2, epsilon)
    A = np.vstack([A_T / sigma_T, A_N / sigma_N])
    y = np.concatenate([tas_truth / sigma_T, rndt_truth / sigma_N])
    if lam > 0:
        D = np.diff(np.eye(n), n=2, axis=0)
        A = np.vstack([A, np.sqrt(lam) * D])
        y = np.concatenate([y, np.zeros(D.shape[0])])
    forcing, *_ = np.linalg.lstsq(A, y, rcond=None)
    chi2 = np.sum(((A_T @ forcing - tas_truth) / sigma_T) ** 2 + ((A_N @ forcing - rndt_truth) / sigma_N) ** 2)
    return forcing, chi2


# %%
# sanity check: the matrix representation reproduces a direct EBM run
_rng = np.random.default_rng(0)
_F = _rng.normal(size=50)
_row = ebm_df.iloc[0]
_pars = (_row.C1, _row.C2, _row.kappa1, _row.kappa2, _row.epsilon)
_A_T, _A_N = response_matrices(50, *_pars)
_ebm = make_ebm(*_pars)
_ebm.add_forcing(_F, timestep=1)
_ebm.run()
np.testing.assert_allclose(_A_T @ _F, _ebm.temperature[:, 0], atol=1e-10)
np.testing.assert_allclose(_A_N @ _F, _ebm.toa_imbalance, atol=1e-10)


# %%
overrides = {}
for idx, row in ebm_df.iterrows():
    overrides[row.model] = 'r*' + row.run[-6:]

# %%
overrides

# %%
overrides['GISS-E2-1-G'] = 'r*i1p1f2'
overrides['GISS-E2-1-H'] = 'r*i1p1f2'
overrides['CanESM5'] = 'r*i1p2f1'


# %%
len(overrides)

# %%
data = {}

for idx, row in tqdm(ebm_df.iterrows(), total=len(overrides)):
    if row.model not in sigma_lookup.index:
        continue
    available_files = glob.glob(f"../data/cmip6-hbf/cmip_data/{row.model}/historical/*_{overrides[row.model]}_*")
    if len(available_files) == 0:
        continue
    sigma_T = sigma_lookup.loc[row.model, 'sigma_T']
    sigma_N = sigma_lookup.loc[row.model, 'sigma_N']
    data[row.model] = {}
    data[row.model]['historical'] = {}
    for file in available_files:
        run = PurePath(file).parts[6].split("_")[2]

        # remove short and fast warming runs from EC-Earth3
        if row.model == 'EC-Earth3':
            if int(run.split('i')[0][1:]) >= 100:
                continue
        data[row.model]['historical'][run] = {}
        hist_df = pd.read_csv(file, index_col=0)
        hist_df['rndt'] = hist_df['rsdt'] - hist_df['rsut'] - hist_df['rlut']

        # AWI has NaN tas in 1850 - relatively safe to call it zero
        if row.model == 'AWI-CM-1-1-MR':
            hist_df.loc[1850, 'tas'] = 0

        # TODO: remove short run 1 and run 4 from E3SM-1-0
        # TODO: remove r10 from EC-Earth3-Veg - missing 1880

        # EBM parameters
        C1 = row.C1
        C2 = row.C2
        kappa1 = row.kappa1
        kappa2 = row.kappa2
        epsilon = row.epsilon

        # exact weighted least-squares solve for the forcing
        forcing_fitted, chi2 = solve_forcing(
            hist_df.tas.values, hist_df.rndt.values, sigma_T, sigma_N, C1, C2, kappa1, kappa2, epsilon
        )

        # run EBM one more time in forward mode with forcing
        ebm = make_ebm(C1, C2, kappa1, kappa2, epsilon)
        ebm.add_forcing(forcing_fitted, timestep=1)
        ebm.run()

        data[row.model]['historical'][run]['temperature_fitted'] = ebm.temperature[:, 0]
        data[row.model]['historical'][run]['temperature_truth'] = hist_df.tas.values
        data[row.model]['historical'][run]['toa_fitted'] = ebm.toa_imbalance
        data[row.model]['historical'][run]['toa_truth'] = hist_df.rndt.values
        data[row.model]['historical'][run]['forcing_fitted'] = forcing_fitted
        data[row.model]['historical'][run]['sigma_T'] = sigma_T
        data[row.model]['historical'][run]['sigma_N'] = sigma_N
        data[row.model]['historical'][run]['chi2'] = chi2

# %%
# # manual trimming - EC-Earth3 simulations with r>100 are too short and warm very quickly
# ecearth3_runs = list(data['EC-Earth3']['historical'].keys())
# for run in ecearth3_runs:
#     if int(run.split('i')[0][1:]) >= 100:
#         del data['EC-Earth3']['historical'][run]

# %%
def make_grid(n, ncols_max=6, panel=(3.2, 2.4)):
    """Roughly 4:3 landscape grid with no more empty panels than needed."""
    ncols = min(n, ncols_max, int(np.ceil(np.sqrt(n * 4 / 3))))
    nrows = int(np.ceil(n / ncols))
    fig, ax = pl.subplots(
        nrows, ncols,
        figsize=(panel[0] * ncols, panel[1] * nrows),
        squeeze=False, sharex=True,
    )
    ax = ax.ravel()
    for a in ax[n:]:
        a.set_visible(False)
    return fig, ax


# %%
os.makedirs('../plots/diagnostics/temperature/historical', exist_ok=True)
for idx, row in ebm_df.iterrows():
    if row.model not in data:
        continue
    n_runs = len(data[row.model]['historical'])
    fig, ax = make_grid(n_runs)
    for irun, run in enumerate(data[row.model]['historical']):
        ax[irun].plot(np.arange(1850, 1850+len(data[row.model]['historical'][run]['temperature_fitted'])), data[row.model]['historical'][run]['temperature_fitted'], color='k')
        ax[irun].plot(np.arange(1850, 1850+len(data[row.model]['historical'][run]['temperature_fitted'])), data[row.model]['historical'][run]['temperature_truth'], color='b')
        ax[irun].set_title(f'{row.model}, {run}')
    fig.tight_layout()
    pl.savefig(f'../plots/diagnostics/temperature/historical/{row.model}.png')
    pl.close(fig)

# %%
os.makedirs('../plots/diagnostics/toa/historical', exist_ok=True)
for idx, row in ebm_df.iterrows():
    if row.model not in data:
        continue
    n_runs = len(data[row.model]['historical'])
    fig, ax = make_grid(n_runs)
    for irun, run in enumerate(data[row.model]['historical']):
        ax[irun].plot(np.arange(1850, 1850+len(data[row.model]['historical'][run]['toa_fitted'])), data[row.model]['historical'][run]['toa_fitted'], color='k')
        ax[irun].plot(np.arange(1850, 1850+len(data[row.model]['historical'][run]['toa_truth'])), data[row.model]['historical'][run]['toa_truth'], color='b')
        ax[irun].set_title(f'{row.model}, {run}')
    fig.tight_layout()
    pl.savefig(f'../plots/diagnostics/toa/historical/{row.model}.png')
    pl.close(fig)

# %%
os.makedirs('../plots/diagnostics/forcing/historical', exist_ok=True)
for idx, row in ebm_df.iterrows():
    if row.model not in data:
        continue
    n_runs = len(data[row.model]['historical'])
    fig, ax = make_grid(n_runs)
    for irun, run in enumerate(data[row.model]['historical']):
        ax[irun].plot(np.arange(1850, 1850+len(data[row.model]['historical'][run]['forcing_fitted'])), data[row.model]['historical'][run]['forcing_fitted'], color='k')
        ax[irun].set_title(f'{row.model}, {run}')
    fig.tight_layout()
    pl.savefig(f'../plots/diagnostics/forcing/historical/{row.model}.png')
    pl.close(fig)

# %%
# estimate CO2 and non-CO2 forcing
df_co2_conc_ssp = pd.read_csv('../data/ssp_co2_concentration.csv', index_col=0)
alpha = ebm_df['F_4xCO2'] / np.log(4)

x0=284.316999854786

def myhre(x, alpha):
    return alpha * np.log(x/x0)

co2_conc = df_co2_conc_ssp.loc[:, 'ssp245'].values

for idx, row in ebm_df.iterrows():
    if row.model not in data:
        continue
    for irun, run in enumerate(data[row.model]['historical']):
        sim_length = len(data[row.model]['historical'][run]['forcing_fitted'])
        data[row.model]['historical'][run]['forcing_co2'] = myhre(co2_conc[:sim_length], ebm_df.loc[ebm_df.model==row.model, ['F_4xCO2']].values[0,0] / np.log(4))
        data[row.model]['historical'][run]['forcing_nonco2'] = data[row.model]['historical'][run]['forcing_fitted'] - data[row.model]['historical'][run]['forcing_co2']

# %%
os.makedirs('../plots/diagnostics/forcing_nonco2/historical', exist_ok=True)
for idx, row in ebm_df.iterrows():
    if row.model not in data:
        continue
    n_runs = len(data[row.model]['historical'])
    fig, ax = make_grid(n_runs)
    for irun, run in enumerate(data[row.model]['historical']):
        ax[irun].plot(np.arange(1850, 1850+len(data[row.model]['historical'][run]['forcing_nonco2'])), data[row.model]['historical'][run]['forcing_nonco2'], color='k')
        ax[irun].set_title(f'{row.model}, {run}')
    fig.tight_layout()
    pl.savefig(f'../plots/diagnostics/forcing_nonco2/historical/{row.model}.png')
    pl.close(fig)

# %%
with open('../output/results_historical.pickle', 'wb') as handle:
    pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

# %%
