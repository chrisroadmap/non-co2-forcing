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

# %%
import os
from pathlib import PurePath
import glob

from tqdm.auto import tqdm
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as pl

from fair.energy_balance_model import EnergyBalanceModel

# %%
with open('../output/results_historical.pickle', 'rb') as handle:
    data = pickle.load(handle)

# %%
ebm_df = pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv')


# %%
# per-model internal variability of annual-mean tas and rndt, from detrended piControl (written by script 04)
sigma_lookup = pd.read_csv('../output/calibrations/piControl_sigma_cmip6.csv', index_col='model')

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
    """Minimise the noise-weighted chi-squared (plus optional smoothness penalty) exactly."""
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
overrides = {model: '*' for model in data}
overrides['GISS-E2-1-G'] = 'r*i1p1f2'
overrides['GISS-E2-1-H'] = 'r*i1p1f2'
overrides['CanESM5'] = 'r*i1p2f1'

# %%
# has a strange offset issue in 1pctCO2 and historical simulation also starts a bit warm - better to not trust
del data['KIOST-ESM']

# %%
for model in tqdm(data):
    for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
        available_files = glob.glob(f"../data/cmip6-hbf/cmip_data/{model}/{scenario}/*{overrides[model]}*.csv")
        if len(available_files) > 0:
            data[model][scenario] = {}
        for file in available_files:
            run = PurePath(file).parts[6].split("_")[2]
        
            # remove short and fast warming runs from EC-Earth3
            if model=='EC-Earth3':
                if int(run.split('i')[0][1:]) >= 100:
                    continue

            # remove dodgy r10
            if model=='EC-Earth3-Veg':
                if int(run.split('i')[0][1:]) == 10:
                    continue
            
            if run in data[model]['historical']:
                data[model][scenario][run] = {}
                scen_df = pd.read_csv(file, index_col=0)
                scen_df['rndt'] = scen_df['rsdt'] - scen_df['rsut'] - scen_df['rlut']
                data[model][scenario][run]['toa_truth'] = np.zeros(165 + len(scen_df['rndt']))
                data[model][scenario][run]['toa_truth'][:165] = data[model]['historical'][run]['toa_truth'][:165]
                data[model][scenario][run]['toa_truth'][165:] = scen_df['rndt']
                data[model][scenario][run]['temperature_truth'] = np.zeros(165 + len(scen_df['tas']))
                data[model][scenario][run]['temperature_truth'][:165] = data[model]['historical'][run]['temperature_truth'][:165]
                data[model][scenario][run]['temperature_truth'][165:] = scen_df['tas']
            

                # EBM parameters
                C1 = ebm_df.loc[ebm_df['model']==model, 'C1'].values[0]
                C2 = ebm_df.loc[ebm_df['model']==model, 'C2'].values[0]
                kappa1 = ebm_df.loc[ebm_df['model']==model, 'kappa1'].values[0]
                kappa2 = ebm_df.loc[ebm_df['model']==model, 'kappa2'].values[0]
                epsilon = ebm_df.loc[ebm_df['model']==model, 'epsilon'].values[0]
    
                # exact noise-weighted least-squares solve for the forcing
                sigma_T = sigma_lookup.loc[model, 'sigma_T']
                sigma_N = sigma_lookup.loc[model, 'sigma_N']
                forcing_fitted, chi2 = solve_forcing(
                    data[model][scenario][run]['temperature_truth'],
                    data[model][scenario][run]['toa_truth'],
                    sigma_T, sigma_N, C1, C2, kappa1, kappa2, epsilon
                )

                # run EBM one more time in forward mode with forcing
                ebm = make_ebm(C1, C2, kappa1, kappa2, epsilon)
                ebm.add_forcing(forcing_fitted, timestep=1)
                ebm.run()
        
                data[model][scenario][run]['temperature_fitted'] = ebm.temperature[:, 0]
                data[model][scenario][run]['toa_fitted'] = ebm.toa_imbalance
                data[model][scenario][run]['forcing_fitted'] = forcing_fitted
                data[model][scenario][run]['chi2'] = chi2

# %%
# estimate CO2 and non-CO2 forcing
df_co2_conc_ssp = pd.read_csv('../data/ssp_co2_concentration.csv', index_col=0)
alpha = ebm_df['F_4xCO2'] / np.log(4)

x0=284.316999854786

def myhre(x, alpha):
    return alpha * np.log(x/x0)

for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
    co2_conc = df_co2_conc_ssp.loc[:, scenario].values

    for model in data:
        if scenario not in data[model]:
            continue
        n_runs = len(data[model][scenario])
        if n_runs == 0:
            continue
        for irun, run in enumerate(data[model][scenario]):
            sim_length = len(data[model][scenario][run]['forcing_fitted'])
            data[model][scenario][run]['forcing_co2'] = myhre(co2_conc[:sim_length], ebm_df.loc[ebm_df.model==model, ['F_4xCO2']].values[0,0] / np.log(4))
            data[model][scenario][run]['forcing_nonco2'] = data[model][scenario][run]['forcing_fitted'] - data[model][scenario][run]['forcing_co2']

# %%
with open('../output/results_scenarios.pickle', 'wb') as handle:
    pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

# %%
for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
    os.makedirs(f'../plots/diagnostics/temperature/{scenario}', exist_ok=True)
    for model in data:
        if scenario not in data[model]:
            continue
        n_runs = len(data[model][scenario])
        if n_runs == 0:
            continue
        fig, ax = make_grid(n_runs)
        for irun, run in enumerate(data[model][scenario]):
            ax[irun].plot(np.arange(1850, 1850+len(data[model][scenario][run]['temperature_fitted'])), data[model][scenario][run]['temperature_fitted'], color='k')
            ax[irun].plot(np.arange(1850, 1850+len(data[model][scenario][run]['temperature_truth'])), data[model][scenario][run]['temperature_truth'], color='b')
            ax[irun].set_title(f'{model}, {scenario}, {run}')
        fig.tight_layout()
        pl.savefig(f'../plots/diagnostics/temperature/{scenario}/{model}.png')
        pl.close(fig)

# %%
for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:

    os.makedirs(f'../plots/diagnostics/toa/{scenario}', exist_ok=True)
    for model in data:
        if scenario not in data[model]:
            continue
        n_runs = len(data[model][scenario])
        if n_runs == 0:
            continue
        fig, ax = make_grid(n_runs)
        for irun, run in enumerate(data[model][scenario]):
            ax[irun].plot(np.arange(1850, 1850+len(data[model][scenario][run]['toa_fitted'])), data[model][scenario][run]['toa_fitted'], color='k')
            ax[irun].plot(np.arange(1850, 1850+len(data[model][scenario][run]['toa_truth'])), data[model][scenario][run]['toa_truth'], color='b')
            ax[irun].set_title(f'{model}, {scenario}, {run}')
        fig.tight_layout()
        pl.savefig(f'../plots/diagnostics/toa/{scenario}/{model}.png')
        pl.close(fig)

# %%
for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
    os.makedirs(f'../plots/diagnostics/forcing_nonco2/{scenario}', exist_ok=True)
    for model in data:
        if scenario not in data[model]:
            continue
        n_runs = len(data[model][scenario])
        if n_runs == 0:
            continue
        fig, ax = make_grid(n_runs)
        for irun, run in enumerate(data[model][scenario]):
            ax[irun].plot(np.arange(1850, 1850+len(data[model][scenario][run]['forcing_nonco2'])), data[model][scenario][run]['forcing_nonco2'], color='k')
            ax[irun].set_title(f'{model}, {scenario}, {run}')
        fig.tight_layout()
        pl.savefig(f'../plots/diagnostics/forcing_nonco2/{scenario}/{model}.png')
        pl.close(fig)

# %%
for scenario in ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']:
    os.makedirs(f'../plots/diagnostics/forcing/{scenario}', exist_ok=True)
    for model in data:
        if scenario not in data[model]:
            continue
        n_runs = len(data[model][scenario])
        if n_runs == 0:
            continue
        fig, ax = make_grid(n_runs)
        for irun, run in enumerate(data[model][scenario]):
            ax[irun].plot(np.arange(1850, 1850+len(data[model][scenario][run]['forcing_fitted'])), data[model][scenario][run]['forcing_fitted'], color='k')
            ax[irun].set_title(f'{model}, {scenario}, {run}')
        fig.tight_layout()
        pl.savefig(f'../plots/diagnostics/forcing/{scenario}/{model}.png')
        pl.close(fig)

# %%
