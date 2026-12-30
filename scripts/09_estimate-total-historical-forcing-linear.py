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
# # Calculate total, CO2 and non-CO2 forcing in each model
#
# We take the EBM calibrations from 4xCO2 and estimate F so that the EBM matches the ESM N and T.
#
# The EBM is linear in the forcing, so (T, N) = A F, where A is a lower-triangular Toeplitz matrix
# built from the EBM's response to a unit impulse of forcing. The noise-weighted chi-squared
# is then minimised exactly with one weighted linear least-squares solve, rather than iteratively.
# Optionally a second-difference smoothness penalty `LAMBDA_SMOOTH` can be applied (0 = none).
#
# This is done for both CMIP6 and CMIP7. CMIP6 outputs are unchanged (`results_historical.pickle`,
# `piControl_sigma_cmip6.csv`, plots in `plots/diagnostics/*/historical/`). CMIP7 outputs are written
# alongside as `results_historical_cmip7.pickle`, `piControl_sigma_cmip7.csv` and
# `plots/diagnostics/*/historical_cmip7/`.
#
# CMIP7 also fits the emissions-driven `esm-hist` runs (against `esm-piControl` noise), where the model's
# own CO2 is available: the `co2` column of the anomaly file, else `data/cmip7_co2`. That CO2 is used for the
# CO2/non-CO2 split of those runs. Runs without CO2 output (ACCESS-ESM1-6, CanESM6-0-MR) get total forcing
# only, with the CO2 and non-CO2 forcing set to NaN. Results are stored under the `esm-hist` key of each
# model, alongside `historical`.
#
# The CO2/non-CO2 split of the concentration-driven `historical` runs uses the prescribed CO2
# concentration: CMIP6 SSP2-4.5 (`data/ssp_co2_concentration.csv`, historical to 2014) for CMIP6 and the
# CMIP7 ScenarioMIP series (`data/cmip7_co2_concentration.csv`, made by `02_download-cmip7-co2-concentration.py`;
# 1850-2021 is the same in every scenario) for CMIP7. The total fitted forcing does not depend on it.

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
LAMBDA_SMOOTH = 0.0  # weight on squared second differences of F (chi-squared units per (W m-2)^2); 0 = off


def detrended_variance(x):
    """Variance of a series about its least-squares linear trend (removes drift)."""
    t = np.arange(len(x))
    resid = x - np.polyval(np.polyfit(t, x, 1), t)
    return np.sum(resid ** 2) / (len(x) - 2), len(x) - 2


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
_ebm_check = pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv')
_rng = np.random.default_rng(0)
_F = _rng.normal(size=50)
_row = _ebm_check.iloc[0]
_pars = (_row.C1, _row.C2, _row.kappa1, _row.kappa2, _row.epsilon)
_A_T, _A_N = response_matrices(50, *_pars)
_ebm = make_ebm(*_pars)
_ebm.add_forcing(_F, timestep=1)
_ebm.run()
np.testing.assert_allclose(_A_T @ _F, _ebm.temperature[:, 0], atol=1e-10)
np.testing.assert_allclose(_A_N @ _F, _ebm.toa_imbalance, atol=1e-10)


# %%
# where each MIP era keeps its data and outputs. CMIP6 paths are those used by the later scripts.
eras = {
    'cmip6': {
        'ebm_file': '../output/calibrations/4xCO2_cummins_ebm2_cmip6.csv',
        'data_dir': '../data/cmip6-hbf/cmip_data',
        'sigma_file': '../output/calibrations/piControl_sigma_cmip6.csv',
        'pickle_file': '../output/results_historical.pickle',
        'plot_subdir': 'historical',
        'co2_file': '../data/ssp_co2_concentration.csv',
        'co2_column': 'ssp245',
    },
    'cmip7': {
        'ebm_file': '../output/calibrations/4xCO2_cummins_ebm2_cmip7.csv',
        'data_dir': '../data/cmip7_anomalies/cmip_data',
        'sigma_file': '../output/calibrations/piControl_sigma_cmip7.csv',
        'pickle_file': '../output/results_historical_cmip7.pickle',
        'plot_subdir': 'historical_cmip7',
        'co2_file': '../data/cmip7_co2_concentration.csv',
        'co2_column': 'scen7-m',
    },
}


def myhre(x, alpha, x0):
    return alpha * np.log(x / x0)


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


def piControl_sigma(ebm_df, data_dir, control='piControl'):
    """Noise level of T and N in each model from the detrended control run."""
    records = []
    for model in ebm_df.model:
        files = glob.glob(f'{data_dir}/{model}/{control}/*_anomalies.csv')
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
            print(f'No usable {control} for {model}')
            continue
        # pool across piControl segments, weighting by degrees of freedom
        records.append({
            'model': model,
            'sigma_T': np.sqrt(np.average(var_T, weights=dof)),
            'sigma_N': np.sqrt(np.average(var_N, weights=dof)),
            'n_years': int(np.sum(dof)) + 2 * len(dof),
            'n_segments': len(dof),
        })
    return pd.DataFrame(records)


def read_co2(model, experiment, run, file_df):
    """The model's own annual CO2 (ppm) for an emissions-driven run, or None if not available."""
    if 'co2' in file_df.columns and file_df['co2'].notna().all():
        return file_df['co2'].values
    co2_file = f'../data/cmip7_co2/cmip_data/{model}/{experiment}/{model}_{experiment}_{run}_co2.csv'
    if os.path.exists(co2_file):
        return pd.read_csv(co2_file, index_col=0)['co2'].values
    return None


def run_era(era, calibration=''):
    """Fit one MIP era. `calibration` is the suffix of an alternative EBM calibration ('_300yr'): its results get
    the same suffix, and the control noise levels and diagnostic plots of the main run are not rewritten."""
    cfg = dict(eras[era])
    for key in ('ebm_file', 'pickle_file'):
        root, ext = os.path.splitext(cfg[key])
        cfg[key] = root + calibration + ext
    ebm_df = pd.read_csv(cfg['ebm_file'])
    # one calibration per model (CMIP7 FGOALS-g3-5 has two members; use the first)
    ebm_df = ebm_df.drop_duplicates(subset='model', keep='first').reset_index(drop=True)
    print(f'--- {era.upper()}: {len(ebm_df)} models ---')
    # prescribed CO2 concentration (ppm), 1850 onwards
    co2_conc = pd.read_csv(cfg['co2_file'], index_col=0, encoding='utf-8-sig').loc[:, cfg['co2_column']].values
    # reference (1850) concentration for the CO2 forcing, used for historical and esm-hist alike
    x0 = co2_conc[0]
    print(f'1850 CO2 reference: {x0:.3f} ppm')

    # experiments to fit, with the control run that sets the noise level of each
    experiments = {'historical': 'piControl'}
    if era == 'cmip7':
        experiments['esm-hist'] = 'esm-piControl'

    sigma_tables = {
        experiment: piControl_sigma(ebm_df, cfg['data_dir'], control)
        for experiment, control in experiments.items()
    }
    os.makedirs('../output/calibrations', exist_ok=True)
    if calibration:
        pass  # the noise levels do not depend on the calibration
    elif era == 'cmip6':
        sigma_tables['historical'].to_csv(cfg['sigma_file'], index=False)
    else:
        pd.concat(
            [t.assign(control=experiments[e]) for e, t in sigma_tables.items()]
        ).to_csv(cfg['sigma_file'], index=False)

    # which ensemble members of the historical run go with each calibration: same i, p and f as
    # the calibrated abrupt-4xCO2 run, apart from the exceptions below
    overrides = {row.model: 'r*' + row.run[-6:] for _, row in ebm_df.iterrows()}
    if era == 'cmip6':
        overrides['GISS-E2-1-G'] = 'r*i1p1f2'
        overrides['GISS-E2-1-H'] = 'r*i1p1f2'
        overrides['CanESM5'] = 'r*i1p2f1'
    else:
        # the UKESM1-3-LL historical runs use forcing index f2; its other runs use f1
        overrides['UKESM1-3-LL'] = 'r*i1p1f2'
    # esm-hist members: any forcing index (UKESM1-3-LL r7 and r8 are f2, the rest f1)
    esm_overrides = {model: pattern[:-1] + '*' for model, pattern in
                     {row.model: 'r*' + row.run[-6:] for _, row in ebm_df.iterrows()}.items()}

    data = {}
    for experiment in experiments:
        sigma_lookup = sigma_tables[experiment].set_index('model')
        patterns = overrides if experiment == 'historical' else esm_overrides
        for idx, row in tqdm(ebm_df.iterrows(), total=len(ebm_df), desc=experiment):
            if row.model not in sigma_lookup.index:
                continue
            available_files = sorted(glob.glob(
                f"{cfg['data_dir']}/{row.model}/{experiment}/*_{patterns[row.model]}_*"
            ))
            if len(available_files) == 0:
                print(f'No {experiment} runs for {row.model}')
                continue
            sigma_T = sigma_lookup.loc[row.model, 'sigma_T']
            sigma_N = sigma_lookup.loc[row.model, 'sigma_N']
            runs_out = {}
            for file in available_files:
                run = PurePath(file).name.split("_")[2]

                # remove short and fast warming runs from EC-Earth3
                if row.model == 'EC-Earth3':
                    if int(run.split('i')[0][1:]) >= 100:
                        continue
                hist_df = pd.read_csv(file, index_col=0)
                hist_df['rndt'] = hist_df['rsdt'] - hist_df['rsut'] - hist_df['rlut']

                # AWI has NaN tas in 1850 - relatively safe to call it zero
                if row.model == 'AWI-CM-1-1-MR':
                    hist_df.loc[1850, 'tas'] = 0

                # TODO: remove short run 1 and run 4 from E3SM-1-0
                # TODO: remove r10 from EC-Earth3-Veg - missing 1880

                if hist_df[['tas', 'rndt']].isna().any().any():
                    print(f'Skipping {row.model} {experiment} {run}: missing values')
                    continue

                # exact weighted least-squares solve for the forcing
                forcing_fitted, chi2 = solve_forcing(
                    hist_df.tas.values, hist_df.rndt.values, sigma_T, sigma_N,
                    row.C1, row.C2, row.kappa1, row.kappa2, row.epsilon
                )

                # run EBM one more time in forward mode with forcing
                ebm = make_ebm(row.C1, row.C2, row.kappa1, row.kappa2, row.epsilon)
                ebm.add_forcing(forcing_fitted, timestep=1)
                ebm.run()

                # CO2 and non-CO2 forcing: prescribed concentration for historical, the run's own
                # CO2 for esm-hist (NaN where the run has none)
                n = len(forcing_fitted)
                if experiment == 'historical':
                    co2 = co2_conc[:n]
                else:
                    co2 = read_co2(row.model, experiment, run, hist_df.reset_index())
                    if co2 is None or len(co2) < n:
                        co2 = np.full(n, np.nan)
                    co2 = co2[:n]
                forcing_co2 = myhre(co2, row.F_4xCO2 / np.log(4), x0)

                runs_out[run] = {
                    'temperature_fitted': ebm.temperature[:, 0],
                    'temperature_truth': hist_df.tas.values,
                    'toa_fitted': ebm.toa_imbalance,
                    'toa_truth': hist_df.rndt.values,
                    'forcing_fitted': forcing_fitted,
                    'sigma_T': sigma_T,
                    'sigma_N': sigma_N,
                    'chi2': chi2,
                    'forcing_co2': forcing_co2,
                    'forcing_nonco2': forcing_fitted - forcing_co2,
                }
            if runs_out:
                data.setdefault(row.model, {})[experiment] = runs_out

    # diagnostic plots
    panels = {
        'temperature': [('temperature_fitted', 'k'), ('temperature_truth', 'b')],
        'toa': [('toa_fitted', 'k'), ('toa_truth', 'b')],
        'forcing': [('forcing_fitted', 'k')],
        'forcing_nonco2': [('forcing_nonco2', 'k')],
    }
    for experiment in ([] if calibration else experiments):
        for name, series in panels.items():
            outdir = f"../plots/diagnostics/{name}/{cfg['plot_subdir']}"
            if experiment != 'historical':
                outdir = f"../plots/diagnostics/{name}/{experiment}_{era}"
            os.makedirs(outdir, exist_ok=True)
            for model in ebm_df.model:
                if model not in data or experiment not in data[model]:
                    continue
                runs = data[model][experiment]
                if name == 'forcing_nonco2' and all(np.isnan(r['forcing_nonco2']).all() for r in runs.values()):
                    continue
                fig, ax = make_grid(len(runs))
                for irun, run in enumerate(runs):
                    for key, color in series:
                        y = runs[run][key]
                        ax[irun].plot(np.arange(1850, 1850 + len(y)), y, color=color)
                    ax[irun].set_title(f'{model}, {run}')
                fig.tight_layout()
                pl.savefig(f'{outdir}/{model}.png')
                pl.savefig(f'{outdir}/{model}.pdf')
                pl.close(fig)

    with open(cfg['pickle_file'], 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return data, pd.concat([t.assign(control=experiments[e]) for e, t in sigma_tables.items()])


# %%
data_cmip6, sigma_cmip6 = run_era('cmip6')

# %%
data_cmip7, sigma_cmip7 = run_era('cmip7')

# %%
# CMIP7 again with the 300-year and full-length EBM calibrations, for the models that have them
data_cmip7_300yr, _ = run_era('cmip7', '_300yr')
data_cmip7_full, _ = run_era('cmip7', '_full')

# %%
sigma_cmip7

# %%
# CMIP7 fit quality: chi-squared per data point, mean over members, for a quick sanity check
pd.DataFrame({
    (model, experiment): {
        'n_members': len(runs),
        'chi2_per_point': np.mean([r['chi2'] / (2 * len(r['forcing_fitted'])) for r in runs.values()]),
        'has_co2': not np.isnan(next(iter(runs.values()))['forcing_co2']).all(),
    }
    for model, d in data_cmip7.items()
    for experiment, runs in d.items()
}).T

# %%
