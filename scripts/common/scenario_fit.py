"""Fit the forcing in scenario runs: the code shared by scripts 13 (CMIP6) and 14 (CMIP7).

Each scenario run is joined to its historical run and the forcing over the whole period is fitted as in
script 09: the EBM calibrated to abrupt-4xCO2 is matched to the ESM T and N with one weighted linear
least-squares solve.
"""

import os
from pathlib import PurePath
import glob

from tqdm.auto import tqdm
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as pl

from fair.energy_balance_model import EnergyBalanceModel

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


def read_co2(model, experiment, run, file_df):
    """The model's own annual CO2 (ppm) for an emissions-driven run, or None if not available."""
    if 'co2' in file_df.columns and file_df['co2'].notna().all():
        return file_df['co2'].values
    co2_file = f'../data/cmip7_co2/cmip_data/{model}/{experiment}/{model}_{experiment}_{run}_co2.csv'
    if os.path.exists(co2_file):
        return pd.read_csv(co2_file, index_col=0)['co2'].values
    return None


def read_anomalies(data_dir, model, experiment, run):
    """One run's anomaly table (indexed by year), or None if there is no such file."""
    path = f'{data_dir}/{model}/{experiment}/{model}_{experiment}_{run}_anomalies.csv'
    return pd.read_csv(path, index_col=0) if os.path.exists(path) else None


def plot_diagnostics(data, scenarios):
    panels = {
        'temperature': [('temperature_fitted', 'k'), ('temperature_truth', 'b')],
        'toa': [('toa_fitted', 'k'), ('toa_truth', 'b')],
        'forcing_nonco2': [('forcing_nonco2', 'k')],
        'forcing': [('forcing_fitted', 'k')],
    }
    for name, series in panels.items():
        for scenario in scenarios:
            outdir = f'../plots/diagnostics/{name}/{scenario}'
            os.makedirs(outdir, exist_ok=True)
            for model in data:
                if scenario not in data[model] or len(data[model][scenario]) == 0:
                    continue
                if name == 'forcing_nonco2' and all(
                    np.isnan(r['forcing_nonco2']).all() for r in data[model][scenario].values()
                ):
                    continue
                fig, ax = make_grid(len(data[model][scenario]))
                for irun, run in enumerate(data[model][scenario]):
                    for key, color in series:
                        y = data[model][scenario][run][key]
                        ax[irun].plot(np.arange(1850, 1850 + len(y)), y, color=color)
                    ax[irun].set_title(f'{model}, {scenario}, {run}')
                fig.tight_layout()
                pl.savefig(f'{outdir}/{model}.png')
                pl.savefig(f'{outdir}/{model}.pdf')
                pl.close(fig)


def run_era(era, cfg):
    """Fit every scenario run of one MIP era ('cmip6' or 'cmip7') and save the results to cfg['out_pickle']."""
    with open(cfg['historical_pickle'], 'rb') as handle:
        data = pickle.load(handle)
    ebm_df = pd.read_csv(cfg['ebm_file']).drop_duplicates(subset='model', keep='first')
    ebm_df = ebm_df.set_index('model')
    sigma_all = pd.read_csv(cfg['sigma_file'])
    co2_conc_df = pd.read_csv(cfg['co2_file'], index_col=0, encoding='utf-8-sig')
    x0 = co2_conc_df.iloc[0, 0] if era == 'cmip7' else co2_conc_df.loc[1850, 'ssp245']  # 1850 CO2 (ppm)
    n_hist = cfg['n_history']

    if era == 'cmip6':
        # has a strange offset issue in 1pctCO2 and historical simulation also starts a bit warm - better to not trust
        del data['KIOST-ESM']
    # which ensemble members of the scenario go with each calibration (CMIP6; see run_label below)
    overrides = {model: '*' for model in data}
    overrides['GISS-E2-1-G'] = 'r*i1p1f2'
    overrides['GISS-E2-1-H'] = 'r*i1p1f2'
    overrides['CanESM5'] = 'r*i1p2f1'

    def parent_run(model, scenario, parent_experiment, run):
        """The historical (or esm-hist) run a scenario run continues, or None."""
        runs = data[model].get(parent_experiment, {})
        parents = cfg.get('parent_runs', {}).get((model, scenario))
        if parents is not None:  # member numbers do not match: taken from the files' metadata
            return parents[run] if parents[run] in runs else None
        if run in runs:
            return run
        if era == 'cmip7':
            # same realisation, i and p index; the forcing index may differ
            for candidate in runs:
                if candidate[:-1] == run[:-1]:
                    return candidate
        return None

    for scenario, (parent_experiment, conc_column) in cfg['scenarios'].items():
        experiment_sigma = 'esm-piControl' if parent_experiment == 'esm-hist' else 'piControl'
        scenario_dir = cfg.get('scenario_dirs', {}).get(scenario, cfg['data_dir'])
        bridge = cfg.get('bridges', {}).get(scenario)
        # years of history before the scenario starts (fewer for a scenario that branches early)
        n_before = cfg.get('branch_years', {}).get(scenario, 1850 + n_hist) - 1850
        for model in tqdm(data, desc=scenario):
            if model not in ebm_df.index or parent_experiment not in data[model]:
                continue
            if era == 'cmip6':
                pattern = cfg.get('member_exceptions', {}).get((model, scenario), overrides[model])
                available_files = glob.glob(f"{scenario_dir}/{model}/{scenario}/*{pattern}*.csv")
            else:
                available_files = glob.glob(f"{cfg['data_dir']}/{model}/{scenario}/*_anomalies.csv")
            available_files = sorted(available_files)
            if len(available_files) > 0:
                data[model][scenario] = {}
            if era == 'cmip7':
                sigma_rows = sigma_all[(sigma_all['model'] == model) & (sigma_all['control'] == experiment_sigma)]
                if len(sigma_rows) == 0:
                    continue
                sigma_T, sigma_N = sigma_rows.iloc[0][['sigma_T', 'sigma_N']]
            else:
                sigma_T, sigma_N = sigma_all.set_index('model').loc[model, ['sigma_T', 'sigma_N']]

            C1, C2, kappa1, kappa2, epsilon = ebm_df.loc[model, ['C1', 'C2', 'kappa1', 'kappa2', 'epsilon']]
            alpha = ebm_df.loc[model, 'F_4xCO2'] / np.log(4)
            for file in available_files:
                run = PurePath(file).name.split("_")[2]

                # remove short and fast warming runs from EC-Earth3
                if model == 'EC-Earth3':
                    if int(run.split('i')[0][1:]) >= 100:
                        continue

                # remove dodgy r10
                if model == 'EC-Earth3-Veg':
                    if int(run.split('i')[0][1:]) == 10:
                        continue

                scen_df = pd.read_csv(file, index_col=0)
                hist_run = parent_run(model, scenario, parent_experiment, run)
                if hist_run is not None:
                    hist = data[model][parent_experiment][hist_run]
                else:
                    # a member excepted from the calibration's variant has no fitted historical: read its data
                    if (model, scenario) not in cfg.get('member_exceptions', {}):
                        continue
                    hist_df = read_anomalies(cfg['data_dir'], model, parent_experiment, run)
                    if hist_df is None:
                        continue
                    hist_run = run
                    hist = {
                        'temperature_truth': hist_df['tas'].values,
                        'toa_truth': (hist_df['rsdt'] - hist_df['rsut'] - hist_df['rlut']).values,
                    }
                # a scenario that branches from another one (ssp534-over from ssp585) needs the years between
                first_year = 1850 + n_before
                if bridge is not None and scen_df.index[0] > first_year:
                    bridge_df = read_anomalies(cfg['data_dir'], model, bridge, run)
                    if bridge_df is None:
                        continue
                    scen_df = pd.concat([bridge_df.loc[:scen_df.index[0] - 1], scen_df])
                    assert (np.diff(scen_df.index) == 1).all() and scen_df.index[0] == first_year, (model, run)
                if cfg['last_year'] is not None:
                    scen_df = scen_df.loc[: cfg['last_year']]
                scen_df['rndt'] = scen_df['rsdt'] - scen_df['rsut'] - scen_df['rlut']
                result = {}
                result['toa_truth'] = np.concatenate([hist['toa_truth'][:n_before], scen_df['rndt'].values])
                result['temperature_truth'] = np.concatenate([hist['temperature_truth'][:n_before], scen_df['tas'].values])

                # exact noise-weighted least-squares solve for the forcing
                forcing_fitted, chi2 = solve_forcing(
                    result['temperature_truth'], result['toa_truth'],
                    sigma_T, sigma_N, C1, C2, kappa1, kappa2, epsilon
                )

                # run EBM one more time in forward mode with forcing
                ebm = make_ebm(C1, C2, kappa1, kappa2, epsilon)
                ebm.add_forcing(forcing_fitted, timestep=1)
                ebm.run()

                result['temperature_fitted'] = ebm.temperature[:, 0]
                result['toa_fitted'] = ebm.toa_imbalance
                result['forcing_fitted'] = forcing_fitted
                result['chi2'] = chi2

                # CO2 and non-CO2 forcing
                n = len(forcing_fitted)
                if conc_column is not None:
                    forcing_co2 = alpha * np.log(co2_conc_df[conc_column].values[:n] / x0)
                else:
                    # emissions-driven: the history's own CO2 forcing, continued with the run's own CO2
                    scen_co2 = read_co2(model, scenario, run, scen_df.reset_index())
                    if scen_co2 is None or len(scen_co2) < len(scen_df):
                        scen_co2 = np.full(len(scen_df), np.nan)
                    forcing_co2 = np.concatenate([
                        hist['forcing_co2'][:n_before], alpha * np.log(scen_co2[:len(scen_df)] / x0)
                    ])
                result['forcing_co2'] = forcing_co2
                result['forcing_nonco2'] = forcing_fitted - forcing_co2
                result['parent_run'] = hist_run
                data[model][scenario][run] = result
            if scenario in data[model] and not data[model][scenario]:
                del data[model][scenario]  # every file was excluded

    with open(cfg['out_pickle'], 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)
    if cfg.get('diagnostics', True):
        plot_diagnostics(data, list(cfg['scenarios']))
    return data
