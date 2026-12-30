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
# # Fill every CMIP6 and CMIP7 scenario for every model
#
# Writes copies of the scenario results (scripts 13 and 14) in which a model's missing scenarios are filled,
# as `results_scenarios_filled.pickle` and `results_scenarios_cmip7_filled.pickle`. Script 23 makes the forcing
# and warming figures and tables from them. A filled scenario is a single run called `filled` with the total,
# CO2 and non-CO2 forcing and the energy balance model (EBM) response to the total. Model runs are unchanged.
#
# - **CMIP6**: a model with at least one SSP takes its own SSP closest in CO2 forcing and adds the forcing
#   difference other models show between the two (*nearest run + difference*, as in script 21). A model with history
#   only adds other models' mean change in forcing from 2005-14 to its own 2005-14 level (*anchored mean*). Script
#   25's choice for this case, which also scales the change by a forcing ratio (*anchored forcing*), does worse here
#   than no scaling at all: with many models and only history in common, the ratios are poorly constrained.
#   Runs that stop a year or two before 2100 are extended.
# - **CMIP7**: the forcing is that of script 21 (`vl`, `hl`, `m`, `h` and PolMIP), on each model's track
#   (`cmip7_tracks.py`).
#
# CO2 forcing is from the prescribed concentration. For a CMIP7 model on the emissions-driven track it is that,
# plus the difference from it in the model's own `esm` scenario closest in CO2 forcing.

# %%
import os
import pickle

import numpy as np
import pandas as pd

from common.cmip7_tracks import select_tracks
from common.scenario_fit import make_ebm
from common.scenario_sets import ALL, CMIP7_ALL, CMIP7_BRANCH_YEAR

# %%
N = 251  # 1850-2100
os.makedirs('../output/tables', exist_ok=True)


def read_ebm(era):
    return (pd.read_csv(f'../output/calibrations/4xCO2_cummins_ebm2_{era}.csv')
            .drop_duplicates('model').set_index('model'))


def respond(pars, forcing):
    ebm = make_ebm(*pars[['C1', 'C2', 'kappa1', 'kappa2', 'epsilon']])
    ebm.add_forcing(forcing, timestep=1)
    ebm.run()
    return ebm.temperature[:, 0]


def mean_of(runs, key, n):
    return np.mean([run[key][:n] for run in runs.values()], axis=0)


def filled_run(pars, forcing, forcing_co2, source):
    return {'filled': {
        'forcing_fitted': forcing,
        'forcing_co2': forcing_co2,
        'forcing_nonco2': forcing - forcing_co2,
        'temperature_fitted': respond(pars, forcing),
        'source': source,
    }}


# %% [markdown]
# ## CMIP6

# %%
N_HIST = 165  # 1850-2014
RECENT = slice(2005 - 1850, N_HIST)  # level that the anchored methods add changes to
EXTEND_FROM = 2090 - 1850 + 1  # shortest run (years from 1850) that is extended to 2100 rather than replaced
# the runs that scripts 16, 17, 18 and 19 leave out
EXCLUDED_HISTORICAL = [('E3SM-1-0', 'r1i1p1f1'), ('E3SM-1-0', 'r4i1p1f1'), ('EC-Earth3-Veg', 'r10i1p1f1')]

with open('../output/results_scenarios.pickle', 'rb') as handle:
    cmip6 = pickle.load(handle)
ebm6 = read_ebm('cmip6')
co2_6 = pd.read_csv('../data/ssp_co2_concentration.csv', index_col=0, encoding='utf-8-sig')
for model, run in EXCLUDED_HISTORICAL:
    cmip6[model]['historical'].pop(run, None)


def extend(run, pars, forcing_co2):
    """A run that stops just short of 2100: non-CO2 forcing held at its last 10-year mean, CO2 as prescribed."""
    n = len(run['forcing_fitted'])
    nonco2 = np.concatenate([run['forcing_nonco2'], np.full(N - n, run['forcing_nonco2'][-10:].mean())])
    total = np.concatenate([run['forcing_fitted'], forcing_co2[n:] + nonco2[n:]])
    return {'forcing_fitted': total, 'forcing_co2': total - nonco2, 'forcing_nonco2': nonco2,
            'temperature_fitted': respond(pars, total), 'source': 'extended'}


# Scenario runs that stop before 2100 are not used by the figures. Those that stop just short are extended; the rest
# (the AerChemMIP ssp370 runs to 2055) count as not run.
extended = set()
for model in cmip6:
    for scenario in ALL:
        runs = {}
        for name, run in cmip6[model].pop(scenario, {}).items():
            n = len(run['forcing_fitted'])
            if n >= N:
                runs[name] = run
            elif n >= EXTEND_FROM:
                alpha = ebm6.loc[model, 'F_4xCO2'] / np.log(4)
                co2 = alpha * np.log(co2_6[scenario].values[:N] / co2_6.loc[1850, 'ssp245'])
                runs[name] = extend(run, ebm6.loc[model], co2)
                extended.add((model, scenario))
        if runs:
            cmip6[model][scenario] = runs

history = {m: mean_of(d['historical'], 'forcing_fitted', N_HIST) for m, d in cmip6.items() if d.get('historical')}
runs6 = {m: {s: mean_of(cmip6[m][s], 'forcing_fitted', N) for s in ALL if s in cmip6[m]} for m in history}


def co2_forcing6(model, scenario):
    return ebm6.loc[model, 'F_4xCO2'] / np.log(4) * np.log(co2_6[scenario].values[:N] / co2_6.loc[1850, 'ssp245'])


def ratio6(model, donor, withheld):
    """Least-squares ratio of the target's forcing to the donor's over history and the scenarios both ran."""
    shared = [s for s in runs6[model] if s in runs6[donor] and s not in withheld]
    x = np.concatenate([history[donor]] + [runs6[donor][s][N_HIST:] for s in shared])
    y = np.concatenate([history[model]] + [runs6[model][s][N_HIST:] for s in shared])
    return (x @ y) / (x @ x)


def nearest_run_plus_difference(model, scenario, withheld):
    own = [s for s in runs6[model] if s not in withheld]
    wanted = co2_forcing6(model, scenario)[N_HIST:]
    for reference in sorted(own, key=lambda s: np.abs(co2_forcing6(model, s)[N_HIST:] - wanted).mean()):
        deltas = [ratio6(model, d, withheld) * (runs6[d][scenario] - runs6[d][reference])[N_HIST:]
                  for d in runs6 if d != model and scenario in runs6[d] and reference in runs6[d]]
        if deltas:
            future = runs6[model][reference][N_HIST:] + np.mean(deltas, axis=0)
            return np.concatenate([history[model], future])
    return None


def anchored(model, scenario, withheld, scale=False):
    futures = []
    for donor in runs6:
        if donor != model and scenario in runs6[donor]:
            ratio = ratio6(model, donor, withheld) if scale else 1
            futures.append(ratio * (runs6[donor][scenario][N_HIST:] - history[donor][RECENT].mean())
                           + history[model][RECENT].mean())
    return np.concatenate([history[model], np.mean(futures, axis=0)])


def anchored_mean(model, scenario, withheld):
    return anchored(model, scenario, withheld)


def anchored_forcing(model, scenario, withheld):
    return anchored(model, scenario, withheld, scale=True)


def donor_mean(model, scenario, withheld):
    return np.concatenate([history[model], np.mean(
        [runs6[d][scenario][N_HIST:] for d in runs6 if d != model and scenario in runs6[d]], axis=0)])


# %% [markdown]
# ### Leave-one-scenario-out test
#
# Each scenario a model ran is withheld, predicted and compared with the run: forcing against the diagnosed
# forcing, and temperature against the EBM response to it (which is what the warming figures show).

# %%
rows = []
for model in runs6:
    for scenario, truth in runs6[model].items():
        t_truth = respond(ebm6.loc[model], truth)
        for withheld_name, withheld in [('one scenario', [scenario]), ('all scenarios', ALL)]:
            for method, function in [('nearest run + difference', nearest_run_plus_difference),
                                     ('anchored mean', anchored_mean), ('anchored forcing', anchored_forcing),
                                     ('donor mean', donor_mean)]:
                if method == 'nearest run + difference' and not set(runs6[model]) - set(withheld):
                    continue
                predicted = function(model, scenario, withheld)
                if predicted is None:
                    continue
                erf_error = (predicted - truth)[N_HIST:]
                t_error = (respond(ebm6.loc[model], predicted) - t_truth)[N_HIST:]
                rows.append({
                    'model': model, 'scenario': scenario, 'withheld': withheld_name, 'method': method,
                    'rmse': np.sqrt(np.mean(t_error ** 2)), 'bias_2081_2100': t_error[-20:].mean(),
                    'erf_rmse': np.sqrt(np.mean(erf_error ** 2)), 'erf_bias_2081_2100': erf_error[-20:].mean(),
                })
loo = pd.DataFrame(rows)
loo.round(3).to_csv('../output/tables/emulation_leave_one_out_cmip6.csv', index=False)
loo.assign(abs_bias=loo['bias_2081_2100'].abs(), erf_abs_bias=loo['erf_bias_2081_2100'].abs()).groupby(
    ['withheld', 'method'])[['rmse', 'abs_bias', 'erf_rmse', 'erf_abs_bias']].mean().round(3)

# %% [markdown]
# ### Fill

# %%
sources = []
for model in history:
    for scenario in ALL:
        if scenario in runs6[model]:
            sources.append(('CMIP6', model, scenario, 'extended' if (model, scenario) in extended else 'run', ''))
            continue
        method = 'nearest run + difference' if runs6[model] else 'anchored mean'
        function = nearest_run_plus_difference if runs6[model] else anchored_mean
        forcing = function(model, scenario, [])
        cmip6[model][scenario] = filled_run(ebm6.loc[model], forcing, co2_forcing6(model, scenario), 'emulated')
        sources.append(('CMIP6', model, scenario, 'emulated', method))

with open('../output/results_scenarios_filled.pickle', 'wb') as handle:
    pickle.dump(cmip6, handle, protocol=pickle.HIGHEST_PROTOCOL)

# %% [markdown]
# ## CMIP7

# %%
N_HIST7 = 172  # 1850-2021
OFFSET_WINDOW = slice(1995 - 1850, N_HIST7)  # as in script 21

with open('../output/results_scenarios_cmip7.pickle', 'rb') as handle:
    cmip7, tracks = select_tracks(pickle.load(handle))
ebm7 = read_ebm('cmip7')
co2_7 = pd.read_csv('../data/cmip7_co2_concentration.csv', index_col=0, encoding='utf-8-sig')
emulated = pd.read_csv('../output/emulated_scenarios_cmip7_scmdata.csv')
emulated = emulated[emulated['variable'] == 'Effective Radiative Forcing'].set_index(['model', 'scenario'])
YEAR_COLUMNS = [str(year) for year in range(1850, 1850 + N)]

# CO2 forcing of the runs, before any filling
co2_runs = {m: {s: mean_of(cmip7[m][s], 'forcing_co2', N) for s in CMIP7_ALL if cmip7[m].get(s)} for m in cmip7}
co2_history = {m: mean_of(cmip7[m]['historical'], 'forcing_co2', N_HIST7) for m in cmip7 if cmip7[m].get('historical')}


def first_index(scenario):
    return CMIP7_BRANCH_YEAR.get(scenario, 1850 + N_HIST7) - 1850


def prescribed(model, scenario):
    return ebm7.loc[model, 'F_4xCO2'] / np.log(4) * np.log(co2_7[scenario].values[:N] / co2_7.iloc[0, 0])


def history_offset(model):
    """The model's historical CO2 forcing minus that of the prescribed concentration."""
    return (co2_history[model] - prescribed(model, 'scen7-m')[:N_HIST7])[OFFSET_WINDOW].mean()


def co2_forcing7(model, scenario, withheld=()):
    wanted = prescribed(model, scenario)
    if tracks[model] == 'concentration':
        return wanted
    start = first_index(scenario)
    own = [s for s in co2_runs[model] if s not in withheld]
    if own:
        reference = min(own, key=lambda s: np.abs(prescribed(model, s) - wanted)[start:].mean())
        future = wanted + co2_runs[model][reference] - prescribed(model, reference)
    else:  # history only: other emissions-driven models' departure, moved to this model's historical level
        future = wanted + history_offset(model) + np.mean([
            co2_runs[d][scenario] - prescribed(d, scenario) - history_offset(d)
            for d in co2_runs if d != model and tracks[d] == 'esm' and scenario in co2_runs[d]], axis=0)
    return np.concatenate([co2_history[model][:start], future[start:]])


# %% [markdown]
# Test of the emissions-driven CO2 forcing, withholding each scenario such a model ran.

# %%
rows = []
for model in co2_runs:
    if tracks[model] != 'esm':
        continue
    for scenario, truth in co2_runs[model].items():
        for name, co2 in [('used', co2_forcing7(model, scenario, [scenario])),
                          ('prescribed concentration', prescribed(model, scenario))]:
            error = (co2 - truth)[N_HIST7:]
            rows.append({'model': model, 'scenario': scenario, 'method': name,
                         'rmse': np.sqrt(np.mean(error ** 2)), 'abs_bias_2081_2100': abs(error[-20:].mean())})
co2_test = pd.DataFrame(rows)
co2_test.round(3).to_csv('../output/tables/emulation_esm_co2_forcing_cmip7.csv', index=False)
co2_test.groupby('method')[['rmse', 'abs_bias_2081_2100']].mean().round(3)

# %%
for model in co2_runs:
    for scenario in CMIP7_ALL:
        if scenario in co2_runs[model]:
            sources.append(('CMIP7', model, scenario, 'run', ''))
            continue
        name = ('esm-' if tracks[model] == 'esm' else '') + scenario
        if (model, name) not in emulated.index:
            sources.append(('CMIP7', model, scenario, 'not filled', ''))
            continue
        row = emulated.loc[(model, name)]
        forcing = row[YEAR_COLUMNS].to_numpy(dtype=float)
        cmip7[model][scenario] = filled_run(ebm7.loc[model], forcing, co2_forcing7(model, scenario), row['source'])
        sources.append(('CMIP7', model, scenario, row['source'], '' if row['method'] == 'none' else row['method']))

with open('../output/results_scenarios_cmip7_filled.pickle', 'wb') as handle:
    pickle.dump(cmip7, handle, protocol=pickle.HIGHEST_PROTOCOL)

# %% [markdown]
# ## Where each series comes from

# %%
sources = pd.DataFrame(sources, columns=['era', 'model', 'scenario', 'source', 'method'])
sources.to_csv('../output/tables/scenario_fill_sources.csv', index=False)
sources.groupby(['era', 'scenario', 'source'], sort=False).size().unstack(fill_value=0)
