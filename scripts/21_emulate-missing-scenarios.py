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
# # Emulate the CMIP7 scenarios that a model did not run
#
# Global annual mean temperature and effective radiative forcing (ERF) for `vl`, `hl`, `m` and `h`, separately for concentration-driven and
# emissions-driven (`esm-`) runs. Reads the output of script 14. For each model, track and scenario, in order
# of preference:
#
# 1. **run**: the model's own ensemble mean.
# 2. **transferred**: the model ran the scenario in the other track only. Copy it across, adding or removing
#    a shift for the difference between the two tracks.
# 3. **emulated**: the model ran it in neither track. Predict the concentration-driven series from other
#    models ("donors") that ran it, then apply step 2 for the emissions-driven one.
#
# The ERF of a run is the one diagnosed by script 14. It is filled in the same three ways. The ERF shift
# between tracks is the model's historical `esm-hist` minus `historical` forcing difference, and the
# temperature shift is its energy balance model's response to that, so that the two are consistent.
# Diagnosed forcing absorbs internal variability, so it
# is much noisier year to year than the forcing actually applied.
#
# A model with no emissions-driven historical run has no difference to apply: its emissions-driven series
# repeat the concentration-driven ones and are flagged `difference_assumed_zero`.
#
# The emulation methods are compared by withholding one scenario at a time (from both tracks).
#
# The PolMIP scenarios `SSP2-com-CMIP7` and `vl-cf` are filled separately (below), for models that ran some
# other scenario. They play no part in the methods, tests or ratios of `vl`, `hl`, `m` and `h`.

# %%
import os
import pickle
from functools import partial

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from common.palette import SCEN_COLOR, SLOTS
from common.paths import plot_path
from common.scenario_fit import make_ebm, make_grid
from common.scenario_sets import CMIP7_BRANCH_YEAR, CMIP7_POLMIP

# %%
pl.style.use('../defaults.mplstyle')
os.makedirs('../plots', exist_ok=True)
os.makedirs('../output/tables', exist_ok=True)

SCENARIOS = ['vl', 'hl', 'm', 'h']
N_HIST = 172  # 1850-2021
N = 251  # 1850-2100
YEARS = np.arange(1850, 1850 + N)
OFFSET_WINDOW = slice(1995 - 1850, N_HIST)  # years used for the esm minus concentration difference
LATE = slice(2081 - 1850, N)
RECENT = slice(2012 - 1850, N_HIST)  # level that the anchored methods scale changes from
TRACKS = {'concentration': ('historical', 'scen7-{}'), 'esm': ('esm-hist', 'esm-scen7-{}')}

# %% [markdown]
# ## Data
#
# Ensemble means of temperature and diagnosed total forcing. Models without a 4xCO2 calibration are not in
# script 14's output, so they are not emulated here.

# %%
with open('../output/results_scenarios_cmip7.pickle', 'rb') as handle:
    results = pickle.load(handle)
ebm_df = (pd.read_csv('../output/calibrations/4xCO2_cummins_ebm2_cmip7.csv')
          .drop_duplicates('model').set_index('model'))
co2 = pd.read_csv('../data/cmip7_co2_concentration.csv', index_col=0, encoding='utf-8-sig')


def ensemble_mean(runs, key, n):
    return np.mean([r[key][:n] for r in runs.values()], axis=0)


T, F, n_runs = {}, {}, {}  # [model][track][experiment]: 'hist' or a scenario name
for model, experiments in results.items():
    T[model], F[model], n_runs[model] = ({t: {} for t in TRACKS} for _ in range(3))
    for track, (hist_name, scen_name) in TRACKS.items():
        for key, name, n in [('hist', hist_name, N_HIST)] + [(s, scen_name.format(s), N) for s in SCENARIOS]:
            runs = experiments.get(name)
            if not runs:
                continue
            T[model][track][key] = ensemble_mean(runs, 'temperature_truth', n)
            F[model][track][key] = ensemble_mean(runs, 'forcing_fitted', n)
            n_runs[model][track][key] = len(runs)
models = [m for m in T if 'hist' in T[m]['concentration']]

pd.DataFrame(
    {m: {f'{t} {s}': n_runs[m][t].get(s, 0) for t in TRACKS for s in ['hist'] + SCENARIOS} for m in models}
).T

# %% [markdown]
# ## Difference between emissions- and concentration-driven runs
#
# The forcing shift is the mean `esm-hist` minus `historical` diagnosed forcing over OFFSET_WINDOW, held
# constant over 1850-2100. The temperature shift is the energy balance model's response to it. The
# temperature difference between the historical runs themselves is shown for comparison and is not used.

# %%
def respond(model, forcing):
    ebm = make_ebm(*ebm_df.loc[model, ['C1', 'C2', 'kappa1', 'kappa2', 'epsilon']])
    ebm.add_forcing(forcing, timestep=1)
    ebm.run()
    return ebm.temperature[:, 0]


def difference(data, model):
    """Mean esm-hist minus historical over OFFSET_WINDOW."""
    return (data[model]['esm']['hist'] - data[model]['concentration']['hist'])[OFFSET_WINDOW].mean()


has_difference = {m for m in models if 'hist' in F[m]['esm']}
# what is added to a concentration-driven series to give the emissions-driven one; zero without esm-hist
F_shift = {m: np.full(N, difference(F, m) if m in has_difference else 0.0) for m in models}
T_shift = {m: respond(m, F_shift[m]) for m in models}
pd.DataFrame({
    m: {
        'forcing shift (W m-2)': F_shift[m][0],
        'temperature shift 2022-2100 (K)': T_shift[m][N_HIST:].mean(),
        'historical temperature difference (K)': difference(T, m),
    } for m in models if m in has_difference
}).T.round(3)

# %%
both = [m for m in models if m in has_difference]
fig, ax = make_grid(len(both), ncols_max=3, panel=(4, 2.8))
for a, model in zip(ax, both):
    for i, key in enumerate(['hist'] + SCENARIOS):
        if key in T[model]['concentration'] and key in T[model]['esm']:
            first = 0 if key == 'hist' else N_HIST
            d = T[model]['esm'][key] - T[model]['concentration'][key]
            a.plot(YEARS[first:len(d)], d[first:], color='k' if key == 'hist' else SCEN_COLOR[key], label=key)
    a.plot(YEARS, T_shift[model], color='0.5', ls='--', label='shift used')
    a.set_title(model)
ax[0].legend()
fig.supylabel('esm minus concentration-driven temperature (K)')
fig.tight_layout()
pl.savefig(plot_path('emulation_esm_minus_concentration.png'))
pl.savefig(plot_path('emulation_esm_minus_concentration.pdf'))
pl.show()

# %% [markdown]
# ## Emulation methods
#
# All predict a concentration-driven scenario for a target model from that model's historical run and any
# other scenarios it ran (in either track, converted to concentration-driven with the shift above). The methods that work from forcing also predict the ERF.
#
# - **donor mean**: the mean of the donors, unscaled. The baseline to beat.
# - **scaled temperature**: each donor's scenario, scaled by the target's to donor's ratio over the runs
#   they share (historical, plus any common scenarios).
# - **scaled forcing**: the same scaling on diagnosed forcing, then run through the target's energy balance
#   model.
# - **anchored temperature**, **anchored forcing**: the same, but only the donor's change from its 2012-2021
#   level is scaled and added to the target's level, so there is no step at 2022.
# - **CO2 + own non-CO2**: no donors. CO2 forcing from the prescribed concentration, plus non-CO2 forcing
#   interpolated between the target's own scenarios according to their CO2 forcing that year.
# - **nearest run + difference**: the target's own scenario closest in CO2 forcing, plus its energy balance
#   model response to the donor's forcing difference between the two scenarios (scaled as above).

# %%
def own_runs(data, shift, model, withheld):
    """The target's concentration-driven series, one per scenario it ran in either track."""
    out = {}
    for s in SCENARIOS:
        if s in withheld:
            continue
        if s in data[model]['concentration']:
            out[s] = data[model]['concentration'][s]
        elif s in data[model]['esm']:
            out[s] = data[model]['esm'][s] - shift[model]
    return out


def ratio_to(data, shift, model, donor, withheld):
    """Least-squares ratio of the target to the donor over the runs they share (history, common scenarios)."""
    target, donor_runs = own_runs(data, shift, model, withheld), own_runs(data, shift, donor, [])
    shared = [s for s in target if s in donor_runs]
    x = np.concatenate([data[donor]['concentration']['hist']] + [donor_runs[s][N_HIST:] for s in shared])
    y = np.concatenate([data[model]['concentration']['hist']] + [target[s][N_HIST:] for s in shared])
    return (x @ y) / (x @ x)


def scaled_ratio(model, withheld):
    """{donor: forcing ratio of the target to the donor}."""
    return {donor: ratio_to(F, F_shift, model, donor, withheld) for donor in models if donor != model}


def scaled(data, shift, model, scenario, withheld, anchored=False):
    """{donor: the donor's scenario scaled to the target model}, years after the history."""
    out = {}
    for donor in models:
        donor_runs = own_runs(data, shift, donor, [])
        if donor == model or scenario not in donor_runs:
            continue
        ratio = ratio_to(data, shift, model, donor, withheld)
        future = ratio * donor_runs[scenario][N_HIST:]
        if anchored:  # start from the target's recent level and scale only the donor's change from its own
            future += (data[model]['concentration']['hist'][RECENT].mean()
                       - ratio * data[donor]['concentration']['hist'][RECENT].mean())
        out[donor] = future
    return out


def co2_forcing(model, scenario):
    alpha = ebm_df.loc[model, 'F_4xCO2'] / np.log(4)
    return alpha * np.log(co2[f'scen7-{scenario}'].values[:N] / co2.iloc[0, 0])


def join(history, future):
    return np.concatenate([history[:N_HIST], future])


def donor_mean(model, scenario, withheld):
    members = [own_runs(T, T_shift, d, [])[scenario][N_HIST:] for d in models
               if d != model and scenario in own_runs(T, T_shift, d, [])]
    if not members:
        return None
    return join(T[model]['concentration']['hist'], np.mean(members, axis=0)), members, None, None


def scaled_temperature(model, scenario, withheld, anchored=False):
    members = list(scaled(T, T_shift, model, scenario, withheld, anchored).values())
    if not members:
        return None
    return join(T[model]['concentration']['hist'], np.mean(members, axis=0)), members, None, None


def scaled_forcing(model, scenario, withheld, anchored=False):
    history = F[model]['concentration']['hist']
    futures = list(scaled(F, F_shift, model, scenario, withheld, anchored).values())
    if not futures:
        return None
    members = [respond(model, join(history, f))[N_HIST:] for f in futures]
    # the energy balance model is linear, so this is the response to the mean forcing
    return (join(T[model]['concentration']['hist'], np.mean(members, axis=0)), members,
            join(history, np.mean(futures, axis=0)), futures)


def co2_plus_nonco2(model, scenario, withheld):
    target = own_runs(F, F_shift, model, withheld)
    if not target:
        return None
    x = np.array([co2_forcing(model, s) for s in target])
    y = np.array([target[s] - co2_forcing(model, s) for s in target])
    order = np.argsort(x, axis=0)
    x, y = np.take_along_axis(x, order, axis=0), np.take_along_axis(y, order, axis=0)
    x_new = co2_forcing(model, scenario)
    nonco2 = np.array([np.interp(x_new[t], x[:, t], y[:, t]) for t in range(N)])
    forcing = join(F[model]['concentration']['hist'], (x_new + nonco2)[N_HIST:])
    temperature = respond(model, forcing)[N_HIST:]
    return join(T[model]['concentration']['hist'], temperature), [temperature], forcing, [forcing[N_HIST:]]


def nearest_run_plus_difference(model, scenario, withheld):
    temperature, forcing = own_runs(T, T_shift, model, withheld), own_runs(F, F_shift, model, withheld)
    target = co2_forcing(model, scenario)[N_HIST:]
    by_distance = sorted(temperature, key=lambda s: np.abs(co2_forcing(model, s)[N_HIST:] - target).mean())
    ratios = scaled_ratio(model, withheld)
    for reference in by_distance:  # the nearest own scenario that some donor also ran, with the target one
        members, forcing_members = [], []
        for donor, ratio in ratios.items():
            runs = own_runs(F, F_shift, donor, [])
            if scenario in runs and reference in runs:
                delta = np.zeros(N)
                delta[N_HIST:] = ratio * (runs[scenario] - runs[reference])[N_HIST:]
                members.append(temperature[reference][N_HIST:] + respond(model, delta)[N_HIST:])
                forcing_members.append(forcing[reference][N_HIST:] + delta[N_HIST:])
        if members:
            return (join(T[model]['concentration']['hist'], np.mean(members, axis=0)), members,
                    join(F[model]['concentration']['hist'], np.mean(forcing_members, axis=0)), forcing_members)
    return None


METHODS = {
    'donor mean': donor_mean,
    'scaled temperature': scaled_temperature,
    'scaled forcing': scaled_forcing,
    'anchored temperature': partial(scaled_temperature, anchored=True),
    'anchored forcing': partial(scaled_forcing, anchored=True),
    'CO2 + own non-CO2': co2_plus_nonco2,
    'nearest run + difference': nearest_run_plus_difference,
}

# %% [markdown]
# ## Leave-one-scenario-out test
#
# Each scenario a model ran is withheld from both tracks, predicted, and compared with the run. For the
# emissions-driven runs this tests steps 3 and 2 together. `all scenarios` withholds every scenario of the
# target, as for a model that ran history only.

# %%
def add_track(model, track, series, shift):
    return series + shift[model] if track == 'esm' else series


rows, loo_series, loo_forcing = [], {}, {}
for model in models:
    for track in TRACKS:
        for scenario in SCENARIOS:
            if scenario not in T[model][track]:
                continue
            truth = T[model][track][scenario]
            for withheld_name, withheld in [('one scenario', [scenario]), ('all scenarios', SCENARIOS)]:
                for method, function in METHODS.items():
                    predicted = function(model, scenario, withheld)
                    if predicted is None:
                        continue
                    series = add_track(model, track, predicted[0], T_shift)
                    error = (series - truth)[N_HIST:]
                    erf_rmse = erf_bias = np.nan
                    if predicted[2] is not None:
                        erf = add_track(model, track, predicted[2], F_shift)
                        erf_error = erf - F[model][track][scenario]
                        erf_rmse = np.sqrt(np.mean(erf_error[N_HIST:] ** 2))
                        erf_bias = erf_error[LATE].mean()
                        loo_forcing[model, track, scenario, withheld_name, method] = erf
                    rows.append({
                        'model': model, 'track': track, 'scenario': scenario, 'withheld': withheld_name,
                        'method': method, 'rmse': np.sqrt(np.mean(error ** 2)),
                        'bias_2081_2100': (series - truth)[LATE].mean(), 'erf_rmse': erf_rmse,
                        'erf_bias_2081_2100': erf_bias, 'n_runs': n_runs[model][track][scenario],
                    })
                    loo_series[model, track, scenario, withheld_name, method] = series
loo = pd.DataFrame(rows)
loo.round(3).to_csv('../output/tables/emulation_leave_one_out_cmip7.csv', index=False)

# %% [markdown]
# Scores over the cases that every applicable method can predict, so that the methods are compared like for like
# (`hl` has one donor, ACCESS-ESM1-6, so it cannot be tested for that model).

# %%
case = ['model', 'track', 'scenario', 'withheld']
n_methods = loo.groupby('withheld')['method'].nunique()  # some methods cannot run with all withheld
common = loo.groupby(case)['method'].transform('count') == loo['withheld'].map(n_methods)
scores = loo[common].assign(
    abs_bias=lambda d: d['bias_2081_2100'].abs(), erf_abs_bias=lambda d: d['erf_bias_2081_2100'].abs(),
).groupby(['withheld', 'method'])[['rmse', 'abs_bias', 'erf_rmse', 'erf_abs_bias']].mean()
scores['n_cases'] = loo[common].groupby(['withheld', 'method']).size()
scores.round(3)

# %%
fig, ax = pl.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for a, withheld in zip(ax, ['one scenario', 'all scenarios']):
    for i, method in enumerate(METHODS):
        d = loo[common & (loo['withheld'] == withheld) & (loo['method'] == method)]
        for scenario in SCENARIOS:
            y = d.loc[d['scenario'] == scenario, 'rmse']
            a.scatter(np.full(len(y), i) + 0.08 * (SCENARIOS.index(scenario) - 1.5), y, s=18,
                      color=SCEN_COLOR[scenario], label=scenario if i == 0 else None)
        a.hlines(d['rmse'].mean(), i - 0.3, i + 0.3, color='k')
    a.set_xticks(range(len(METHODS)), METHODS, rotation=30, ha='right')
    a.set_title(f'{withheld} withheld')
ax[0].set_ylabel('RMSE 2022-2100 (K)')
ax[0].legend()
fig.tight_layout()
pl.savefig(plot_path('emulation_method_scores.png'))
pl.savefig(plot_path('emulation_method_scores.pdf'))
pl.show()

# %% [markdown]
# Every method and case, including those not all methods can do.

# %%
loo.pivot_table(index=['model', 'track', 'scenario'], columns=['withheld', 'method'], values='rmse').round(2)

# %% [markdown]
# ## The methods used
#
# `METHOD` is used for a model with at least one scenario run, `METHOD_HISTORY_ONLY` for a model with none
# (the best-scoring one). Change either to try another.
#
# `METHOD` is set by hand: 'scaled forcing' scores almost the same, but it leaves a flat stretch after 2022
# in the CanESM `hl` series, which the tests cannot see because only one model ran `hl`.

# %%
METHOD = 'nearest run + difference'
METHOD_HISTORY_ONLY = scores.loc['all scenarios', 'rmse'].idxmin()
print(f'with scenario runs: {METHOD}; history only: {METHOD_HISTORY_ONLY}')

# %%
cases = loo[(loo['withheld'] == 'one scenario') & (loo['method'] == METHOD)]
fig, ax = make_grid(len(cases), ncols_max=6, panel=(2.8, 2.2))
for a, (_, row) in zip(ax, cases.iterrows()):
    key = (row['model'], row['track'], row['scenario'])
    a.plot(YEARS[N_HIST:], T[key[0]][key[1]][key[2]][N_HIST:], color='k', label='model run')
    a.plot(YEARS[N_HIST:], loo_series[(*key, 'one scenario', METHOD)][N_HIST:], color=SCEN_COLOR[key[2]],
           label='predicted')
    a.set_title(f"{key[0]}\n{key[1]} {key[2]}, RMSE {row['rmse']:.2f} K", fontsize=8)
ax[0].legend()
fig.supylabel('temperature (K)')
fig.tight_layout()
pl.savefig(plot_path('emulation_withheld_timeseries.png'))
pl.savefig(plot_path('emulation_withheld_timeseries.pdf'))
pl.show()

# %%
fig, ax = pl.subplots(figsize=(4.5, 4.5))
for marker, track in zip(['o', '^'], TRACKS):
    d = cases[cases['track'] == track]
    for _, row in d.iterrows():
        truth = T[row['model']][track][row['scenario']][LATE].mean()
        ax.scatter(truth, truth + row['bias_2081_2100'], color=SCEN_COLOR[row['scenario']], marker=marker)
    ax.scatter([], [], color='0.5', marker=marker, label=track)
limits = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
ax.plot(limits, limits, color='0.5', lw=1)
for s in SCENARIOS:
    ax.scatter([], [], color=SCEN_COLOR[s], marker='s', label=s)
ax.set(xlim=limits, ylim=limits, xlabel='model run, 2081-2100 (K)', ylabel='predicted (K)')
ax.legend()
fig.tight_layout()
pl.savefig(plot_path('emulation_withheld_2081_2100.png'))
pl.savefig(plot_path('emulation_withheld_2081_2100.pdf'))
pl.show()

# %% [markdown]
# ## Projections for every model, track and scenario
#
# `tas_min`/`tas_max` and `erf_min`/`erf_max` are the range over the donors, for emulated series only. It is not an uncertainty
# estimate, and is zero where there is one donor (`hl`). The history is the model's own.

# %%
table = []
for model in models:
    for track in TRACKS:
        other = 'esm' if track == 'concentration' else 'concentration'
        sign = 1 if track == 'esm' else -1
        for scenario in SCENARIOS:
            low = high = erf = erf_low = erf_high = None
            n_donors = 0
            assumed = False
            if scenario in T[model][track]:
                source, series, erf = 'run', T[model][track][scenario], F[model][track][scenario]
            elif scenario in T[model][other]:
                source = 'transferred'
                series = T[model][other][scenario] + sign * T_shift[model]
                erf = F[model][other][scenario] + sign * F_shift[model]
                assumed = model not in has_difference
            else:
                method = METHOD if own_runs(T, T_shift, model, []) else METHOD_HISTORY_ONLY
                predicted = METHODS[method](model, scenario, [])
                if predicted is None:
                    continue
                source = 'emulated'
                series = add_track(model, track, predicted[0], T_shift)
                members = np.array([join(T[model]['concentration']['hist'], m) for m in predicted[1]])
                low, high = (add_track(model, track, f(members, axis=0), T_shift) for f in (np.min, np.max))
                n_donors = len(predicted[1])
                if predicted[2] is not None:
                    erf = add_track(model, track, predicted[2], F_shift)
                    erf_members = np.array([join(F[model]['concentration']['hist'], m) for m in predicted[3]])
                    erf_low, erf_high = (add_track(model, track, f(erf_members, axis=0), F_shift)
                                         for f in (np.min, np.max))
                assumed = track == 'esm' and model not in has_difference
            history = T[model][track].get('hist', T[model]['concentration']['hist'])
            erf_history = F[model][track].get('hist', F[model]['concentration']['hist'])
            scenario_only = lambda x: np.nan if x is None else np.where(YEARS >= 2022, x, np.nan)
            table.append(pd.DataFrame({
                'model': model, 'track': track, 'scenario': scenario, 'year': YEARS,
                'tas': join(history, series[N_HIST:]), 'source': source,
                'method': method if source == 'emulated' else '', 'n_donors': n_donors,
                'n_members': (n_runs[model][track if source == 'run' else other][scenario]
                              if source != 'emulated' else 0),
                'difference_assumed_zero': assumed,
                'tas_min': scenario_only(low), 'tas_max': scenario_only(high),
                'erf': np.nan if erf is None else join(erf_history, erf[N_HIST:]),
                'erf_min': scenario_only(erf_low), 'erf_max': scenario_only(erf_high),
            }))
projections = pd.concat(table, ignore_index=True)

# %% [markdown]
# ## PolMIP scenarios
#
# `SSP2-com-CMIP7` and `vl-cf` are filled with *nearest run + difference*: the target's own scenario closest in
# CO2 forcing, plus its energy balance model response to the donor's forcing difference between the wanted and
# the chosen scenario, scaled by the forcing ratio. The donors are the models that ran the PolMIP scenario,
# currently only FGOALS-g3-5. `vl-cf` leaves the historical run in 2016, so the difference is applied from then.
# A model with no scenario runs at all (MRI-ESM3-4) is not filled: with one donor the error is too large.

# %%
POLMIP_TRACKS = {'concentration': '{}', 'esm': 'esm-{}'}
Tp, Fp, n_runs_p = {}, {}, {}  # [model][track][PolMIP scenario]
for model in models:
    Tp[model], Fp[model], n_runs_p[model] = ({t: {} for t in POLMIP_TRACKS} for _ in range(3))
    for track, name in POLMIP_TRACKS.items():
        for scenario in CMIP7_POLMIP:
            runs = results[model].get(name.format(scenario))
            if not runs:
                continue
            Tp[model][track][scenario] = ensemble_mean(runs, 'temperature_truth', N)
            Fp[model][track][scenario] = ensemble_mean(runs, 'forcing_fitted', N)
            n_runs_p[model][track][scenario] = len(runs)


def first_index(scenario):
    """Index of the first year in which the scenario differs from the historical run."""
    return CMIP7_BRANCH_YEAR.get(scenario, 1850 + N_HIST) - 1850


def donor_forcing(donor, scenario, shift):
    """The donor's concentration-driven forcing for a scenario of either kind, or None."""
    if scenario not in CMIP7_POLMIP:
        return own_runs(F, F_shift, donor, []).get(scenario)
    if scenario in Fp[donor]['concentration']:
        return Fp[donor]['concentration'][scenario]
    if scenario in Fp[donor]['esm']:
        return Fp[donor]['esm'][scenario] - shift[donor]
    return None


def from_nearest_run(model, scenario, donors, withheld=()):
    """Concentration-driven temperature and forcing, with their members per donor, or None.

    Unlike `nearest_run_plus_difference`, the difference can start before 2022 and the donors are given.
    """
    temperature, forcing = own_runs(T, T_shift, model, withheld), own_runs(F, F_shift, model, withheld)
    start = first_index(scenario)
    column = scenario if scenario in CMIP7_POLMIP else f'scen7-{scenario}'
    alpha = ebm_df.loc[model, 'F_4xCO2'] / np.log(4)
    wanted_co2 = alpha * np.log(co2[column].values[:N] / co2.iloc[0, 0])
    by_distance = sorted(temperature, key=lambda s: np.abs(co2_forcing(model, s) - wanted_co2)[start:].mean())
    for reference in by_distance:
        t_members, f_members = [], []
        for donor in donors:
            wanted = donor_forcing(donor, scenario, F_shift)
            base = donor_forcing(donor, reference, F_shift)
            if wanted is None or base is None:
                continue
            base = join(F[donor]['concentration']['hist'], base[N_HIST:])
            delta = np.zeros(N)
            delta[start:] = ratio_to(F, F_shift, model, donor, list(withheld)) * (wanted - base)[start:]
            t_members.append(join(T[model]['concentration']['hist'], temperature[reference][N_HIST:])
                             + respond(model, delta))
            f_members.append(join(F[model]['concentration']['hist'], forcing[reference][N_HIST:]) + delta)
        if t_members:
            return np.array(t_members), np.array(f_members), reference
    return None


# %% [markdown]
# ### How well does a single donor do?
#
# The PolMIP fills cannot be tested, as no second model ran these scenarios. As a stand-in, `vl` and `h` are
# withheld in turn and predicted with the PolMIP donors alone (the same code), and compared with *nearest run +
# difference* using all donors on the same cases. Only FGOALS-g3-5 `vl` and `h` are available, so each is
# predicted from the other, a much bigger step than from `vl` to either PolMIP scenario.

# %%
polmip_donors = [m for m in models if Tp[m]['concentration'] or Tp[m]['esm']]
rows = []
for model in models:
    if model in polmip_donors:
        continue
    for track in TRACKS:
        for scenario in SCENARIOS:
            if scenario not in T[model][track]:
                continue
            predicted = from_nearest_run(model, scenario, polmip_donors, withheld=[scenario])
            all_donors = loo_series.get((model, track, scenario, 'one scenario', METHOD))
            if predicted is None or all_donors is None:
                continue
            for donors, series, erf in [
                ('PolMIP donors only', add_track(model, track, predicted[0].mean(axis=0), T_shift),
                 add_track(model, track, predicted[1].mean(axis=0), F_shift)),
                ('all donors', all_donors, loo_forcing[model, track, scenario, 'one scenario', METHOD]),
            ]:
                error = (series - T[model][track][scenario])[N_HIST:]
                erf_error = (erf - F[model][track][scenario])[N_HIST:]
                rows.append({
                    'model': model, 'track': track, 'scenario': scenario, 'donors': donors,
                    'rmse': np.sqrt(np.mean(error ** 2)), 'abs_bias_2081_2100': abs(error[-20:].mean()),
                    'erf_rmse': np.sqrt(np.mean(erf_error ** 2)), 'erf_abs_bias_2081_2100': abs(erf_error[-20:].mean()),
                })
single_donor = pd.DataFrame(rows)
single_donor.round(3).to_csv('../output/tables/emulation_single_donor_cmip7.csv', index=False)
single_donor.groupby('donors')[['rmse', 'abs_bias_2081_2100', 'erf_rmse', 'erf_abs_bias_2081_2100']].mean().round(2)

# %%
table = []
for model in models:
    if not own_runs(T, T_shift, model, []):
        continue
    for track in POLMIP_TRACKS:
        other = 'esm' if track == 'concentration' else 'concentration'
        sign = 1 if track == 'esm' else -1
        for scenario in CMIP7_POLMIP:
            start = first_index(scenario)
            low = high = erf_low = erf_high = None
            n_donors, method, assumed = 0, '', False
            if scenario in Tp[model][track]:
                source, series, erf = 'run', Tp[model][track][scenario], Fp[model][track][scenario]
            elif scenario in Tp[model][other]:
                source = 'transferred'
                series = Tp[model][other][scenario] + sign * T_shift[model]
                erf = Fp[model][other][scenario] + sign * F_shift[model]
                assumed = model not in has_difference
            else:
                predicted = from_nearest_run(model, scenario, polmip_donors)
                if predicted is None:
                    continue
                source, method = 'emulated', METHOD
                members, erf_members = predicted[0], predicted[1]
                n_donors = len(members)
                series, erf = (add_track(model, track, x.mean(axis=0), shift)
                               for x, shift in [(members, T_shift), (erf_members, F_shift)])
                low, high = (add_track(model, track, f(members, axis=0), T_shift) for f in (np.min, np.max))
                erf_low, erf_high = (add_track(model, track, f(erf_members, axis=0), F_shift) for f in (np.min, np.max))
                assumed = track == 'esm' and model not in has_difference
            history = T[model][track].get('hist', T[model]['concentration']['hist'])
            erf_history = F[model][track].get('hist', F[model]['concentration']['hist'])
            scenario_only = lambda x: np.nan if x is None else np.where(np.arange(N) >= start, x, np.nan)
            table.append(pd.DataFrame({
                'model': model, 'track': track, 'scenario': scenario, 'year': YEARS,
                'tas': np.concatenate([history[:start], series[start:]]), 'source': source,
                'method': method, 'n_donors': n_donors,
                'n_members': (n_runs_p[model][track if source == 'run' else other][scenario]
                              if source != 'emulated' else 0),
                'difference_assumed_zero': assumed,
                'tas_min': scenario_only(low), 'tas_max': scenario_only(high),
                'erf': np.concatenate([erf_history[:start], erf[start:]]),
                'erf_min': scenario_only(erf_low), 'erf_max': scenario_only(erf_high),
            }))
polmip = pd.concat(table, ignore_index=True)
# %% [markdown]
# ## ScmData layout
#
# The projections are saved with one timeseries per row and one column per year, which `scmdata.ScmRun` reads directly.
# `model` is the Earth system model. Emissions-driven scenarios are named `esm-scen7-*`, and `esm-` plus the
# name for PolMIP. The donor range of the emulated series goes in a second file, for 2022-2100 only, with
# `statistic` `donor_min` or `donor_max`.

# %%
VARIABLES = {
    'tas': ('Surface Air Temperature Change', 'K'),
    'erf': ('Effective Radiative Forcing', 'W/m^2'),
}
STATISTICS = {'central': '', 'donor_min': '_min', 'donor_max': '_max'}
SERIES = ['model', 'track', 'scenario']

everything = pd.concat([projections, polmip], ignore_index=True)
info = everything.drop_duplicates(SERIES)[
    SERIES + ['source', 'method', 'n_members', 'n_donors', 'difference_assumed_zero']]
wide = []
for short, (variable, unit) in VARIABLES.items():
    for statistic, suffix in STATISTICS.items():
        values = everything.pivot(index=SERIES, columns='year', values=short + suffix).dropna(how='all')
        rows = info.merge(values.round(4).reset_index(), on=SERIES)
        rows = rows.assign(variable=variable, unit=unit, statistic=statistic)
        wide.append(rows)
wide = pd.concat(wide, ignore_index=True)
wide = wide.assign(
    scenario=(np.where(wide['track'] == 'esm', 'esm-', '')
              + np.where(wide['scenario'].isin(CMIP7_POLMIP), '', 'scen7-') + wide['scenario']),
    region='World',
    mip_era='CMIP7',
    method=wide['method'].replace('', 'none'),
)
META = ['model', 'scenario', 'region', 'variable', 'unit', 'mip_era',
        'source', 'method', 'n_members', 'n_donors', 'difference_assumed_zero']
central = wide[wide['statistic'] == 'central'][META + list(YEARS)]
central.to_csv('../output/emulated_scenarios_cmip7_scmdata.csv', index=False)
donor_range = wide[wide['statistic'] != 'central'][META + ['statistic'] + list(YEARS[N_HIST:])]
donor_range.to_csv('../output/emulated_scenarios_cmip7_donor_range_scmdata.csv', index=False)
print(f'{len(central)} series, {len(donor_range)} donor range rows')

# %%
summary = (projections[projections['year'] >= 2081]
           .groupby(['model', 'track', 'scenario', 'source'], sort=False)['tas'].mean().reset_index())
summary.pivot(index=['model', 'track'], columns='scenario', values='tas')[SCENARIOS].round(2)

# %%
summary.pivot(index=['model', 'track'], columns='scenario', values='source')[SCENARIOS]

# %% [markdown]
# Solid: the model's own run. Dashed: transferred from the other track. Dotted: emulated, with the donor
# range shaded. A `*` marks a panel where the emissions-driven difference is assumed to be zero.

# %%
LINESTYLE = {'run': '-', 'transferred': '--', 'emulated': ':'}


def plot_projections(variable, label, filename):
    fig, ax = pl.subplots(len(models), 2, figsize=(9, 2.4 * len(models)), sharex=True, sharey=True, squeeze=False)
    for i, model in enumerate(models):
        for j, track in enumerate(TRACKS):
            a = ax[i, j]
            d = projections[(projections['model'] == model) & (projections['track'] == track)]
            for scenario, s in d.groupby('scenario', sort=False):
                s = s[s['year'] >= 2022]
                source = s['source'].iloc[0]
                a.plot(s['year'], s[variable], color=SCEN_COLOR[scenario], ls=LINESTYLE[source])
                if source == 'emulated':
                    a.fill_between(s['year'], s[f'{variable}_min'], s[f'{variable}_max'], color=SCEN_COLOR[scenario], alpha=0.15,
                                   lw=0)
            history = d[(d['year'] <= 2021) & (d['scenario'] == d['scenario'].iloc[0])]
            a.plot(history['year'], history[variable], color='k')
            a.set_title(f"{model}, {track}{' *' if d['difference_assumed_zero'].any() else ''}", fontsize=9)
    for s in SCENARIOS:
        ax[0, 0].plot([], [], color=SCEN_COLOR[s], label=s)
    for source, ls in LINESTYLE.items():
        ax[0, 0].plot([], [], color='0.4', ls=ls, label=source)
    ax[0, 0].legend(ncols=2, fontsize=8)
    ax[0, 0].set_xlim(1950, 2100)
    fig.supylabel(label)
    fig.tight_layout()
    pl.savefig(f'{filename}.png')
    pl.savefig(f'{filename}.pdf')
    pl.show()


plot_projections('tas', 'temperature relative to pre-industrial (K)', plot_path('emulation_projections'))

# %%
plot_projections('erf', 'effective radiative forcing (W m-2)', plot_path('emulation_projections_erf'))

# %%
erf_summary = (projections[projections['year'] >= 2081]
               .groupby(['model', 'track', 'scenario'], sort=False)['erf'].mean().reset_index())
erf_summary.pivot(index=['model', 'track'], columns='scenario', values='erf')[SCENARIOS].round(2)

# %% [markdown]
# ERF of the withheld scenarios against the ERF diagnosed from the run, for the two methods used.

# %%
cases = loo[(loo['withheld'] == 'one scenario') & (loo['method'] == METHOD)]
fig, ax = make_grid(len(cases), ncols_max=6, panel=(2.8, 2.2))
for a, (_, row) in zip(ax, cases.iterrows()):
    key = (row['model'], row['track'], row['scenario'])
    a.plot(YEARS[N_HIST:], F[key[0]][key[1]][key[2]][N_HIST:], color='k', label='diagnosed from run')
    a.plot(YEARS[N_HIST:], loo_forcing[(*key, 'one scenario', METHOD)][N_HIST:], color=SCEN_COLOR[key[2]],
           label='predicted')
    a.set_title(f"{key[0]}\n{key[1]} {key[2]}, RMSE {row['erf_rmse']:.2f} W m-2", fontsize=8)
ax[0].legend()
fig.supylabel('effective radiative forcing (W m-2)')
fig.tight_layout()
pl.savefig(plot_path('emulation_withheld_timeseries_erf.png'))
pl.savefig(plot_path('emulation_withheld_timeseries_erf.pdf'))
pl.show()

# %% [markdown]
# ## PolMIP projections
#
# Kept apart from the figures above. Line styles as there. The models that could not be filled are left out.

# %%
colors = {'vl-cf': SCEN_COLOR['vl-cf'], 'SSP2-com-CMIP7': SCEN_COLOR['ssp2-com']}
for variable, label, filename in [
    ('tas', 'temperature relative to pre-industrial (K)', plot_path('emulation_projections_polmip')),
    ('erf', 'effective radiative forcing (W m-2)', plot_path('emulation_projections_polmip_erf')),
]:
    filled = [m for m in models if m in set(polmip['model'])]
    fig, ax = pl.subplots(len(filled), 2, figsize=(9, 2.4 * len(filled)), sharex=True, sharey=True, squeeze=False)
    for i, model in enumerate(filled):
        for j, track in enumerate(POLMIP_TRACKS):
            a = ax[i, j]
            d = polmip[(polmip['model'] == model) & (polmip['track'] == track)]
            for scenario, s in d.groupby('scenario', sort=False):
                s = s[s['year'] >= 1850 + first_index(scenario)]
                a.plot(s['year'], s[variable], color=colors[scenario], ls=LINESTYLE[s['source'].iloc[0]], label=scenario)
            history = d[(d['year'] <= 2015) & (d['scenario'] == d['scenario'].iloc[0])]
            a.plot(history['year'], history[variable], color='k')
            a.set_title(f"{model}, {track}{' *' if d['difference_assumed_zero'].any() else ''}", fontsize=9)
    for scenario in CMIP7_POLMIP:
        ax[0, 0].plot([], [], color=colors[scenario], label=scenario)
    for source, ls in LINESTYLE.items():
        ax[0, 0].plot([], [], color='0.4', ls=ls, label=source)
    ax[0, 0].legend(handles=ax[0, 0].get_lines()[-5:], ncols=2, fontsize=8)
    ax[0, 0].set_xlim(1950, 2100)
    fig.supylabel(label)
    fig.tight_layout()
    pl.savefig(f'{filename}.png')
    pl.savefig(f'{filename}.pdf')
    pl.show()
