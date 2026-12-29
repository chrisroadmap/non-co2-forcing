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
import pickle
import pandas as pd
import matplotlib.pyplot as pl

from common.calibration_compare import VARIABLES, load_calibrations, plot_calibration_points

# %%
pl.style.use('../defaults.mplstyle')
pl.rcParams['xtick.minor.visible'] = False
pl.rcParams['xtick.major.top'] = False
pl.rcParams['xtick.top'] = False
pl.rcParams['xtick.major.size'] = 0
#pl.rcParams['xtick.bottom'] = False

# %%
# CMIP6 and CMIP7 are treated alike. CMIP6 outputs keep their names; CMIP7 outputs have a `-cmip7` suffix.
# CMIP7 shows the concentration-driven `historical` runs and the emissions-driven `esm-hist` runs (CO2
# forcing from each run's own CO2); CMIP6 has `historical` only. Models without `esm-hist` are left blank there.
# Periods are means over the annual series starting in 1850, relative to 1850 (zero forcing).
# CMIP6 historical simulations end in 2014; CMIP7 ones run to 2021, so CMIP7 also shows 2012-21.
eras = {
    'CMIP6': {
        'pickle': '../output/results_historical.pickle',
        'suffix': '',
        # has a strange offset issue in 1pctCO2 and historical simulation also starts a bit warm - better to not trust
        'exclude': ['KIOST-ESM'],
        'experiments': ['historical'],
        'periods': {'2005-14': (2005, 2014)},
    },
    'CMIP7': {
        'pickle': '../output/results_historical_cmip7.pickle',
        'suffix': '-cmip7',
        'exclude': [],
        'experiments': ['historical', 'esm-hist'],
        'periods': {'2005-14': (2005, 2014), '2012-21': (2012, 2021)},
    },
}
# colours of the CMIP7 periods: slots 1 and 2 of the cmip7-analysis palette (palette.py), as in scripts 05 and 06
from common.palette import SLOTS
from common.paths import plot_path
period_colors = {'2005-14': SLOTS[0], '2012-21': SLOTS[1]}


# %%
def diagnose(era):
    cfg = eras[era]
    periods = cfg['periods']
    with open(cfg['pickle'], 'rb') as handle:
        data = pickle.load(handle)
    for model in cfg['exclude']:
        del data[model]
    print(f'{era}: {len(data)} models')

    # one series per period and experiment, named after the period if there is only one experiment
    experiments = cfg['experiments']
    series = {
        (period if len(experiments) == 1 else f'{period} {experiment}'): (period, experiment)
        for period in periods for experiment in experiments
    }

    # per series: run values and the mean over runs (runs with NaN CO2 forcing are left out of the mean)
    fraction = {name: {} for name in series}
    absolute = {name: {} for name in series}
    for name, (period, experiment) in series.items():
        first, last = periods[period]
        window = slice(first - 1850, last - 1850 + 1)
        for model in data.keys():
            fraction[name][model] = {}
            absolute[name][model] = {}
            for run, result in data[model].get(experiment, {}).items():
                fraction[name][model][run] = (
                    result['forcing_nonco2'][window].mean() / result['forcing_fitted'][window].mean()
                )
                absolute[name][model][run] = result['forcing_nonco2'][window].mean()
            valid = [r for r, v in fraction[name][model].items() if not np.isnan(v)]
            for values in (fraction[name][model], absolute[name][model]):
                values['mean'] = np.mean([values[r] for r in valid]) if valid else np.nan

    # models are ordered by the mean of the first series
    first_series = next(iter(series))
    fraction_mean_df = pd.DataFrame(
        {name: {model: fraction[name][model]['mean'] for model in data} for name in series}
    )
    absolute_mean_df = pd.DataFrame(
        {name: {model: absolute[name][model]['mean'] for model in data} for name in series}
    )

    def plot(values, mean_df, ylim, title, filename, ylabel=None, yticks=None):
        fig, ax = pl.subplots(figsize=(18/2.54, 10/2.54))
        order = mean_df.sort_values(first_series).index
        for fillbounds in np.arange(-0.5, len(data.keys()), 2):
            ax.fill_between([fillbounds, fillbounds+1], *ylim, color='0.95')
        handles = {}
        for iseries, (name, (period, experiment)) in enumerate(series.items()):
            # several series are placed side by side within each model's slot
            offset = 0 if len(series) == 1 else (iseries - (len(series) - 1) / 2) * 0.8 / len(series)
            color = '0.6' if len(series) == 1 else period_colors[period]
            mean_color = 'k' if len(series) == 1 else period_colors[period]
            # colour gives the period; the mean is a bar for historical and an open circle for esm-hist
            if experiment == 'historical':
                mean_style = {'marker': '_', 'color': mean_color, 's': 49 if len(series) == 1 else 25}
            else:
                mean_style = {'marker': 'o', 'facecolors': 'none', 'edgecolors': mean_color, 's': 14}
            for imodel, model in enumerate(order):
                for run in data[model].get(experiment, {}):
                    ax.scatter(imodel + offset, values[name][model][run], marker='x', color=color,
                               s=9 if len(series) == 1 else 5, alpha=1 if len(series) == 1 else 0.35)
                handles[name] = ax.scatter(imodel + offset, mean_df.loc[model, name], **mean_style)
        ax.axhline(0, ls=':', color='k')
        ax.set_xticks(np.arange(len(mean_df)))
        if yticks is not None:
            ax.set_yticks(yticks)
        ax.set_xticklabels(order, rotation=90)
        ax.set_xlim(-0.8, len(data.keys())-0.2)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        if ylabel is not None:
            ax.set_ylabel(ylabel)
        if len(series) > 1:
            ax.legend(list(handles.values()), [f'{name} mean' for name in handles],
                      loc='upper left', frameon=False, ncol=len(periods), fontsize=6)
        fig.tight_layout()
        pl.savefig(filename)
        pl.savefig(filename.replace('.png', '.pdf'))
        return fig

    suffix = cfg['suffix']
    period_text = ' and '.join(periods)
    experiment_text = ' and '.join(experiments)
    plot(
        fraction, fraction_mean_df, (-0.75, 0.4),
        f'non-CO$_2$ forcing fraction in {era} {experiment_text} simulations, {period_text} relative to 1850',
        plot_path(f'non-co2-fraction-historical{suffix}.png'),
    )
    plot(
        absolute, absolute_mean_df, (-0.8, 1.2),
        f'non-CO$_2$ forcing in {era} {experiment_text} simulations, {period_text} relative to 1850',
        plot_path(f'non-co2-absolute-historical{suffix}.png'),
        ylabel='W m$^{-2}$', yticks=np.arange(-0.8, 1.4, 0.2),
    )
    return fraction_mean_df, absolute_mean_df


# %%
fraction_cmip6, absolute_cmip6 = diagnose('CMIP6')

# %%
fraction_cmip6.sort_values('2005-14')

# %%
fraction_cmip7, absolute_cmip7 = diagnose('CMIP7')

# %%
pd.concat({'fraction': fraction_cmip7, 'absolute (W m-2)': absolute_cmip7}, axis=1).sort_values(('fraction', '2005-14 historical'))

# %% [markdown]
# ## 150-year, 300-year and full-length EBM calibrations
#
# CMIP7 forcing in 2012-21 with each calibration, for the models with a 300-year one (plus full-length where
# run beyond 300 years), in `historical` (top) and `esm-hist` (bottom).

# %%
pl.rcParams['xtick.major.size'] = 2
data_calibrations, _ = load_calibrations('historical', select=False)
panels = [
    (f'{name} forcing, {experiment}', 'W m$^{-2}$', experiment, variable, 2012, 2021, False)
    for experiment in ['historical', 'esm-hist'] for variable, name in VARIABLES.items()
]
fig = plot_calibration_points(panels, data_calibrations, {}, 'calibration-150-300-historical-cmip7',
                              (18/2.54, 14/2.54), ncols=3)
