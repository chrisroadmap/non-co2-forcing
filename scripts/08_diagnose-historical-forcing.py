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

# %%
pl.style.use('../defaults.mplstyle')
pl.rcParams['xtick.minor.visible'] = False
pl.rcParams['xtick.major.top'] = False
pl.rcParams['xtick.top'] = False
pl.rcParams['xtick.major.size'] = 0
#pl.rcParams['xtick.bottom'] = False

# %%
# CMIP6 and CMIP7 are treated alike. CMIP6 outputs keep their names; CMIP7 outputs have a `-cmip7` suffix.
# Only the concentration-driven `historical` runs are shown (the CMIP7 `esm-hist` runs are not).
# Periods are means over the annual series starting in 1850, relative to 1850 (zero forcing).
# CMIP6 historical simulations end in 2014; CMIP7 ones run to 2021, so CMIP7 also shows 2012-21.
eras = {
    'CMIP6': {
        'pickle': '../output/results_historical.pickle',
        'suffix': '',
        # has a strange offset issue in 1pctCO2 and historical simulation also starts a bit warm - better to not trust
        'exclude': ['KIOST-ESM'],
        'periods': {'2005-14': (2005, 2014)},
    },
    'CMIP7': {
        'pickle': '../output/results_historical_cmip7.pickle',
        'suffix': '-cmip7',
        'exclude': [],
        'periods': {'2005-14': (2005, 2014), '2012-21': (2012, 2021)},
    },
}
# colours of the CMIP7 periods: slots 1 and 2 of the cmip7-analysis palette (palette.py), as in scripts 03 and 04
from palette import SLOTS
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

    # per period: run values and the mean over runs (runs with NaN CO2 forcing are left out of the mean)
    fraction = {period: {} for period in periods}
    absolute = {period: {} for period in periods}
    for period, (first, last) in periods.items():
        window = slice(first - 1850, last - 1850 + 1)
        for model in data.keys():
            fraction[period][model] = {}
            absolute[period][model] = {}
            for run, result in data[model]['historical'].items():
                fraction[period][model][run] = (
                    result['forcing_nonco2'][window].mean() / result['forcing_fitted'][window].mean()
                )
                absolute[period][model][run] = result['forcing_nonco2'][window].mean()
            valid = [v for v in fraction[period][model].values() if not np.isnan(v)]
            fraction[period][model]['mean'] = np.sum(valid) / len(valid)
            valid = [absolute[period][model][r] for r, v in fraction[period][model].items()
                     if r != 'mean' and not np.isnan(v)]
            absolute[period][model]['mean'] = np.sum(valid) / len(valid)

    # models are ordered by the mean of the first period
    first_period = next(iter(periods))
    fraction_mean_df = pd.DataFrame(
        {period: {model: fraction[period][model]['mean'] for model in data} for period in periods}
    )
    absolute_mean_df = pd.DataFrame(
        {period: {model: absolute[period][model]['mean'] for model in data} for period in periods}
    )

    def plot(values, mean_df, ylim, title, filename, ylabel=None, yticks=None):
        fig, ax = pl.subplots(figsize=(18/2.54, 10/2.54))
        order = mean_df.sort_values(first_period).index
        for fillbounds in np.arange(-0.5, len(data.keys()), 2):
            ax.fill_between([fillbounds, fillbounds+1], *ylim, color='0.95')
        handles = {}
        for iperiod, period in enumerate(periods):
            # several periods are placed side by side within each model's slot
            offset = 0 if len(periods) == 1 else (iperiod - (len(periods) - 1) / 2) * 0.3
            color = '0.6' if len(periods) == 1 else period_colors[period]
            mean_color = 'k' if len(periods) == 1 else period_colors[period]
            for imodel, model in enumerate(order):
                for run in data[model]['historical']:
                    ax.scatter(imodel + offset, values[period][model][run], marker='x', color=color,
                               s=9, alpha=1 if len(periods) == 1 else 0.5)
                handles[period] = ax.scatter(
                    imodel + offset, mean_df.loc[model, period], marker='_', color=mean_color, s=49
                )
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
        if len(periods) > 1:
            ax.legend(list(handles.values()), [f'{period} mean' for period in handles],
                      loc='upper left', frameon=False, ncol=len(periods))
        fig.tight_layout()
        pl.savefig(filename)
        return fig

    suffix = cfg['suffix']
    period_text = ' and '.join(periods)
    plot(
        fraction, fraction_mean_df, (-0.75, 0.4),
        f'non-CO$_2$ forcing fraction in {era} historical simulations, {period_text} relative to 1850',
        f'../plots/non-co2-fraction-historical{suffix}.png',
    )
    plot(
        absolute, absolute_mean_df, (-0.8, 1.2),
        f'non-CO$_2$ forcing in {era} historical simulations, {period_text} relative to 1850',
        f'../plots/non-co2-absolute-historical{suffix}.png',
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
pd.concat({'fraction': fraction_cmip7, 'absolute (W m-2)': absolute_cmip7}, axis=1).sort_values(('fraction', '2005-14'))
