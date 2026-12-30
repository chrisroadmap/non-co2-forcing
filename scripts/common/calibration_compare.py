"""Compare the CMIP7 forcing derived with the 150-year, 300-year and full-length EBM calibrations.

The 150-year calibration is the one used everywhere else. The others (script 04) exist only for models whose
abrupt-4xCO2 run is long enough: comparisons cover the models with 150-year and 300-year calibrations, and add
the full-length one for those run beyond 300 years. A model's calibrations are compared on the same runs.
"""

import pickle

import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from common.cmip7_tracks import select_tracks
from common.palette import CALIBRATION_COLOR
from common.paths import plot_path

# label -> suffix of the calibration and result files
CALIBRATIONS = {'150 yr': '', '300 yr': '_300yr', 'full': '_full'}
VARIABLES = {'forcing_fitted': 'Total', 'forcing_co2': 'CO$_2$', 'forcing_nonco2': 'Non-CO$_2$'}


def load_calibrations(kind, select=True):
    """({calibration: results}, {model: track}) restricted to the models, experiments and runs that have both
    the 150-year and 300-year calibrations. 'full' holds only the models that also have that calibration.

    kind: 'historical' (script 09) or 'scenarios' (script 14). With select, each model has one track
    (`cmip7_tracks.py`); without, every experiment is kept under its own name and the tracks are empty.
    """
    data, tracks = {}, {}
    for label, suffix in CALIBRATIONS.items():
        with open(f'../output/results_{kind}_cmip7{suffix}.pickle', 'rb') as handle:
            data[label] = pickle.load(handle)
        if select:
            data[label], label_tracks = select_tracks(data[label])
            tracks = tracks or label_tracks  # from the 150-year results, which have every model
    first, second = data['150 yr'], data['300 yr']
    common = {label: {} for label in data}
    for model in first.keys() & second.keys():
        for label in data:
            if model not in data[label]:
                continue
            common[label][model] = {
                experiment: {run: data[label][model][experiment][run]
                             for run in first[model][experiment].keys() & second[model][experiment].keys()
                             if run in data[label][model].get(experiment, {})}
                for experiment in first[model].keys() & second[model].keys()
            }
    return {label: dict(sorted(results.items())) for label, results in common.items()}, tracks


def window_means(results, experiment, variable, first, last, fraction=False):
    """One value per model: the mean over runs of the first-to-last (years) mean of `variable`.

    With fraction, each run's value is divided by its mean total forcing. Runs that end before `last` or
    have no CO2 are left out.
    """
    window = slice(first - 1850, last - 1850 + 1)
    out = {}
    for model, experiments in results.items():
        values = []
        for run in experiments.get(experiment, {}).values():
            if len(run[variable]) < window.stop:
                continue
            value = run[variable][window].mean()
            if fraction:
                value = value / run['forcing_fitted'][window].mean()
            if np.isfinite(value):
                values.append(value)
        if values:
            out[model] = np.mean(values)
    return pd.Series(out, dtype=float)


def plot_calibration_points(panels, data, tracks, filename, figsize, ncols):
    """One panel per entry of `panels`, showing each model's value with its calibrations joined by a line.

    panels: list of (title, y label, experiment, variable, first year, last year, fraction).
    """
    models = list(data['150 yr'])
    names = [f'{m} (esm)' if tracks.get(m) == 'esm' else m for m in models]
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = pl.subplots(nrows, ncols, figsize=figsize, squeeze=False, sharex=True)
    for iax, (ax, (title, ylabel, experiment, variable, first, last, fraction)) in enumerate(zip(axes.flat, panels)):
        values = pd.DataFrame({
            label: window_means(results, experiment, variable, first, last, fraction)
            for label, results in data.items()
        }).reindex(models)
        x = np.arange(len(models))
        ax.vlines(x, values.min(axis=1), values.max(axis=1), color='0.7', lw=1)
        for label in data:
            ax.plot(x, values[label], ls='', marker='o', ms=3, mfc='w', mew=1,
                    color=CALIBRATION_COLOR[label], label=f'{label} calibration')
        ax.axhline(0, ls=':', color='k', lw=0.5)
        ax.set_xlim(-0.6, len(models) - 0.4)
        ax.set_xticks(x, names, rotation=90, fontsize=5)
        ax.tick_params(axis='x', which='minor', bottom=False, top=False)
        ax.set_title(f"({'abcdefghijkl'[iax]}) {title}", fontsize=6)
        if iax % ncols == 0:
            ax.set_ylabel(ylabel)
    axes.flat[0].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    pl.savefig(plot_path(f'{filename}.png'))
    pl.savefig(plot_path(f'{filename}.pdf'))
    return fig
