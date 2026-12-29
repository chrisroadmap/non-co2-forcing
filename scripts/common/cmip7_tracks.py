"""Choose, for each CMIP7 model, between the emissions-driven and the concentration-driven runs.

A model uses its `esm-*` runs if they can give both the total forcing and its CO2 / non-CO2 split: `esm-hist`
has at least one run with CO2, and so does the `esm-scen7-*` counterpart of every `scen7-*` scenario the
model ran. Otherwise it uses the concentration-driven `historical` and scenario runs. The choice is made
per model, so that history and scenarios always come from the same track.

PolMIP scenarios (`scenario_sets.py`) come from the same track as the rest but do not enter the choice: they
are not in the main figures, so must not change which runs those use.

The selected runs are returned under the concentration-driven names (`historical`, `scen7-*`), so the
plotting and analysis code does not depend on the track.
"""

import numpy as np

from common.scenario_sets import CMIP7_POLMIP


def has_co2(run):
    """False for an emissions-driven run without its own CO2 (NaN CO2 forcing).

    The temperature attribution results (script 18) only hold runs with CO2 and have no `forcing_co2` key.
    """
    return 'forcing_co2' not in run or bool(np.isfinite(run['forcing_co2']).all())


def select_tracks(data):
    """(data with one track per model, {model: 'esm' or 'concentration'}).

    `data` is {model: {experiment: {run: results}}}; it is not modified. With historical results only, the
    choice rests on `esm-hist` alone.
    """
    selected, tracks = {}, {}
    for model, experiments in data.items():
        esm = {
            experiment: {name: run for name, run in runs.items() if has_co2(run)}
            for experiment, runs in experiments.items() if experiment.startswith('esm-')
        }
        concentration = {
            experiment: runs for experiment, runs in experiments.items()
            if experiment in ['historical'] + CMIP7_POLMIP or experiment.startswith('scen7-')
        }
        use_esm = bool(esm.get('esm-hist')) and all(
            esm.get(f'esm-{scenario}') for scenario, runs in concentration.items()
            if scenario.startswith('scen7-') and runs
        )
        if use_esm:
            tracks[model] = 'esm'
            selected[model] = {
                ('historical' if experiment == 'esm-hist' else experiment.removeprefix('esm-')): runs
                for experiment, runs in esm.items() if runs and experiment != 'esm-piControl'
            }
        else:
            tracks[model] = 'concentration'
            selected[model] = concentration
    return selected, tracks


# abrupt-4xCO2 runs that are calibrated but not used in the paper: FGOALS-g3-5 has two
# members and the paper uses r1i1p1f1 (as the forcing fits do)
EXCLUDED_4XCO2_RUNS = [('FGOALS-g3-5', 'r2i1p1f1')]


def drop_excluded_runs(calibration):
    """Remove the excluded abrupt-4xCO2 runs from a table of EBM calibrations."""
    excluded = [(m, r) in EXCLUDED_4XCO2_RUNS for m, r in zip(calibration['model'], calibration['run'])]
    return calibration[[not e for e in excluded]].reset_index(drop=True)
