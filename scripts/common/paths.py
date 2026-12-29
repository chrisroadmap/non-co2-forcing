"""Where each figure goes under ../plots, decided from its filename."""

import os
import re

PLOTS = '../plots'

# filename start -> folder. Scenario figures are split further by scenario set (scenario_sets.py).
FOLDERS = {
    'calibration': ('gregory-', 'abrupt-', '1pctCO2-'),
    'calibration-length': ('calibration-150-300',),
    'historical': ('historical-forcing-', 'non-co2-absolute-historical'),
    'scenarios': ('forcing-timeseries', 'temperature-timeseries', 'non-co2-timeseries',
                  'non-co2-fraction-historical-future', 'ebm-residuals'),
    'emulation': ('emulation_',),
    'analysis': ('tcre-', 'peak-lags-', 'rfmip-', 'extension-'),
}


def plot_folder(filename):
    """Folder under ../plots for a figure, from its name with or without the extension."""
    stem = filename.removesuffix('.png').removesuffix('.pdf')
    if re.fullmatch(r'non-co2-fraction-historical(-cmip7)?', stem):
        return 'historical'
    for folder, starts in FOLDERS.items():
        if stem.startswith(starts):
            if folder != 'scenarios':
                return folder
            for scenario_set in ['all-ssps', 'filled']:
                if stem.endswith(f'-{scenario_set}'):
                    return f'{folder}/{scenario_set}'
            return f'{folder}/main'
    raise ValueError(f'no plot folder for {filename}: add it to common/paths.py')


def plot_path(filename):
    """Path to save a figure to, making its folder if needed."""
    folder = f'{PLOTS}/{plot_folder(filename)}'
    os.makedirs(folder, exist_ok=True)
    return f'{folder}/{filename}'
