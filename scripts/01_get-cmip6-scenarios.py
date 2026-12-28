#!/usr/bin/env python
"""Global annual mean anomalies for CMIP6 scenarios that are not in Hege-Beate Fredriksen's dataset.

Fetches tas, rsdt, rsut and rlut for ssp434, ssp460 and ssp534-over from the Pangeo CMIP6 mirror and
processes them as in https://github.com/Hegebf/CMIP6-forcing:

- area weights from the lat/lon bounds (areacella for the CNRM and IPSL models);
- annual means weighted by month length;
- anomalies relative to a linear fit of the parent piControl.

The piControl baseline is not refitted. For each member, Hege's historical global means minus her historical
anomalies is exactly the straight line she subtracted (including branch point and model-specific choices), so
it is extrapolated to the scenario years. Members without a historical run in her data are skipped.

Run from the `scripts` directory:

    python 01_get-cmip6-scenarios.py --validate   # reproduce some of Hege's ssp585 runs from Pangeo
    python 01_get-cmip6-scenarios.py              # make the new scenarios

ssp534-over branches from ssp585 (usually in 2040): join it to ssp585 before using it.
"""

import argparse
import io
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import xarray as xr

CATALOGUE = 'https://storage.googleapis.com/cmip6/cmip6-zarr-consolidated-stores.csv'
HBF_COMMIT = '576f088'  # Hegebf/CMIP6-forcing, 2023-03-17
HBF_MEANS = (
    f'https://raw.githubusercontent.com/Hegebf/CMIP6-forcing/{HBF_COMMIT}/'
    'Processed_data/Global_annual_means'
)
HBF_DIR = '../data/cmip6-hbf/cmip_data'
OUT_DIR = '../data/cmip6-scens'
CACHE_DIR = '../output/cache/cmip6'

SCENARIOS = ['ssp434', 'ssp460', 'ssp534-over']
VARIABLES = ['tas', 'rlut', 'rsut', 'rsdt']  # column order of Hege's files
NO_HISTORICAL = 'no historical run for this member in the HBF data'
AREACELLA_MODELS = ['CNRM-CM6-1', 'CNRM-CM6-1-HR', 'CNRM-ESM2-1', 'IPSL-CM6A-LR', 'IPSL-CM5A2-INCA']


def load_catalogue():
    path = f'{CACHE_DIR}/pangeo-cmip6.csv'
    if not os.path.exists(path):
        os.makedirs(CACHE_DIR, exist_ok=True)
        urllib.request.urlretrieve(CATALOGUE, path + '.part')
        os.replace(path + '.part', path)
    cat = pd.read_csv(path, low_memory=False)
    # one store per model/experiment/member/variable: native grid if there is one, then the latest version
    cat['not_native'] = cat['grid_label'] != 'gn'
    cat = cat.sort_values(['not_native', 'version'], ascending=[True, False])
    return cat.drop_duplicates(['source_id', 'experiment_id', 'member_id', 'table_id', 'variable_id'])


def open_store(fs, url):
    return xr.open_zarr(fs.get_mapper(url), consolidated=True, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))


def area_weights(fs, cat, model, ds):
    """Weights with a mean of one, as in Hege's global_annual_means.py."""
    if model in AREACELLA_MODELS:
        rows = cat[(cat.source_id == model) & (cat.variable_id == 'areacella')]
        rows = rows.sort_values('experiment_id', key=lambda e: e != 'piControl')
        if rows.empty:
            raise ValueError('no areacella')
        area = open_store(fs, rows.zstore.iloc[0])['areacella'].load()
        weights = area.isel(lon=0, drop=True)  # latitude profile
        if weights.sizes['lat'] != ds.sizes['lat'] or not np.allclose(weights.lat, ds.lat, atol=1e-3):
            raise ValueError('areacella is on a different grid')
        weights = weights.assign_coords(lat=ds.lat)
    else:
        names = {'lat': ('lat_bnds', 'lat_bounds'), 'lon': ('lon_bnds', 'lon_bounds')}
        bounds = {}
        for dim, options in names.items():
            found = [n for n in options if n in ds.variables]
            if not found:
                raise ValueError(f'no {dim} bounds')
            b = ds[found[0]]
            if 'time' in b.dims:
                b = b.isel(time=0, drop=True)
            bounds[dim] = b.transpose(dim, ...).values
        dlon = bounds['lon'][0, 1] - bounds['lon'][0, 0]
        sines = np.sin(np.deg2rad(bounds['lat']))
        weights = xr.DataArray(dlon * (sines[:, 1] - sines[:, 0]), coords={'lat': ds.lat}, dims='lat')
    return weights / weights.mean()


def month_lengths(years, months, calendar):
    lengths = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[months - 1]
    if calendar == '360_day':
        return np.full(len(months), 30)
    if calendar in ('noleap', '365_day'):
        return lengths
    leap = years % 4 == 0
    century = (years % 100 == 0) & (years % 400 != 0)
    if calendar == 'proleptic_gregorian':
        leap = leap & ~century
    elif calendar in ('standard', 'gregorian'):
        # Hege applies the century rule only before 1583 (so 2100 is a leap year); kept for comparability
        leap = leap & ~(century & (years < 1583))
    elif calendar != 'julian':
        raise ValueError(f'unknown calendar {calendar}')
    return lengths + ((months == 2) & leap)


def global_annual_mean(fs, cat, model, url, variable):
    ds = open_store(fs, url).sortby('time')
    years, months = ds.time.dt.year.values, ds.time.dt.month.values
    ym = years * 12 + months - 1
    if months[0] != 1 or len(ym) % 12 or not np.all(np.diff(ym) == 1):
        raise ValueError(f'{variable}: time axis has gaps, duplicates or part years')
    weights = area_weights(fs, cat, model, ds)
    monthly = (ds[variable] * weights).mean(['lat', 'lon']).values
    days = month_lengths(years, months, ds.time.encoding.get('calendar', 'standard')).reshape(-1, 12)
    annual = (monthly.reshape(-1, 12) * days).sum(axis=1) / days.sum(axis=1)
    if not np.all(np.isfinite(annual)):
        raise ValueError(f'{variable}: non-finite values')
    return pd.Series(annual, index=pd.Index(years[::12], name='year'), name=variable)


def global_means(fs, cat, model, experiment, member):
    rows = cat[
        (cat.source_id == model) & (cat.experiment_id == experiment)
        & (cat.member_id == member) & (cat.table_id == 'Amon')
    ].set_index('variable_id')
    return pd.concat(
        [global_annual_mean(fs, cat, model, rows.zstore[v], v) for v in VARIABLES], axis=1, join='inner'
    )


def hbf_means(model, experiment, member):
    """Hege's absolute global means, downloaded once; None if she has none."""
    name = f'{model}/{experiment}/{model}_{experiment}_{member}_means.csv'
    path = f'{CACHE_DIR}/hbf_means/{name}'
    if not os.path.exists(path):
        try:
            with urllib.request.urlopen(f'{HBF_MEANS}/{name}', timeout=60) as response:
                content = response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as handle:
            handle.write(content)
    with open(path, 'rb') as handle:
        return pd.read_csv(io.BytesIO(handle.read()), index_col=0)


def baseline(model, member):
    """{variable: polyfit coefficients} of Hege's piControl line in the scenario's calendar years."""
    anomaly_file = f'{HBF_DIR}/{model}/historical/{model}_historical_{member}_anomalies.csv'
    means = hbf_means(model, 'historical', member)
    if means is None or not os.path.exists(anomaly_file):
        return None
    line = means - pd.read_csv(anomaly_file, index_col=0)
    coefficients = {}
    for v in VARIABLES:
        coefficients[v] = np.polyfit(line.index, line[v], 1)
        if np.abs(np.polyval(coefficients[v], line.index) - line[v]).max() > 1e-6:
            raise ValueError(f'{v}: historical means minus anomalies is not a straight line')
    return coefficients


def write(frame, kind, model, experiment, member):
    folder = f'{OUT_DIR}/{kind}/{model}/{experiment}'
    os.makedirs(folder, exist_ok=True)
    suffix = 'anomalies' if kind == 'cmip_data' else 'means'
    frame.to_csv(f'{folder}/{model}_{experiment}_{member}_{suffix}.csv')


def process(fs, cat, model, experiment, member):
    coefficients = baseline(model, member)
    if coefficients is None:
        return 'skipped', NO_HISTORICAL
    means = global_means(fs, cat, model, experiment, member)
    anomalies = means - pd.DataFrame(
        {v: np.polyval(coefficients[v], means.index) for v in VARIABLES}, index=means.index
    )
    write(means, 'global_means', model, experiment, member)
    write(anomalies, 'cmip_data', model, experiment, member)
    return 'ok', f'{means.index[0]}-{means.index[-1]}'


def filesystem():
    import gcsfs  # imported here so that a run with nothing to download does not need it

    return gcsfs.GCSFileSystem(token='anon')


def find_runs(cat, scenarios, models):
    """(runs with all four variables, runs with only some of them)."""
    sel = cat[
        cat.experiment_id.isin(scenarios) & (cat.table_id == 'Amon') & cat.variable_id.isin(VARIABLES)
    ]
    if models:
        sel = sel[sel.source_id.isin(models)]
    count = sel.groupby(['source_id', 'experiment_id', 'member_id']).variable_id.nunique()
    return list(count[count == len(VARIABLES)].index), list(count[count < len(VARIABLES)].index)


def validate(fs, cat, models):
    """Recompute one ssp585 run per model from Pangeo and compare with Hege's global means."""
    print('largest absolute difference from the HBF global means (K, W m-2)')
    for model in models:
        rows = cat[(cat.source_id == model) & (cat.experiment_id == 'ssp585') & (cat.table_id == 'Amon')]
        count = rows[rows.variable_id.isin(VARIABLES)].groupby('member_id').variable_id.nunique()
        for member in sorted(count[count == len(VARIABLES)].index):
            reference = hbf_means(model, 'ssp585', member)
            if reference is not None:
                break
        else:
            print(f'{model}: nothing to compare')
            continue
        try:
            difference = (global_means(fs, cat, model, 'ssp585', member) - reference).abs()
        except Exception as error:  # report and carry on with the other models
            print(f'{model} {member}: failed: {error}')
            continue
        print(f'{model} {member}: ' + ', '.join(f'{v} {difference[v].max():.2g}' for v in VARIABLES))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--scenarios', nargs='+', default=SCENARIOS)
    parser.add_argument('--models', nargs='+', help='default: every model with data')
    parser.add_argument('--validate', action='store_true', help='compare with Hege\'s ssp585 runs and stop')
    parser.add_argument('--overwrite', action='store_true', help='redo runs that already have output')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    cat = load_catalogue()
    runs, incomplete = find_runs(cat, args.scenarios, args.models)

    if args.validate:
        validate(filesystem(), cat, sorted({model for model, _, _ in runs}))
        return 0

    log = [(*run, 'skipped', 'not all four variables on Pangeo') for run in incomplete]
    # keep what an earlier run recorded, so that nothing changes when there is nothing new to do
    previous = {}
    if os.path.exists(f'{OUT_DIR}/log.csv') and not args.overwrite:
        for row in pd.read_csv(f'{OUT_DIR}/log.csv').itertuples(index=False):
            previous[row.model, row.experiment, row.member] = (row.status, row.detail)

    todo = []
    for model, experiment, member in runs:
        path = f'{OUT_DIR}/cmip_data/{model}/{experiment}/{model}_{experiment}_{member}_anomalies.csv'
        status, detail = previous.get((model, experiment, member), (None, None))
        if os.path.exists(path) and not args.overwrite:
            log.append((model, experiment, member, 'ok', detail if status == 'ok' else 'already done'))
        elif status == 'skipped' and detail == NO_HISTORICAL:
            log.append((model, experiment, member, status, detail))
        else:
            todo.append((model, experiment, member))

    fs = filesystem() if todo else None  # only needed if there is something to download
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(process, fs, cat, *run): run for run in todo}
        for i, future in enumerate(as_completed(futures), 1):
            run = futures[future]
            try:
                status, detail = future.result()
            except Exception as error:  # one bad store should not stop the others
                status, detail = 'failed', str(error)
            log.append((*run, status, detail))
            print(f'[{i}/{len(todo)}]', *run, status, detail, flush=True)

    log = pd.DataFrame(log, columns=['model', 'experiment', 'member', 'status', 'detail'])
    log = log.sort_values(['experiment', 'model', 'member'])
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.scenarios == SCENARIOS and not args.models:  # a partial run must not replace the full log
        log.to_csv(f'{OUT_DIR}/log.csv', index=False)
    print(log.groupby(['experiment', 'status']).size().to_string())
    return int((log.status == 'failed').any())


if __name__ == '__main__':
    sys.exit(main())
