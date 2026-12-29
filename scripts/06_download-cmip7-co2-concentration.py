#!/usr/bin/env python
# coding: utf-8

"""Download the CMIP7 ScenarioMIP CO2 concentrations and tabulate them like ssp_co2_concentration.csv.

Source: Nicholls, Meinshausen et al., "CMIP7 ScenarioMIP GHG Forcing", version 1.1.0,
https://zenodo.org/records/19243739 (CC BY 4.0), DOI 10.5281/zenodo.19243739.

Two files from the record are used:

- data--interim--annual-means.tar.gz: annual global-mean CO2 (ppm) for the seven scenarios, 2022-2500.
- data--interim--monthly-means.tar.gz: monthly global-mean CO2 (ppm), 1750-2500. Before 2022 this is the
  CMIP7 historical concentration, the same in every scenario. Its annual means are checked against the
  annual-means file for 2022 onwards, and are used for 1850-2021.

Output: ../data/cmip7_co2_concentration.csv, columns year, scen7-h, scen7-hl, scen7-l, scen7-ln,
scen7-m, scen7-ml, scen7-vl, one row per year 1850-2500 (as ssp_co2_concentration.csv does for the SSPs).

Downloads go to a temporary directory and are checked against the md5 checksums Zenodo publishes.
The PolMIP scenarios SSP2-com-CMIP7 and vl-cf are added as columns of the same names, from the input4MIPs
annual global means on ESGF (CR-SSP2-com-CMIP7-1-1-0 from 2022, CR-vl-cf-1-1-0 from 2016), with the CMIP7
historical concentration before that. They are checked against the sha256 checksums ESGF publishes.

If the output file already has every column nothing is downloaded (so run_all.sh does not fetch it every time);
pass --force to download and rebuild it. Run from anywhere. Needs pandas, pyarrow (feather files), xarray and netCDF4 (or h5netcdf).
"""

import argparse
import hashlib
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

RECORD = "19243739"
URL = f"https://zenodo.org/api/records/{RECORD}/files/{{name}}/content"
FILES = {
    "annual": (
        "data--interim--annual-means.tar.gz",
        "0826866de50553b71c7eebd8e78dab58",
        "data/interim/annual-means/gradient-aware-harmonisation_co2_annual-mean.feather",
    ),
    "monthly": (
        "data--interim--monthly-means.tar.gz",
        "6521ee06f6c667e00701725ec2dfc915",
        "data/interim/monthly-means/modelling-based-projection_co2_monthly-mean.nc",
    ),
}
FIRST_YEAR = 1850
FIRST_SCENARIO_YEAR = 2022

OUT_FILE = Path(__file__).resolve().parent.parent / "data" / "cmip7_co2_concentration.csv"

ESGF = "https://esgf-node.ornl.gov/thredds/fileServer/user_pub_work/input4MIPs/CMIP7/PolMIP/CR"
# scenario: (input4MIPs source ID, version, first year, sha256)
POLMIP = {
    "SSP2-com-CMIP7": (
        "CR-SSP2-com-CMIP7-1-1-0",
        "v20261109",
        2022,
        "c3eb52f180a02666eb3f20eb907d1c8ffa29cec89f2128ec6dc243acf10b0b20",
    ),
    "vl-cf": (
        "CR-vl-cf-1-1-0",
        "v20260723",
        2016,
        "c4cf9e9113a2a881bd25ccb26b049fdbdbbcdb2f6e1ec08ffdd0922046866842",
    ),
}


def download(name, md5, directory):
    """Download one file of the record, check its md5, and return its path."""
    path = directory / name
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(URL.format(name=name), path)
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != md5:
        raise RuntimeError(f"{name}: md5 {digest} does not match the Zenodo checksum {md5}")
    return path


def extract_member(archive, member, directory):
    """Extract only the one wanted file, refusing anything that is not a plain file."""
    with tarfile.open(archive) as tar:
        info = tar.getmember(member)
        if not info.isfile():
            raise RuntimeError(f"{member} is not a regular file in {archive}")
        tar.extract(info, directory, filter="data")
    return directory / member


def add_polmip(table):
    """Add a column for each PolMIP scenario: the historical concentration, then the scenario's own."""
    with tempfile.TemporaryDirectory() as tmp:
        for scenario, (source, version, first_year, sha256) in POLMIP.items():
            name = f"co2_input4MIPs_GHGConcentrations_PolMIP_{source}_gm_{first_year}-2100.nc"
            path = Path(tmp) / name
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(f"{ESGF}/{source}/atmos/yr/co2/gm/{version}/{name}", path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != sha256:
                raise RuntimeError(f"{name}: sha256 {digest} does not match the ESGF checksum {sha256}")
            with xr.open_dataset(path) as data:
                values = pd.Series(data["co2"].values, index=data["time"].dt.year.values)
            # history is the same in every ScenarioMIP column; these files end in 2100
            history = table.loc[FIRST_YEAR : first_year - 1, "scen7-h"]
            table[scenario] = pd.concat([history, values.round(3)])
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="download and rebuild even if the output exists")
    if not parser.parse_args().force and OUT_FILE.exists():
        table = pd.read_csv(OUT_FILE, index_col=0)
        if set(POLMIP) <= set(table.columns):
            print(f"{OUT_FILE.name} already exists; use --force to download it again")
        else:
            add_polmip(table).to_csv(OUT_FILE)
            print(f"Added the PolMIP scenarios to {OUT_FILE.name}")
        return

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        paths = {}
        for key, (name, md5, member) in FILES.items():
            workdir = tmp / key
            workdir.mkdir()
            archive = download(name, md5, workdir)
            paths[key] = extract_member(archive, member, workdir)

        # scenarios, 2022 onwards: one row per scenario, one column per year
        annual = pd.read_feather(paths["annual"])
        annual = annual.droplevel(["unit", "ghg"]).T  # years down, scenarios across
        annual.index = annual.index.astype(int)
        assert (annual.index == np.arange(FIRST_SCENARIO_YEAR, annual.index.max() + 1)).all()

        # monthly means: annual mean for each scenario and year
        monthly = xr.open_dataset(paths["monthly"])["co2"]
        years = np.array([t.year for t in monthly.time.values])
        monthly_annual = pd.DataFrame(
            {
                str(scenario): pd.Series(monthly.sel(scenario=scenario).values).groupby(years).mean()
                for scenario in monthly.scenario.values
            }
        )
        assert set(monthly_annual.columns) == set(annual.columns)

        # check the monthly file against the annual one where they overlap
        overlap = monthly_annual.loc[annual.index, annual.columns]
        max_diff = float(np.abs(overlap.values - annual.values).max())
        print(f"Largest difference between the monthly and annual means, 2022 onwards: {max_diff:.4f} ppm")
        if max_diff > 0.1:
            raise RuntimeError("Annual means of the monthly file do not match the annual-means file")

        # the historical part must be the same in every scenario
        history = monthly_annual.loc[FIRST_YEAR : FIRST_SCENARIO_YEAR - 1]
        spread = float((history.max(axis=1) - history.min(axis=1)).max())
        if spread > 1e-6:
            raise RuntimeError(f"Historical CO2 differs between scenarios by up to {spread} ppm")

        table = pd.concat([history, annual]).loc[FIRST_YEAR:, sorted(annual.columns)]
        table.columns = [f"scen7-{scenario}" for scenario in table.columns]
        table.index.name = "year"

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    table = add_polmip(table.round(3))
    table.to_csv(OUT_FILE)
    print(f"Wrote {OUT_FILE.name}: {table.shape[0]} years ({table.index[0]}-{table.index[-1]}), {table.shape[1]} scenarios")


if __name__ == "__main__":
    main()
