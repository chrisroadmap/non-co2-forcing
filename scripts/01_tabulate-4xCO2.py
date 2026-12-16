#!/usr/bin/env python
# coding: utf-8

"""Combine the CMIP6 (Hege-Beate's) and CMIP7 abrupt-4xCO2 data into tables."""

import glob
import os
from pathlib import PurePath

import pandas as pd

print("Making nice 4xCO2 data...")

# runs shorter than this, or with missing values within it, are dropped, as the
# calibration uses the first 150 years
MIN_YEARS = 150

# Where to find the anomaly files for each MIP era. The year column in the CMIP7 files
# is the model's own calendar (e.g. starting in 201 or 6601), so years are numbered
# from the start of the experiment: X1 is the first year after the CO2 quadrupling.
sources = {
    "CMIP6": "../data/cmip6-hbf/cmip_data/*/abrupt-4xCO2/*_abrupt-4xCO2_*_anomalies.txt",
    "CMIP7": "../data/cmip7_anomalies/cmip_data/*/abrupt-4xCO2/*_abrupt-4xCO2_*_anomalies.csv",
}

# where we have more than one ensemble member in a model, there is usually only one well-
# behaving ensemble member
multi_runs = {
    "CMIP6": {
        "GISS-E2-1-G": "r1i1p1f1",
        "GISS-E2-1-H": "r1i1p1f1",
        "MRI-ESM2-0": "r1i1p1f1",
        "EC-Earth3": "r3i1p1f1",
        "FIO-ESM-2-0": "r1i1p1f1",
        "CanESM5": "r1i1p2f1",
        "FGOALS-f3-L": "r1i1p1f1",
        "CNRM-ESM2-1": "r1i1p1f2",
    },
    "CMIP7": {},
}

meta_columns = [
    "activity_id",
    "climate_model",
    "member_id",
    "mip_era",
    "model",
    "region",
    "scenario",
    "unit",
    "variable",
]


def tabulate(mip_era, pattern):
    lines = []
    for file in sorted(glob.glob(pattern)):
        path = PurePath(file)
        model = path.parent.parent.name
        run = path.name.split("_")[2]
        if model in multi_runs[mip_era] and run != multi_runs[mip_era][model]:
            continue
        df = pd.read_csv(file)
        data = {var: df[var].values.squeeze() for var in ["tas", "rlut", "rsut", "rsdt"]}
        data["rndt"] = data["rsdt"] - data["rsut"] - data["rlut"]
        # drop runs that are too short or have gaps in the years used for calibration
        if len(data["tas"]) < MIN_YEARS or any(
            pd.isna(data[var][:MIN_YEARS]).any() for var in data
        ):
            continue
        for var in ["tas", "rlut", "rsut", "rsdt", "rndt"]:
            lines.append(
                [
                    "CMIP",
                    model,
                    run,
                    mip_era,
                    "unspecified",
                    "World",
                    "abrupt-4xCO2",
                    "K" if var == "tas" else "W m^-2",
                    var,
                ]
                + list(data[var])
            )

    # rows are as long as the longest run; shorter runs are padded with NaN
    n_years = max(len(line) for line in lines) - len(meta_columns)
    return pd.DataFrame(
        lines, columns=meta_columns + [f"X{year}" for year in range(1, n_years + 1)]
    )


os.makedirs(
    "../output/calibrations/",
    exist_ok=True,
)

for mip_era, pattern in sources.items():
    df = tabulate(mip_era, pattern)
    print(f"{mip_era}: {df.climate_model.nunique()} models")
    df.to_csv(
        f"../output/calibrations/4xCO2_{mip_era.lower()}.csv",
        index=False,
    )
