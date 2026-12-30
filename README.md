# non-co2-forcing

Calculate the split of CO2 and non-CO2 forcing from Earth System Models.

## installation

### requirements
- `anaconda` for `python3`
- `python>=3.7`
- for the Cummins calibration, `R>=4.1.1` and `cmake>=3.2`

### set up environments for Python and R

First, create the `conda` environment for `python`. You will require an installation of `anaconda`. We recommend [miniconda](https://docs.anaconda.com/miniconda/) or [miniforge](https://github.com/conda-forge/miniforge). After installing `conda`, run the following commands

 
```
conda env create -f environment.yml
conda activate fair-calibrate
```

As of around June 2024, the `R` environments no longer install properly from `conda`, so we'll need to do this manually.

First, you'll require a version of `R` at least as new as 4.1.1 and `cmake` at least as new as 3.2. 

#### Linux

Depending on your Linux distribution this might do the trick

```
sudo apt install r-base-core
sudo apt install cmake
```

#### Mac

This seems the easiest way to get going

```
brew install r
brew install cmake
```

If not, grab `R` from https://www.r-project.org/. `cmake` is probably also freely distributed somewhere.

Second, you'll need Donald Cummins' `EBM` package binary, which can be downloaded from [here](https://github.com/donaldcummins/EBM/archive/refs/tags/v1.1.0.tar.gz). Download this file into base directory. Then

```
R
> install.packages(c("expm", "FKF", "nloptr", "numDeriv"))
> install.packages("./EBM-1.1.0.tar.gz", repos = NULL)
```

## Reproduction

`cd` to the `scripts` directory and run everything in order, either with `./run_all.sh` or one at a time. Scripts must
be run from that directory. The `.py` files with a jupytext header can also be opened as `jupyter` notebooks.

### Scripts

Scripts are numbered in the order they run, and a script only needs the output of lower numbers. Shared code is in
`scripts/common/`.

| Scripts | Stage |
|---|---|
| 01-02 | Download data |
| 03-08 | Calibrate and check the energy balance model |
| 09-12 | Historical forcing |
| 13-20 | Scenario forcing and warming: diagnosis, figures, tables, export |
| 21-23 | Emulation of scenarios that models did not run, and the `-filled` figures and tables |
| 24-28 | Further analysis: TCRE, peak lags, extension scenarios, RFMIP comparison (does not need 21-23) |

### Plots

Figures are not tracked on the code branches. The latest set is on the
[`plots` branch](https://github.com/chrisroadmap/non-co2-forcing/tree/plots/plots). After a full run, publish it from
`scripts/` with `./publish_plots.sh`, which replaces the previous set and keeps no history.

| Folder | Contents |
|---|---|
| `plots/calibration/` | 4xCO2 fits and time series, 1pctCO2 validation |
| `plots/calibration-length/` | Effect of calibrating to 150 years, 300 years or the full run |
| `plots/historical/` | Historical forcing |
| `plots/scenarios/main/` | Forcing and warming with the principal scenarios |
| `plots/scenarios/all-ssps/` | The same with all scenarios, only the models that ran them |
| `plots/scenarios/filled/` | The same with all scenarios and every model, gaps emulated |
| `plots/emulation/` | Method tests and emulated projections for CMIP7 |
| `plots/analysis/` | TCRE, peak lags, extension scenarios, RFMIP comparison |
| `plots/diagnostics/` | Per-model fit diagnostics (not published) |

`scripts/common/paths.py` puts each figure in its folder according to its filename.

## Extra CMIP6 scenarios

`scripts/01_get-cmip6-scenarios.py` downloads ssp434, ssp460 and ssp534-over from the Pangeo CMIP6 mirror and writes
global annual mean anomalies to `data/cmip6-scens/`, processed as in
[Hege-Beate Fredriksen's dataset](https://github.com/Hegebf/CMIP6-forcing) (`data/cmip6-hbf/`). `log.csv` there lists
every run that was processed or skipped. It runs first in `run_all.sh` and skips runs it has already made (`--overwrite` redoes them), so it only needs
`gcsfs` when there is something to download. Script 13 reads its output.
Script 13 prepends ssp585 to the ssp534-over runs that start at the 2040 branch point, and uses the CanESM5 p1
members for these three scenarios (its other scenarios use p2). No EC-Earth3 runs can be used: they belong to the
r101+ ensemble, whose historical runs start in 1970.

The figures and tables of scripts 14, 15, 16, 17, 18 and 19 come in two versions: the usual filenames have the five principal
SSPs and CMIP7 `scen7-vl`, `scen7-m` and `scen7-h`; copies ending `-all-ssps` add these three, `scen7-hl` and the PolMIP scenarios
`SSP2-com-CMIP7` and `vl-cf` (see `scripts/common/scenario_sets.py`).

Script 22 fills every scenario that a model did not run, for CMIP6 and CMIP7, and script 23 repeats the forcing and
warming figures and tables of scripts 16, 17, 18 and 19 with them, as files ending `-filled` (see [EMULATION.md](EMULATION.md#all-scenarios-filled)).
