# Emulating the CMIP7 scenarios that a model did not run

`scripts/25_emulate-missing-scenarios.py` estimates global annual mean temperature (`tas`) and effective radiative
forcing (`erf`) for every combination of model, scenario (`vl`, `hl`, `m`, `h`) and run type (concentration-driven,
and emissions-driven or `esm-`), 1850-2100. Where a model ran a combination, its own result is used. Where it did not,
the gap is filled from what that model and other models did run.

The PolMIP scenarios `SSP2-com-CMIP7` and `vl-cf` are also filled, with more limitations (see
[PolMIP scenarios](#polmip-scenarios)). The counts, tests and figures elsewhere on this page are for `vl`, `hl`,
`m` and `h`.

## Running it

The script needs the output of scripts 09 and 13 (`output/results_scenarios_cmip7.pickle` and the calibrations in
`output/calibrations/`). `run_all.sh` includes it. To run it alone, or to read it as a notebook:

```
cd scripts
python 25_emulate-missing-scenarios.py
jupytext --to ipynb 25_emulate-missing-scenarios.py
jupyter lab 25_emulate-missing-scenarios.ipynb
```

## Inputs

| Input | Used for |
|---|---|
| `output/results_scenarios_cmip7.pickle` | Temperature of each run, and the forcing diagnosed from it by script 13 |
| `output/calibrations/4xCO2_cummins_ebm2_cmip7.csv` | Each model's two-layer energy balance model (EBM) and 4xCO2 forcing |
| `data/cmip7_co2_concentration.csv` | Prescribed CO2 concentration of each scenario |

Each model, run type and experiment is first averaged over its ensemble members. History is 1850-2021 and scenarios
are 2022-2100.

Eight models are covered. CAS-ESM2-1-CSM and GFDL-ESM4p5 are not in script 13's results, so they are left out. The
other CMIP7 scenarios (`l`, `ln`, `ml`) have no runs in these results and are not estimated.

## How each series is filled

Every series gets one of three labels, recorded in the `source` column of the output.

1. **run**: the model ran this scenario in this run type. The ensemble mean is used.
2. **transferred**: the model ran the scenario, but only in the other run type. The series is copied across and shifted
   to account for the difference between run types.
3. **emulated**: the model did not run the scenario in either run type. It is predicted as a concentration-driven
   series, then shifted as in step 2 if the emissions-driven one is wanted.

In the current output there are 29 run, 11 transferred and 24 emulated series.

### The difference between emissions- and concentration-driven runs

The **forcing shift** is the mean of `esm-hist` minus `historical` diagnosed forcing over 1995-2021, held constant over
1850-2100. The **temperature shift** is the model's EBM response to that forcing shift. Both are added to go from
concentration- to emissions-driven, and subtracted to go the other way. This applies to transferred series and to
emissions-driven emulated series.

The temperature and ERF of a filled series therefore differ from those of its source exactly as the EBM requires. The
source's own departure from the EBM (mostly internal variability) is carried over unchanged.

| Model | Forcing shift (W m⁻²) | Temperature shift, 2022-2100 (K) | Historical temperature difference, not used (K) |
|---|---|---|---|
| ACCESS-ESM1-6 | +0.01 | +0.01 | -0.02 |
| CanESM5-1 | -0.01 | -0.01 | -0.02 |
| CanESM6-0-MR | +0.03 | +0.03 | +0.02 |
| MRI-ESM3-4 | +0.08 | +0.07 | +0.03 |
| UKESM1-3-LL | -0.10 | -0.11 | -0.14 |

FGOALS-g3-5, UKCM2-0-LL and UKCM2a-0-HH have no `esm-hist` run. Their shifts are taken as zero, so their
emissions-driven series repeat the concentration-driven ones. These rows have `difference_assumed_zero` set.

![Emissions- minus concentration-driven temperature](plots/emulation_esm_minus_concentration.png)

### Emulation

The model being filled is the *target*. Other models that ran the wanted scenario, in either run type, are *donors*.
Donors are compared with the target using a single ratio per donor: a least-squares fit through the origin of the
target against the donor, over the historical run and any scenarios both ran.

**Targets with at least one scenario run** (*nearest run + difference*):

1. Pick the target's own scenario closest to the wanted one in CO2 forcing over 2022-2100.
2. For each donor, take the forcing difference between the wanted and the chosen scenario, and multiply it by the
   donor's forcing ratio.
3. The forcing is the chosen run's forcing plus that difference. The temperature is the chosen run's temperature plus
   the target's EBM response to that difference.
4. Average over donors.

Because the two scenarios barely differ in the 2020s, the result starts from the target's own run with no step.

**Targets with no scenario runs** (*anchored forcing*, currently only MRI-ESM3-4): for each donor, take the change in
forcing from its 2012-2021 mean, multiply by the ratio, and add it to the target's 2012-2021 mean. Average over donors
and run the target's EBM.

## Choosing the methods

Seven methods were compared by withholding a scenario that a model did run (from both run types), predicting it, and
comparing with the run. This was done twice: withholding only that scenario, and withholding all of the model's
scenarios, to mimic a model that ran history only. For emissions-driven runs, this tests the emulation and the shift
together.

| Method | What it does |
|---|---|
| donor mean | Unscaled mean of the donors: the baseline |
| scaled temperature | Donor temperature times the temperature ratio |
| scaled forcing | Donor forcing times the forcing ratio, run through the target's EBM |
| anchored temperature | As scaled temperature, but scaling only the change since 2012-2021 |
| anchored forcing | As scaled forcing, but scaling only the change since 2012-2021 |
| CO2 + own non-CO2 | No donors: prescribed CO2 forcing plus non-CO2 forcing interpolated between the target's own runs |
| nearest run + difference | Described above |

Mean temperature RMSE over 2022-2100 across 27 test cases:

| Method | One scenario withheld (K) | All scenarios withheld (K) |
|---|---|---|
| scaled forcing | 0.129 | 0.337 |
| nearest run + difference | **0.132** | not applicable |
| scaled temperature | 0.153 | 0.474 |
| anchored forcing | 0.165 | **0.244** |
| anchored temperature | 0.216 | 0.402 |
| CO2 + own non-CO2 | 0.221 | not applicable |
| donor mean | 0.474 | 0.474 |

Bold marks the method used in each situation.

*Scaled forcing* scores slightly better than *nearest run + difference*, for temperature and for ERF (0.27 against
0.29 W m⁻²). It was not used because it left a flat stretch after 2022 in the CanESM `hl`
series, which these tests cannot detect.

![Method scores](plots/emulation_method_scores.png)

## Accuracy of the methods used

| Situation | Quantity | RMSE, annual, 2022-2100 | Mean absolute error of 2081-2100 mean | Largest 2081-2100 error |
|---|---|---|---|---|
| Model ran other scenarios | temperature | 0.13 K | 0.16 K | 0.43 K |
| Model ran other scenarios | ERF | 0.29 W m⁻² | 0.24 W m⁻² | 0.76 W m⁻² |
| Model ran no scenarios | temperature | 0.24 K | 0.34 K | 1.01 K |
| Model ran no scenarios | ERF | 0.44 W m⁻² | 0.52 W m⁻² | 1.33 W m⁻² |

The largest errors with scenarios available are for FGOALS-g3-5 `h`. Without them, they are for UKESM1-3-LL `h`.

![Predicted and actual temperature for withheld scenarios](plots/emulation_withheld_timeseries.png)

![Predicted and actual 2081-2100 temperature](plots/emulation_withheld_2081_2100.png)

![Predicted and diagnosed ERF for withheld scenarios](plots/emulation_withheld_timeseries_erf.png)

### Transferred series

The script's tests do not score transfer on its own. A separate one-off test, on the three models with both run types
and concentration-driven scenarios, gave these mean errors over both directions:

| Shift | Temperature RMSE (K) | ERF RMSE (W m⁻²) |
|---|---|---|
| Temperature from the forcing shift (used) | 0.07 | 0.17 |
| Forcing from the historical temperature difference | 0.08 | 0.18 |
| Independent temperature and forcing differences (not consistent) | 0.08 | 0.17 |

So consistency did not cost any accuracy. By model, the temperature RMSE of the shift used is 0.06 K for ACCESS-ESM1-6,
0.05 K for CanESM6-0-MR and 0.12 K for UKESM1-3-LL.

An earlier one-off test tried swapping in the run's own CO2 forcing and keeping non-CO2 forcing unchanged. Only UKESM1-3-LL had
the data for it, and the error was larger (0.25-0.27 K, or 0.12-0.15 K with the historical non-CO2 difference added,
against 0.12 K for copying with the historical temperature difference).
It also needs CO2 from an emissions-driven run, which is only available for 4 of the 11 transferred series. This could
be revisited with CO2 output from ACCESS-ESM1-6 and CanESM6-0-MR.

## Limitations

- **`hl` is untested.** Only ACCESS-ESM1-6 ran it, so every emulated `hl` rests on that one model.
- **MRI-ESM3-4 scenarios are not consistent with each other.** `hl` uses one donor while `m` and `h` average several,
  and `hl` sits about 0.6 K above `h` around 2060.
- **The test errors are somewhat optimistic**, because the methods were chosen using the same tests.
- **Small ensembles are noisy.** Some runs have one member, and the noise carries into series built from them.
- **Diagnosed ERF is noisy.** It absorbs internal variability, so use multi-year means.
- **The donor range is not an uncertainty estimate.** It shows disagreement between donors, and is zero with one donor.
- **Consistency is between a filled series and its source.** No series satisfies the EBM exactly year by year, because
  temperature from runs includes internal variability.

## PolMIP scenarios

Only FGOALS-g3-5 has run `SSP2-com-CMIP7` and `vl-cf`, so it is the only donor. Both are filled for the six other
models that ran at least one of `vl`, `hl`, `m` or `h`, using *nearest run + difference* from the model's own run
closest in CO2 forcing. `vl-cf` leaves the historical run in 2016, so the difference is applied from then.
MRI-ESM3-4 ran no scenarios and is not filled.

These fills cannot be tested directly. As a stand-in, `vl` and `h` were withheld and predicted with FGOALS-g3-5 as
the only donor, and compared with all donors on the same 18 cases:

| Donors | Temperature RMSE, 2022-2100 (K) | Mean absolute error of 2081-2100 temperature (K) | Largest (K) | ERF RMSE (W m⁻²) | Mean absolute error of 2081-2100 ERF (W m⁻²) |
|---|---|---|---|---|---|
| all | 0.13 | 0.15 | 0.36 | 0.29 | 0.22 |
| FGOALS-g3-5 only | 0.22 | 0.29 | 0.59 | 0.42 | 0.43 |

FGOALS-g3-5 has only `vl` and `h`, so each was predicted from the other. The PolMIP fills start from `vl`, which is
a smaller step, so their errors may well be lower, but this is not tested. The scores are in
`output/tables/emulation_single_donor_cmip7.csv`.

![PolMIP temperature projections](plots/emulation_projections_polmip.png)

![PolMIP ERF projections](plots/emulation_projections_polmip_erf.png)

## Outputs

`output/emulated_scenarios_cmip7_scmdata.csv` holds the projections in ScmData layout, one timeseries per row and one
column per year, so that `scmdata.ScmRun('output/emulated_scenarios_cmip7_scmdata.csv')` reads it.

| Column | Meaning |
|---|---|
| `model` | The Earth system model (not the integrated assessment model, as ScmData files often have it) |
| `scenario` | `scen7-*`, `SSP2-com-CMIP7` or `vl-cf`; with an `esm-` prefix for emissions-driven series |
| `region`, `mip_era` | `World`, `CMIP7` |
| `variable`, `unit` | `Surface Air Temperature Change` (K, relative to pre-industrial) and `Effective Radiative Forcing` (W/m^2) |
| `source` | `run`, `transferred` or `emulated` |
| `method` | Emulation method, `none` if not emulated |
| `n_members` | Ensemble members behind a run or transferred series, 0 if emulated |
| `n_donors` | Number of donors, for emulated series |
| `difference_assumed_zero` | No `esm-hist` run, so no shift was applied |

`output/emulated_scenarios_cmip7_donor_range_scmdata.csv` holds the donor range of the emulated series, for 2022-2100.
It has the same columns plus `statistic` (`donor_min` or `donor_max`). It starts in 2022, also for `vl-cf`.

`output/tables/emulation_leave_one_out_cmip7.csv` has the test scores for every method and case. Plots are saved as
`plots/emulation_*.png` and `.pdf`. In the projection plots, solid lines are runs, dashed are transferred and dotted are
emulated, and `*` marks an assumed zero difference.

![Temperature projections](plots/emulation_projections.png)

![ERF projections](plots/emulation_projections_erf.png)
