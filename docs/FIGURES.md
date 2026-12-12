# GeoUNO 1.3.0 figures

[Project home](../README.md) · [Numerical examples](../geouno/resources/source_data/pod512/figures) · [PDF export](#export-from-pdf)

Open any figure to see the full-resolution PNG. The geothermal applications use
the 512-mode `podmix512_p1` model with source checkpoint SHA-256
`8c7913b608e76afd696606f92837c7baa331c76a15680275ab3cee8015fcddea`.
The [downloadable checkpoint](PROVENANCE.md) has identical tensors and normalized metadata.
The CO₂ experiment uses a separately trained model.

## Overview

[![Figure 1. Geothermal reservoir, GeoUNO architecture and applications.](images/fig1.png)](images/fig1.png)

**Figure 1.** The six reservoir sections show finite-element (FE) temperatures
after ten years. GeoUNO uses a shared encoder and separate temperature and pressure
decoders with 512 POD modes per field. The examples show how permeability
uncertainty enters forecasts, well design and inference.

In panel c, the seven red points are synthetic producer observations through
year 4.02 for `test_01`. Each adds independent Gaussian noise (standard
deviation 0.5 K) to the FE cooling averaged over the producer block. The
blue curve shows median cooling across the 256 ES-MDA members. The middle
map below it shows their pointwise mean log-permeability.

[Temperature fields](../geouno/resources/source_data/pod512/figures/temperature.npz)
contain the six FE maps in °C for realizations 000 and 019 of `v4s00031`,
`v4s01471` and `v4s01741`.

## Reservoir forecasts

[![Figure 2. Cooling forecasts, spatial errors, producer responses and thermal power.](images/fig2.png)](images/fig2.png)

**Figure 2.** The rows show scenarios near the 25th, 50th, 75th and 90th
percentiles of ten-year ensemble-mean cooling RMSE across 532 test scenarios.
Each selected realization has positive producer cooling at ten years in both
FE and GeoUNO. Cooling is initial temperature minus current temperature.
Stars mark injectors and triangles mark producers.

| Percentile | Cooling scenario | RMSE (K) | Pressure scenario | RMSE (MPa) | Pressure bias (MPa) |
| --- | --- | ---: | --- | ---: | ---: |
| P25 | `v4s02357` | 0.387 | `v4m03629` | 0.112 | +0.015 |
| P50 | `v4n01153` | 0.519 | `v4s01481` | 0.301 | +0.297 |
| P75 | `v4m00017` | 0.682 | `v4d00229` | 0.676 | −0.675 |
| P90 | `v4m00451` | 0.942 | `v4s01482` | 1.174 | +1.173 |

## Pressure forecasts

[![Figure 3. Pressure-change forecasts, centered spatial errors and injector responses.](images/fig3.png)](images/fig3.png)

**Figure 3.** Pressure scenarios are ranked by ten-year ensemble-mean pressure RMSE.
For each target percentile, the figure shows the scenario with the largest
spatial standard deviation of the FE ensemble-mean pressure change among
those within one percentile point of the target.
The spatial error panels subtract the reservoir-wide mean bias from GeoUNO
minus FE. The RMSE values above include that bias.

[Forecast arrays](../geouno/resources/source_data/pod512/figures/forecasts.npz)
cover the P50 row in each figure, with 7 realizations for cooling and 20 for pressure.
The `cooling_` and `pressure_` arrays give both means, the GeoUNO sample standard
deviation, the producer coordinates in meters and the symmetric error limit.
The maps cover the central 128 × 128 cells. The error limits use the 99.5th
percentile of absolute error on the native grid before cropping.

## Well placement

[![Figure 4. Candidate locations, FE and GeoUNO rankings, well trajectories and operating choices.](images/fig4.png)](images/fig4.png)

**Figure 4.** The location study compares 164 location–rate configurations
across six permeability ensembles. The operating study evaluates nine settings
in each of two ensembles under a 50 MPa limit on P90 absolute injector pressure.

[Ensemble 1 results](../geouno/resources/source_data/pod512/figures/well-design.csv)
give all 45 positions, rates and P90 injector pressure changes for panel c.
Using eight shared realizations, FE and GeoUNO both select `v4s00003` at
(0, 0) m and 1.10 kg/s.

## Permeability inference

[![Figure 5. Permeability and forecasts for reservoir 20, with error ratios and timing across 24 reservoirs.](images/fig5.png)](images/fig5.png)

**Figure 5.** The maps compare two priors, MAP, ES-MDA and NUTS against
the reference for `test_20` (`v4m01467_r006`). Its ES-MDA temperature-field
RMSE of 6.748 K ranks 13th among 24 reservoirs. The pressure history shows
how the forecast evolves after the last observation at 4.02 years.

[Permeability arrays](../geouno/resources/source_data/pod512/figures/permeability.npz)
include the geologic prior, locally conditioned prior, ES-MDA mean and FE input
on the log₁₀ scale for permeability in m², plus the 17 monitoring coordinates.

## Monitoring design

[![Figure 6. Forecast errors by monitoring geometry, location count, history duration and observed quantities.](images/fig6.png)](images/fig6.png)

**Figure 6.** The three layouts allow multiple wells, one vertical monitoring
well or one inclined monitoring well. For the error ratios, each reservoir's
ten-year forecast RMSE is divided by its own geologic-prior RMSE before
averaging over 24 reservoirs.

[Multiwell results](../geouno/resources/source_data/pod512/figures/budgets.csv)
cover panels e and i. The guided and space-filling curves share budgets of
5, 9, 17 and 33 locations. The 95% intervals use 10,000 reservoir bootstrap
resamples with seed `20261002`.

## CO₂ storage

[![CO₂ benchmark. Saturation and pressure build-up in four test cases at stored times 12, 18 and 24.](images/co2.png)](images/co2.png)

**CO₂ benchmark.** The 512-mode model trained with seed `20261003` predicts
gas saturation and pressure build-up. Cases 221, 240, 148 and 428 rank 125th,
250th, 375th and 450th among 500 cases by joint relative error. The figure
compares predictions with the U-FNO benchmark of Wen et al. (2022).

[Prediction arrays](../geouno/resources/source_data/pod512/figures/storage.npz)
contain only GeoUNO gas saturation and pressure build-up in bar for case 240
at the three displayed times. The benchmark inputs, masks and numerical
reference fields are excluded. See the [benchmark guide](CO2.md) and
[provider terms](../THIRD_PARTY.md#co₂-benchmark).

## Export from PDF

The [export script](../scripts/render_readme.py) renders each standalone
figure directly at 3,600 pixels wide. It keeps the page proportions, panel
labels and linework and skips PDF annotations. The source PDFs are external
inputs. The linked numerical examples cover selected panels only.

Place the seven single-page files `Fig1.pdf` through `Fig6.pdf` and `CO2.pdf`
in a directory named `figure-pdfs`. From the repository root, run

```bash
python -m pip install "PyMuPDF>=1.24.3"
python scripts/render_readme.py figure-pdfs
```

The script writes `fig1.png` through `fig6.png` and `co2.png` to `docs/images/`.
Use `--output-dir` for a separate destination or `--width` to change the resolution.
