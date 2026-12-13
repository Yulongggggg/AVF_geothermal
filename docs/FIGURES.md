# GeoUNO figures

[Project home](../README.md) · [CO₂ predictions](CO2.md#from-geology-to-plume-evolution) · [Numerical examples](../geouno/resources/source_data/pod512/figures) · [PDF export](#export-from-pdf)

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
Cooling is initial temperature minus current temperature.
Stars mark injectors and triangles mark producers.

| Percentile | Cooling scenario | RMSE (K) | Pressure scenario | RMSE (MPa) | Pressure bias (MPa) |
| --- | --- | ---: | --- | ---: | ---: |
| P25 | `v4s02357` | 0.387 | `v4d00633` | 0.118 | +0.118 |
| P50 | `v4n01153` | 0.519 | `v4n00891` | 0.300 | −0.297 |
| P75 | `v4m00017` | 0.682 | `v4s00044` | 0.671 | −0.670 |
| P90 | `v4m00451` | 0.942 | `v4s00779` | 1.158 | +1.158 |

## Pressure forecasts

[![Figure 3. Pressure-change forecasts, centered spatial errors and injector responses.](images/fig3.png)](images/fig3.png)

**Figure 3.** [Pressure scenarios](../geouno/resources/source_data/pod512/figures/scenarios.csv)
are ranked by ten-year ensemble-mean pressure-change RMSE. The spatial error
maps show GeoUNO minus FE after subtracting each map’s mean pressure bias.
The RMSE values above include that bias.

[Forecast arrays](../geouno/resources/source_data/pod512/figures/forecasts.npz)
cover the P50 row in each figure, with 7 realizations for cooling and 6 for pressure.
The `cooling_` and `pressure_` arrays give both means, the GeoUNO sample standard
deviation, the producer coordinates in meters and the symmetric error limit.
The maps cover the central 128 × 128 cells. The error limits use the 99.5th
percentile of absolute error on the native grid before cropping.

## Well placement

[![Figure 4. Candidate locations, FE and GeoUNO rankings, well trajectories and operating choices.](images/fig4.png)](images/fig4.png)

**Figure 4.** The location study compares 164 location–rate configurations
across six permeability ensembles. The operating study evaluates nine settings
in each of two ensembles under a 50 MPa limit on P90 absolute injector pressure.

[Placement data](../geouno/resources/source_data/pod512/figures/well-design.csv)
give the shared realization count and all three objectives for each candidate.
[Operating data](../geouno/resources/source_data/pod512/figures/operating.csv)
give the absolute FE and GeoUNO values, feasibility and selected settings for
panels f and g. Panel h shows 100 × (GeoUNO − FE) / FE for each quantity.

## Permeability inference

[![Figure 5. Permeability and forecasts for reservoir 20, with error ratios and timing across 24 reservoirs.](images/fig5.png)](images/fig5.png)

**Figure 5.** The maps compare two priors, MAP, ES-MDA and NUTS against
the reference for `test_20` (`v4m01467_r006`). Its ES-MDA temperature-field
RMSE of 6.748 K ranks 13th among 24 reservoirs. Panel d compares error ratios and panel e shows
mean inference times. The pressure history in f extends beyond the last
observation at 4.02 years. Panels g and h show [absolute field RMSE](../geouno/resources/source_data/pod512/figures/histories.csv)
under the geologic prior and after 1.02, 2.52 and 4.02 years of monitoring.
The whiskers show 95% bootstrap intervals for the mean across 24 reservoirs.

[Permeability arrays](../geouno/resources/source_data/pod512/figures/permeability.npz)
include the geologic prior, locally conditioned prior, ES-MDA mean and FE input
on the log₁₀ scale for permeability in m², plus the 17 monitoring coordinates.

## Monitoring design

[![Figure 6. Forecast errors by monitoring geometry, location count and observed quantities.](images/fig6.png)](images/fig6.png)

**Figure 6.** The three layouts allow multiple wells, one vertical monitoring
well or one inclined monitoring well. For the error ratios, each reservoir's
ten-year forecast RMSE is divided by its own geologic-prior RMSE before
averaging over 24 reservoirs.

[Placement curves](../geouno/resources/source_data/pod512/figures/budgets.csv)
cover panels d–l, with 2–9 locations for multiwell access and 2–33 for
each single-well geometry. The two-location designs share the operating wells.
Bands show 95% intervals from 10,000 reservoir bootstrap samples (seed `20261002`).
[Observation combinations](../geouno/resources/source_data/pod512/figures/observations.csv)
give absolute mean errors and mean ratios for panels m–o at nine guided locations.
The three data sources are temperature histories (T), pressure histories (p)
and local permeability (k). Pressure curves use a logarithmic vertical axis.

## CO₂ storage

[![CO₂ benchmark. Saturation and pressure build-up in four test cases at stored times 12, 18 and 24.](images/co2.png)](images/co2.png)

**Supplementary Figure 12.** The CO₂ model uses 512 modes per field and seed
`20261003`. From top to bottom, the four cases have 22, 5, 16 and 60 active
layers. The input grids show padding, while the field panels show active
layers only, with depth increasing downward. Differences are GeoUNO minus
reference. Each reported score covers 24 times.

[Prediction arrays](../geouno/resources/source_data/pod512/figures/co2_predictions.npz)
contain saturation and pressure build-up in bar at all three displayed times
for test cases 221, 240, 148 and 428. The benchmark inputs, masks and numerical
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
