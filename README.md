# GeoUNO

**Joint neural operator for efficient geothermal forecasting and inference under uncertainty**

Yulong Liu · Jonah Botvinick-Greenhouse · Yunan Yang · Chloé Arson

[Quick start](#quick-start) · [CO₂ predictions](#carbon-storage) · [Figures](docs/FIGURES.md) · [Source data](geouno/resources/source_data) · [Reproduction guide](docs/REPRODUCIBILITY.md)

GeoUNO predicts cooling and pressure changes in geothermal reservoirs. A single
differentiable model links ten-year forecasts to well design and permeability
inference from sparse observations.

[![Figure 1. Reservoir sections, the joint neural operator and its applications.](docs/images/fig1.png)](docs/images/fig1.png)

**Fig. 1** · A shared encoder and two decoders predict temperature and pressure. Each field
uses 512 fixed spatial modes obtained by proper orthogonal decomposition (POD).
[Model and inputs](docs/MODEL.md)

## Quick start

Python 3.10 or newer is required. The example runs on a CPU.

```bash
git clone --depth 1 https://github.com/Yulongggggg/AVF_geothermal.git
cd AVF_geothermal
python -m pip install -e .
geouno download --group core
geouno verify
geouno predict --case test_01 --times 10 --threads 4 --out forecast.npz
```

The core download is about 255 MB. It includes the selected GeoUNO checkpoint,
a permeability prior and 25 reservoir cases. The example saves both predicted fields and their
finite-element (FE) references at the last stored time. For `test_01`, the
reservoir errors are approximately 0.956 K and 0.698 MPa.

Run `geouno paper-numbers` to check the reported values from the bundled data.
This step works offline and needs no model download.

## Geothermal forecasts

[![Figure 2. Four cooling forecasts compared with FE fields, producer temperatures and thermal power.](docs/images/fig2.png)](docs/images/fig2.png)

**Fig. 2** · The rows show cases near the 25th, 50th, 75th and 90th percentiles of
ten-year ensemble-mean cooling RMSE across 532 scenarios with at least four realizations each.

The paired field comparison covers 618 test scenarios. The table reports the mean
RMSE and sample standard deviation across three training runs.

| Evaluation | Cooling (K) | Pressure change (MPa) |
| --- | ---: | ---: |
| Trajectory, 11 times | 0.336 ± 0.004 | 0.432 ± 0.003 |
| Ten-year endpoint | 0.744 ± 0.008 | 0.601 ± 0.007 |

[Eight-model comparison](geouno/resources/source_data/pod512/forward) · [Training and validation](docs/TRAINING.md)

<details>
<summary>Fig. 3 · Pressure changes and injector responses</summary>

[![Figure 3. Pressure forecasts, spatial errors and injector responses.](docs/images/fig3.png)](docs/images/fig3.png)

The error maps show the spatial variation that remains after subtracting the
mean pressure bias printed above each map. [Selected scenarios](geouno/resources/source_data/pod512/figures/scenarios.csv)

</details>

## Carbon storage

[![GeoUNO forecasts of CO₂ gas saturation and pressure build-up at 159 days, 3.63 years and 30 years in test case 428.](docs/images/co2_forecast.png)](docs/images/co2_forecast.png)

**CO₂ plume evolution** · The 512-mode GeoUNO trained on the [U-FNO benchmark](docs/CO2.md)
predicts both fields in test case 428. Radial distance increases to the right
and depth increases downward. Each column uses the same color scale at all three times.

<details>
<summary>Supplementary Fig. 12 · Explore all four cases, inputs, reference fields and errors</summary>

[![Supplementary Figure 12. CO₂ storage inputs, gas saturation, pressure build-up and prediction errors for four test cases.](docs/images/co2.png)](docs/images/co2.png)

The four reservoirs have 22, 5, 16 and 60 active layers. Each triplet shows the
reference, the prediction and the difference (GeoUNO minus reference).
Scores below each case cover all 24 times.

</details>

[Full-resolution figure](docs/images/co2.png) · [Prediction arrays](geouno/resources/source_data/pod512/figures/co2_predictions.npz) · [Seven-model comparison on 500 cases](docs/CO2.md#recompute-the-table-offline)

## Well design

[![Figure 4. Well placement, injection rate and operating choices under permeability uncertainty.](docs/images/fig4.png)](docs/images/fig4.png)

**Fig. 4** · The well placement study compares [164 location–rate combinations](geouno/resources/source_data/pod512/figures/well-design.csv)
across six ensembles. In a separate comparison of [nine operating settings](geouno/resources/source_data/pod512/figures/operating.csv)
per ensemble, GeoUNO and FE select the same feasible setting in both ensembles.
Panel h shows percentage differences relative to FE.

## Inference and monitoring

[![Figure 5. Permeability reconstruction and ten-year forecasts for reservoir 20, with the 24-reservoir comparison.](docs/images/fig5.png)](docs/images/fig5.png)

**Fig. 5** · Combining local permeability measurements with 4.02 years of temperature
and pressure observations reduces mean ten-year field RMSE by **45% for temperature**
and **97% for pressure** relative to the geologic prior across 24 reservoirs.

The following command runs ensemble smoothing with multiple data assimilation
(ES-MDA) at 17 monitoring locations.

```bash
python -m pip install -e ".[esmda]"
geouno run --config multiwell_opt17 --case test_01 --method esmda --threads 4
```

[![Figure 6. Monitoring geometries, placement strategies and seven combinations of observations.](docs/images/fig6.png)](docs/images/fig6.png)

**Fig. 6** · With nine multiwell locations, guided placement reduces mean
near-producer temperature RMSE by **39%** relative to space-filling placement.
The curves and bars show field RMSE divided by geologic-prior RMSE for each
reservoir, then averaged across reservoirs.

[Placement curves](geouno/resources/source_data/pod512/figures/budgets.csv) · [Observation combinations](geouno/resources/source_data/pod512/figures/observations.csv) · [Monitoring duration](geouno/resources/source_data/pod512/figures/histories.csv)

## Code and data

| Task | Resources |
| --- | --- |
| Predict fields from your own inputs | [Input format](docs/MODEL.md) · [Python example](examples/predict_fields.py) |
| Check the experiments | [Reproduction guide](docs/REPRODUCIBILITY.md) · [Run records](protocols) · [Data formats](docs/DATA.md) |
| Estimate permeability | [Prior and likelihood](docs/INVERSE.md) · [Monitoring designs](geouno/monitoring) |
| Train and compare models | [Geothermal protocol](docs/TRAINING.md) · [Public CO₂ benchmark](docs/CO2.md) |

The [downloads](geouno/resources/release_manifest.json) cover the application cases,
trained model and auxiliary data. Training from scratch requires the separate [FE training corpus](geouno/resources/training_final_20261015/corpus_manifest.json).

## Citation and licence

Please cite the [manuscript and software](CITATION.cff) when using this work.
The code is available under the [MIT licence](LICENSE) and the authors’ geothermal
data and weights under [CC BY 4.0](docs/DATA.md#licence).
[Third-party terms](THIRD_PARTY.md) apply to external packages and the CO₂ benchmark.
